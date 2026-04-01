import json
import hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from loguru import logger

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings


@dataclass
class ConceptRecord:
    concept_id: str
    term: str
    definition: str
    context: str
    bloom_level: str
    bloom_level_number: int
    difficulty: str
    relevance_score: float
    source_segment_id: str
    source_hash: str
    extraction_method: str


@dataclass
class SearchResult:
    concept_id: str
    term: str
    definition: str
    context: str
    bloom_level: str
    difficulty: str
    similarity_score: float
    rank: int


class VectorStore:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    DIFFICULTY_MAP = {
        "remember": "easy",
        "understand": "easy",
        "apply": "medium",
        "analyze": "hard",
    }

    def __init__(self):
        if hasattr(self, 'collection') and self.collection is not None:
            return
        self.vector_dir = Path(settings.vector_dir)
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = settings.chroma_collection
        self.client = None
        self.collection = None
        self._initialize_client()
        logger.info(
            f"VectorStore initialized "
            f"(collection={self.collection_name})"
        )

    def _initialize_client(self):
        try:
            self.client = chromadb.PersistentClient(
                path=str(self.vector_dir),
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            count = self.collection.count()
            logger.info(
                f"ChromaDB connected: "
                f"{count} concepts in collection"
            )
        except Exception as e:
            logger.error(f"ChromaDB initialization failed: {e}")
            raise

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def add_concept(
        self,
        concept_id: str,
        term: str,
        definition: str,
        context: str,
        bloom_level: str,
        bloom_level_number: int,
        relevance_score: float,
        source_segment_id: str,
        source_hash: str,
        extraction_method: str,
        embedding: list,
    ) -> bool:
        try:
            difficulty = self.DIFFICULTY_MAP.get(
                bloom_level.lower(), "medium"
            )

            document = f"{term} | {definition} | {context[:200]}"

            metadata = {
                "term": term,
                "definition": definition[:500] if definition else "",
                "context": context[:500] if context else "",
                "bloom_level": bloom_level,
                "bloom_level_number": bloom_level_number,
                "difficulty": difficulty,
                "relevance_score": float(relevance_score),
                "source_segment_id": source_segment_id,
                "source_hash": source_hash,
                "extraction_method": extraction_method,
            }

            self.collection.upsert(
                ids=[concept_id],
                embeddings=[embedding],
                documents=[document],
                metadatas=[metadata],
            )

            return True

        except Exception as e:
            logger.error(f"Failed to add concept {concept_id}: {e}")
            return False

    def add_concepts_batch(
        self,
        enriched_concepts: list,
        bloom_classifications: dict,
        source_hash: str,
        source_name: str = "",
    ) -> int:
        added = 0
        ids = []
        embeddings = []
        documents = []
        metadatas = []

        for item in enriched_concepts:
            concept = item["concept"]
            embedding = item["embedding"]
            concept_id = concept.concept_id

            bloom_info = bloom_classifications.get(concept_id, {})
            bloom_level = bloom_info.get("bloom_level", "understand")
            bloom_level_number = bloom_info.get("bloom_level_number", 2)
            difficulty = self.DIFFICULTY_MAP.get(bloom_level, "medium")

            document = (
                f"{concept.term} | "
                f"{concept.definition} | "
                f"{concept.context[:200]}"
            )

            metadata = {
                "term": concept.term,
                "definition": (
                    concept.definition[:500]
                    if concept.definition else ""
                ),
                "context": (
                    concept.context[:500]
                    if concept.context else ""
                ),
                "bloom_level": bloom_level,
                "bloom_level_number": int(bloom_level_number),
                "difficulty": difficulty,
                "relevance_score": float(concept.relevance_score),
                "source_segment_id": concept.source_segment_id,
                "source_hash": source_hash,
                "extraction_method": concept.extraction_method,
                "source_name": source_name,
            }

            ids.append(concept_id)
            embeddings.append(embedding)
            documents.append(document)
            metadatas.append(metadata)

        if ids:
            try:
                self.collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=metadatas,
                )
                added = len(ids)
                logger.info(
                    f"Batch upserted {added} concepts "
                    f"into vector store"
                )
            except Exception as e:
                logger.error(f"Batch upsert failed: {e}")

        return added

    def search(
        self,
        query_embedding: list,
        top_n: int = 5,
        bloom_level: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> list:
        where_filter = {}

        if bloom_level and difficulty:
            where_filter = {
                "$and": [
                    {"bloom_level": {"$eq": bloom_level}},
                    {"difficulty": {"$eq": difficulty}},
                ]
            }
        elif bloom_level:
            where_filter = {"bloom_level": {"$eq": bloom_level}}
        elif difficulty:
            where_filter = {"difficulty": {"$eq": difficulty}}

        try:
            query_kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": min(top_n, self.collection.count()),
                "include": ["metadatas", "distances", "documents"],
            }

            if where_filter:
                query_kwargs["where"] = where_filter

            results = self.collection.query(**query_kwargs)

            search_results = []
            if results and results["ids"] and results["ids"][0]:
                for rank, (
                    concept_id,
                    metadata,
                    distance,
                ) in enumerate(
                    zip(
                        results["ids"][0],
                        results["metadatas"][0],
                        results["distances"][0],
                    )
                ):
                    similarity = round(1.0 - float(distance), 4)
                    search_results.append(
                        SearchResult(
                            concept_id=concept_id,
                            term=metadata.get("term", ""),
                            definition=metadata.get("definition", ""),
                            context=metadata.get("context", ""),
                            bloom_level=metadata.get("bloom_level", ""),
                            difficulty=metadata.get("difficulty", ""),
                            similarity_score=similarity,
                            rank=rank + 1,
                        )
                    )

            return search_results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def search_by_text(
        self,
        query_text: str,
        embedder,
        top_n: int = 5,
        bloom_level: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> list:
        query_emb = embedder.embed_text(query_text)
        return self.search(
            query_embedding=query_emb.embedding,
            top_n=top_n,
            bloom_level=bloom_level,
            difficulty=difficulty,
        )

    def get_concept_by_id(self, concept_id: str) -> Optional[dict]:
        try:
            result = self.collection.get(
                ids=[concept_id],
                include=["metadatas", "documents"],
            )
            if result and result["ids"]:
                return {
                    "concept_id": result["ids"][0],
                    "metadata": result["metadatas"][0],
                    "document": result["documents"][0],
                }
            return None
        except Exception as e:
            logger.error(f"Get concept failed: {e}")
            return None

    def get_all_concepts(self) -> list:
        try:
            count = self.collection.count()
            if count == 0:
                return []

            result = self.collection.get(
                include=["metadatas", "documents"],
                limit=count,
            )

            concepts = []
            for concept_id, metadata, document in zip(
                result["ids"],
                result["metadatas"],
                result["documents"],
            ):
                concepts.append({
                    "concept_id": concept_id,
                    "metadata": metadata,
                    "document": document,
                })

            return concepts

        except Exception as e:
            logger.error(f"Get all concepts failed: {e}")
            return []

    def get_concepts_by_bloom_level(self, bloom_level: str) -> list:
        try:
            count = self.collection.count()
            if count == 0:
                return []

            result = self.collection.get(
                where={"bloom_level": {"$eq": bloom_level}},
                include=["metadatas"],
                limit=count,
            )

            return [
                {"concept_id": cid, "metadata": meta}
                for cid, meta in zip(
                    result["ids"], result["metadatas"]
                )
            ]
        except Exception as e:
            logger.error(f"Filter by bloom level failed: {e}")
            return []

    def get_stats(self) -> dict:
        try:
            total = self.collection.count()
            if total == 0:
                return {
                    "total_concepts": 0,
                    "by_bloom_level": {},
                    "by_difficulty": {},
                }

            all_concepts = self.get_all_concepts()
            bloom_counts = {}
            difficulty_counts = {}

            for item in all_concepts:
                meta = item["metadata"]
                bl = meta.get("bloom_level", "unknown")
                diff = meta.get("difficulty", "unknown")
                bloom_counts[bl] = bloom_counts.get(bl, 0) + 1
                difficulty_counts[diff] = difficulty_counts.get(diff, 0) + 1

            return {
                "total_concepts": total,
                "by_bloom_level": bloom_counts,
                "by_difficulty": difficulty_counts,
            }

        except Exception as e:
            logger.error(f"Stats failed: {e}")
            return {"total_concepts": 0}

    def delete_concept(self, concept_id: str) -> bool:
        try:
            self.collection.delete(ids=[concept_id])
            return True
        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return False

    def reset_collection(self) -> bool:
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.warning(
                f"Collection '{self.collection_name}' reset"
            )
            return True
        except Exception as e:
            logger.error(f"Reset failed: {e}")
            return False

    def count(self) -> int:
        try:
            return self.collection.count()
        except Exception:
            return 0