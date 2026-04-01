import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import settings


@dataclass
class EmbeddingResult:
    text: str
    text_hash: str
    embedding: list
    model_used: str
    dimensions: int


class Embedder:
    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = settings.embedding_model
        self.model = None
        self.dimensions = 384
        logger.info(f"Embedder initialized (model={self.model_name})")

    def _load_model(self):
        if self.model is None:
            logger.info(f"Loading SentenceTransformer: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            test_emb = self.model.encode(["test"], convert_to_numpy=True)
            self.dimensions = test_emb.shape[1]
            logger.info(
                f"Embedding model loaded: "
                f"dim={self.dimensions}"
            )

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _get_cache_path(self, text_hash: str) -> Path:
        return self.processed_dir / f"{text_hash}_embedding.json"

    def _load_cached(self, text_hash: str) -> Optional[EmbeddingResult]:
        cache_path = self._get_cache_path(text_hash)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return EmbeddingResult(**data)
        return None

    def _save_cache(self, result: EmbeddingResult):
        cache_path = self._get_cache_path(result.text_hash)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, ensure_ascii=False)

    def embed_text(
        self,
        text: str,
        use_cache: bool = True,
    ) -> EmbeddingResult:
        self._load_model()
        text_hash = self._compute_hash(text)

        if use_cache:
            cached = self._load_cached(text_hash)
            if cached:
                return cached

        embedding = self.model.encode(
            [text],
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )[0]

        result = EmbeddingResult(
            text=text,
            text_hash=text_hash,
            embedding=embedding.tolist(),
            model_used=self.model_name,
            dimensions=self.dimensions,
        )

        self._save_cache(result)
        return result

    def embed_batch(
        self,
        texts: list,
        batch_size: int = 32,
        use_cache: bool = True,
    ) -> list:
        self._load_model()

        results = []
        to_encode_indices = []
        to_encode_texts = []

        for i, text in enumerate(texts):
            text_hash = self._compute_hash(text)
            if use_cache:
                cached = self._load_cached(text_hash)
                if cached:
                    results.append((i, cached))
                    continue
            to_encode_indices.append(i)
            to_encode_texts.append(text)

        if to_encode_texts:
            logger.info(
                f"Encoding {len(to_encode_texts)} texts "
                f"(batch_size={batch_size})..."
            )
            embeddings = self.model.encode(
                to_encode_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=True,
                normalize_embeddings=True,
            )

            for idx, (original_idx, text) in enumerate(
                zip(to_encode_indices, to_encode_texts)
            ):
                text_hash = self._compute_hash(text)
                result = EmbeddingResult(
                    text=text,
                    text_hash=text_hash,
                    embedding=embeddings[idx].tolist(),
                    model_used=self.model_name,
                    dimensions=self.dimensions,
                )
                self._save_cache(result)
                results.append((original_idx, result))

        results.sort(key=lambda x: x[0])
        return [r for _, r in results]

    def embed_concepts(self, concepts: list) -> list:
        texts = []
        for concept in concepts:
            parts = [concept.term]
            if concept.definition:
                parts.append(concept.definition)
            if concept.context:
                parts.append(concept.context[:150])
            texts.append(" | ".join(parts))

        logger.info(f"Embedding {len(concepts)} concepts...")
        embedding_results = self.embed_batch(texts)

        enriched = []
        for concept, emb_result in zip(concepts, embedding_results):
            enriched.append({
                "concept": concept,
                "embedding": emb_result.embedding,
                "text_hash": emb_result.text_hash,
                "dimensions": emb_result.dimensions,
            })

        logger.info(f"Concepts embedded: {len(enriched)}")
        return enriched

    def compute_similarity(
        self,
        text1: str,
        text2: str,
    ) -> float:
        self._load_model()
        emb1 = np.array(self.embed_text(text1).embedding)
        emb2 = np.array(self.embed_text(text2).embedding)
        similarity = float(np.dot(emb1, emb2))
        return round(similarity, 4)

    def compute_similarity_matrix(self, texts: list) -> np.ndarray:
        self._load_model()
        results = self.embed_batch(texts)
        embeddings = np.array([r.embedding for r in results])
        similarity_matrix = np.dot(embeddings, embeddings.T)
        return similarity_matrix

    def get_most_similar(
        self,
        query: str,
        candidates: list,
        top_n: int = 5,
    ) -> list:
        self._load_model()
        query_emb = np.array(self.embed_text(query).embedding)
        candidate_results = self.embed_batch(candidates)
        candidate_embs = np.array([r.embedding for r in candidate_results])

        similarities = np.dot(candidate_embs, query_emb)
        top_indices = np.argsort(similarities)[::-1][:top_n]

        return [
            {
                "text": candidates[i],
                "similarity": round(float(similarities[i]), 4),
                "rank": rank + 1,
            }
            for rank, i in enumerate(top_indices)
        ]