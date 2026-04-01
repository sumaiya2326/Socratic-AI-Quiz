from loguru import logger
from modules.embeddings.embedder import Embedder
from modules.vectordb.vector_store import VectorStore
from modules.extraction.concept_extractor import ConceptExtractor
from modules.taxonomy.bloom_classifier import BloomClassifier
from modules.segmentation.topic_segmenter import TopicSegmenter
from modules.preprocessing.text_cleaner import TextCleaner


class KnowledgeBasePipeline:
    def __init__(self):
        self.cleaner = TextCleaner()
        self.segmenter = TopicSegmenter()
        self.extractor = ConceptExtractor()
        self.classifier = BloomClassifier()
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        logger.info("KnowledgeBasePipeline initialized")

    def process_text(
        self,
        text: str,
        source_name: str = "unknown",
        top_n_concepts: int = 10,
    ) -> dict:
        logger.info(f"Processing text from source: {source_name}")

        logger.info("Step 1: Cleaning text...")
        cleaned = self.cleaner.clean(text)

        logger.info("Step 2: Segmenting topics...")
        seg_result = self.segmenter.segment(
            cleaned.sentences,
            window_size=2,
            min_segment_size=2,
        )

        logger.info("Step 3: Extracting concepts...")
        ext_result = self.extractor.extract_from_segments(
            seg_result.segments,
            top_n_per_segment=top_n_concepts,
        )

        if not ext_result.concepts:
            logger.warning("No concepts extracted from text")
            return {
                "source": source_name,
                "sentences": cleaned.sentence_count,
                "segments": seg_result.total_segments,
                "concepts_extracted": 0,
                "concepts_stored": 0,
                "bloom_distribution": {},
            }

        logger.info("Step 4: Classifying Bloom levels...")
        bloom_result = self.classifier.classify_concepts(
            ext_result.concepts
        )

        bloom_map = {
            c.concept_id: {
                "bloom_level": c.bloom_level,
                "bloom_level_number": c.bloom_level_number,
                "confidence": c.confidence,
            }
            for c in bloom_result.classifications
        }

        logger.info("Step 5: Generating embeddings...")
        enriched = self.embedder.embed_concepts(ext_result.concepts)

        logger.info("Step 6: Storing in vector database...")
        stored = self.vector_store.add_concepts_batch(
            enriched_concepts=enriched,
            bloom_classifications=bloom_map,
            source_hash=ext_result.source_hash,
        )

        stats = self.vector_store.get_stats()

        result = {
            "source": source_name,
            "sentences": cleaned.sentence_count,
            "segments": seg_result.total_segments,
            "concepts_extracted": ext_result.total_concepts,
            "concepts_stored": stored,
            "bloom_distribution": bloom_result.level_distribution,
            "total_in_db": stats["total_concepts"],
        }

        logger.info(
            f"Pipeline complete: "
            f"{ext_result.total_concepts} concepts extracted, "
            f"{stored} stored"
        )

        return result

    def search(
        self,
        query: str,
        top_n: int = 5,
        bloom_level: str = None,
        difficulty: str = None,
    ) -> list:
        return self.vector_store.search_by_text(
            query_text=query,
            embedder=self.embedder,
            top_n=top_n,
            bloom_level=bloom_level,
            difficulty=difficulty,
        )

    def get_stats(self) -> dict:
        return self.vector_store.get_stats()