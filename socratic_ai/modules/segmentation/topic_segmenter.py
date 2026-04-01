import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import settings


@dataclass
class TopicSegment:
    segment_id: str
    topic_index: int
    sentences: list
    text: str
    word_count: int
    start_sentence_index: int
    end_sentence_index: int
    cohesion_score: float


@dataclass
class SegmentationResult:
    source_hash: str
    total_sentences: int
    total_segments: int
    segments: list
    model_used: str


class TopicSegmenter:
    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = settings.embedding_model
        self.embedding_model = None
        logger.info("TopicSegmenter initialized (lazy load)")

    def _load_model(self):
        if self.embedding_model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.embedding_model = SentenceTransformer(self.model_name)
            logger.info("Embedding model loaded")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _get_cache_path(self, source_hash: str) -> Path:
        return self.processed_dir / f"{source_hash}_segments.json"

    def _load_cached(self, source_hash: str) -> Optional[SegmentationResult]:
        cache_path = self._get_cache_path(source_hash)
        if cache_path.exists():
            logger.info(f"Loading cached segmentation: {cache_path}")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            segments = [TopicSegment(**s) for s in data["segments"]]
            data["segments"] = segments
            return SegmentationResult(**data)
        return None

    def _save_cache(self, result: SegmentationResult):
        cache_path = self._get_cache_path(result.source_hash)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2, ensure_ascii=False)
        logger.info(f"Segmentation cached: {cache_path}")

    def _embed_sentences(self, sentences: list) -> np.ndarray:
        self._load_model()
        logger.info(f"Embedding {len(sentences)} sentences...")
        embeddings = self.embedding_model.encode(
            sentences,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings

    def _compute_similarity_scores(
        self,
        embeddings: np.ndarray,
        window_size: int = 3,
    ) -> list:
        scores = []
        n = len(embeddings)

        for i in range(window_size, n - window_size):
            left_block = embeddings[max(0, i - window_size): i]
            right_block = embeddings[i: min(n, i + window_size)]

            left_mean = left_block.mean(axis=0).reshape(1, -1)
            right_mean = right_block.mean(axis=0).reshape(1, -1)

            sim = cosine_similarity(left_mean, right_mean)[0][0]
            scores.append((i, float(sim)))

        return scores

    def _detect_boundaries(
        self,
        similarity_scores: list,
        threshold: float = None,
        min_segment_size: int = 3,
    ) -> list:
        if not similarity_scores:
            return []

        sim_values = [s[1] for s in similarity_scores]

        if threshold is None:
            mean_sim = np.mean(sim_values)
            std_sim = np.std(sim_values)
            threshold = mean_sim - (0.5 * std_sim)

        logger.info(
            f"Boundary detection: mean={mean_sim:.3f}, "
            f"std={std_sim:.3f}, threshold={threshold:.3f}"
        )

        boundaries = []
        last_boundary = 0

        for idx, sim in similarity_scores:
            if sim < threshold:
                if idx - last_boundary >= min_segment_size:
                    boundaries.append(idx)
                    last_boundary = idx

        return boundaries

    def _build_segments(
        self,
        sentences: list,
        boundaries: list,
        embeddings: np.ndarray,
    ) -> list:
        split_points = [0] + boundaries + [len(sentences)]
        segments = []

        for topic_index, (start, end) in enumerate(
            zip(split_points[:-1], split_points[1:])
        ):
            segment_sentences = sentences[start:end]

            if not segment_sentences:
                continue

            segment_text = " ".join(segment_sentences)
            segment_hash = self._compute_hash(
                f"{segment_text}{topic_index}"
            )[:8]

            segment_embeddings = embeddings[start:end]
            mean_embedding = segment_embeddings.mean(axis=0)

            sentence_sims = []
            for emb in segment_embeddings:
                sim = cosine_similarity(
                    emb.reshape(1, -1),
                    mean_embedding.reshape(1, -1)
                )[0][0]
                sentence_sims.append(float(sim))

            cohesion = float(np.mean(sentence_sims)) if sentence_sims else 0.0

            segments.append(
                TopicSegment(
                    segment_id=f"seg_{topic_index}_{segment_hash}",
                    topic_index=topic_index,
                    sentences=segment_sentences,
                    text=segment_text,
                    word_count=len(segment_text.split()),
                    start_sentence_index=start,
                    end_sentence_index=end - 1,
                    cohesion_score=round(cohesion, 4),
                )
            )

        return segments

    def segment(
        self,
        sentences: list,
        window_size: int = 3,
        threshold: float = None,
        min_segment_size: int = 3,
        use_cache: bool = True,
    ) -> SegmentationResult:
        if not sentences:
            raise ValueError("No sentences provided for segmentation")

        source_hash = self._compute_hash(" ".join(sentences))

        if use_cache:
            cached = self._load_cached(source_hash)
            if cached:
                return cached

        if len(sentences) < min_segment_size * 2:
            logger.warning(
                f"Too few sentences ({len(sentences)}) for segmentation. "
                "Treating as single segment."
            )
            embeddings = self._embed_sentences(sentences)
            segments = self._build_segments(sentences, [], embeddings)
            result = SegmentationResult(
                source_hash=source_hash,
                total_sentences=len(sentences),
                total_segments=len(segments),
                segments=segments,
                model_used=self.model_name,
            )
            self._save_cache(result)
            return result

        embeddings = self._embed_sentences(sentences)
        similarity_scores = self._compute_similarity_scores(
            embeddings, window_size=window_size
        )
        boundaries = self._detect_boundaries(
            similarity_scores,
            threshold=threshold,
            min_segment_size=min_segment_size,
        )

        logger.info(
            f"Detected {len(boundaries)} boundaries "
            f"in {len(sentences)} sentences"
        )

        segments = self._build_segments(sentences, boundaries, embeddings)

        result = SegmentationResult(
            source_hash=source_hash,
            total_sentences=len(sentences),
            total_segments=len(segments),
            segments=segments,
            model_used=self.model_name,
        )

        self._save_cache(result)

        logger.info(
            f"Segmentation complete: {len(sentences)} sentences -> "
            f"{len(segments)} topics"
        )

        return result

    def segment_text(
        self,
        text: str,
        window_size: int = 3,
        min_segment_size: int = 3,
    ) -> SegmentationResult:
        from modules.preprocessing.text_cleaner import TextCleaner
        cleaner = TextCleaner()
        cleaned = cleaner.clean(text)
        return self.segment(
            cleaned.sentences,
            window_size=window_size,
            min_segment_size=min_segment_size,
        )

    def get_segment_texts(self, result: SegmentationResult) -> list:
        return [
            {
                "topic_index": seg.topic_index,
                "segment_id": seg.segment_id,
                "text": seg.text,
                "word_count": seg.word_count,
                "cohesion_score": seg.cohesion_score,
            }
            for seg in result.segments
        ]

    def label_segments(self, result: SegmentationResult) -> list:
        labeled = []
        for seg in result.segments:
            words = [
                w.lower() for w in seg.text.split()
                if len(w) > 4 and w.isalpha()
            ]

            from collections import Counter
            word_freq = Counter(words)
            top_words = [w for w, _ in word_freq.most_common(3)]
            label = " / ".join(top_words) if top_words else f"Topic {seg.topic_index + 1}"

            labeled.append({
                "topic_index": seg.topic_index,
                "label": label,
                "sentence_count": len(seg.sentences),
                "word_count": seg.word_count,
                "cohesion_score": seg.cohesion_score,
            })

        return labeled