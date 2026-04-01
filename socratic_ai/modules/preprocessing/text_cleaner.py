import re
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize


@dataclass
class CleanedText:
    source_hash: str
    original_text: str
    cleaned_text: str
    sentences: list
    tokens: list
    filtered_tokens: list
    word_count_original: int
    word_count_cleaned: int
    sentence_count: int


@dataclass
class TextChunk:
    chunk_id: str
    text: str
    sentences: list
    word_count: int
    chunk_index: int
    total_chunks: int


class TextCleaner:
    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading NLP models for preprocessing...")

        self.nlp = spacy.load("en_core_web_sm")
        self.stop_words = set(stopwords.words("english"))

        self.NOISE_PATTERNS = [
            r"\[Page \d+\]",
            r"http[s]?://\S+",
            r"www\.\S+",
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            r"\s+",
            r"[^\x00-\x7F]+",
            r"\.{3,}",
            r"-{3,}",
            r"={3,}",
            r"\*{3,}",
            r"_{3,}",
            r"#{1,6}\s",
            r"\[\d+\]",
            r"\(\d+\)",
        ]

        logger.info("TextCleaner initialized")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _get_cache_path(self, source_hash: str) -> Path:
        return self.processed_dir / f"{source_hash}_cleaned.json"

    def _load_cached(self, source_hash: str) -> Optional[CleanedText]:
        cache_path = self._get_cache_path(source_hash)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return CleanedText(**data)
        return None

    def _save_cache(self, cleaned: CleanedText):
        cache_path = self._get_cache_path(cleaned.source_hash)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(cleaned), f, indent=2, ensure_ascii=False)

    def remove_noise(self, text: str) -> str:
        cleaned = text

        cleaned = re.sub(r"\[Page \d+\]", "", cleaned)
        cleaned = re.sub(r"http[s]?://\S+", "", cleaned)
        cleaned = re.sub(r"www\.\S+", "", cleaned)
        cleaned = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "", cleaned
        )
        cleaned = re.sub(r"\.{3,}", ".", cleaned)
        cleaned = re.sub(r"-{3,}", " ", cleaned)
        cleaned = re.sub(r"={3,}", " ", cleaned)
        cleaned = re.sub(r"\*{3,}", " ", cleaned)
        cleaned = re.sub(r"_{3,}", " ", cleaned)
        cleaned = re.sub(r"#{1,6}\s", "", cleaned)
        cleaned = re.sub(r"\[\d+\]", "", cleaned)
        cleaned = re.sub(r"\(\d+\)", "", cleaned)
        cleaned = re.sub(r"[^\x00-\x7F]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = cleaned.strip()

        return cleaned

    def normalize_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"([.!?])\s*([A-Za-z])", r"\1 \2", text)
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        return text

    def segment_sentences(self, text: str) -> list:
        try:
            sentences = sent_tokenize(text)
        except Exception:
            sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

        cleaned_sentences = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent.split()) >= 3:
                cleaned_sentences.append(sent)

        return cleaned_sentences

    def tokenize(self, text: str) -> list:
        try:
            tokens = word_tokenize(text.lower())
        except Exception:
            tokens = text.lower().split()
        return tokens

    def remove_stopwords(self, tokens: list) -> list:
        return [
            token for token in tokens
            if token.isalpha()
            and token not in self.stop_words
            and len(token) > 2
        ]

    def lemmatize_tokens(self, tokens: list) -> list:
        text = " ".join(tokens)
        doc = self.nlp(text)
        return [token.lemma_ for token in doc if not token.is_space]
    def remove_video_meta(self, text: str) -> str:
        meta_patterns = [
            r"(?i)welcome\s+to\s+(this|the|our)\s+\w+",
            r"(?i)in\s+this\s+video\s+we\s+(will|are going to|shall)",
            r"(?i)don'?t\s+forget\s+to\s+(like|subscribe|comment)",
            r"(?i)if\s+you\s+(like|enjoyed)\s+this\s+video",
            r"(?i)check\s+out\s+(the|our|this)\s+(description|link|channel|playlist)",
            r"(?i)you\s+can\s+find\s+(the|this|our)\s+(course|material|code|link)",
            r"(?i)let'?s\s+(get\s+started|begin|dive\s+in)",
            r"(?i)so\s+guys",
            r"(?i)hey\s+(guys|everyone|folks|there)",
            r"(?i)make\s+sure\s+to\s+(like|subscribe|comment|follow)",
            r"(?i)in\s+the\s+(next|previous|last)\s+(video|lecture|part|section)",
            # Scenario/story based intros
            r"(?i)imagine\s+you\s+are\s+[^.]+\.",
            r"(?i)imagine\s+you\s+[^.]+\.",
            r"(?i)suppose\s+you\s+are\s+[^.]+\.",
            r"(?i)suppose\s+you\s+[^.]+\.",
            r"(?i)consider\s+a\s+scenario\s+[^.]+\.",
            r"(?i)let'?s\s+say\s+you\s+[^.]+\.",
            r"(?i)for\s+example\s*,?\s+you\s+are\s+[^.]+\.",
            r"(?i)sitting\s+on\s+(a|the)\s+\w+",
            r"(?i)your\s+mom\s+asks\s+[^.]+\.",
            r"(?i)your\s+(mom|dad|friend|teacher)\s+[^.]+\.",
            r"(?i)you\s+are\s+sitting\s+[^.]+\.",
            r"(?i)you\s+are\s+watching\s+[^.]+\.",
            r"(?i)recliner[^.]*\.",
        ]
        cleaned = text
        for pattern in meta_patterns:
            cleaned = re.sub(pattern, " ", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    def clean(self, text: str, use_cache: bool = True) -> CleanedText:
        if not text or not text.strip():
            raise ValueError("Input text is empty")

        source_hash = self._compute_hash(text)

        if use_cache:
            cached = self._load_cached(source_hash)
            if cached:
                logger.info("Loaded cached cleaned text")
                return cached

        logger.info(f"Cleaning text ({len(text)} chars)...")

        denoised = self.remove_noise(text)
        sentences = self.segment_sentences(denoised)
        tokens = self.tokenize(denoised)
        filtered = self.remove_stopwords(tokens)

        cleaned_text = " ".join(sentences)

        result = CleanedText(
            source_hash=source_hash,
            original_text=text,
            cleaned_text=cleaned_text,
            sentences=sentences,
            tokens=tokens,
            filtered_tokens=filtered,
            word_count_original=len(text.split()),
            word_count_cleaned=len(cleaned_text.split()),
            sentence_count=len(sentences),
        )

        self._save_cache(result)

        logger.info(
            f"Cleaning complete: {result.word_count_original} -> "
            f"{result.word_count_cleaned} words, "
            f"{result.sentence_count} sentences"
        )

        return result

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 300,
        overlap: int = 50,
    ) -> list:
        sentences = self.segment_sentences(text)

        if not sentences:
            return []

        chunks = []
        chunk_index = 0
        current_sentences = []
        current_word_count = 0

        for sentence in sentences:
            words_in_sentence = len(sentence.split())

            if (
                current_word_count + words_in_sentence > chunk_size
                and current_sentences
            ):
                chunk_text = " ".join(current_sentences)
                chunk_hash = self._compute_hash(
                    f"{chunk_text}{chunk_index}"
                )[:8]

                chunks.append(
                    TextChunk(
                        chunk_id=f"chunk_{chunk_index}_{chunk_hash}",
                        text=chunk_text,
                        sentences=current_sentences.copy(),
                        word_count=current_word_count,
                        chunk_index=chunk_index,
                        total_chunks=0,
                    )
                )

                overlap_sentences = []
                overlap_words = 0
                for sent in reversed(current_sentences):
                    w = len(sent.split())
                    if overlap_words + w <= overlap:
                        overlap_sentences.insert(0, sent)
                        overlap_words += w
                    else:
                        break

                current_sentences = overlap_sentences
                current_word_count = overlap_words
                chunk_index += 1

            current_sentences.append(sentence)
            current_word_count += words_in_sentence

        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunk_hash = self._compute_hash(f"{chunk_text}{chunk_index}")[:8]
            chunks.append(
                TextChunk(
                    chunk_id=f"chunk_{chunk_index}_{chunk_hash}",
                    text=chunk_text,
                    sentences=current_sentences,
                    word_count=current_word_count,
                    chunk_index=chunk_index,
                    total_chunks=0,
                )
            )

        for chunk in chunks:
            chunk.total_chunks = len(chunks)

        logger.info(
            f"Chunking complete: {len(sentences)} sentences -> "
            f"{len(chunks)} chunks (size={chunk_size}, overlap={overlap})"
        )

        return chunks

    def clean_and_chunk(
        self,
        text: str,
        chunk_size: int = 300,
        overlap: int = 50,
    ) -> tuple:
        cleaned = self.clean(text)
        chunks = self.chunk_text(cleaned.cleaned_text, chunk_size, overlap)
        return cleaned, chunks