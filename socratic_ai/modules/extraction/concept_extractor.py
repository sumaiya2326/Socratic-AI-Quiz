import json
import hashlib
import re
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import spacy
from keybert import KeyBERT
from sentence_transformers import SentenceTransformer


@dataclass
class Concept:
    concept_id: str
    term: str
    definition: str
    context: str
    relevance_score: float
    source_segment_id: str
    extraction_method: str


@dataclass
class ExtractionResult:
    source_hash: str
    total_concepts: int
    concepts: list
    model_used: str


class ConceptExtractor:

    DEFINITION_PATTERNS = [
        r"([A-Za-z\s]+)\s+is\s+defined\s+as\s+([^.]+\.)",
        r"([A-Za-z\s]+)\s+refers\s+to\s+([^.]+\.)",
        r"([A-Za-z\s]+)\s+is\s+known\s+as\s+([^.]+\.)",
        r"([A-Za-z\s]+)\s+means\s+([^.]+\.)",
        r"([A-Za-z\s]+)\s+is\s+the\s+([^.]+\.)",
        r"([A-Za-z\s]+)\s+are\s+defined\s+as\s+([^.]+\.)",
        r"([A-Za-z\s]+)\s+can\s+be\s+defined\s+as\s+([^.]+\.)",
        r"([A-Za-z\s]+),\s+which\s+is\s+([^.]+\.)",
    ]

    STOP_TERMS = {
        "this", "that", "these", "those", "there", "here",
    "example", "figure", "table", "note", "section",
    "chapter", "page", "equation", "following", "above",
    "below", "however", "therefore", "thus", "hence",
    # Video/lecture meta
    "video", "lecture", "course", "material", "slide", "slides",
    "description", "manual", "link", "click", "watch", "subscribe",
    "channel", "playlist", "tutorial", "intro", "introduction",
    # Generic fragments
    "means", "things", "something", "anything", "everything",
    "way", "ways", "kind", "kinds", "type", "types",
    "part", "parts", "lot", "lots", "bit", "bits",
    "use", "uses", "used", "give", "gives", "given",
    }

    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.nlp = None
        self.kw_model = None
        self.embedding_model_name = "all-MiniLM-L6-v2"
        logger.info("ConceptExtractor initialized (lazy load)")

    def _load_models(self):
        if self.nlp is None:
            logger.info("Loading spaCy model...")
            self.nlp = spacy.load("en_core_web_sm")

        if self.kw_model is None:
            logger.info("Loading KeyBERT model...")
            sentence_model = SentenceTransformer(self.embedding_model_name)
            self.kw_model = KeyBERT(model=sentence_model)
            logger.info("KeyBERT model loaded")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _get_cache_path(self, source_hash: str) -> Path:
        return self.processed_dir / f"{source_hash}_concepts.json"

    def _load_cached(self, source_hash: str) -> Optional[ExtractionResult]:
        cache_path = self._get_cache_path(source_hash)
        if cache_path.exists():
            logger.info(f"Loading cached concepts: {cache_path}")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            concepts = [Concept(**c) for c in data["concepts"]]
            data["concepts"] = concepts
            return ExtractionResult(**data)
        return None

    def _save_cache(self, result: ExtractionResult):
        cache_path = self._get_cache_path(result.source_hash)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2, ensure_ascii=False)
        logger.info(f"Concepts cached: {cache_path}")

    def _is_valid_term(self, term: str) -> bool:
        term_stripped = term.strip()
        term_lower = term_stripped.lower()
        words = term_lower.split()

        if len(term_stripped) < 3:
          return False
    # Single word too short
        if len(words) == 1 and len(term_stripped) < 5:
          return False
        if term_lower in self.STOP_TERMS:
          return False
    # Catch phrases containing stop terms e.g. "k means" -> "means" is stop
        if len(words) > 1 and all(w in self.STOP_TERMS for w in words):
          return False
        if not any(c.isalpha() for c in term_stripped):
          return False
        if re.match(r"^\d+$", term_stripped):
          return False
    # Generic single verbs
        generic_singles = {
          "means", "gives", "takes", "makes", "gets", "puts",
          "uses", "finds", "shows", "tells", "works", "runs",
          "used", "given", "taken", "made", "found", "shown",
        }
        if len(words) == 1 and term_lower in generic_singles:
          return False
        return True
    
    def extract_keyphrases(
    self,
    text: str,
    top_n: int = 10,
    diversity: float = 0.5,
) -> list:
        self._load_models()

        if len(text.split()) < 5:
            return []

        try:
            # Prefer 2-4 word technical phrases
            multi_keywords = self.kw_model.extract_keywords(
                text,
                keyphrase_ngram_range=(2, 4),
                stop_words="english",
                use_mmr=True,
                diversity=diversity,
                top_n=top_n,
            )
            # Also get important single technical words
            single_keywords = self.kw_model.extract_keywords(
                text,
                keyphrase_ngram_range=(1, 1),
                stop_words="english",
                use_mmr=True,
                diversity=0.3,
                top_n=top_n,
            )

            # Merge, deduplicate, filter
            seen = set()
            merged = []
            for term, score in multi_keywords + single_keywords:
                if term.lower() not in seen and self._is_valid_term(term):
                    seen.add(term.lower())
                    merged.append((term, score))

            merged.sort(key=lambda x: x[1], reverse=True)
            return merged[:top_n]

        except Exception as e:
            logger.warning(f"KeyBERT extraction failed: {e}")
            return []

    def extract_definitions(self, text: str) -> list:
        definitions = []

        for pattern in self.DEFINITION_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                term = match.group(1).strip()
                definition = match.group(2).strip()

                term = re.sub(r"\s+", " ", term)
                term = term.strip(".,;:\"'()")

                if (
                    self._is_valid_term(term)
                    and len(term.split()) <= 5
                    and len(definition) > 10
                ):
                    definitions.append({
                        "term": term,
                        "definition": definition,
                        "pattern": pattern[:30],
                    })

        seen_terms = set()
        unique_definitions = []
        for d in definitions:
            term_lower = d["term"].lower()
            if term_lower not in seen_terms:
                seen_terms.add(term_lower)
                unique_definitions.append(d)

        return unique_definitions

    def extract_named_entities(self, text: str) -> list:
        self._load_models()
        doc = self.nlp(text)

        entities = []
        seen = set()

        for ent in doc.ents:
            if ent.label_ in {"ORG", "PERSON", "GPE", "WORK_OF_ART"}:
                continue
            term = ent.text.strip()
            if self._is_valid_term(term) and term.lower() not in seen:
                seen.add(term.lower())
                entities.append({
                    "term": term,
                    "label": ent.label_,
                    "context": text[
                        max(0, ent.start_char - 50):
                        min(len(text), ent.end_char + 50)
                    ].strip(),
                })

        return entities

    def _find_context(self, term: str, text: str, window: int = 150) -> str:
        idx = text.lower().find(term.lower())
        if idx == -1:
            return text[:window].strip()
        start = max(0, idx - window // 2)
        end = min(len(text), idx + len(term) + window // 2)
        return text[start:end].strip()

    def extract_from_segment(
        self,
        segment_text: str,
        segment_id: str,
        top_n: int = 8,
    ) -> list:
        self._load_models()
        concepts = []
        seen_terms = set()

        definitions = self.extract_definitions(segment_text)
        for defn in definitions:
            term = defn["term"]
            term_lower = term.lower()

            if term_lower in seen_terms:
                continue
            seen_terms.add(term_lower)

            concept_id = self._compute_hash(f"{term}{segment_id}")[:8]
            concepts.append(
                Concept(
                    concept_id=f"con_{concept_id}",
                    term=term,
                    definition=defn["definition"],
                    context=self._find_context(term, segment_text),
                    relevance_score=1.0,
                    source_segment_id=segment_id,
                    extraction_method="definition_pattern",
                )
            )

        keyphrases = self.extract_keyphrases(segment_text, top_n=top_n)
        for term, score in keyphrases:
            term_lower = term.lower()

            if term_lower in seen_terms:
                continue
            seen_terms.add(term_lower)

            definition = ""
            for defn in definitions:
                if term_lower in defn["term"].lower():
                    definition = defn["definition"]
                    break

            concept_id = self._compute_hash(f"{term}{segment_id}")[:8]
            concepts.append(
                Concept(
                    concept_id=f"con_{concept_id}",
                    term=term,
                    definition=definition,
                    context=self._find_context(term, segment_text),
                    relevance_score=round(float(score), 4),
                    source_segment_id=segment_id,
                    extraction_method="keybert",
                )
            )

        return concepts

    def extract_from_segments(
        self,
        segments: list,
        top_n_per_segment: int = 8,
        use_cache: bool = True,
    ) -> ExtractionResult:
        all_text = " ".join([s.text for s in segments])
        source_hash = self._compute_hash(all_text)

        if use_cache:
            cached = self._load_cached(source_hash)
            if cached:
                return cached

        all_concepts = []

        for segment in segments:
            logger.info(
                f"Extracting concepts from segment "
                f"{segment.topic_index} ({segment.word_count} words)..."
            )
            concepts = self.extract_from_segment(
                segment.text,
                segment.segment_id,
                top_n=top_n_per_segment,
            )
            all_concepts.extend(concepts)
            logger.info(
                f"  Segment {segment.topic_index}: "
                f"{len(concepts)} concepts extracted"
            )

        all_concepts = self._deduplicate_concepts(all_concepts)

        result = ExtractionResult(
            source_hash=source_hash,
            total_concepts=len(all_concepts),
            concepts=all_concepts,
            model_used=self.embedding_model_name,
        )

        self._save_cache(result)

        logger.info(
            f"Extraction complete: {result.total_concepts} unique concepts"
        )

        return result

    def _deduplicate_concepts(self, concepts: list) -> list:
        seen = {}

        for concept in concepts:
            term_lower = concept.term.lower()

            if term_lower not in seen:
                seen[term_lower] = concept
            else:
                existing = seen[term_lower]
                if not existing.definition and concept.definition:
                    seen[term_lower] = concept
                elif concept.relevance_score > existing.relevance_score:
                    if not existing.definition:
                        seen[term_lower] = concept

        return list(seen.values())

    def extract_from_text(
        self,
        text: str,
        top_n: int = 15,
        use_cache: bool = True,
    ) -> ExtractionResult:
        source_hash = self._compute_hash(text)

        if use_cache:
            cached = self._load_cached(source_hash)
            if cached:
                return cached

        from modules.segmentation.topic_segmenter import TopicSegmenter
        segmenter = TopicSegmenter()
        seg_result = segmenter.segment_text(text)

        return self.extract_from_segments(
            seg_result.segments,
            top_n_per_segment=top_n,
            use_cache=False,
        )