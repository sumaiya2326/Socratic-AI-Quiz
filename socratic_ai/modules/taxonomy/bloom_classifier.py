import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import pickle


BLOOM_LEVELS = {
    "remember": {
        "level": 1,
        "description": "Recall facts and basic concepts",
        "action_verbs": [
            "define", "list", "recall", "recognize", "identify",
            "name", "state", "describe", "memorize", "repeat",
            "reproduce", "match", "label", "select", "arrange",
            "duplicate", "memorize", "order", "outline", "quote",
        ],
        "question_stems": [
            "What is", "Who is", "When did", "Where is",
            "How do you define", "List the", "Name the",
            "Which of the following is", "What are the",
        ],
        "example_concepts": [
            "define acceleration",
            "list newton laws",
            "name the SI unit",
            "what is velocity",
            "recall the formula",
            "identify the term",
            "state the definition",
        ],
    },
    "understand": {
        "level": 2,
        "description": "Explain ideas or concepts",
        "action_verbs": [
            "explain", "summarize", "paraphrase", "describe",
            "classify", "discuss", "interpret", "compare",
            "contrast", "distinguish", "illustrate", "infer",
            "predict", "translate", "convert", "generalize",
        ],
        "question_stems": [
            "Explain why", "Describe how", "What is the difference between",
            "Summarize", "How would you classify", "What does this mean",
            "Compare and contrast", "In your own words",
        ],
        "example_concepts": [
            "explain acceleration",
            "describe the relationship between force and mass",
            "summarize newton second law",
            "compare velocity and speed",
            "interpret the graph of motion",
            "what does acceleration mean",
            "how does gravity work",
        ],
    },
    "apply": {
        "level": 3,
        "description": "Use information in new situations",
        "action_verbs": [
            "apply", "calculate", "use", "solve", "demonstrate",
            "execute", "implement", "operate", "compute",
            "determine", "find", "show", "produce", "construct",
            "develop", "make", "perform", "practice",
        ],
        "question_stems": [
            "Calculate", "Solve for", "Apply the formula",
            "How would you use", "Demonstrate", "Find the value",
            "What would happen if", "Compute the",
            "Using the formula", "Determine the",
        ],
        "example_concepts": [
            "calculate the acceleration",
            "apply newtons second law",
            "solve for force",
            "compute the velocity",
            "use the formula to find",
            "demonstrate the concept",
            "determine the net force",
        ],
    },
    "analyze": {
        "level": 4,
        "description": "Draw connections among ideas",
        "action_verbs": [
            "analyze", "differentiate", "examine", "break down",
            "investigate", "distinguish", "deconstruct", "compare",
            "contrast", "separate", "organize", "attribute",
            "outline", "relate", "prioritize", "infer",
        ],
        "question_stems": [
            "Analyze why", "What are the components of",
            "How does this relate to", "What evidence supports",
            "Distinguish between", "Break down the",
            "Examine the relationship", "What factors influence",
            "Why does", "How would you differentiate",
        ],
        "example_concepts": [
            "analyze the factors affecting acceleration",
            "examine the relationship between force and motion",
            "distinguish between mass and weight",
            "break down the components of velocity",
            "investigate why objects fall",
            "compare different types of forces",
            "what factors influence gravitational force",
        ],
    },
}


@dataclass
class BloomClassification:
    concept_id: str
    term: str
    bloom_level: str
    bloom_level_number: int
    confidence: float
    all_scores: dict
    classification_method: str


@dataclass
class ClassificationResult:
    source_hash: str
    total_classified: int
    classifications: list
    level_distribution: dict


class BloomClassifier:

    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = None
        self.embedding_model_name = "all-MiniLM-L6-v2"
        self.level_embeddings = {}
        self._build_level_embeddings_on_load = True
        logger.info("BloomClassifier initialized (lazy load)")

    def _load_model(self):
        if self.embedding_model is None:
            logger.info("Loading embedding model for Bloom classifier...")
            self.embedding_model = SentenceTransformer(
                self.embedding_model_name
            )
            self._build_level_reference_embeddings()
            logger.info("BloomClassifier model ready")

    def _build_level_reference_embeddings(self):
        logger.info("Building Bloom level reference embeddings...")
        for level_name, level_data in BLOOM_LEVELS.items():
            reference_texts = (
                level_data["example_concepts"]
                + level_data["action_verbs"]
                + level_data["question_stems"]
            )
            embeddings = self.embedding_model.encode(
                reference_texts,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            self.level_embeddings[level_name] = embeddings
        logger.info("Reference embeddings built for all 4 Bloom levels")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _extract_features(self, text: str) -> dict:
        text_lower = text.lower()
        features = {}

        for level_name, level_data in BLOOM_LEVELS.items():
            verb_count = sum(
                1 for verb in level_data["action_verbs"]
                if verb in text_lower
            )
            features[f"{level_name}_verb_count"] = verb_count

        features["has_calculate"] = int(
            any(w in text_lower for w in ["calculat", "comput", "solv", "find"])
        )
        features["has_explain"] = int(
            any(w in text_lower for w in ["explain", "describ", "summar"])
        )
        features["has_analyze"] = int(
            any(w in text_lower for w in ["analyz", "examin", "investigat"])
        )
        features["has_define"] = int(
            any(w in text_lower for w in ["defin", "what is", "name", "list"])
        )
        features["word_count"] = len(text.split())
        features["has_question_mark"] = int("?" in text)
        features["has_formula"] = int(
            any(c in text for c in ["=", "+", "-", "*", "/", "^"])
        )

        return features

    def _classify_by_similarity(self, text: str) -> dict:
        self._load_model()

        text_embedding = self.embedding_model.encode(
            [text],
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        level_scores = {}
        for level_name, ref_embeddings in self.level_embeddings.items():
            sims = cosine_similarity(text_embedding, ref_embeddings)[0]
            level_scores[level_name] = float(np.mean(sims))

        total = sum(level_scores.values())
        if total > 0:
            normalized = {k: v / total for k, v in level_scores.items()}
        else:
            normalized = {k: 0.25 for k in level_scores}

        return normalized

    def _classify_by_verbs(self, text: str) -> dict:
        text_lower = text.lower()
        level_scores = {}

        for level_name, level_data in BLOOM_LEVELS.items():
            score = 0.0
            for verb in level_data["action_verbs"]:
                if verb in text_lower:
                    score += 1.0
            level_scores[level_name] = score

        total = sum(level_scores.values())
        if total > 0:
            return {k: v / total for k, v in level_scores.items()}

        return {k: 0.25 for k in BLOOM_LEVELS}

    def _combine_scores(
        self,
        similarity_scores: dict,
        verb_scores: dict,
        sim_weight: float = 0.7,
        verb_weight: float = 0.3,
    ) -> dict:
        combined = {}
        for level in BLOOM_LEVELS:
            combined[level] = (
                sim_weight * similarity_scores.get(level, 0.0)
                + verb_weight * verb_scores.get(level, 0.0)
            )

        total = sum(combined.values())
        if total > 0:
            combined = {k: v / total for k, v in combined.items()}

        return combined

    def classify_concept(
        self,
        term: str,
        context: str = "",
        definition: str = "",
    ) -> BloomClassification:
        self._load_model()

        text_parts = [term]
        if definition:
            text_parts.append(definition)
        if context:
            text_parts.append(context[:200])
        full_text = " ".join(text_parts)

        similarity_scores = self._classify_by_similarity(full_text)
        verb_scores = self._classify_by_verbs(full_text)
        combined_scores = self._combine_scores(similarity_scores, verb_scores)

        best_level = max(combined_scores, key=combined_scores.get)
        confidence = combined_scores[best_level]

        concept_id = self._compute_hash(term)[:8]

        return BloomClassification(
            concept_id=f"bloom_{concept_id}",
            term=term,
            bloom_level=best_level,
            bloom_level_number=BLOOM_LEVELS[best_level]["level"],
            confidence=round(confidence, 4),
            all_scores={k: round(v, 4) for k, v in combined_scores.items()},
            classification_method="similarity+verb",
        )

    def classify_concepts(
        self,
        concepts: list,
        use_cache: bool = True,
    ) -> ClassificationResult:
        all_terms = " ".join([c.term for c in concepts])
        source_hash = self._compute_hash(all_terms)

        cache_path = self.processed_dir / f"{source_hash}_bloom.json"
        if use_cache and cache_path.exists():
            logger.info("Loading cached Bloom classifications")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            classifications = [
                BloomClassification(**c) for c in data["classifications"]
            ]
            data["classifications"] = classifications
            return ClassificationResult(**data)

        classifications = []
        level_counts = {level: 0 for level in BLOOM_LEVELS}

        for concept in concepts:
            classification = self.classify_concept(
                term=concept.term,
                context=concept.context,
                definition=concept.definition,
            )
            classifications.append(classification)
            level_counts[classification.bloom_level] += 1

        total = len(classifications)
        level_distribution = {
            k: round(v / total, 3) if total > 0 else 0
            for k, v in level_counts.items()
        }

        result = ClassificationResult(
            source_hash=source_hash,
            total_classified=total,
            classifications=classifications,
            level_distribution=level_distribution,
        )

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2, ensure_ascii=False)

        logger.info(
            f"Bloom classification complete: {total} concepts, "
            f"distribution={level_distribution}"
        )

        return result

    def get_concepts_by_level(
        self,
        result: ClassificationResult,
        level: str,
    ) -> list:
        level = level.lower()
        if level not in BLOOM_LEVELS:
            raise ValueError(
                f"Invalid level: {level}. "
                f"Choose from: {list(BLOOM_LEVELS.keys())}"
            )
        return [
            c for c in result.classifications
            if c.bloom_level == level
        ]

    def suggest_question_stem(self, bloom_level: str) -> list:
        bloom_level = bloom_level.lower()
        if bloom_level not in BLOOM_LEVELS:
            return ["What is"]
        return BLOOM_LEVELS[bloom_level]["question_stems"]

    def get_level_info(self, bloom_level: str) -> dict:
        bloom_level = bloom_level.lower()
        if bloom_level not in BLOOM_LEVELS:
            raise ValueError(f"Invalid level: {bloom_level}")
        return BLOOM_LEVELS[bloom_level]