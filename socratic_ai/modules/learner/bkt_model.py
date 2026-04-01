import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger


@dataclass
class ConceptMastery:
    concept_id: str
    concept_term: str
    bloom_level: str
    p_knowledge: float
    p_learn: float
    p_slip: float
    p_guess: float
    attempts: int
    correct: int
    incorrect: int
    mastery_reached: bool
    last_updated: str


@dataclass
class LearnerProfile:
    learner_id: str
    total_attempts: int
    total_correct: int
    overall_accuracy: float
    mastered_concepts: list
    weak_concepts: list
    recommended_concepts: list
    bloom_performance: dict
    difficulty_performance: dict
    concept_masteries: dict


@dataclass
class LearnerUpdate:
    learner_id: str
    concept_term: str
    bloom_level: str
    was_correct: bool
    p_knowledge_before: float
    p_knowledge_after: float
    mastery_reached: bool
    recommended_next: list


class BKTModel:
    MASTERY_THRESHOLD = 0.80
    MIN_ATTEMPTS_FOR_MASTERY = 2

    DEFAULT_PARAMS = {
        "p_init": 0.30,
        "p_learn": 0.20,
        "p_slip": 0.10,
        "p_guess": 0.20,
    }

    BLOOM_PARAMS = {
        "remember": {
            "p_init": 0.40,
            "p_learn": 0.25,
            "p_slip": 0.08,
            "p_guess": 0.25,
        },
        "understand": {
            "p_init": 0.30,
            "p_learn": 0.20,
            "p_slip": 0.10,
            "p_guess": 0.20,
        },
        "apply": {
            "p_init": 0.20,
            "p_learn": 0.15,
            "p_slip": 0.12,
            "p_guess": 0.15,
        },
        "analyze": {
            "p_init": 0.15,
            "p_learn": 0.12,
            "p_slip": 0.15,
            "p_guess": 0.10,
        },
    }

    def __init__(self, learner_dir: str = "data/processed"):
        self.learner_dir = Path(learner_dir)
        self.learner_dir.mkdir(parents=True, exist_ok=True)
        self.profiles = {}
        logger.info("BKTModel initialized")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()[:16]

    def _get_profile_path(self, learner_id: str) -> Path:
        return self.learner_dir / f"{learner_id}_learner.json"

    def _get_timestamp(self) -> str:
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def create_learner(self, learner_id: str) -> LearnerProfile:
        profile = LearnerProfile(
            learner_id=learner_id,
            total_attempts=0,
            total_correct=0,
            overall_accuracy=0.0,
            mastered_concepts=[],
            weak_concepts=[],
            recommended_concepts=[],
            bloom_performance={
                "remember": {"correct": 0, "total": 0, "accuracy": 0.0},
                "understand": {"correct": 0, "total": 0, "accuracy": 0.0},
                "apply": {"correct": 0, "total": 0, "accuracy": 0.0},
                "analyze": {"correct": 0, "total": 0, "accuracy": 0.0},
            },
            difficulty_performance={
                "easy": {"correct": 0, "total": 0, "accuracy": 0.0},
                "medium": {"correct": 0, "total": 0, "accuracy": 0.0},
                "hard": {"correct": 0, "total": 0, "accuracy": 0.0},
            },
            concept_masteries={},
        )

        self.profiles[learner_id] = profile
        self._save_profile(profile)

        logger.info(f"Learner profile created: {learner_id}")
        return profile

    def load_learner(
        self, learner_id: str
    ) -> Optional[LearnerProfile]:
        if learner_id in self.profiles:
            return self.profiles[learner_id]

        path = self._get_profile_path(learner_id)
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            concept_masteries = {}
            for term, mastery_data in data.get(
                "concept_masteries", {}
            ).items():
                concept_masteries[term] = ConceptMastery(
                    **mastery_data
                )
            data["concept_masteries"] = concept_masteries

            profile = LearnerProfile(**data)
            self.profiles[learner_id] = profile
            return profile

        return None

    def get_or_create_learner(self, learner_id: str) -> LearnerProfile:
        profile = self.load_learner(learner_id)
        if not profile:
            profile = self.create_learner(learner_id)
        return profile

    def _save_profile(self, profile: LearnerProfile):
        path = self._get_profile_path(profile.learner_id)
        data = asdict(profile)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _get_or_create_mastery(
        self,
        profile: LearnerProfile,
        concept_term: str,
        bloom_level: str,
    ) -> ConceptMastery:
        if concept_term in profile.concept_masteries:
            return profile.concept_masteries[concept_term]

        params = self.BLOOM_PARAMS.get(
            bloom_level,
            self.DEFAULT_PARAMS,
        )

        concept_id = self._compute_hash(concept_term)[:8]

        mastery = ConceptMastery(
            concept_id=f"con_{concept_id}",
            concept_term=concept_term,
            bloom_level=bloom_level,
            p_knowledge=params["p_init"],
            p_learn=params["p_learn"],
            p_slip=params["p_slip"],
            p_guess=params["p_guess"],
            attempts=0,
            correct=0,
            incorrect=0,
            mastery_reached=False,
            last_updated=self._get_timestamp(),
        )

        profile.concept_masteries[concept_term] = mastery
        return mastery

    def _bkt_update(
        self,
        mastery: ConceptMastery,
        is_correct: bool,
    ) -> float:
        p_k = mastery.p_knowledge
        p_l = mastery.p_learn
        p_s = mastery.p_slip
        p_g = mastery.p_guess

        if is_correct:
            p_obs = p_k * (1 - p_s) + (1 - p_k) * p_g
            if p_obs > 0:
                p_k_given_obs = (p_k * (1 - p_s)) / p_obs
            else:
                p_k_given_obs = p_k
        else:
            p_obs = p_k * p_s + (1 - p_k) * (1 - p_g)
            if p_obs > 0:
                p_k_given_obs = (p_k * p_s) / p_obs
            else:
                p_k_given_obs = p_k

        p_k_new = p_k_given_obs + (1 - p_k_given_obs) * p_l
        p_k_new = max(0.0, min(1.0, p_k_new))

        return round(p_k_new, 4)

    def update(
        self,
        learner_id: str,
        concept_term: str,
        bloom_level: str,
        is_correct: bool,
        difficulty: str = "medium",
    ) -> LearnerUpdate:
        profile = self.get_or_create_learner(learner_id)
        mastery = self._get_or_create_mastery(
            profile, concept_term, bloom_level
        )

        p_knowledge_before = mastery.p_knowledge
        p_knowledge_after = self._bkt_update(mastery, is_correct)

        mastery.p_knowledge = p_knowledge_after
        mastery.attempts += 1
        mastery.last_updated = self._get_timestamp()

        if is_correct:
            mastery.correct += 1
        else:
            mastery.incorrect += 1

        mastery_reached = (
            p_knowledge_after >= self.MASTERY_THRESHOLD
            and mastery.attempts >= self.MIN_ATTEMPTS_FOR_MASTERY
        )
        mastery.mastery_reached = mastery_reached

        profile.concept_masteries[concept_term] = mastery
        profile.total_attempts += 1

        if is_correct:
            profile.total_correct += 1

        profile.overall_accuracy = round(
            profile.total_correct / profile.total_attempts, 3
        ) if profile.total_attempts > 0 else 0.0

        if bloom_level in profile.bloom_performance:
            profile.bloom_performance[bloom_level]["total"] += 1
            if is_correct:
                profile.bloom_performance[bloom_level]["correct"] += 1
            total = profile.bloom_performance[bloom_level]["total"]
            correct = profile.bloom_performance[bloom_level]["correct"]
            profile.bloom_performance[bloom_level]["accuracy"] = round(
                correct / total, 3
            ) if total > 0 else 0.0

        if difficulty in profile.difficulty_performance:
            profile.difficulty_performance[difficulty]["total"] += 1
            if is_correct:
                profile.difficulty_performance[difficulty]["correct"] += 1
            total = profile.difficulty_performance[difficulty]["total"]
            correct = profile.difficulty_performance[difficulty]["correct"]
            profile.difficulty_performance[difficulty]["accuracy"] = round(
                correct / total, 3
            ) if total > 0 else 0.0

        profile.mastered_concepts = [
            term for term, m in profile.concept_masteries.items()
            if m.mastery_reached
        ]

        profile.weak_concepts = [
            term for term, m in profile.concept_masteries.items()
            if m.p_knowledge < 0.40 and m.attempts >= 1
        ]

        profile.recommended_concepts = self._get_recommendations(
            profile
        )

        self.profiles[learner_id] = profile
        self._save_profile(profile)

        logger.info(
            f"BKT update: learner={learner_id} "
            f"concept='{concept_term}' "
            f"correct={is_correct} "
            f"p_knowledge: {p_knowledge_before:.3f} "
            f"-> {p_knowledge_after:.3f} "
            f"mastery={mastery_reached}"
        )

        return LearnerUpdate(
            learner_id=learner_id,
            concept_term=concept_term,
            bloom_level=bloom_level,
            was_correct=is_correct,
            p_knowledge_before=p_knowledge_before,
            p_knowledge_after=p_knowledge_after,
            mastery_reached=mastery_reached,
            recommended_next=profile.recommended_concepts[:3],
        )

    def _get_recommendations(
        self, profile: LearnerProfile
    ) -> list:
        recommendations = []

        weak = [
            (term, m.p_knowledge)
            for term, m in profile.concept_masteries.items()
            if not m.mastery_reached and m.p_knowledge < 0.60
        ]
        weak.sort(key=lambda x: x[1])
        recommendations.extend([t for t, _ in weak[:3]])

        unmastered = [
            term for term, m in profile.concept_masteries.items()
            if not m.mastery_reached
            and m.p_knowledge >= 0.60
        ]
        recommendations.extend(unmastered[:2])

        return recommendations[:5]

    def get_mastery_level(
        self,
        learner_id: str,
        concept_term: str,
    ) -> float:
        profile = self.load_learner(learner_id)
        if not profile:
            return 0.0
        mastery = profile.concept_masteries.get(concept_term)
        return mastery.p_knowledge if mastery else 0.0

    def get_next_difficulty(
        self,
        learner_id: str,
        concept_term: str,
    ) -> str:
        p_knowledge = self.get_mastery_level(
            learner_id, concept_term
        )

        if p_knowledge >= 0.75:
            return "hard"
        elif p_knowledge >= 0.50:
            return "medium"
        else:
            return "easy"

    def get_learner_summary(self, learner_id: str) -> dict:
        profile = self.load_learner(learner_id)
        if not profile:
            return {}

        concept_details = []
        for term, mastery in profile.concept_masteries.items():
            concept_details.append({
                "term": term,
                "p_knowledge": mastery.p_knowledge,
                "attempts": mastery.attempts,
                "correct": mastery.correct,
                "accuracy": round(
                    mastery.correct / mastery.attempts, 2
                ) if mastery.attempts > 0 else 0.0,
                "mastery_reached": mastery.mastery_reached,
                "bloom_level": mastery.bloom_level,
            })

        concept_details.sort(
            key=lambda x: x["p_knowledge"],
            reverse=True,
        )

        return {
            "learner_id": profile.learner_id,
            "total_attempts": profile.total_attempts,
            "total_correct": profile.total_correct,
            "overall_accuracy": profile.overall_accuracy,
            "mastered_count": len(profile.mastered_concepts),
            "weak_count": len(profile.weak_concepts),
            "mastered_concepts": profile.mastered_concepts,
            "weak_concepts": profile.weak_concepts,
            "recommended_next": profile.recommended_concepts,
            "bloom_performance": profile.bloom_performance,
            "difficulty_performance": profile.difficulty_performance,
            "concept_details": concept_details,
        }

    def reset_learner(self, learner_id: str) -> LearnerProfile:
        path = self._get_profile_path(learner_id)
        if path.exists():
            path.unlink()
        if learner_id in self.profiles:
            del self.profiles[learner_id]
        return self.create_learner(learner_id)

    def get_adaptive_config(
        self,
        learner_id: str,
        concept_term: str,
    ) -> dict:
        profile = self.load_learner(learner_id)
        if not profile:
            return {
                "difficulty": "easy",
                "bloom_level": "remember",
                "question_type": "mcq",
            }

        difficulty = self.get_next_difficulty(
            learner_id, concept_term
        )

        bloom_accs = {
            level: data["accuracy"]
            for level, data in profile.bloom_performance.items()
            if data["total"] > 0
        }

        if not bloom_accs:
            bloom_level = "remember"
        elif min(bloom_accs.values()) < 0.50:
            bloom_level = min(bloom_accs, key=bloom_accs.get)
        else:
            current_levels = list(bloom_accs.keys())
            all_levels = ["remember", "understand", "apply", "analyze"]
            next_levels = [
                l for l in all_levels
                if l not in current_levels
            ]
            bloom_level = (
                next_levels[0] if next_levels else "analyze"
            )

        p_knowledge = self.get_mastery_level(
            learner_id, concept_term
        )
        question_type = (
            "mcq" if p_knowledge < 0.50
            else "fill_blank" if p_knowledge < 0.75
            else "true_false"
        )

        return {
            "difficulty": difficulty,
            "bloom_level": bloom_level,
            "question_type": question_type,
            "p_knowledge": p_knowledge,
        }