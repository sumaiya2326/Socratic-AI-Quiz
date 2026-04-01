import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import numpy as np
from groq import Groq

from config.settings import settings
from modules.embeddings.embedder import Embedder


@dataclass
class EvaluationResult:
    evaluation_id: str
    question_id: str
    question_text: str
    correct_answer: str
    correct_answer_text: str
    student_answer: str
    is_correct: bool
    similarity_score: float
    confidence: str
    feedback: str
    explanation: str
    needs_socratic: bool
    needs_remediation: bool


@dataclass
class SessionResult:
    session_id: str
    total_questions: int
    correct_count: int
    incorrect_count: int
    accuracy: float
    evaluations: list
    concept_performance: dict
    bloom_performance: dict
    weak_concepts: list
    strong_concepts: list


class AnswerEvaluator:
    SIMILARITY_THRESHOLDS = {
        "correct": 0.75,
        "partial": 0.45,
        "incorrect": 0.0,
    }

    CONFIDENCE_LEVELS = {
        "high": 0.85,
        "medium": 0.65,
        "low": 0.0,
    }

    def __init__(self):
        self.embedder = Embedder()
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = "llama-3.3-70b-versatile"
        self.processed_dir = Path(settings.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        logger.info("AnswerEvaluator initialized")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _get_confidence_level(self, score: float) -> str:
        if score >= self.CONFIDENCE_LEVELS["high"]:
            return "high"
        elif score >= self.CONFIDENCE_LEVELS["medium"]:
            return "medium"
        else:
            return "low"

    def evaluate_mcq(
        self,
        question_id: str,
        question_text: str,
        options: dict,
        correct_answer: str,
        student_answer: str,
        explanation: str,
        concept_term: str = "",
        bloom_level: str = "understand",
    ) -> EvaluationResult:
        student_answer = student_answer.strip().upper()
        correct_answer = correct_answer.strip().upper()

        correct_answer_text = options.get(correct_answer, "")
        student_answer_text = options.get(student_answer, student_answer)

        is_correct = student_answer == correct_answer

        if is_correct:
            similarity_score = 1.0
        else:
            correct_emb = np.array(
                self.embedder.embed_text(correct_answer_text).embedding
            )
            student_emb = np.array(
                self.embedder.embed_text(student_answer_text).embedding
            )
            similarity_score = float(np.dot(correct_emb, student_emb))
            similarity_score = max(0.0, min(1.0, similarity_score))

        confidence = self._get_confidence_level(
            1.0 if is_correct else similarity_score
        )

        if is_correct:
            feedback = (
                f"Correct! {explanation}"
            )
            needs_socratic = False
            needs_remediation = False
        elif similarity_score >= self.SIMILARITY_THRESHOLDS["partial"]:
            feedback = (
                f"Not quite right. You selected '{student_answer_text}' "
                f"but the correct answer is '{correct_answer_text}'. "
                f"Your answer shows partial understanding."
            )
            needs_socratic = True
            needs_remediation = False
        else:
            feedback = (
                f"Incorrect. You selected '{student_answer_text}' "
                f"but the correct answer is '{correct_answer_text}'. "
                f"Let's work through this together."
            )
            needs_socratic = True
            needs_remediation = True

        eval_id = self._compute_hash(
            f"{question_id}{student_answer}"
        )[:10]

        return EvaluationResult(
            evaluation_id=f"eval_{eval_id}",
            question_id=question_id,
            question_text=question_text,
            correct_answer=correct_answer,
            correct_answer_text=correct_answer_text,
            student_answer=student_answer,
            is_correct=is_correct,
            similarity_score=round(similarity_score, 4),
            confidence=confidence,
            feedback=feedback,
            explanation=explanation,
            needs_socratic=needs_socratic,
            needs_remediation=needs_remediation,
        )

    def evaluate_open_ended(
        self,
        question_id: str,
        question_text: str,
        correct_answer: str,
        student_answer: str,
        context: str = "",
        bloom_level: str = "understand",
    ) -> EvaluationResult:
        if not student_answer.strip():
            return EvaluationResult(
                evaluation_id=f"eval_{self._compute_hash(question_id)[:10]}",
                question_id=question_id,
                question_text=question_text,
                correct_answer=correct_answer,
                correct_answer_text=correct_answer,
                student_answer=student_answer,
                is_correct=False,
                similarity_score=0.0,
                confidence="low",
                feedback="No answer provided.",
                explanation="Please attempt to answer the question.",
                needs_socratic=True,
                needs_remediation=True,
            )

        correct_emb = np.array(
            self.embedder.embed_text(correct_answer).embedding
        )
        student_emb = np.array(
            self.embedder.embed_text(student_answer).embedding
        )
        similarity_score = float(np.dot(correct_emb, student_emb))
        similarity_score = max(0.0, min(1.0, similarity_score))

        is_correct = (
            similarity_score >= self.SIMILARITY_THRESHOLDS["correct"]
        )
        confidence = self._get_confidence_level(similarity_score)

        llm_feedback = self._get_llm_feedback(
            question_text=question_text,
            correct_answer=correct_answer,
            student_answer=student_answer,
            similarity_score=similarity_score,
            bloom_level=bloom_level,
        )

        needs_socratic = not is_correct
        needs_remediation = (
            similarity_score < self.SIMILARITY_THRESHOLDS["partial"]
        )

        eval_id = self._compute_hash(
            f"{question_id}{student_answer}"
        )[:10]

        return EvaluationResult(
            evaluation_id=f"eval_{eval_id}",
            question_id=question_id,
            question_text=question_text,
            correct_answer=correct_answer,
            correct_answer_text=correct_answer,
            student_answer=student_answer,
            is_correct=is_correct,
            similarity_score=round(similarity_score, 4),
            confidence=confidence,
            feedback=llm_feedback,
            explanation=correct_answer,
            needs_socratic=needs_socratic,
            needs_remediation=needs_remediation,
        )

    def _get_llm_feedback(
        self,
        question_text: str,
        correct_answer: str,
        student_answer: str,
        similarity_score: float,
        bloom_level: str,
    ) -> str:
        prompt = f"""You are an educational assessment assistant.

Question: {question_text}
Correct Answer: {correct_answer}
Student Answer: {student_answer}
Similarity Score: {similarity_score:.2f} (0=wrong, 1=perfect)
Bloom Level: {bloom_level}

Provide brief constructive feedback (2-3 sentences max) that:
1. Acknowledges what the student got right (if anything)
2. Points out what is missing or incorrect
3. Does NOT reveal the full correct answer directly

Return only the feedback text, no JSON, no formatting."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful educational tutor. "
                            "Give concise, encouraging feedback."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                max_tokens=200,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"LLM feedback failed: {e}")
            if similarity_score >= self.SIMILARITY_THRESHOLDS["correct"]:
                return "Good answer! You demonstrated solid understanding."
            elif similarity_score >= self.SIMILARITY_THRESHOLDS["partial"]:
                return (
                    "Your answer shows partial understanding. "
                    "Try to be more specific."
                )
            else:
                return (
                    "Your answer needs more work. "
                    "Review the concept and try again."
                )

    def evaluate_session(
        self,
        questions: list,
        student_answers: list,
    ) -> SessionResult:
        if len(questions) != len(student_answers):
            raise ValueError(
                "Number of questions and answers must match"
            )

        evaluations = []
        concept_scores = {}
        bloom_scores = {}

        for question, student_answer in zip(questions, student_answers):
            if question.question_type in ["mcq", "true_false", "fill_blank"]:
                evaluation = self.evaluate_mcq(
                    question_id=question.question_id,
                    question_text=question.question_text,
                    options=question.options,
                    correct_answer=question.correct_answer,
                    student_answer=student_answer,
                    explanation=question.explanation,
                    concept_term=question.concept_term,
                    bloom_level=question.bloom_level,
                )
            else:
                evaluation = self.evaluate_open_ended(
                    question_id=question.question_id,
                    question_text=question.question_text,
                    correct_answer=question.correct_answer,
                    student_answer=student_answer,
                    bloom_level=question.bloom_level,
                )

            evaluations.append(evaluation)

            concept = question.concept_term or "general"
            if concept not in concept_scores:
                concept_scores[concept] = {
                    "correct": 0,
                    "total": 0,
                }
            concept_scores[concept]["total"] += 1
            if evaluation.is_correct:
                concept_scores[concept]["correct"] += 1

            bloom = question.bloom_level
            if bloom not in bloom_scores:
                bloom_scores[bloom] = {
                    "correct": 0,
                    "total": 0,
                }
            bloom_scores[bloom]["total"] += 1
            if evaluation.is_correct:
                bloom_scores[bloom]["correct"] += 1

        correct_count = sum(1 for e in evaluations if e.is_correct)
        incorrect_count = len(evaluations) - correct_count
        accuracy = (
            correct_count / len(evaluations)
            if evaluations else 0.0
        )

        concept_performance = {
            concept: {
                "correct": scores["correct"],
                "total": scores["total"],
                "accuracy": round(
                    scores["correct"] / scores["total"], 2
                ) if scores["total"] > 0 else 0.0,
            }
            for concept, scores in concept_scores.items()
        }

        bloom_performance = {
            level: {
                "correct": scores["correct"],
                "total": scores["total"],
                "accuracy": round(
                    scores["correct"] / scores["total"], 2
                ) if scores["total"] > 0 else 0.0,
            }
            for level, scores in bloom_scores.items()
        }

        weak_concepts = [
            concept
            for concept, perf in concept_performance.items()
            if perf["accuracy"] < 0.5
        ]

        strong_concepts = [
            concept
            for concept, perf in concept_performance.items()
            if perf["accuracy"] >= 0.8
        ]

        session_id = self._compute_hash(
            "".join([e.evaluation_id for e in evaluations])
        )[:10]

        session_result = SessionResult(
            session_id=f"session_{session_id}",
            total_questions=len(evaluations),
            correct_count=correct_count,
            incorrect_count=incorrect_count,
            accuracy=round(accuracy, 3),
            evaluations=evaluations,
            concept_performance=concept_performance,
            bloom_performance=bloom_performance,
            weak_concepts=weak_concepts,
            strong_concepts=strong_concepts,
        )

        self._save_session(session_result)

        logger.info(
            f"Session evaluation complete: "
            f"{correct_count}/{len(evaluations)} correct "
            f"({accuracy:.1%})"
        )

        return session_result

    def _save_session(self, session: SessionResult):
        session_path = (
            self.processed_dir
            / f"{session.session_id}_session.json"
        )
        data = asdict(session)
        with open(session_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Session saved: {session_path}")