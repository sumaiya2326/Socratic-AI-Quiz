import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

from groq import Groq

from config.settings import settings
from modules.embeddings.embedder import Embedder


@dataclass
class SocraticQuestion:
    question_id: str
    question_text: str
    hint_level: int
    purpose: str


@dataclass
class SocraticSession:
    session_id: str
    original_question: str
    correct_answer: str
    student_answer: str
    concept_term: str
    bloom_level: str
    socratic_questions: list
    student_responses: list
    resolved: bool
    total_hints_given: int
    final_understanding: str


@dataclass
class SocraticResponse:
    session_id: str
    hint_level: int
    socratic_question: str
    encouragement: str
    is_final_hint: bool
    should_remediate: bool
    understanding_improved: bool
    similarity_to_correct: float


class SocraticEngine:
    MAX_HINTS = 3

    SOCRATIC_STRATEGIES = {
        "remember": [
            "definition_recall",
            "term_recognition",
            "context_clue",
        ],
        "understand": [
            "analogy_probe",
            "explanation_probe",
            "comparison_probe",
        ],
        "apply": [
            "process_probe",
            "scenario_probe",
            "formula_probe",
        ],
        "analyze": [
            "relationship_probe",
            "cause_effect_probe",
            "component_probe",
        ],
    }

    def __init__(self):
        self.embedder = Embedder()
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = "llama-3.3-70b-versatile"
        self.processed_dir = Path(settings.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.active_sessions = {}
        logger.info("SocraticEngine initialized")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _compute_similarity(self, text1: str, text2: str) -> float:
        import numpy as np
        emb1 = np.array(self.embedder.embed_text(text1).embedding)
        emb2 = np.array(self.embedder.embed_text(text2).embedding)
        return float(np.dot(emb1, emb2))

    def _get_session_cache_path(self, session_id: str) -> Path:
        return self.processed_dir / f"{session_id}_socratic.json"

    def _save_session(self, session: SocraticSession):
        cache_path = self._get_session_cache_path(session.session_id)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(session), f, indent=2, ensure_ascii=False)

    def _load_session(self, session_id: str) -> Optional[SocraticSession]:
        cache_path = self._get_session_cache_path(session_id)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            socratic_questions = [
                SocraticQuestion(**q)
                for q in data["socratic_questions"]
            ]
            data["socratic_questions"] = socratic_questions
            return SocraticSession(**data)
        return None

    def generate_socratic_questions(
        self,
        original_question: str,
        correct_answer: str,
        student_answer: str,
        concept_term: str,
        bloom_level: str,
        context: str = "",
    ) -> list:
        strategy = self.SOCRATIC_STRATEGIES.get(
            bloom_level,
            self.SOCRATIC_STRATEGIES["understand"],
        )

        prompt = f"""You are a Socratic tutor helping a student understand a concept.

ORIGINAL QUESTION: {original_question}
CORRECT ANSWER: {correct_answer}
STUDENT'S WRONG ANSWER: {student_answer}
CONCEPT: {concept_term}
BLOOM LEVEL: {bloom_level}
CONTEXT: {context[:300] if context else "Not provided"}
STRATEGIES TO USE: {", ".join(strategy)}

Generate exactly 3 Socratic guiding questions that:
1. Question 1 (hint_level=1): Gently probe the student's thinking without revealing the answer. Use indirect questioning.
2. Question 2 (hint_level=2): Guide the student closer to the correct concept with a more focused hint.
3. Question 3 (hint_level=3): Almost reveal the answer by asking the student to complete a near-complete thought.

RULES:
- Never directly state the correct answer
- Each question should build on the previous
- Questions should stimulate critical thinking
- Keep questions concise and clear
- Questions must be directly related to the concept

Return ONLY valid JSON in this exact format:
{{
  "questions": [
    {{
      "hint_level": 1,
      "question": "socratic question text",
      "purpose": "what this question aims to achieve"
    }},
    {{
      "hint_level": 2,
      "question": "socratic question text",
      "purpose": "what this question aims to achieve"
    }},
    {{
      "hint_level": 3,
      "question": "socratic question text",
      "purpose": "what this question aims to achieve"
    }}
  ]
}}"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a Socratic tutor. "
                            "Guide students to discover answers themselves. "
                            "Never reveal answers directly. "
                            "Always respond with valid JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=800,
            )

            response_text = response.choices[0].message.content.strip()

            if response_text.startswith("```"):
                lines = response_text.split("\n")
                response_text = "\n".join(lines[1:-1])

            data = json.loads(response_text)
            questions = []

            for q in data.get("questions", []):
                question_id = self._compute_hash(
                    f"{q['question']}{q['hint_level']}"
                )[:8]
                questions.append(
                    SocraticQuestion(
                        question_id=f"sq_{question_id}",
                        question_text=q["question"],
                        hint_level=q["hint_level"],
                        purpose=q.get("purpose", ""),
                    )
                )

            logger.info(
                f"Generated {len(questions)} Socratic questions "
                f"for concept: '{concept_term}'"
            )
            return questions

        except Exception as e:
            logger.error(f"Socratic question generation failed: {e}")
            return self._get_fallback_questions(
                original_question,
                concept_term,
                bloom_level,
            )

    def _get_fallback_questions(
        self,
        original_question: str,
        concept_term: str,
        bloom_level: str,
    ) -> list:
        fallbacks = {
            "remember": [
                (1, f"What do you already know about {concept_term}?",
                 "Activate prior knowledge"),
                (2, f"Have you encountered {concept_term} before? "
                    f"What context was it in?",
                 "Connect to prior experience"),
                (3, f"If you had to define {concept_term} "
                    f"in one sentence, what would you say?",
                 "Encourage definition attempt"),
            ],
            "understand": [
                (1, f"Can you think of a real-world example "
                    f"of {concept_term}?",
                 "Connect to real world"),
                (2, f"How would you explain {concept_term} "
                    f"to a friend?",
                 "Encourage explanation"),
                (3, f"What is the key relationship involved "
                    f"in {concept_term}?",
                 "Focus on relationships"),
            ],
            "apply": [
                (1, f"What formula or process relates "
                    f"to {concept_term}?",
                 "Recall procedure"),
                (2, f"What information do you need to "
                    f"solve a problem about {concept_term}?",
                 "Identify required info"),
                (3, f"If you apply the concept of {concept_term}, "
                    f"what steps would you follow?",
                 "Guide through steps"),
            ],
            "analyze": [
                (1, f"What are the components that make up "
                    f"{concept_term}?",
                 "Break down concept"),
                (2, f"How does {concept_term} relate to "
                    f"other concepts you know?",
                 "Find relationships"),
                (3, f"What factors would change if "
                    f"{concept_term} changed?",
                 "Analyze dependencies"),
            ],
        }

        level_fallbacks = fallbacks.get(
            bloom_level,
            fallbacks["understand"],
        )

        questions = []
        for level, text, purpose in level_fallbacks:
            qid = self._compute_hash(f"{text}{level}")[:8]
            questions.append(
                SocraticQuestion(
                    question_id=f"sq_{qid}",
                    question_text=text,
                    hint_level=level,
                    purpose=purpose,
                )
            )

        return questions

    def start_session(
        self,
        original_question: str,
        correct_answer: str,
        student_answer: str,
        concept_term: str,
        bloom_level: str = "understand",
        context: str = "",
    ) -> SocraticSession:
        session_id = self._compute_hash(
            f"{original_question}{student_answer}"
        )[:10]

        socratic_questions = self.generate_socratic_questions(
            original_question=original_question,
            correct_answer=correct_answer,
            student_answer=student_answer,
            concept_term=concept_term,
            bloom_level=bloom_level,
            context=context,
        )

        session = SocraticSession(
            session_id=f"soc_{session_id}",
            original_question=original_question,
            correct_answer=correct_answer,
            student_answer=student_answer,
            concept_term=concept_term,
            bloom_level=bloom_level,
            socratic_questions=socratic_questions,
            student_responses=[],
            resolved=False,
            total_hints_given=0,
            final_understanding="unknown",
        )

        self.active_sessions[session.session_id] = session
        self._save_session(session)

        logger.info(
            f"Socratic session started: {session.session_id} "
            f"concept='{concept_term}'"
        )

        return session

    def get_next_hint(
        self,
        session_id: str,
        student_response: str = "",
    ) -> SocraticResponse:
        session = self.active_sessions.get(session_id)

        if not session:
            session = self._load_session(session_id)

        if not session:
            raise ValueError(f"Session not found: {session_id}")

        if student_response:
            session.student_responses.append(student_response)

        current_hint_level = session.total_hints_given + 1

        understanding_improved = False
        similarity = 0.0

        if student_response:
            similarity = self._compute_similarity(
                student_response,
                session.correct_answer,
            )
            understanding_improved = similarity >= 0.65

            if understanding_improved or similarity >= 0.75:
                session.resolved = True
                session.final_understanding = "improved"
                self._save_session(session)

                return SocraticResponse(
                    session_id=session_id,
                    hint_level=current_hint_level,
                    socratic_question=(
                        "Great progress! You are on the right track. "
                        "Can you now state the complete answer?"
                    ),
                    encouragement=(
                        "Your understanding has improved significantly!"
                    ),
                    is_final_hint=True,
                    should_remediate=False,
                    understanding_improved=True,
                    similarity_to_correct=round(similarity, 4),
                )

        if current_hint_level > self.MAX_HINTS:
            session.resolved = True
            session.final_understanding = "needs_remediation"
            self._save_session(session)

            return SocraticResponse(
                session_id=session_id,
                hint_level=current_hint_level,
                socratic_question=(
                    "Let me help you with a detailed explanation."
                ),
                encouragement=(
                    "Don't worry, let's review this concept together."
                ),
                is_final_hint=True,
                should_remediate=True,
                understanding_improved=False,
                similarity_to_correct=round(similarity, 4),
            )

        question_index = min(
            current_hint_level - 1,
            len(session.socratic_questions) - 1,
        )
        socratic_q = session.socratic_questions[question_index]

        encouragements = [
            "Think carefully about this.",
            "You are getting closer!",
            "Almost there, keep thinking!",
        ]
        encouragement = encouragements[
            min(current_hint_level - 1, len(encouragements) - 1)
        ]

        session.total_hints_given += 1
        is_final = current_hint_level >= self.MAX_HINTS
        should_remediate = (
            is_final and not understanding_improved
        )

        self.active_sessions[session_id] = session
        self._save_session(session)

        logger.info(
            f"Hint {current_hint_level}/{self.MAX_HINTS} given "
            f"for session {session_id}"
        )

        return SocraticResponse(
            session_id=session_id,
            hint_level=current_hint_level,
            socratic_question=socratic_q.question_text,
            encouragement=encouragement,
            is_final_hint=is_final,
            should_remediate=should_remediate,
            understanding_improved=understanding_improved,
            similarity_to_correct=round(similarity, 4),
        )

    def evaluate_final_response(
        self,
        session_id: str,
        final_response: str,
    ) -> dict:
        session = self.active_sessions.get(session_id)
        if not session:
            session = self._load_session(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")

        similarity = self._compute_similarity(
            final_response,
            session.correct_answer,
        )

        understood = similarity >= 0.65

        session.student_responses.append(final_response)
        session.resolved = True
        session.final_understanding = (
            "understood" if understood else "needs_remediation"
        )
        self._save_session(session)

        return {
            "session_id": session_id,
            "understood": understood,
            "similarity": round(similarity, 4),
            "final_understanding": session.final_understanding,
            "total_hints_used": session.total_hints_given,
            "concept_term": session.concept_term,
        }

    def get_session_summary(self, session_id: str) -> dict:
        session = self.active_sessions.get(session_id)
        if not session:
            session = self._load_session(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")

        return {
            "session_id": session.session_id,
            "concept_term": session.concept_term,
            "bloom_level": session.bloom_level,
            "original_question": session.original_question,
            "student_initial_answer": session.student_answer,
            "correct_answer": session.correct_answer,
            "hints_given": session.total_hints_given,
            "student_responses": session.student_responses,
            "resolved": session.resolved,
            "final_understanding": session.final_understanding,
            "total_socratic_questions": len(
                session.socratic_questions
            ),
        }