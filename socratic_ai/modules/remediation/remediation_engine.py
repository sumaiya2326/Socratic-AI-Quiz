import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

from groq import Groq

from config.settings import settings
from modules.embeddings.embedder import Embedder
from modules.vectordb.vector_store import VectorStore


@dataclass
class RemediationContent:
    remediation_id: str
    concept_term: str
    bloom_level: str
    simplified_explanation: str
    key_points: list
    examples: list
    analogy: str
    common_misconceptions: list
    practice_tip: str
    summary: str


@dataclass
class RemediationSession:
    session_id: str
    concept_term: str
    bloom_level: str
    original_question: str
    student_answer: str
    correct_answer: str
    remediation_content: dict
    followup_question: str
    followup_answer: str
    completed: bool
    understood_after_remediation: bool


class RemediationEngine:
    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = "llama-3.3-70b-versatile"
        self.processed_dir = Path(settings.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.active_sessions = {}
        logger.info("RemediationEngine initialized")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def _get_cache_path(self, remediation_id: str) -> Path:
        return (
            self.processed_dir
            / f"{remediation_id}_remediation.json"
        )

    def _load_cached(
        self, remediation_id: str
    ) -> Optional[RemediationContent]:
        cache_path = self._get_cache_path(remediation_id)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return RemediationContent(**data)
        return None

    def _save_cache(self, content: RemediationContent):
        cache_path = self._get_cache_path(content.remediation_id)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(content), f, indent=2, ensure_ascii=False)

    def _get_related_context(self, concept_term: str) -> str:
        try:
            results = self.vector_store.search_by_text(
                query_text=concept_term,
                embedder=self.embedder,
                top_n=3,
            )
            if results:
                parts = []
                for r in results:
                    part = f"Concept: {r.term}"
                    if r.definition:
                        part += f"\nDefinition: {r.definition}"
                    if r.context:
                        part += f"\nContext: {r.context}"
                    parts.append(part)
                return "\n\n".join(parts)
        except Exception as e:
            logger.warning(f"Could not retrieve context: {e}")
        return ""

    def generate_remediation(
        self,
        concept_term: str,
        bloom_level: str,
        original_question: str,
        student_answer: str,
        correct_answer: str,
        use_cache: bool = True,
    ) -> RemediationContent:
        remediation_id = self._compute_hash(
            f"{concept_term}{bloom_level}"
        )[:10]

        if use_cache:
            cached = self._load_cached(remediation_id)
            if cached:
                logger.info(
                    f"Loaded cached remediation for: {concept_term}"
                )
                return cached

        related_context = self._get_related_context(concept_term)

        prompt = f"""You are an expert educational content creator.
A student struggled with this concept and needs remediation.

CONCEPT: {concept_term}
BLOOM LEVEL: {bloom_level}
ORIGINAL QUESTION: {original_question}
STUDENT'S WRONG ANSWER: {student_answer}
CORRECT ANSWER: {correct_answer}
RELATED CONTEXT: {related_context[:400] if related_context else "Not available"}

Create comprehensive remediation content to help the student understand this concept.

Return ONLY valid JSON in this exact format:
{{
  "simplified_explanation": "Clear, simple explanation of the concept in 2-3 sentences",
  "key_points": [
    "Key point 1",
    "Key point 2",
    "Key point 3"
  ],
  "examples": [
    "Concrete real-world example 1",
    "Concrete real-world example 2"
  ],
  "analogy": "A simple analogy that makes this concept easy to understand",
  "common_misconceptions": [
    "Common misconception 1 and why it is wrong",
    "Common misconception 2 and why it is wrong"
  ],
  "practice_tip": "One specific tip for remembering or applying this concept",
  "summary": "One sentence summary of the most important thing to remember"
}}"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert educational content creator. "
                            "Create clear, engaging remediation content. "
                            "Always respond with valid JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.6,
                max_tokens=1200,
            )

            response_text = response.choices[0].message.content.strip()

            if response_text.startswith("```"):
                lines = response_text.split("\n")
                response_text = "\n".join(lines[1:-1])

            data = json.loads(response_text)

            content = RemediationContent(
                remediation_id=f"rem_{remediation_id}",
                concept_term=concept_term,
                bloom_level=bloom_level,
                simplified_explanation=data.get(
                    "simplified_explanation", ""
                ),
                key_points=data.get("key_points", []),
                examples=data.get("examples", []),
                analogy=data.get("analogy", ""),
                common_misconceptions=data.get(
                    "common_misconceptions", []
                ),
                practice_tip=data.get("practice_tip", ""),
                summary=data.get("summary", ""),
            )

            self._save_cache(content)

            logger.info(
                f"Remediation generated for: '{concept_term}'"
            )
            return content

        except Exception as e:
            logger.error(f"Remediation generation failed: {e}")
            return self._get_fallback_remediation(
                remediation_id,
                concept_term,
                bloom_level,
                correct_answer,
            )

    def _get_fallback_remediation(
        self,
        remediation_id: str,
        concept_term: str,
        bloom_level: str,
        correct_answer: str,
    ) -> RemediationContent:
        return RemediationContent(
            remediation_id=f"rem_{remediation_id}",
            concept_term=concept_term,
            bloom_level=bloom_level,
            simplified_explanation=correct_answer,
            key_points=[
                f"Understand the definition of {concept_term}",
                f"Apply {concept_term} in context",
                f"Recognize {concept_term} in examples",
            ],
            examples=[
                f"Example of {concept_term} in everyday life",
                f"Scientific example of {concept_term}",
            ],
            analogy=f"Think of {concept_term} as something familiar.",
            common_misconceptions=[
                f"Many students confuse {concept_term} with related terms."
            ],
            practice_tip=(
                f"Review the definition of {concept_term} "
                f"and try to use it in a sentence."
            ),
            summary=correct_answer[:100],
        )

    def generate_followup_question(
        self,
        concept_term: str,
        remediation_content: RemediationContent,
        bloom_level: str,
    ) -> dict:
        prompt = f"""You are an educational assessment designer.

A student just received this remediation content:
CONCEPT: {concept_term}
EXPLANATION: {remediation_content.simplified_explanation}
KEY POINTS: {', '.join(remediation_content.key_points[:3])}
SUMMARY: {remediation_content.summary}

Generate ONE simple follow-up question to check if the student now understands.
The question should be easier than the original and directly test the core concept.
Bloom level: {bloom_level}

Return ONLY valid JSON:
{{
  "question": "follow-up question text",
  "correct_answer": "expected correct answer",
  "hint": "a gentle hint if they struggle"
}}"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an educational assessment designer. "
                            "Always respond with valid JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                max_tokens=400,
            )

            response_text = response.choices[0].message.content.strip()

            if response_text.startswith("```"):
                lines = response_text.split("\n")
                response_text = "\n".join(lines[1:-1])

            return json.loads(response_text)

        except Exception as e:
            logger.error(f"Follow-up question generation failed: {e}")
            return {
                "question": (
                    f"In your own words, what is {concept_term}?"
                ),
                "correct_answer": (
                    remediation_content.simplified_explanation
                ),
                "hint": remediation_content.summary,
            }

    def start_session(
        self,
        concept_term: str,
        bloom_level: str,
        original_question: str,
        student_answer: str,
        correct_answer: str,
    ) -> RemediationSession:
        session_id = self._compute_hash(
            f"{concept_term}{student_answer}"
        )[:10]

        remediation = self.generate_remediation(
            concept_term=concept_term,
            bloom_level=bloom_level,
            original_question=original_question,
            student_answer=student_answer,
            correct_answer=correct_answer,
        )

        followup = self.generate_followup_question(
            concept_term=concept_term,
            remediation_content=remediation,
            bloom_level=bloom_level,
        )

        session = RemediationSession(
            session_id=f"remed_{session_id}",
            concept_term=concept_term,
            bloom_level=bloom_level,
            original_question=original_question,
            student_answer=student_answer,
            correct_answer=correct_answer,
            remediation_content=asdict(remediation),
            followup_question=followup.get("question", ""),
            followup_answer=followup.get("correct_answer", ""),
            completed=False,
            understood_after_remediation=False,
        )

        self.active_sessions[session.session_id] = session
        self._save_session(session)

        logger.info(
            f"Remediation session started: {session.session_id} "
            f"concept='{concept_term}'"
        )

        return session

    def _save_session(self, session: RemediationSession):
        path = (
            self.processed_dir
            / f"{session.session_id}_remed_session.json"
        )
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(session), f, indent=2, ensure_ascii=False)

    def evaluate_followup(
        self,
        session_id: str,
        student_response: str,
    ) -> dict:
        session = self.active_sessions.get(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")

        import numpy as np
        correct_emb = np.array(
            self.embedder.embed_text(
                session.followup_answer
            ).embedding
        )
        student_emb = np.array(
            self.embedder.embed_text(student_response).embedding
        )
        similarity = float(np.dot(correct_emb, student_emb))
        similarity = max(0.0, min(1.0, similarity))

        understood = similarity >= 0.60

        session.completed = True
        session.understood_after_remediation = understood
        self.active_sessions[session_id] = session
        self._save_session(session)

        logger.info(
            f"Remediation followup evaluated: "
            f"understood={understood}, similarity={similarity:.3f}"
        )

        return {
            "session_id": session_id,
            "understood": understood,
            "similarity": round(similarity, 4),
            "correct_answer": session.followup_answer,
            "feedback": (
                "Well done! You now understand the concept."
                if understood
                else (
                    "Keep reviewing this concept. "
                    f"The key idea is: "
                    f"{session.remediation_content.get('summary', '')}"
                )
            ),
        }

    def format_for_display(
        self, remediation: RemediationContent
    ) -> str:
        lines = [
            f"=== REMEDIATION: {remediation.concept_term.upper()} ===",
            "",
            "EXPLANATION:",
            f"  {remediation.simplified_explanation}",
            "",
            "KEY POINTS:",
        ]
        for i, point in enumerate(remediation.key_points, 1):
            lines.append(f"  {i}. {point}")

        lines += ["", "EXAMPLES:"]
        for i, example in enumerate(remediation.examples, 1):
            lines.append(f"  {i}. {example}")

        lines += [
            "",
            "ANALOGY:",
            f"  {remediation.analogy}",
            "",
            "COMMON MISCONCEPTIONS:",
        ]
        for m in remediation.common_misconceptions:
            lines.append(f"  - {m}")

        lines += [
            "",
            "PRACTICE TIP:",
            f"  {remediation.practice_tip}",
            "",
            "SUMMARY:",
            f"  {remediation.summary}",
            "",
            "=" * 50,
        ]

        return "\n".join(lines)