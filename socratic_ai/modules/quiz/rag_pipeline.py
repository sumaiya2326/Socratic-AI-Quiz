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
class RetrievedContext:
    query: str
    query_hash: str
    retrieved_concepts: list
    context_text: str
    total_retrieved: int
    bloom_level: str
    difficulty: str


@dataclass
class GeneratedQuestion:
    question_id: str
    question_text: str
    question_type: str
    bloom_level: str
    difficulty: str
    options: dict
    correct_answer: str
    explanation: str
    concept_term: str
    source_context: str


class RAGPipeline:
    QUESTION_TYPE_PROMPTS = {
        "mcq": """Generate a multiple choice question with exactly 4 options (A, B, C, D).
        STRICT RULES:
- The "question" field MUST end with "?" — it must be a proper question
- NEVER write a statement — always ask directly e.g. "What is...", "Which of the following...", "How does..."
- All 4 options must be meaningfully different
- Only one option is correct, others must be plausible but wrong
Return ONLY valid JSON in this exact format:
{
  "question": "question text here",
  "options": {"A": "option1", "B": "option2", "C": "option3", "D": "option4"},
  "correct_answer": "A",
  "explanation": "why this answer is correct"
}""",

        "true_false": """Generate a true/false question.
Return ONLY valid JSON in this exact format:
{
  "question": "statement to evaluate as true or false",
  "options": {"A": "True", "B": "False"},
  "correct_answer": "A",
  "explanation": "why this is true or false"
}""",

        "fill_blank": """Generate a fill-in-the-blank question.
Use _______ to indicate the blank.
Return ONLY valid JSON in this exact format:
{
  "question": "sentence with _______ blank",
  "options": {"A": "correct word", "B": "wrong word1", "C": "wrong word2", "D": "wrong word3"},
  "correct_answer": "A",
  "explanation": "why this word fills the blank correctly"
}""",
    }

    BLOOM_INSTRUCTIONS = {
        "remember": (
            "Focus on recall and recognition. "
            "Ask the student to identify, name, list, or define the concept."
        ),
        "understand": (
            "Focus on comprehension. "
            "Ask the student to explain, describe, summarize, or compare the concept."
        ),
        "apply": (
            "Focus on application. "
            "Ask the student to use, calculate, solve, or demonstrate the concept "
            "in a specific scenario."
        ),
        "analyze": (
            "Focus on analysis. "
            "Ask the student to examine, differentiate, investigate, "
            "or break down relationships between concepts."
        ),
    }

    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = "llama-3.3-70b-versatile"
        self.processed_dir = Path(settings.processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        logger.info("RAGPipeline initialized (Groq backend)")

    def _compute_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def retrieve_context(
        self,
        query: str,
        bloom_level: Optional[str] = None,
        difficulty: Optional[str] = None,
        top_n: int = 5,
    ) -> RetrievedContext:
        logger.info(
            f"Retrieving context: query='{query}' "
            f"bloom={bloom_level} difficulty={difficulty}"
        )

        results = self.vector_store.search_by_text(
            query_text=query,
            embedder=self.embedder,
            top_n=top_n,
            bloom_level=bloom_level,
            difficulty=difficulty,
        )

        if not results:
            logger.warning(
                "No results with filters, retrying without filters..."
            )
            results = self.vector_store.search_by_text(
                query_text=query,
                embedder=self.embedder,
                top_n=top_n,
            )

        context_parts = []
        for r in results:
            part = f"Concept: {r.term}"
            if r.definition:
                part += f"\nDefinition: {r.definition}"
            if r.context:
                part += f"\nContext: {r.context}"
            part += f"\nBloom Level: {r.bloom_level}"
            context_parts.append(part)

        context_text = "\n\n---\n\n".join(context_parts)

        return RetrievedContext(
            query=query,
            query_hash=self._compute_hash(query),
            retrieved_concepts=[
                {
                    "concept_id": r.concept_id,
                    "term": r.term,
                    "definition": r.definition,
                    "context": r.context,
                    "bloom_level": r.bloom_level,
                    "difficulty": r.difficulty,
                    "similarity_score": r.similarity_score,
                }
                for r in results
            ],
            context_text=context_text,
            total_retrieved=len(results),
            bloom_level=bloom_level or "understand",
            difficulty=difficulty or "medium",
        )

    def _build_prompt(
        self,
        context: RetrievedContext,
        question_type: str,
        bloom_level: str,
        difficulty: str,
        concept_term: str = "",
    ) -> str:
        question_format = self.QUESTION_TYPE_PROMPTS.get(
            question_type,
            self.QUESTION_TYPE_PROMPTS["mcq"],
        )

        bloom_instruction = self.BLOOM_INSTRUCTIONS.get(
            bloom_level,
            self.BLOOM_INSTRUCTIONS["understand"],
        )

        difficulty_instruction = {
            "easy": (
                "Make the question straightforward and direct. "
                "Use simple language."
            ),
            "medium": (
                "Make the question moderately challenging. "
                "Require some reasoning."
            ),
            "hard": (
                "Make the question challenging. "
                "Require deep understanding and critical thinking."
            ),
        }.get(difficulty, "Make the question moderately challenging.")

        focus_instruction = (
            f"Focus specifically on the concept: '{concept_term}'"
            if concept_term
            else "Focus on the most important concept in the context."
        )

        prompt = f"""You are an expert educational assessment designer.

LEARNING CONTEXT:
{context.context_text}

TASK:
Generate ONE {question_type.replace("_", " ")} question about the content above.

BLOOM'S TAXONOMY LEVEL: {bloom_level.upper()}
{bloom_instruction}

DIFFICULTY: {difficulty.upper()}
{difficulty_instruction}

CONCEPT FOCUS:
{focus_instruction}

QUESTION FORMAT:
{question_format}

IMPORTANT RULES:
- Base the question ONLY on the provided learning context
- Make wrong options plausible but clearly incorrect
- The explanation must reference the context
- Do not include meta-commentary
- Return ONLY the JSON object, nothing else
"""
        return prompt

    def _parse_llm_response(self, response_text: str) -> dict:
        text = response_text.strip()

        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            import re
            json_match = re.search(r"\{.*\}", text, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass

        logger.warning(
            f"Could not parse LLM response as JSON: {text[:200]}"
        )
        return {}

    def generate_question(
        self,
        bloom_level: str = "understand",
        difficulty: str = "medium",
        question_type: str = "mcq",
        concept_term: str = "",
        top_n_context: int = 3,
    ) -> Optional[GeneratedQuestion]:
        query = (
            concept_term if concept_term
            else f"{bloom_level} {difficulty} question"
        )

        context = self.retrieve_context(
            query=query,
            bloom_level=bloom_level,
            difficulty=difficulty,
            top_n=top_n_context,
        )

        if not context.retrieved_concepts:
            logger.error(
                "No concepts in knowledge base. "
                "Process content first."
            )
            return None

        if not concept_term and context.retrieved_concepts:
            concept_term = context.retrieved_concepts[0]["term"]

        prompt = self._build_prompt(
            context=context,
            question_type=question_type,
            bloom_level=bloom_level,
            difficulty=difficulty,
            concept_term=concept_term,
        )

        logger.info(
            f"Generating {question_type} question: "
            f"bloom={bloom_level}, difficulty={difficulty}, "
            f"concept='{concept_term}'"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert educational assessment designer. "
                            "Always respond with valid JSON only. "
                            "No explanations outside the JSON."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.7,
                max_tokens=1000,
            )
            response_text = response.choices[0].message.content

        except Exception as e:
            logger.error(f"Groq API call failed: {e}")
            return None

        parsed = self._parse_llm_response(response_text)

        if not parsed:
            logger.error("Failed to parse LLM response")
            return None
        question_text = parsed.get("question", "")
        if question_type == "mcq" and not question_text.strip().endswith("?"):
            logger.warning(f"Non-question detected: '{question_text[:60]}' — retrying")
            try:
                retry_response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are an expert educational assessment designer. Always respond with valid JSON only."},
                        {"role": "user", "content": prompt + "\n\nYour previous response was REJECTED. The question MUST end with '?'. Try again."},
                    ],
                    temperature=0.3,
                    max_tokens=1000,
                )
                parsed = self._parse_llm_response(retry_response.choices[0].message.content)
            except Exception as e:
                logger.error(f"Retry failed: {e}")

        question_id = self._compute_hash(
            f"{parsed.get('question', '')}{bloom_level}{difficulty}"
        )[:10]

        question = GeneratedQuestion(
            question_id=f"q_{question_id}",
            question_text=parsed.get("question", ""),
            question_type=question_type,
            bloom_level=bloom_level,
            difficulty=difficulty,
            options=parsed.get("options", {}),
            correct_answer=parsed.get("correct_answer", ""),
            explanation=parsed.get("explanation", ""),
            concept_term=concept_term,
            source_context=context.context_text[:300],
        )

        logger.info(
            f"Question generated: id={question.question_id}, "
            f"type={question_type}"
        )

        return question

    def generate_quiz(
        self,
        num_questions: int = 5,
        bloom_level: str = "understand",
        difficulty: str = "medium",
        question_type: str = "mcq",
        mixed_bloom: bool = False,
        source_filter: str = None,
    ) -> list:
        logger.info(
            f"Generating quiz: {num_questions} questions, "
            f"bloom={bloom_level}, difficulty={difficulty}, "
            f"type={question_type}, mixed={mixed_bloom}"
        )

        all_concepts = self.vector_store.get_all_concepts()
        if source_filter:
            filtered = [
                item for item in all_concepts
                if item["metadata"].get("source_name") == source_filter
            ]
            if filtered:
                all_concepts = filtered

        if not all_concepts:
            logger.error("No concepts in database")
            return []

        concept_terms = list({
            item["metadata"]["term"]
            for item in all_concepts
            if item["metadata"].get("term")
        })
        filtered_terms = [
            t for t in concept_terms
            if len(t.split()) >= 2 or len(t) >= 6
        ]
        if filtered_terms:
            concept_terms = filtered_terms

        bloom_levels_cycle = (
            ["remember", "understand", "apply", "analyze"]
            if mixed_bloom
            else [bloom_level] * num_questions
        )

        questions = []
        used_concepts = set()

        for i in range(num_questions):
            current_bloom = bloom_levels_cycle[i % len(bloom_levels_cycle)]

            available = [
                t for t in concept_terms
                if t not in used_concepts
            ]
            if not available:
                available = concept_terms
                used_concepts.clear()

            import random
            concept = random.choice(available)
            used_concepts.add(concept)

            question = self.generate_question(
                bloom_level=current_bloom,
                difficulty=difficulty,
                question_type=question_type,
                concept_term=concept,
            )

            if question:
                questions.append(question)
                logger.info(
                    f"Question {i+1}/{num_questions} generated: "
                    f"'{concept}'"
                )
            else:
                logger.warning(
                    f"Failed to generate question {i+1}"
                )

        logger.info(
            f"Quiz generation complete: "
            f"{len(questions)}/{num_questions} questions"
        )

        return questions

    def save_quiz(
        self,
        questions: list,
        quiz_name: str = "quiz",
    ) -> str:
        quiz_data = {
            "quiz_name": quiz_name,
            "total_questions": len(questions),
            "questions": [asdict(q) for q in questions],
        }

        quiz_hash = self._compute_hash(quiz_name)[:8]
        quiz_path = (
            self.processed_dir / f"{quiz_hash}_{quiz_name}.json"
        )

        with open(quiz_path, "w", encoding="utf-8") as f:
            json.dump(quiz_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Quiz saved: {quiz_path}")
        return str(quiz_path)

    def load_quiz(self, quiz_path: str) -> list:
        with open(quiz_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [GeneratedQuestion(**q) for q in data["questions"]]