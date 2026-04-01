from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
from loguru import logger

from modules.quiz.rag_pipeline import RAGPipeline
from modules.quiz.answer_evaluator import AnswerEvaluator
from modules.socratic.socratic_engine import SocraticEngine
from modules.remediation.remediation_engine import RemediationEngine
from modules.ingestion.video_processor import VideoProcessor
from config.settings import settings

router = APIRouter()

rag_pipeline = RAGPipeline()
evaluator = AnswerEvaluator()
socratic_engine = SocraticEngine()
remediation_engine = RemediationEngine()
video_processor = VideoProcessor()


class QuizConfigRequest(BaseModel):
    num_questions: int = 5
    bloom_level: str = "understand"
    difficulty: str = "medium"
    question_type: str = "mcq"
    mixed_bloom: bool = False
    source_filter: Optional[str] = None


class SingleQuestionRequest(BaseModel):
    bloom_level: str = "understand"
    difficulty: str = "medium"
    question_type: str = "mcq"
    concept_term: str = ""


class AnswerRequest(BaseModel):
    question_id: str
    question_text: str
    question_type: str
    options: dict
    correct_answer: str
    student_answer: str
    explanation: str
    concept_term: str
    bloom_level: str


class SessionAnswersRequest(BaseModel):
    questions: list
    student_answers: list


class SocraticStartRequest(BaseModel):
    original_question: str
    correct_answer: str
    student_answer: str
    concept_term: str
    bloom_level: str = "understand"
    context: str = ""


class SocraticHintRequest(BaseModel):
    session_id: str
    student_response: str = ""


class RemediationRequest(BaseModel):
    concept_term: str
    bloom_level: str = "understand"
    original_question: str
    student_answer: str
    correct_answer: str
    source_filename: Optional[str] = None   # filename of uploaded video if any


class RemediationFollowupRequest(BaseModel):
    session_id: str
    student_response: str


@router.get("/status")
async def quiz_status():
    return {"status": "Quiz module ready"}


@router.post("/generate")
async def generate_quiz(request: QuizConfigRequest):
    try:
        questions = rag_pipeline.generate_quiz(
            num_questions=request.num_questions,
            bloom_level=request.bloom_level,
            difficulty=request.difficulty,
            question_type=request.question_type,
            mixed_bloom=request.mixed_bloom,
            source_filter=request.source_filter,
        )

        if not questions:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No concepts in knowledge base. "
                    "Please upload content first."
                ),
            )

        return JSONResponse({
            "status": "success",
            "total_questions": len(questions),
            "questions": [
                {
                    "question_id": q.question_id,
                    "question_text": q.question_text,
                    "question_type": q.question_type,
                    "bloom_level": q.bloom_level,
                    "difficulty": q.difficulty,
                    "options": q.options,
                    "correct_answer": q.correct_answer,
                    "explanation": q.explanation,
                    "concept_term": q.concept_term,
                }
                for q in questions
            ],
        })

    except Exception as e:
        logger.error(f"Quiz generation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/question")
async def generate_single_question(
    request: SingleQuestionRequest,
):
    try:
        question = rag_pipeline.generate_question(
            bloom_level=request.bloom_level,
            difficulty=request.difficulty,
            question_type=request.question_type,
            concept_term=request.concept_term,
        )

        if not question:
            raise HTTPException(
                status_code=404,
                detail="Could not generate question",
            )

        return JSONResponse({
            "status": "success",
            "question": {
                "question_id": question.question_id,
                "question_text": question.question_text,
                "question_type": question.question_type,
                "bloom_level": question.bloom_level,
                "difficulty": question.difficulty,
                "options": question.options,
                "correct_answer": question.correct_answer,
                "explanation": question.explanation,
                "concept_term": question.concept_term,
            },
        })

    except Exception as e:
        logger.error(f"Question generation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/evaluate")
async def evaluate_answer(request: AnswerRequest):
    try:
        result = evaluator.evaluate_mcq(
            question_id=request.question_id,
            question_text=request.question_text,
            options=request.options,
            correct_answer=request.correct_answer,
            student_answer=request.student_answer,
            explanation=request.explanation,
            concept_term=request.concept_term,
            bloom_level=request.bloom_level,
        )

        return JSONResponse({
            "status": "success",
            "evaluation": {
                "evaluation_id": result.evaluation_id,
                "is_correct": result.is_correct,
                "similarity_score": result.similarity_score,
                "confidence": result.confidence,
                "feedback": result.feedback,
                "explanation": result.explanation,
                "needs_socratic": result.needs_socratic,
                "needs_remediation": result.needs_remediation,
                "correct_answer": result.correct_answer,
                "correct_answer_text": result.correct_answer_text,
            },
        })

    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/socratic/start")
async def start_socratic_session(
    request: SocraticStartRequest,
):
    try:
        session = socratic_engine.start_session(
            original_question=request.original_question,
            correct_answer=request.correct_answer,
            student_answer=request.student_answer,
            concept_term=request.concept_term,
            bloom_level=request.bloom_level,
            context=request.context,
        )

        first_hint = socratic_engine.get_next_hint(
            session.session_id, ""
        )

        return JSONResponse({
            "status": "success",
            "session_id": session.session_id,
            "concept_term": session.concept_term,
            "total_hints_available": len(
                session.socratic_questions
            ),
            "first_hint": {
                "hint_level": first_hint.hint_level,
                "question": first_hint.socratic_question,
                "encouragement": first_hint.encouragement,
                "is_final": first_hint.is_final_hint,
                "should_remediate": first_hint.should_remediate,
            },
        })

    except Exception as e:
        logger.error(f"Socratic session error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/socratic/hint")
async def get_socratic_hint(request: SocraticHintRequest):
    try:
        hint = socratic_engine.get_next_hint(
            session_id=request.session_id,
            student_response=request.student_response,
        )

        return JSONResponse({
            "status": "success",
            "hint": {
                "hint_level": hint.hint_level,
                "question": hint.socratic_question,
                "encouragement": hint.encouragement,
                "is_final": hint.is_final_hint,
                "should_remediate": hint.should_remediate,
                "understanding_improved": hint.understanding_improved,
                "similarity_to_correct": hint.similarity_to_correct,
            },
        })

    except Exception as e:
        logger.error(f"Socratic hint error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/remediation/start")
async def start_remediation(request: RemediationRequest):
    try:
        session = remediation_engine.start_session(
            concept_term=request.concept_term,
            bloom_level=request.bloom_level,
            original_question=request.original_question,
            student_answer=request.student_answer,
            correct_answer=request.correct_answer,
        )

        content = session.remediation_content

        # ── Video clip lookup ──────────────────────────────────────────────
        # If a video was uploaded, find the exact timestamp for this concept
        video_clip = None
        if request.source_filename:
            try:
                upload_dir = Path(settings.upload_dir)
                video_path = upload_dir / request.source_filename

                # Check common video extensions
                if not video_path.exists():
                    for ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]:
                        candidate = upload_dir / (
                            Path(request.source_filename).stem + ext
                        )
                        if candidate.exists():
                            video_path = candidate
                            break

                if video_path.exists():
                    clip = video_processor.find_concept_timestamp(
                        concept_term=request.concept_term,
                        video_path=str(video_path),
                    )
                    if clip:
                        video_clip = clip
                        logger.info(
                            f"Video clip found for '{request.concept_term}': "
                            f"{clip['start']}s – {clip['end']}s"
                        )
                    else:
                        logger.info(
                            f"No timestamp found for '{request.concept_term}'"
                        )
                else:
                    logger.info(
                        f"Video file not found: {video_path}"
                    )
            except Exception as e:
                logger.warning(f"Video clip lookup failed: {e}")
                video_clip = None

        return JSONResponse({
            "status": "success",
            "session_id": session.session_id,
            "concept_term": session.concept_term,
            "remediation": {
                "simplified_explanation": content.get(
                    "simplified_explanation", ""
                ),
                "key_points": content.get("key_points", []),
                "examples": content.get("examples", []),
                "analogy": content.get("analogy", ""),
                "common_misconceptions": content.get(
                    "common_misconceptions", []
                ),
                "practice_tip": content.get("practice_tip", ""),
                "summary": content.get("summary", ""),
            },
            "followup_question": session.followup_question,
            "video_clip": video_clip,   # {"start": 272.4, "end": 318.6, "filename": "lecture.mp4"} or null
        })

    except Exception as e:
        logger.error(f"Remediation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/remediation/evaluate")
async def evaluate_remediation_followup(
    request: RemediationFollowupRequest,
):
    try:
        result = remediation_engine.evaluate_followup(
            session_id=request.session_id,
            student_response=request.student_response,
        )

        return JSONResponse({
            "status": "success",
            "result": result,
        })

    except Exception as e:
        logger.error(f"Remediation followup error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )