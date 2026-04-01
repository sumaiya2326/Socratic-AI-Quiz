from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from loguru import logger

from modules.learner.bkt_model import BKTModel

router = APIRouter()

bkt_model = BKTModel()


class LearnerUpdateRequest(BaseModel):
    learner_id: str
    concept_term: str
    bloom_level: str
    is_correct: bool
    difficulty: str = "medium"


class AdaptiveConfigRequest(BaseModel):
    learner_id: str
    concept_term: str


@router.get("/status")
async def learner_status():
    return {"status": "Learner module ready"}


@router.post("/create")
async def create_learner(learner_id: str):
    try:
        profile = bkt_model.create_learner(learner_id)
        return JSONResponse({
            "status": "success",
            "learner_id": profile.learner_id,
            "message": "Learner profile created",
        })
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/update")
async def update_learner(request: LearnerUpdateRequest):
    try:
        update = bkt_model.update(
            learner_id=request.learner_id,
            concept_term=request.concept_term,
            bloom_level=request.bloom_level,
            is_correct=request.is_correct,
            difficulty=request.difficulty,
        )

        return JSONResponse({
            "status": "success",
            "update": {
                "learner_id": update.learner_id,
                "concept_term": update.concept_term,
                "bloom_level": update.bloom_level,
                "was_correct": update.was_correct,
                "p_knowledge_before": update.p_knowledge_before,
                "p_knowledge_after": update.p_knowledge_after,
                "mastery_reached": update.mastery_reached,
                "recommended_next": update.recommended_next,
            },
        })

    except Exception as e:
        logger.error(f"Learner update error: {e}")
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.get("/summary/{learner_id}")
async def get_learner_summary(learner_id: str):
    try:
        summary = bkt_model.get_learner_summary(learner_id)
        if not summary:
            raise HTTPException(
                status_code=404,
                detail=f"Learner not found: {learner_id}",
            )
        return JSONResponse({
            "status": "success",
            "summary": summary,
        })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.post("/adaptive-config")
async def get_adaptive_config(request: AdaptiveConfigRequest):
    try:
        config = bkt_model.get_adaptive_config(
            learner_id=request.learner_id,
            concept_term=request.concept_term,
        )
        return JSONResponse({
            "status": "success",
            "config": config,
        })
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.delete("/reset/{learner_id}")
async def reset_learner(learner_id: str):
    try:
        profile = bkt_model.reset_learner(learner_id)
        return JSONResponse({
            "status": "success",
            "message": f"Learner {learner_id} reset",
            "learner_id": profile.learner_id,
        })
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.get("/mastery/{learner_id}/{concept_term}")
async def get_mastery(learner_id: str, concept_term: str):
    try:
        p_knowledge = bkt_model.get_mastery_level(
            learner_id, concept_term
        )
        difficulty = bkt_model.get_next_difficulty(
            learner_id, concept_term
        )
        return JSONResponse({
            "status": "success",
            "learner_id": learner_id,
            "concept_term": concept_term,
            "p_knowledge": p_knowledge,
            "next_difficulty": difficulty,
            "mastery_reached": (
                p_knowledge >= bkt_model.MASTERY_THRESHOLD
            ),
        })
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )