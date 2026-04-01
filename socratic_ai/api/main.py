from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from loguru import logger
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import settings
from api.routes.ingestion_routes import router as ingestion_router
from api.routes.quiz_routes import router as quiz_router
from api.routes.learner_routes import router as learner_router

# Configure logging
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | <cyan>{name}</cyan> - {message}",
    level="DEBUG" if settings.debug else "INFO",
)
logger.add("logs/app.log", rotation="10 MB", retention="7 days", level="INFO")

# Create logs dir
os.makedirs("logs", exist_ok=True)

app = FastAPI(
    title="AI-Powered Socratic Assessment System",
    description="Multimodal education platform with Socratic AI tutoring",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
if os.path.exists("ui/static"):
    app.mount("/static", StaticFiles(directory="ui/static"), name="static")

# Routers
app.include_router(ingestion_router, prefix="/api/ingest", tags=["Ingestion"])
app.include_router(quiz_router, prefix="/api/quiz", tags=["Quiz"])
app.include_router(learner_router, prefix="/api/learner", tags=["Learner"])


@app.get("/")
async def root():
    return {
        "message": "Socratic AI Assessment System",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/api/ingest/video/{filename}")
async def serve_video(filename: str):
    """
    Serve uploaded video files for in-browser playback.
    Supports range requests (needed for #t=start,end timestamp seeking).
    """
    video_path = Path(settings.upload_dir) / filename

    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Video file not found: {filename}"
        )

    # Only allow video files — basic security check
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    if video_path.suffix.lower() not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="File type not allowed"
        )

    media_types = {
        ".mp4":  "video/mp4",
        ".avi":  "video/x-msvideo",
        ".mov":  "video/quicktime",
        ".mkv":  "video/x-matroska",
        ".webm": "video/webm",
    }
    media_type = media_types.get(video_path.suffix.lower(), "video/mp4")

    return FileResponse(
        path=str(video_path),
        media_type=media_type,
        filename=filename,
    )
@app.get("/ui", response_class=HTMLResponse)
async def serve_ui():
    with open("ui/static/index.html", "r", encoding="utf-8") as f:
        return f.read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
    )