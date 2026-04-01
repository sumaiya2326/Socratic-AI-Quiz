import os
import shutil
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from loguru import logger

from config.settings import settings
from modules.ingestion.video_processor import VideoProcessor
from modules.ingestion.audio_processor import AudioProcessor
from modules.ingestion.pdf_processor import PDFProcessor
from modules.ingestion.text_processor import TextProcessor
from modules.vectordb.pipeline import KnowledgeBasePipeline

router = APIRouter()

video_processor = VideoProcessor()
audio_processor = AudioProcessor()
pdf_processor = PDFProcessor(processed_dir=settings.processed_dir)
text_processor = TextProcessor(processed_dir=settings.processed_dir)
kb_pipeline = KnowledgeBasePipeline()

UPLOAD_DIR = Path(settings.upload_dir)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}
PDF_EXTENSIONS = {".pdf"}
TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".text"}


def save_upload(upload_file: UploadFile) -> str:
    dest = UPLOAD_DIR / upload_file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(upload_file.file, f)
    logger.info(f"Saved upload: {dest}")
    return str(dest)


@router.get("/status")
async def ingestion_status():
    stats = kb_pipeline.get_stats()
    return {
        "status": "Ingestion module ready",
        "knowledge_base": stats,
    }


@router.post("/upload")
async def upload_and_process(
    file: UploadFile = File(...),
    force_ocr: bool = Form(False),
    index_content: bool = Form(True),
    top_n_concepts: int = Form(10),
):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided",
        )

    ext = Path(file.filename).suffix.lower()
    file_path = save_upload(file)
    extracted_text = ""

    try:
        if ext in VIDEO_EXTENSIONS:
            logger.info(f"Processing video: {file.filename}")
            transcript = video_processor.transcribe(file_path)
            extracted_text = transcript.full_text
            file_info = {
                "type": "video",
                "source_file": transcript.source_file,
                "language": transcript.language,
                "duration": transcript.duration,
                "segments": len(transcript.segments),
                "word_count": len(extracted_text.split()),
                "file_hash": transcript.file_hash,
            }

        elif ext in AUDIO_EXTENSIONS:
            logger.info(f"Processing audio: {file.filename}")
            transcript = audio_processor.transcribe(file_path)
            extracted_text = transcript.full_text
            file_info = {
                "type": "audio",
                "source_file": transcript.source_file,
                "language": transcript.language,
                "segments": len(transcript.segments),
                "word_count": len(extracted_text.split()),
                "file_hash": transcript.file_hash,
            }

        elif ext in PDF_EXTENSIONS:
            logger.info(f"Processing PDF: {file.filename}")
            document = pdf_processor.extract(
                file_path, force_ocr=force_ocr
            )
            extracted_text = document.full_text
            file_info = {
                "type": "pdf",
                "source_file": document.source_file,
                "total_pages": document.total_pages,
                "extraction_method": document.extraction_method,
                "word_count": len(extracted_text.split()),
                "file_hash": document.file_hash,
            }

        elif ext in TEXT_EXTENSIONS:
            logger.info(f"Processing text: {file.filename}")
            document = text_processor.process_file(file_path)
            extracted_text = document.content
            file_info = {
                "type": "text",
                "source_file": document.source_file,
                "word_count": document.word_count,
                "char_count": document.char_count,
                "encoding": document.encoding,
                "file_hash": document.file_hash,
            }

        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type: {ext}. "
                    f"Supported: video, audio, pdf, txt"
                ),
            )

        kb_result = {}
        if index_content and extracted_text.strip():
            kb_result = kb_pipeline.process_text(
                text=extracted_text,
                source_name=file.filename,
                top_n_concepts=top_n_concepts,
            )

        return JSONResponse({
            "status": "success",
            "filename": file.filename, 
            "file_info": file_info,
            "text_preview": extracted_text[:300] + "...",
            "knowledge_base": kb_result,
        })

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(e)}",
        )


@router.post("/text")
async def ingest_raw_text(
    text: str = Form(...),
    source_name: str = Form("direct_input"),
    index_content: bool = Form(True),
    top_n_concepts: int = Form(10),
):
    if not text.strip():
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty",
        )

    document = text_processor.process_raw_text(text, source_name)

    kb_result = {}
    if index_content:
        kb_result = kb_pipeline.process_text(
            text=text,
            source_name=source_name,
            top_n_concepts=top_n_concepts,
        )

    return JSONResponse({
        "status": "success",
        "type": "raw_text",
        "source_file": document.source_file,
        "word_count": document.word_count,
        "file_hash": document.file_hash,
        "text_preview": document.content[:300] + "...",
        "knowledge_base": kb_result,
    })


@router.get("/list")
async def list_uploads():
    files = []
    for f in UPLOAD_DIR.iterdir():
        if f.is_file():
            files.append({
                "filename": f.name,
                "size_bytes": f.stat().st_size,
                "extension": f.suffix.lower(),
            })
    return {"uploads": files, "total": len(files)}


@router.get("/knowledge-base/stats")
async def knowledge_base_stats():
    return kb_pipeline.get_stats()


@router.delete("/knowledge-base/reset")
async def reset_knowledge_base():
    success = kb_pipeline.vector_store.reset_collection()
    return {
        "status": "reset" if success else "failed",
        "message": (
            "Knowledge base cleared"
            if success
            else "Reset failed"
        ),
    }