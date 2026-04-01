import os
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import whisper

from config.settings import settings


@dataclass
class AudioTranscript:
    source_file: str
    file_hash: str
    segments: list
    full_text: str
    language: str
    model_used: str


class AudioProcessor:
    SUPPORTED_FORMATS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma"}

    def __init__(self):
        self.whisper_model = None
        self.model_name = settings.whisper_model
        self.transcript_dir = Path(settings.transcript_dir)
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"AudioProcessor initialized (model={self.model_name})")

    def _load_model(self):
        if self.whisper_model is None:
            logger.info(f"Loading Whisper model: {self.model_name}")
            self.whisper_model = whisper.load_model(self.model_name)
            logger.info("Whisper model loaded")

    def _compute_file_hash(self, file_path: str) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]

    def _get_cache_path(self, file_hash: str) -> Path:
        return self.transcript_dir / f"{file_hash}_audio_transcript.json"

    def _load_cached(self, file_hash: str) -> Optional[AudioTranscript]:
        cache_path = self._get_cache_path(file_hash)
        if cache_path.exists():
            logger.info(f"Loading cached audio transcript: {cache_path}")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return AudioTranscript(**data)
        return None

    def _save_cache(self, transcript: AudioTranscript):
        cache_path = self._get_cache_path(transcript.file_hash)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(transcript), f, indent=2, ensure_ascii=False)
        logger.info(f"Audio transcript cached: {cache_path}")

    def validate_format(self, file_path: str) -> bool:
        ext = Path(file_path).suffix.lower()
        return ext in self.SUPPORTED_FORMATS

    def transcribe(self, audio_path: str, use_cache: bool = True) -> AudioTranscript:
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        if not self.validate_format(audio_path):
            raise ValueError(
                f"Unsupported format: {Path(audio_path).suffix}. "
                f"Supported: {self.SUPPORTED_FORMATS}"
            )

        file_hash = self._compute_file_hash(audio_path)

        if use_cache:
            cached = self._load_cached(file_hash)
            if cached:
                return cached

        self._load_model()

        logger.info(f"Transcribing audio: {audio_path}")
        result = self.whisper_model.transcribe(
            audio_path,
            verbose=False,
            word_timestamps=False,
        )

        segments = [
            {
                "text": seg["text"].strip(),
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
            }
            for seg in result["segments"]
        ]

        full_text = " ".join([s["text"] for s in segments])

        transcript = AudioTranscript(
            source_file=os.path.basename(audio_path),
            file_hash=file_hash,
            segments=segments,
            full_text=full_text,
            language=result.get("language", "en"),
            model_used=self.model_name,
        )

        self._save_cache(transcript)

        logger.info(
            f"Audio transcription complete: {len(segments)} segments, "
            f"language={transcript.language}"
        )

        return transcript

    def transcribe_to_text(self, audio_path: str) -> str:
        return self.transcribe(audio_path).full_text