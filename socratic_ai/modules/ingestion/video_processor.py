import os
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import ffmpeg
import whisper
from tqdm import tqdm

from config.settings import settings


@dataclass
class TranscriptSegment:
    text: str
    start: float
    end: float
    speaker: Optional[str] = None


@dataclass
class VideoTranscript:
    source_file: str
    file_hash: str
    duration: float
    segments: list
    full_text: str
    language: str
    model_used: str


class VideoProcessor:
    def __init__(self):
        self.whisper_model = None
        self.model_name = settings.whisper_model
        self.transcript_dir = Path(settings.transcript_dir)
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"VideoProcessor initialized (model={self.model_name})")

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
        return self.transcript_dir / f"{file_hash}_transcript.json"

    def _load_cached_transcript(self, file_hash: str) -> Optional[VideoTranscript]:
        cache_path = self._get_cache_path(file_hash)
        if cache_path.exists():
            logger.info(f"Loading cached transcript: {cache_path}")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            segments = [TranscriptSegment(**s) for s in data["segments"]]
            data["segments"] = segments
            return VideoTranscript(**data)
        return None

    def _save_transcript_cache(self, transcript: VideoTranscript):
        cache_path = self._get_cache_path(transcript.file_hash)
        data = asdict(transcript)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Transcript cached: {cache_path}")

    def extract_audio(self, video_path: str, output_path: str) -> str:
        logger.info(f"Extracting audio from: {video_path}")
        try:
            (
                ffmpeg
                .input(video_path)
                .output(
                    output_path,
                    acodec="pcm_s16le",
                    ac=1,
                    ar="16000",
                    loglevel="error",
                )
                .overwrite_output()
                .run()
            )
            logger.info(f"Audio extracted to: {output_path}")
            return output_path
        except ffmpeg.Error as e:
            logger.error(f"FFmpeg error: {e.stderr.decode() if e.stderr else str(e)}")
            raise RuntimeError(f"Audio extraction failed: {str(e)}")

    def get_video_duration(self, video_path: str) -> float:
        try:
            probe = ffmpeg.probe(video_path)
            duration = float(probe["format"]["duration"])
            return duration
        except Exception as e:
            logger.warning(f"Could not get duration: {e}")
            return 0.0

    def transcribe(self, video_path: str, use_cache: bool = True) -> VideoTranscript:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        file_hash = self._compute_file_hash(video_path)

        if use_cache:
            cached = self._load_cached_transcript(file_hash)
            if cached:
                return cached

        self._load_model()

        duration = self.get_video_duration(video_path)

        audio_path = str(self.transcript_dir / f"{file_hash}_audio.wav")
        self.extract_audio(video_path, audio_path)

        logger.info("Transcribing audio with Whisper...")
        result = self.whisper_model.transcribe(
            audio_path,
            verbose=False,
            word_timestamps=False,
        )

        segments = []
        for seg in result["segments"]:
            segments.append(
                TranscriptSegment(
                    text=seg["text"].strip(),
                    start=round(seg["start"], 2),
                    end=round(seg["end"], 2),
                )
            )

        full_text = " ".join([s.text for s in segments])

        transcript = VideoTranscript(
            source_file=os.path.basename(video_path),
            file_hash=file_hash,
            duration=duration,
            segments=segments,
            full_text=full_text,
            language=result.get("language", "en"),
            model_used=self.model_name,
        )

        self._save_transcript_cache(transcript)

        try:
            os.remove(audio_path)
        except Exception:
            pass

        logger.info(
            f"Transcription complete: {len(segments)} segments, "
            f"{len(full_text)} chars, language={transcript.language}"
        )

        return transcript

    def transcribe_to_text(self, video_path: str) -> str:
        transcript = self.transcribe(video_path)
        return transcript.full_text

    def transcribe_with_timestamps(self, video_path: str) -> list:
        transcript = self.transcribe(video_path)
        return [
            {
                "text": seg.text,
                "start": seg.start,
                "end": seg.end,
            }
            for seg in transcript.segments
        ]

    def find_concept_timestamp(self, concept_term: str, video_path: str) -> Optional[dict]:
        """
        Find the best timestamp for a concept term in the video.
        Returns {"start": float, "end": float, "filename": str} or None.

        Strategy: find the segment where the concept term appears AND
        has the longest duration (most thorough explanation).
        """
        try:
            transcript = self.transcribe(video_path)
            term_lower = concept_term.lower()

            matching_segments = []
            for seg in transcript.segments:
                if term_lower in seg.text.lower():
                    duration = seg.end - seg.start
                    matching_segments.append({
                        "text": seg.text,
                        "start": seg.start,
                        "end": seg.end,
                        "duration": duration,
                    })

            if not matching_segments:
                # Fallback: find segment with most word overlap
                concept_words = set(term_lower.split())
                best_seg = None
                best_overlap = 0
                for seg in transcript.segments:
                    seg_words = set(seg.text.lower().split())
                    overlap = len(concept_words & seg_words)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_seg = seg
                if best_seg and best_overlap > 0:
                    matching_segments = [{
                        "start": best_seg.start,
                        "end": best_seg.end,
                        "duration": best_seg.end - best_seg.start,
                    }]

            if not matching_segments:
                return None

            # Pick the longest matching segment — most thorough explanation
            best = max(matching_segments, key=lambda s: s["duration"])

            # Add 2 seconds padding on each side for context
            start = max(0.0, best["start"] - 2.0)
            end = min(transcript.duration, best["end"] + 2.0)

            return {
                "start": round(start, 2),
                "end": round(end, 2),
                "filename": os.path.basename(video_path),
            }

        except Exception as e:
            logger.error(f"find_concept_timestamp failed: {e}")
            return None