import os
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger


@dataclass
class TextDocument:
    source_file: str
    file_hash: str
    content: str
    word_count: int
    char_count: int
    encoding: str


class TextProcessor:
    SUPPORTED_FORMATS = {".txt", ".md", ".rst", ".csv", ".text"}
    ENCODINGS_TO_TRY = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "ascii"]

    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        logger.info("TextProcessor initialized")

    def _compute_hash(self, content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    def _get_cache_path(self, file_hash: str) -> Path:
        return self.processed_dir / f"{file_hash}_text.json"

    def _load_cached(self, file_hash: str) -> Optional[TextDocument]:
        cache_path = self._get_cache_path(file_hash)
        if cache_path.exists():
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return TextDocument(**data)
        return None

    def _save_cache(self, document: TextDocument):
        cache_path = self._get_cache_path(document.file_hash)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(document), f, indent=2, ensure_ascii=False)

    def _read_file(self, file_path: str) -> tuple:
        for encoding in self.ENCODINGS_TO_TRY:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    content = f.read()
                return content, encoding
            except (UnicodeDecodeError, LookupError):
                continue
        raise RuntimeError(
            f"Could not read {file_path} with any supported encoding: "
            f"{self.ENCODINGS_TO_TRY}"
        )

    def process_file(self, file_path: str, use_cache: bool = True) -> TextDocument:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Text file not found: {file_path}")

        ext = Path(file_path).suffix.lower()
        if ext not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {ext}. Supported: {self.SUPPORTED_FORMATS}"
            )

        content, encoding = self._read_file(file_path)
        file_hash = self._compute_hash(content)

        if use_cache:
            cached = self._load_cached(file_hash)
            if cached:
                logger.info(f"Loaded cached text: {file_path}")
                return cached

        document = TextDocument(
            source_file=os.path.basename(file_path),
            file_hash=file_hash,
            content=content.strip(),
            word_count=len(content.split()),
            char_count=len(content),
            encoding=encoding,
        )

        self._save_cache(document)

        logger.info(
            f"Text processed: {document.source_file}, "
            f"words={document.word_count}, encoding={encoding}"
        )

        return document

    def process_raw_text(self, text: str, source_name: str = "direct_input") -> TextDocument:
        file_hash = self._compute_hash(text)

        cached = self._load_cached(file_hash)
        if cached:
            return cached

        document = TextDocument(
            source_file=source_name,
            file_hash=file_hash,
            content=text.strip(),
            word_count=len(text.split()),
            char_count=len(text),
            encoding="utf-8",
        )

        self._save_cache(document)
        return document

    def process_to_text(self, file_path: str) -> str:
        return self.process_file(file_path).content