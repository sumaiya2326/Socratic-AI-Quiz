import os
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional
from loguru import logger

import fitz
import pytesseract
from PIL import Image
from pdf2image import convert_from_path


@dataclass
class PDFPage:
    page_number: int
    text: str
    extraction_method: str
    word_count: int


@dataclass
class PDFDocument:
    source_file: str
    file_hash: str
    total_pages: int
    pages: list
    full_text: str
    extraction_method: str


class PDFProcessor:
    MIN_WORDS_FOR_DIRECT = 20

    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        logger.info("PDFProcessor initialized")

    def _compute_file_hash(self, file_path: str) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]

    def _get_cache_path(self, file_hash: str) -> Path:
        return self.processed_dir / f"{file_hash}_pdf.json"

    def _load_cached(self, file_hash: str) -> Optional[PDFDocument]:
        cache_path = self._get_cache_path(file_hash)
        if cache_path.exists():
            logger.info(f"Loading cached PDF: {cache_path}")
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            pages = [PDFPage(**p) for p in data["pages"]]
            data["pages"] = pages
            return PDFDocument(**data)
        return None

    def _save_cache(self, document: PDFDocument):
        cache_path = self._get_cache_path(document.file_hash)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(asdict(document), f, indent=2, ensure_ascii=False)
        logger.info(f"PDF cached: {cache_path}")

    def _extract_text_direct(self, pdf_path: str) -> list:
        pages = []
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()
            pages.append(
                PDFPage(
                    page_number=page_num + 1,
                    text=text,
                    extraction_method="direct",
                    word_count=len(text.split()),
                )
            )
        doc.close()
        return pages

    def _extract_text_ocr(self, pdf_path: str) -> list:
        logger.info("Using OCR for text extraction...")
        pages_data = []
        try:
            images = convert_from_path(pdf_path, dpi=300)
        except Exception as e:
            logger.error(f"pdf2image failed: {e}")
            raise RuntimeError(
                "pdf2image failed. Make sure poppler is installed: "
                "choco install poppler (Windows) or apt install poppler-utils (Linux)"
            )

        for page_num, image in enumerate(images):
            logger.info(f"OCR page {page_num + 1}/{len(images)}")
            text = pytesseract.image_to_string(image, lang="eng").strip()
            pages_data.append(
                PDFPage(
                    page_number=page_num + 1,
                    text=text,
                    extraction_method="ocr",
                    word_count=len(text.split()),
                )
            )

        return pages_data

    def _needs_ocr(self, pages: list) -> bool:
        if not pages:
            return True
        total_words = sum(p.word_count for p in pages)
        avg_words = total_words / len(pages)
        return avg_words < self.MIN_WORDS_FOR_DIRECT

    def extract(self, pdf_path: str, use_cache: bool = True, force_ocr: bool = False) -> PDFDocument:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        file_hash = self._compute_file_hash(pdf_path)

        if use_cache:
            cached = self._load_cached(file_hash)
            if cached:
                return cached

        logger.info(f"Processing PDF: {pdf_path}")

        if force_ocr:
            pages = self._extract_text_ocr(pdf_path)
            method = "ocr"
        else:
            pages = self._extract_text_direct(pdf_path)
            if self._needs_ocr(pages):
                logger.info("Low text density detected, switching to OCR...")
                pages = self._extract_text_ocr(pdf_path)
                method = "ocr_fallback"
            else:
                method = "direct"

        full_text = "\n\n".join(
            [f"[Page {p.page_number}]\n{p.text}" for p in pages if p.text]
        )

        document = PDFDocument(
            source_file=os.path.basename(pdf_path),
            file_hash=file_hash,
            total_pages=len(pages),
            pages=pages,
            full_text=full_text,
            extraction_method=method,
        )

        self._save_cache(document)

        logger.info(
            f"PDF extraction complete: {len(pages)} pages, "
            f"method={method}, words={len(full_text.split())}"
        )

        return document

    def extract_to_text(self, pdf_path: str) -> str:
        return self.extract(pdf_path).full_text

    def extract_by_page(self, pdf_path: str) -> list:
        doc = self.extract(pdf_path)
        return [{"page": p.page_number, "text": p.text} for p in doc.pages]