import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
from pathlib import Path


def test_text_processor():
    print("\n[1] TextProcessor:")
    from modules.ingestion.text_processor import TextProcessor

    processor = TextProcessor(processed_dir="data/processed")

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(
            "Acceleration is the rate of change of velocity.\n"
            "Newton's second law states that force equals mass times acceleration.\n"
            "Gravitational force acts between any two masses."
        )
        tmp_path = f.name

    try:
        doc = processor.process_file(tmp_path)
        print(f"  OK   source={doc.source_file}")
        print(f"  OK   words={doc.word_count}")
        print(f"  OK   hash={doc.file_hash}")
        assert doc.word_count > 0
        assert doc.file_hash

        doc2 = processor.process_raw_text(
            "Velocity is the rate of change of displacement.", "test_raw"
        )
        print(f"  OK   raw text processed, words={doc2.word_count}")
        return []
    except Exception as e:
        print(f"  FAIL TextProcessor: {e}")
        return ["text_processor"]
    finally:
        os.unlink(tmp_path)


def test_pdf_processor():
    print("\n[2] PDFProcessor:")
    try:
        from modules.ingestion.pdf_processor import PDFProcessor
        processor = PDFProcessor(processed_dir="data/processed")
        print("  OK   PDFProcessor imported")

        import fitz
        print("  OK   PyMuPDF available")

        import pytesseract
        print("  OK   pytesseract available")

        return []
    except Exception as e:
        print(f"  FAIL PDFProcessor: {e}")
        return ["pdf_processor"]


def test_audio_processor():
    print("\n[3] AudioProcessor:")
    try:
        from modules.ingestion.audio_processor import AudioProcessor
        processor = AudioProcessor()
        print("  OK   AudioProcessor imported")

        assert not processor.validate_format("test.xyz")
        assert processor.validate_format("test.mp3")
        assert processor.validate_format("test.wav")
        print("  OK   Format validation works")
        return []
    except Exception as e:
        print(f"  FAIL AudioProcessor: {e}")
        return ["audio_processor"]


def test_video_processor():
    print("\n[4] VideoProcessor:")
    try:
        from modules.ingestion.video_processor import VideoProcessor
        processor = VideoProcessor()
        print("  OK   VideoProcessor imported")
        print("  OK   Whisper model ready (lazy load)")
        return []
    except Exception as e:
        print(f"  FAIL VideoProcessor: {e}")
        return ["video_processor"]


def test_ingestion_route():
    print("\n[5] Ingestion Routes:")
    try:
        from api.routes.ingestion_routes import router
        routes = [r.path for r in router.routes]
        print(f"  OK   Routes: {routes}")
        assert "/status" in routes
        assert "/upload" in routes
        assert "/text" in routes
        return []
    except Exception as e:
        print(f"  FAIL Routes: {e}")
        return ["routes"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 2 — INGESTION MODULE TESTS")
    print("="*45)

    errors = []
    errors += test_text_processor()
    errors += test_pdf_processor()
    errors += test_audio_processor()
    errors += test_video_processor()
    errors += test_ingestion_route()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 2 CHECKS PASSED - Ready for Phase 3")
    print("="*45 + "\n")