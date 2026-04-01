"""
Run this to verify Phase 1 setup is correct.
Usage: python tests/test_setup.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_imports():
    errors = []

    packages = [
        ("fastapi", "FastAPI"),
        ("uvicorn", "uvicorn"),
        ("pydantic", "BaseModel"),
        ("anthropic", "Anthropic"),
        ("chromadb", "chromadb"),
        ("sentence_transformers", "SentenceTransformer"),
        ("keybert", "KeyBERT"),
        ("spacy", "spacy"),
        ("nltk", "nltk"),
        ("sklearn", "scikit-learn"),
        ("numpy", "numpy"),
        ("PIL", "Pillow"),
        ("pdf2image", "pdf2image"),
        ("fitz", "PyMuPDF"),
        ("pytesseract", "pytesseract"),
        ("loguru", "loguru"),
        ("aiofiles", "aiofiles"),
    ]

    for module, display_name in packages:
        try:
            __import__(module)
            print(f"  ✓ {display_name}")
        except ImportError as e:
            print(f"  ✗ {display_name}: {e}")
            errors.append(display_name)

    # Test whisper separately (large import)
    try:
        import whisper
        print(f"  ✓ openai-whisper")
    except ImportError as e:
        print(f"  ✗ openai-whisper: {e}")
        errors.append("openai-whisper")

    return errors


def test_config():
    errors = []
    try:
        from config.settings import settings
        print(f"  ✓ Settings loaded")
        print(f"    - upload_dir: {settings.upload_dir}")
        print(f"    - whisper_model: {settings.whisper_model}")
        print(f"    - embedding_model: {settings.embedding_model}")
    except Exception as e:
        print(f"  ✗ Settings: {e}")
        errors.append("config")
    return errors


def test_directories():
    errors = []
    required_dirs = [
        "data/uploads",
        "data/transcripts",
        "data/processed",
        "data/vectors",
        "config",
        "modules",
        "api",
        "ui",
    ]
    for d in required_dirs:
        if os.path.isdir(d):
            print(f"  ✓ {d}/")
        else:
            print(f"  ✗ {d}/ (missing)")
            errors.append(d)
    return errors


def test_spacy():
    errors = []
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("Acceleration is the rate of change of velocity.")
        print(f"  ✓ spaCy model loaded (tokens: {len(doc)})")
    except Exception as e:
        print(f"  ✗ spaCy model: {e}")
        errors.append("spacy_model")
    return errors


def test_nltk():
    errors = []
    try:
        import nltk
        from nltk.tokenize import sent_tokenize
        result = sent_tokenize("Velocity changes over time. This is acceleration.")
        print(f"  ✓ NLTK tokenizer works (sentences: {len(result)})")
    except Exception as e:
        print(f"  ✗ NLTK: {e}")
        errors.append("nltk")
    return errors


def test_chromadb():
    errors = []
    try:
        import chromadb
        client = chromadb.Client()
        col = client.create_collection("test_col")
        col.add(documents=["test doc"], ids=["id1"])
        result = col.query(query_texts=["test"], n_results=1)
        client.delete_collection("test_col")
        print(f"  ✓ ChromaDB in-memory test passed")
    except Exception as e:
        print(f"  ✗ ChromaDB: {e}")
        errors.append("chromadb")
    return errors


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  SOCRATIC AI — PHASE 1 SETUP VERIFICATION")
    print("="*50)

    all_errors = []

    print("\n[1] Package Imports:")
    all_errors += test_imports()

    print("\n[2] Configuration:")
    all_errors += test_config()

    print("\n[3] Directory Structure:")
    all_errors += test_directories()

    print("\n[4] spaCy Model:")
    all_errors += test_spacy()

    print("\n[5] NLTK:")
    all_errors += test_nltk()

    print("\n[6] ChromaDB:")
    all_errors += test_chromadb()

    print("\n" + "="*50)
    if all_errors:
        print(f"  ✗ {len(all_errors)} issue(s) found: {all_errors}")
        print("  Fix the above issues before proceeding to Phase 2.")
    else:
        print("  ✓ All checks passed! Ready for Phase 2.")
    print("="*50 + "\n")