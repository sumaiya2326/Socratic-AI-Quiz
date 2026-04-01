import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_noise_removal():
    print("\n[1] Noise Removal:")
    try:
        from modules.preprocessing.text_cleaner import TextCleaner
        cleaner = TextCleaner()

        noisy = (
            "[Page 1] Acceleration is the rate of change of velocity. "
            "Visit http://example.com for more. "
            "Email us at test@test.com. "
            "Newton's Laws [1] are fundamental... "
            "=== Section Break === "
            "Force equals mass times acceleration."
        )

        denoised = cleaner.remove_noise(noisy)
        print(f"  Original : {noisy[:80]}...")
        print(f"  Cleaned  : {denoised[:80]}...")

        assert "http://example.com" not in denoised
        assert "test@test.com" not in denoised
        assert "[Page 1]" not in denoised
        print("  OK   Noise patterns removed")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["noise_removal"]


def test_sentence_segmentation():
    print("\n[2] Sentence Segmentation:")
    try:
        from modules.preprocessing.text_cleaner import TextCleaner
        cleaner = TextCleaner()

        text = (
            "Acceleration is the rate of change of velocity. "
            "Newton's second law states F equals ma. "
            "Gravitational force acts between any two masses. "
            "Velocity is a vector quantity."
        )

        sentences = cleaner.segment_sentences(text)
        print(f"  Sentences found: {len(sentences)}")
        for i, s in enumerate(sentences):
            print(f"    [{i+1}] {s}")

        assert len(sentences) >= 3
        print("  OK   Sentence segmentation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["sentence_segmentation"]


def test_tokenization_and_stopwords():
    print("\n[3] Tokenization + Stop Word Removal:")
    try:
        from modules.preprocessing.text_cleaner import TextCleaner
        cleaner = TextCleaner()

        text = "Acceleration is the rate of change of velocity over time."
        tokens = cleaner.tokenize(text)
        filtered = cleaner.remove_stopwords(tokens)

        print(f"  Tokens    : {tokens}")
        print(f"  Filtered  : {filtered}")

        assert "is" not in filtered
        assert "the" not in filtered
        assert "of" not in filtered
        assert "acceleration" in filtered
        assert "velocity" in filtered
        print("  OK   Stop words removed correctly")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["tokenization"]


def test_full_clean():
    print("\n[4] Full Clean Pipeline:")
    try:
        from modules.preprocessing.text_cleaner import TextCleaner
        cleaner = TextCleaner()

        text = (
            "[Page 1] Welcome to Physics 101. "
            "Acceleration is the rate of change of velocity. "
            "http://example.com Newton's second law: F = ma. "
            "Gravitational force pulls objects toward Earth. "
            "Velocity changes when a net force is applied. "
            "Mass determines resistance to acceleration."
        )

        result = cleaner.clean(text)

        print(f"  Original words  : {result.word_count_original}")
        print(f"  Cleaned words   : {result.word_count_cleaned}")
        print(f"  Sentences       : {result.sentence_count}")
        print(f"  Filtered tokens : {len(result.filtered_tokens)}")
        print(f"  Hash            : {result.source_hash}")

        assert result.word_count_cleaned > 0
        assert result.sentence_count > 0
        assert result.source_hash
        print("  OK   Full clean pipeline works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["full_clean"]


def test_chunking():
    print("\n[5] Text Chunking:")
    try:
        from modules.preprocessing.text_cleaner import TextCleaner
        cleaner = TextCleaner()

        text = " ".join([
            f"This is sentence number {i} about physics and motion and forces and velocity and acceleration."
            for i in range(1, 31)
        ])

        chunks = cleaner.chunk_text(text, chunk_size=100, overlap=20)

        print(f"  Total chunks    : {len(chunks)}")
        for c in chunks:
            print(
                f"    Chunk {c.chunk_index}: "
                f"{c.word_count} words, "
                f"{len(c.sentences)} sentences, "
                f"id={c.chunk_id}"
            )

        assert len(chunks) > 1
        assert all(c.total_chunks == len(chunks) for c in chunks)
        print("  OK   Chunking works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["chunking"]


def test_clean_and_chunk():
    print("\n[6] Clean + Chunk Pipeline:")
    try:
        from modules.preprocessing.text_cleaner import TextCleaner
        cleaner = TextCleaner()

        text = (
            "Newton's first law states that an object remains at rest "
            "unless acted upon by a net external force. "
            "Newton's second law defines the relationship between force, "
            "mass, and acceleration as F equals ma. "
            "Newton's third law states that for every action there is an "
            "equal and opposite reaction. "
            "Gravitational force is the attractive force between masses. "
            "Acceleration due to gravity on Earth is 9.8 meters per second squared. "
            "Velocity is a vector quantity with both magnitude and direction. "
            "Speed is the scalar magnitude of velocity. "
            "Momentum is the product of mass and velocity."
        )

        cleaned, chunks = cleaner.clean_and_chunk(text, chunk_size=60, overlap=15)

        print(f"  Cleaned sentences : {cleaned.sentence_count}")
        print(f"  Total chunks      : {len(chunks)}")
        print(f"  First chunk       : {chunks[0].text[:80]}...")

        assert cleaned.sentence_count > 0
        assert len(chunks) > 0
        print("  OK   Clean+Chunk pipeline works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["clean_and_chunk"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 3 — PREPROCESSING TESTS")
    print("="*45)

    errors = []
    errors += test_noise_removal()
    errors += test_sentence_segmentation()
    errors += test_tokenization_and_stopwords()
    errors += test_full_clean()
    errors += test_chunking()
    errors += test_clean_and_chunk()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 3 CHECKS PASSED - Ready for Phase 4")
    print("="*45 + "\n")