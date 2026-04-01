import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


PHYSICS_TEXT = """
Velocity is defined as the rate of change of displacement with respect to time.
Velocity is a vector quantity, meaning it has both magnitude and direction.
The SI unit of velocity is meters per second.

Acceleration is defined as the rate of change of velocity over time.
When velocity increases, the object experiences positive acceleration.
The SI unit of acceleration is meters per second squared.
Acceleration is also a vector quantity with both magnitude and direction.

Newton's first law states that an object at rest stays at rest unless acted upon by a net external force.
This property of matter is known as inertia.
Newton's first law is also known as the law of inertia.

Newton's second law defines the relationship between force, mass and acceleration.
The net force on an object equals its mass multiplied by its acceleration.
Newton's second law is expressed as F equals m times a.

Gravitational force is the attractive force between two masses.
Weight is defined as the gravitational force acting on an object's mass.
On Earth, gravitational acceleration is approximately 9.8 meters per second squared.
"""


def test_import():
    print("\n[1] Import ConceptExtractor:")
    try:
        from modules.extraction.concept_extractor import ConceptExtractor
        extractor = ConceptExtractor()
        print("  OK   ConceptExtractor imported")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["import"]


def test_definition_extraction():
    print("\n[2] Definition Pattern Extraction:")
    try:
        from modules.extraction.concept_extractor import ConceptExtractor
        extractor = ConceptExtractor()

        definitions = extractor.extract_definitions(PHYSICS_TEXT)
        print(f"  Definitions found: {len(definitions)}")
        for d in definitions:
            print(f"    Term       : {d['term']}")
            print(f"    Definition : {d['definition'][:80]}...")
            print()

        assert len(definitions) > 0
        print("  OK   Definition extraction works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["definitions"]


def test_keyphrase_extraction():
    print("\n[3] KeyBERT Keyphrase Extraction:")
    try:
        from modules.extraction.concept_extractor import ConceptExtractor
        extractor = ConceptExtractor()

        keyphrases = extractor.extract_keyphrases(PHYSICS_TEXT, top_n=8)
        print(f"  Keyphrases found: {len(keyphrases)}")
        for term, score in keyphrases:
            print(f"    {term:<35} score={score:.4f}")

        assert len(keyphrases) > 0
        print("  OK   Keyphrase extraction works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["keyphrases"]


def test_extract_from_segment():
    print("\n[4] Extract from Single Segment:")
    try:
        from modules.extraction.concept_extractor import ConceptExtractor
        extractor = ConceptExtractor()

        segment_text = (
            "Acceleration is defined as the rate of change of velocity over time. "
            "When velocity increases, the object experiences positive acceleration. "
            "The SI unit of acceleration is meters per second squared. "
            "Acceleration is also a vector quantity with both magnitude and direction."
        )

        concepts = extractor.extract_from_segment(
            segment_text,
            segment_id="seg_test_001",
            top_n=5,
        )

        print(f"  Concepts found: {len(concepts)}")
        for c in concepts:
            print(f"    [{c.extraction_method:<20}] {c.term}")
            if c.definition:
                print(f"      Definition: {c.definition[:70]}...")

        assert len(concepts) > 0
        print("  OK   Single segment extraction works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["segment_extraction"]


def test_extract_from_segments():
    print("\n[5] Extract from Multiple Segments:")
    try:
        from modules.extraction.concept_extractor import ConceptExtractor
        from modules.segmentation.topic_segmenter import TopicSegmenter
        from modules.preprocessing.text_cleaner import TextCleaner

        cleaner = TextCleaner()
        cleaned = cleaner.clean(PHYSICS_TEXT)

        segmenter = TopicSegmenter()
        seg_result = segmenter.segment(
            cleaned.sentences,
            window_size=2,
            min_segment_size=2,
        )

        extractor = ConceptExtractor()
        result = extractor.extract_from_segments(
            seg_result.segments,
            top_n_per_segment=6,
        )

        print(f"  Total concepts  : {result.total_concepts}")
        print(f"  Source hash     : {result.source_hash}")
        print(f"  Model used      : {result.model_used}")
        print()
        for c in result.concepts:
            print(
                f"    [{c.concept_id}] "
                f"{c.term:<30} "
                f"score={c.relevance_score:.4f} "
                f"method={c.extraction_method}"
            )
            if c.definition:
                print(f"      => {c.definition[:70]}")

        assert result.total_concepts > 0
        print("\n  OK   Multi-segment extraction works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["multi_segment"]


def test_extract_from_text():
    print("\n[6] Full Pipeline - Extract from Raw Text:")
    try:
        from modules.extraction.concept_extractor import ConceptExtractor
        extractor = ConceptExtractor()

        result = extractor.extract_from_text(PHYSICS_TEXT, top_n=8)

        print(f"  Total concepts : {result.total_concepts}")
        for c in result.concepts[:5]:
            print(f"    {c.term:<30} score={c.relevance_score:.4f}")

        assert result.total_concepts > 0
        print("  OK   Full pipeline extraction works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["full_pipeline"]


def test_deduplication():
    print("\n[7] Concept Deduplication:")
    try:
        from modules.extraction.concept_extractor import (
            ConceptExtractor, Concept
        )
        extractor = ConceptExtractor()

        concepts = [
            Concept(
                concept_id="c1", term="acceleration",
                definition="rate of change of velocity",
                context="ctx", relevance_score=0.8,
                source_segment_id="seg1",
                extraction_method="definition_pattern",
            ),
            Concept(
                concept_id="c2", term="acceleration",
                definition="",
                context="ctx2", relevance_score=0.9,
                source_segment_id="seg2",
                extraction_method="keybert",
            ),
            Concept(
                concept_id="c3", term="velocity",
                definition="rate of change of displacement",
                context="ctx3", relevance_score=0.7,
                source_segment_id="seg1",
                extraction_method="definition_pattern",
            ),
        ]

        deduped = extractor._deduplicate_concepts(concepts)
        print(f"  Input concepts  : {len(concepts)}")
        print(f"  After dedup     : {len(deduped)}")
        for c in deduped:
            print(f"    {c.term:<20} def='{c.definition[:40]}'")

        assert len(deduped) == 2
        accel = next(c for c in deduped if c.term == "acceleration")
        assert accel.definition == "rate of change of velocity"
        print("  OK   Deduplication prefers definitions")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["deduplication"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 5 — CONCEPT EXTRACTION TESTS")
    print("="*45)

    errors = []
    errors += test_import()
    errors += test_definition_extraction()
    errors += test_keyphrase_extraction()
    errors += test_extract_from_segment()
    errors += test_extract_from_segments()
    errors += test_extract_from_text()
    errors += test_deduplication()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 5 CHECKS PASSED - Ready for Phase 6")
    print("="*45 + "\n")