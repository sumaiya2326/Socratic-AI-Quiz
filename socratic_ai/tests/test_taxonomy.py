import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_import():
    print("\n[1] Import BloomClassifier:")
    try:
        from modules.taxonomy.bloom_classifier import BloomClassifier, BLOOM_LEVELS
        clf = BloomClassifier()
        print(f"  OK   BloomClassifier imported")
        print(f"  OK   Bloom levels: {list(BLOOM_LEVELS.keys())}")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["import"]


def test_single_classification():
    print("\n[2] Single Concept Classification:")
    try:
        from modules.taxonomy.bloom_classifier import BloomClassifier
        clf = BloomClassifier()

        test_cases = [
            {
                "term": "define acceleration",
                "definition": "what is acceleration",
                "context": "define the term acceleration",
                "expected_hint": "remember",
            },
            {
                "term": "explain velocity",
                "definition": "describe how velocity works",
                "context": "explain the concept of velocity",
                "expected_hint": "understand",
            },
            {
                "term": "calculate net force",
                "definition": "compute force using F equals ma",
                "context": "calculate the net force on an object",
                "expected_hint": "apply",
            },
            {
                "term": "analyze gravitational force",
                "definition": "examine factors affecting gravity",
                "context": "analyze why gravitational force varies",
                "expected_hint": "analyze",
            },
        ]

        for tc in test_cases:
            result = clf.classify_concept(
                term=tc["term"],
                definition=tc["definition"],
                context=tc["context"],
            )
            match = "✓" if result.bloom_level == tc["expected_hint"] else "~"
            print(
                f"  {match}  '{tc['term'][:35]:<35}' "
                f"=> {result.bloom_level:<12} "
                f"(confidence={result.confidence:.3f})"
            )
            print(
                f"       scores: "
                + " | ".join(
                    f"{k}={v:.3f}"
                    for k, v in result.all_scores.items()
                )
            )

        print("  OK   Single classification works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["single_classification"]


def test_classify_concepts():
    print("\n[3] Classify Multiple Concepts:")
    try:
        from modules.taxonomy.bloom_classifier import BloomClassifier
        from modules.extraction.concept_extractor import Concept

        clf = BloomClassifier()

        concepts = [
            Concept(
                concept_id="c1", term="acceleration",
                definition="rate of change of velocity",
                context="acceleration is defined as rate of change of velocity",
                relevance_score=1.0,
                source_segment_id="seg1",
                extraction_method="definition_pattern",
            ),
            Concept(
                concept_id="c2", term="calculate force",
                definition="compute using F equals ma",
                context="calculate the force using newtons second law",
                relevance_score=0.9,
                source_segment_id="seg2",
                extraction_method="keybert",
            ),
            Concept(
                concept_id="c3", term="explain inertia",
                definition="describe why objects resist change in motion",
                context="explain how inertia affects moving objects",
                relevance_score=0.85,
                source_segment_id="seg3",
                extraction_method="keybert",
            ),
            Concept(
                concept_id="c4", term="list newtons laws",
                definition="name all three laws of motion",
                context="list and identify newtons three laws",
                relevance_score=0.8,
                source_segment_id="seg4",
                extraction_method="keybert",
            ),
            Concept(
                concept_id="c5", term="analyze gravitational force",
                definition="examine factors that affect gravity",
                context="analyze why gravitational force varies with distance",
                relevance_score=0.75,
                source_segment_id="seg5",
                extraction_method="keybert",
            ),
        ]

        result = clf.classify_concepts(concepts)

        print(f"  Total classified  : {result.total_classified}")
        print(f"  Level distribution:")
        for level, pct in result.level_distribution.items():
            bar = "█" * int(pct * 20)
            print(f"    {level:<12} {bar:<20} {pct:.1%}")

        print(f"\n  Concept details:")
        for c in result.classifications:
            print(
                f"    {c.term:<35} "
                f"=> {c.bloom_level:<12} "
                f"(conf={c.confidence:.3f})"
            )

        assert result.total_classified == len(concepts)
        print("\n  OK   Multi-concept classification works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["multi_classification"]


def test_get_concepts_by_level():
    print("\n[4] Filter Concepts by Level:")
    try:
        from modules.taxonomy.bloom_classifier import BloomClassifier
        from modules.extraction.concept_extractor import Concept

        clf = BloomClassifier()

        concepts = [
            Concept(
                concept_id=f"c{i}", term=term,
                definition=defn, context=ctx,
                relevance_score=0.8,
                source_segment_id="seg1",
                extraction_method="keybert",
            )
            for i, (term, defn, ctx) in enumerate([
                ("define velocity", "what is velocity", "define the term velocity"),
                ("calculate speed", "compute speed value", "calculate the speed"),
                ("explain force", "describe force concept", "explain how force works"),
                ("list laws", "name the laws", "list all laws of motion"),
            ])
        ]

        result = clf.classify_concepts(concepts)

        for level in ["remember", "understand", "apply", "analyze"]:
            level_concepts = clf.get_concepts_by_level(result, level)
            print(
                f"  {level:<12}: "
                f"{len(level_concepts)} concept(s)"
            )

        print("  OK   Level filtering works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["level_filter"]


def test_question_stems():
    print("\n[5] Question Stem Suggestions:")
    try:
        from modules.taxonomy.bloom_classifier import BloomClassifier
        clf = BloomClassifier()

        for level in ["remember", "understand", "apply", "analyze"]:
            stems = clf.suggest_question_stem(level)
            print(f"  {level:<12}: {stems[:3]}")

        print("  OK   Question stems work")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["question_stems"]


def test_full_pipeline():
    print("\n[6] Full Pipeline Integration:")
    try:
        from modules.taxonomy.bloom_classifier import BloomClassifier
        from modules.extraction.concept_extractor import ConceptExtractor
        from modules.segmentation.topic_segmenter import TopicSegmenter
        from modules.preprocessing.text_cleaner import TextCleaner

        text = """
        Velocity is defined as the rate of change of displacement with respect to time.
        Velocity is a vector quantity with both magnitude and direction.
        Acceleration is defined as the rate of change of velocity over time.
        Calculate the acceleration when velocity changes from 10 to 20 meters per second.
        Explain why acceleration is a vector quantity.
        Analyze the relationship between force mass and acceleration.
        Newton's second law states that force equals mass times acceleration.
        List all three of Newton's laws of motion.
        """

        cleaner = TextCleaner()
        cleaned = cleaner.clean(text)

        segmenter = TopicSegmenter()
        seg_result = segmenter.segment(
            cleaned.sentences,
            window_size=2,
            min_segment_size=2,
        )

        extractor = ConceptExtractor()
        ext_result = extractor.extract_from_segments(
            seg_result.segments,
            top_n_per_segment=5,
        )

        clf = BloomClassifier()
        bloom_result = clf.classify_concepts(ext_result.concepts)

        print(f"  Sentences      : {cleaned.sentence_count}")
        print(f"  Segments       : {seg_result.total_segments}")
        print(f"  Concepts       : {ext_result.total_concepts}")
        print(f"  Classified     : {bloom_result.total_classified}")
        print(f"  Distribution   :")
        for level, pct in bloom_result.level_distribution.items():
            print(f"    {level:<12} {pct:.1%}")

        assert bloom_result.total_classified > 0
        print("\n  OK   Full pipeline works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["full_pipeline"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 6 — BLOOM TAXONOMY TESTS")
    print("="*45)

    errors = []
    errors += test_import()
    errors += test_single_classification()
    errors += test_classify_concepts()
    errors += test_get_concepts_by_level()
    errors += test_question_stems()
    errors += test_full_pipeline()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 6 CHECKS PASSED - Ready for Phase 7")
    print("="*45 + "\n")