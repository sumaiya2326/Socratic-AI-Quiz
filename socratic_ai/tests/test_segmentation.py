import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


PHYSICS_TEXT = """
Velocity is defined as the rate of change of displacement with respect to time.
Velocity is a vector quantity, meaning it has both magnitude and direction.
The SI unit of velocity is meters per second.
Average velocity is calculated by dividing total displacement by total time.
Instantaneous velocity refers to the velocity at a specific moment in time.

Acceleration is the rate of change of velocity over time.
When velocity increases, the object experiences positive acceleration.
When velocity decreases, the object experiences deceleration or negative acceleration.
The SI unit of acceleration is meters per second squared.
Acceleration is also a vector quantity with both magnitude and direction.

Newton's first law states that an object at rest stays at rest.
An object in motion continues in motion unless acted upon by a net external force.
This property of matter is called inertia.
Newton's first law is also known as the law of inertia.

Newton's second law defines the relationship between force, mass and acceleration.
The net force on an object equals its mass multiplied by its acceleration.
If the mass is constant, increasing force increases acceleration proportionally.
Newton's second law is expressed as F equals m times a.

Gravitational force is the attractive force between two masses.
The gravitational force depends on the masses of the two objects.
It also depends on the distance between the objects.
On Earth, gravitational acceleration is approximately 9.8 meters per second squared.
Weight is the gravitational force acting on an object's mass.
"""


def test_segmenter_import():
    print("\n[1] Import TopicSegmenter:")
    try:
        from modules.segmentation.topic_segmenter import TopicSegmenter
        segmenter = TopicSegmenter()
        print("  OK   TopicSegmenter imported")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["import"]


def test_segment_sentences():
    print("\n[2] Segment from sentence list:")
    try:
        from modules.segmentation.topic_segmenter import TopicSegmenter
        from modules.preprocessing.text_cleaner import TextCleaner

        cleaner = TextCleaner()
        cleaned = cleaner.clean(PHYSICS_TEXT)

        print(f"  Total sentences: {cleaned.sentence_count}")

        segmenter = TopicSegmenter()
        result = segmenter.segment(
            cleaned.sentences,
            window_size=2,
            min_segment_size=2,
        )

        print(f"  Total segments : {result.total_segments}")
        print(f"  Model used     : {result.model_used}")
        print(f"  Source hash    : {result.source_hash}")

        for seg in result.segments:
            print(
                f"    Segment {seg.topic_index}: "
                f"{len(seg.sentences)} sentences, "
                f"{seg.word_count} words, "
                f"cohesion={seg.cohesion_score}"
            )

        assert result.total_segments >= 1
        assert result.total_sentences == cleaned.sentence_count
        print("  OK   Segmentation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["segment_sentences"]


def test_segment_text():
    print("\n[3] Segment from raw text:")
    try:
        from modules.segmentation.topic_segmenter import TopicSegmenter

        segmenter = TopicSegmenter()
        result = segmenter.segment_text(PHYSICS_TEXT, window_size=2)

        print(f"  Segments found: {result.total_segments}")
        assert result.total_segments >= 1
        print("  OK   segment_text works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["segment_text"]


def test_segment_labels():
    print("\n[4] Segment Labels:")
    try:
        from modules.segmentation.topic_segmenter import TopicSegmenter

        segmenter = TopicSegmenter()
        result = segmenter.segment_text(PHYSICS_TEXT, window_size=2)
        labels = segmenter.label_segments(result)

        print(f"  Labels generated: {len(labels)}")
        for lbl in labels:
            print(
                f"    Topic {lbl['topic_index']}: "
                f"'{lbl['label']}' "
                f"({lbl['sentence_count']} sentences)"
            )

        assert len(labels) == result.total_segments
        print("  OK   Labeling works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["labels"]


def test_cache():
    print("\n[5] Caching:")
    try:
        from modules.segmentation.topic_segmenter import TopicSegmenter
        from modules.preprocessing.text_cleaner import TextCleaner

        cleaner = TextCleaner()
        cleaned = cleaner.clean(PHYSICS_TEXT)

        segmenter = TopicSegmenter()

        result1 = segmenter.segment(cleaned.sentences, window_size=2)
        result2 = segmenter.segment(cleaned.sentences, window_size=2)

        assert result1.source_hash == result2.source_hash
        assert result1.total_segments == result2.total_segments
        print(f"  OK   Cache hit works (hash={result1.source_hash})")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["cache"]


def test_get_segment_texts():
    print("\n[6] Get Segment Texts:")
    try:
        from modules.segmentation.topic_segmenter import TopicSegmenter

        segmenter = TopicSegmenter()
        result = segmenter.segment_text(PHYSICS_TEXT, window_size=2)
        texts = segmenter.get_segment_texts(result)

        print(f"  Segment text entries: {len(texts)}")
        for t in texts:
            print(
                f"    [{t['topic_index']}] "
                f"words={t['word_count']} "
                f"cohesion={t['cohesion_score']}"
            )

        assert len(texts) == result.total_segments
        print("  OK   get_segment_texts works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["segment_texts"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 4 — TOPIC SEGMENTATION TESTS")
    print("="*45)

    errors = []
    errors += test_segmenter_import()
    errors += test_segment_sentences()
    errors += test_segment_text()
    errors += test_segment_labels()
    errors += test_cache()
    errors += test_get_segment_texts()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 4 CHECKS PASSED - Ready for Phase 5")
    print("="*45 + "\n")