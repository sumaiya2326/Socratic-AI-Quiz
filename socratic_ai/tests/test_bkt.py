import sys
import os
sys.path.insert(0, os.getcwd())

from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"))


def test_import():
    print("\n[1] Import BKTModel:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()
        print("  OK   BKTModel imported")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["import"]


def test_create_learner():
    print("\n[2] Create Learner Profile:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()

        profile = model.create_learner("student_001")

        print(f"  Learner ID       : {profile.learner_id}")
        print(f"  Total attempts   : {profile.total_attempts}")
        print(f"  Overall accuracy : {profile.overall_accuracy}")
        print(f"  Bloom performance: {list(profile.bloom_performance.keys())}")

        assert profile.learner_id == "student_001"
        assert profile.total_attempts == 0
        assert profile.overall_accuracy == 0.0
        print("  OK   Learner creation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["create_learner"]


def test_bkt_update_correct():
    print("\n[3] BKT Update - Correct Answer:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()

        model.reset_learner("student_bkt_test")

        update = model.update(
            learner_id="student_bkt_test",
            concept_term="acceleration",
            bloom_level="understand",
            is_correct=True,
            difficulty="medium",
        )

        print(f"  Concept          : {update.concept_term}")
        print(f"  Was correct      : {update.was_correct}")
        print(
            f"  P(Knowledge)     : "
            f"{update.p_knowledge_before:.3f} -> "
            f"{update.p_knowledge_after:.3f}"
        )
        print(f"  Mastery reached  : {update.mastery_reached}")
        print(f"  Recommended next : {update.recommended_next}")

        assert update.p_knowledge_after > update.p_knowledge_before
        assert not update.mastery_reached
        print("  OK   BKT correct update works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["bkt_correct"]


def test_bkt_update_incorrect():
    print("\n[4] BKT Update - Incorrect Answer:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()

        model.reset_learner("student_incorrect_test")

        update1 = model.update(
            learner_id="student_incorrect_test",
            concept_term="velocity",
            bloom_level="understand",
            is_correct=True,
        )

        update2 = model.update(
            learner_id="student_incorrect_test",
            concept_term="velocity",
            bloom_level="understand",
            is_correct=False,
        )

        print(f"  After correct    : {update1.p_knowledge_after:.3f}")
        print(f"  After incorrect  : {update2.p_knowledge_after:.3f}")
        print(
            f"  Knowledge drop   : "
            f"{update1.p_knowledge_after - update2.p_knowledge_after:.3f}"
        )

        assert update2.p_knowledge_after < update1.p_knowledge_after
        print("  OK   BKT incorrect update works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["bkt_incorrect"]


def test_mastery_progression():
    print("\n[5] Mastery Progression:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()

        model.reset_learner("student_mastery_test")

        concept = "Newton second law"
        bloom = "understand"

        print(f"  Simulating learning progression for '{concept}':")
        print(f"  {'Attempt':<10} {'Correct':<10} {'P(Know)':<12} {'Mastered'}")

        for i in range(8):
            is_correct = i >= 2
            update = model.update(
                learner_id="student_mastery_test",
                concept_term=concept,
                bloom_level=bloom,
                is_correct=is_correct,
            )
            print(
                f"  {i+1:<10} "
                f"{'Yes' if is_correct else 'No':<10} "
                f"{update.p_knowledge_after:<12.3f} "
                f"{'✓' if update.mastery_reached else '-'}"
            )

            if update.mastery_reached:
                print(f"\n  Mastery reached at attempt {i+1}!")
                break

        assert update.p_knowledge_after > 0.3
        print("  OK   Mastery progression works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["mastery"]


def test_adaptive_config():
    print("\n[6] Adaptive Configuration:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()

        model.reset_learner("student_adaptive_test")

        model.update(
            learner_id="student_adaptive_test",
            concept_term="acceleration",
            bloom_level="remember",
            is_correct=True,
        )
        model.update(
            learner_id="student_adaptive_test",
            concept_term="acceleration",
            bloom_level="remember",
            is_correct=True,
        )

        config = model.get_adaptive_config(
            learner_id="student_adaptive_test",
            concept_term="acceleration",
        )

        print(f"  Difficulty    : {config['difficulty']}")
        print(f"  Bloom level   : {config['bloom_level']}")
        print(f"  Question type : {config['question_type']}")
        print(f"  P(Knowledge)  : {config['p_knowledge']:.3f}")

        assert config["difficulty"] in ["easy", "medium", "hard"]
        assert config["bloom_level"] in [
            "remember", "understand", "apply", "analyze"
        ]
        print("  OK   Adaptive config works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["adaptive_config"]


def test_learner_summary():
    print("\n[7] Learner Summary:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()

        model.reset_learner("student_summary_test")

        concepts = [
            ("acceleration", "understand", True),
            ("acceleration", "understand", True),
            ("velocity", "remember", True),
            ("velocity", "remember", False),
            ("inertia", "understand", False),
            ("inertia", "understand", False),
            ("Newton second law", "apply", True),
        ]

        for concept, bloom, correct in concepts:
            model.update(
                learner_id="student_summary_test",
                concept_term=concept,
                bloom_level=bloom,
                is_correct=correct,
            )

        summary = model.get_learner_summary("student_summary_test")

        print(f"  Learner ID       : {summary['learner_id']}")
        print(f"  Total attempts   : {summary['total_attempts']}")
        print(f"  Total correct    : {summary['total_correct']}")
        print(f"  Overall accuracy : {summary['overall_accuracy']:.1%}")
        print(f"  Mastered         : {summary['mastered_concepts']}")
        print(f"  Weak concepts    : {summary['weak_concepts']}")
        print(f"  Recommended next : {summary['recommended_next']}")
        print(f"\n  Bloom Performance:")
        for level, perf in summary["bloom_performance"].items():
            if perf["total"] > 0:
                print(
                    f"    {level:<12} "
                    f"{perf['correct']}/{perf['total']} "
                    f"({perf['accuracy']:.0%})"
                )
        print(f"\n  Concept Details:")
        for c in summary["concept_details"]:
            print(
                f"    {c['term']:<25} "
                f"p={c['p_knowledge']:.3f} "
                f"acc={c['accuracy']:.0%} "
                f"{'✓ MASTERED' if c['mastery_reached'] else ''}"
            )

        assert summary["total_attempts"] == len(concepts)
        print("\n  OK   Learner summary works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["summary"]


def test_difficulty_adaptation():
    print("\n[8] Difficulty Adaptation:")
    try:
        from modules.learner.bkt_model import BKTModel
        model = BKTModel()

        model.reset_learner("student_diff_test")

        diff1 = model.get_next_difficulty(
            "student_diff_test", "acceleration"
        )
        print(f"  No attempts yet  : difficulty = {diff1}")

        for _ in range(3):
            model.update(
                learner_id="student_diff_test",
                concept_term="acceleration",
                bloom_level="understand",
                is_correct=True,
            )

        diff2 = model.get_next_difficulty(
            "student_diff_test", "acceleration"
        )
        print(f"  After 3 correct  : difficulty = {diff2}")

        p = model.get_mastery_level(
            "student_diff_test", "acceleration"
        )
        print(f"  P(Knowledge)     : {p:.3f}")

        assert diff1 == "easy"
        print("  OK   Difficulty adaptation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["difficulty"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 12 — LEARNER MODELING TESTS")
    print("="*45)

    errors = []
    errors += test_import()
    errors += test_create_learner()
    errors += test_bkt_update_correct()
    errors += test_bkt_update_incorrect()
    errors += test_mastery_progression()
    errors += test_adaptive_config()
    errors += test_learner_summary()
    errors += test_difficulty_adaptation()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 12 CHECKS PASSED - Ready for Phase 13")
    print("="*45 + "\n")