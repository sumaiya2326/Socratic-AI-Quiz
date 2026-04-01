import sys
import os
sys.path.insert(0, os.getcwd())

from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"))


def test_import():
    print("\n[1] Import RemediationEngine:")
    try:
        from modules.remediation.remediation_engine import RemediationEngine
        engine = RemediationEngine()
        print("  OK   RemediationEngine imported")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["import"]


def test_generate_remediation():
    print("\n[2] Generate Remediation Content:")
    try:
        from modules.remediation.remediation_engine import RemediationEngine
        engine = RemediationEngine()

        content = engine.generate_remediation(
            concept_term="acceleration",
            bloom_level="understand",
            original_question="What is acceleration?",
            student_answer="Acceleration is speed.",
            correct_answer=(
                "Acceleration is the rate of change of "
                "velocity over time."
            ),
        )

        print(f"  Remediation ID  : {content.remediation_id}")
        print(f"  Concept         : {content.concept_term}")
        print(f"  Explanation     : {content.simplified_explanation[:80]}...")
        print(f"  Key points      : {len(content.key_points)}")
        print(f"  Examples        : {len(content.examples)}")
        print(f"  Analogy         : {content.analogy[:60]}...")
        print(f"  Misconceptions  : {len(content.common_misconceptions)}")
        print(f"  Practice tip    : {content.practice_tip[:60]}...")
        print(f"  Summary         : {content.summary[:60]}...")

        assert content.simplified_explanation
        assert len(content.key_points) > 0
        assert len(content.examples) > 0
        assert content.summary
        print("  OK   Remediation generation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["generate_remediation"]


def test_format_for_display():
    print("\n[3] Format Remediation for Display:")
    try:
        from modules.remediation.remediation_engine import RemediationEngine
        engine = RemediationEngine()

        content = engine.generate_remediation(
            concept_term="inertia",
            bloom_level="understand",
            original_question="What is inertia?",
            student_answer="Inertia is a force.",
            correct_answer=(
                "Inertia is the resistance of an object "
                "to change in its state of motion."
            ),
        )

        formatted = engine.format_for_display(content)
        print(formatted)

        assert "REMEDIATION" in formatted
        assert "EXPLANATION" in formatted
        assert "KEY POINTS" in formatted
        assert "EXAMPLES" in formatted
        assert "ANALOGY" in formatted
        assert "SUMMARY" in formatted
        print("  OK   Format for display works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["format_display"]


def test_followup_question():
    print("\n[4] Generate Follow-up Question:")
    try:
        from modules.remediation.remediation_engine import RemediationEngine
        engine = RemediationEngine()

        content = engine.generate_remediation(
            concept_term="Newton second law",
            bloom_level="understand",
            original_question="What does Newton's second law state?",
            student_answer="Newton's law is about gravity.",
            correct_answer="Force equals mass times acceleration. F = ma.",
        )

        followup = engine.generate_followup_question(
            concept_term="Newton second law",
            remediation_content=content,
            bloom_level="understand",
        )

        print(f"  Follow-up question : {followup.get('question', '')}")
        print(f"  Expected answer    : {followup.get('correct_answer', '')[:80]}")
        print(f"  Hint               : {followup.get('hint', '')[:80]}")

        assert followup.get("question")
        assert followup.get("correct_answer")
        print("  OK   Follow-up question generation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["followup_question"]


def test_full_session():
    print("\n[5] Full Remediation Session:")
    try:
        from modules.remediation.remediation_engine import RemediationEngine
        engine = RemediationEngine()

        session = engine.start_session(
            concept_term="velocity",
            bloom_level="understand",
            original_question="What is velocity?",
            student_answer="Velocity is how fast something moves.",
            correct_answer=(
                "Velocity is the rate of change of displacement "
                "with respect to time. It is a vector quantity."
            ),
        )

        print(f"  Session ID       : {session.session_id}")
        print(f"  Concept          : {session.concept_term}")
        print(f"  Follow-up Q      : {session.followup_question}")
        print(f"  Completed        : {session.completed}")

        result = engine.evaluate_followup(
            session_id=session.session_id,
            student_response=(
                "Velocity is the rate of change of displacement "
                "over time and has both magnitude and direction."
            ),
        )

        print(f"\n  After remediation:")
        print(f"  Understood       : {result['understood']}")
        print(f"  Similarity       : {result['similarity']}")
        print(f"  Feedback         : {result['feedback'][:80]}...")

        assert session.session_id
        assert session.followup_question
        assert "understood" in result
        print("  OK   Full remediation session works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["full_session"]


def test_caching():
    print("\n[6] Remediation Caching:")
    try:
        from modules.remediation.remediation_engine import RemediationEngine
        engine = RemediationEngine()

        content1 = engine.generate_remediation(
            concept_term="gravitational force",
            bloom_level="understand",
            original_question="What is gravitational force?",
            student_answer="Gravity is a type of energy.",
            correct_answer=(
                "Gravitational force is the attractive force "
                "between two masses."
            ),
        )

        content2 = engine.generate_remediation(
            concept_term="gravitational force",
            bloom_level="understand",
            original_question="What is gravitational force?",
            student_answer="Gravity is a type of energy.",
            correct_answer=(
                "Gravitational force is the attractive force "
                "between two masses."
            ),
        )

        assert content1.remediation_id == content2.remediation_id
        print(
            f"  OK   Cache works "
            f"(id={content1.remediation_id})"
        )
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["caching"]


def test_fallback_remediation():
    print("\n[7] Fallback Remediation:")
    try:
        from modules.remediation.remediation_engine import RemediationEngine
        engine = RemediationEngine()

        fallback = engine._get_fallback_remediation(
            remediation_id="test_fallback",
            concept_term="momentum",
            bloom_level="understand",
            correct_answer=(
                "Momentum is the product of mass and velocity."
            ),
        )

        print(f"  Concept     : {fallback.concept_term}")
        print(f"  Explanation : {fallback.simplified_explanation[:60]}...")
        print(f"  Key points  : {len(fallback.key_points)}")
        print(f"  Examples    : {len(fallback.examples)}")

        assert fallback.concept_term == "momentum"
        assert fallback.simplified_explanation
        print("  OK   Fallback remediation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["fallback"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 11 — REMEDIATION ENGINE TESTS")
    print("="*45)

    errors = []
    errors += test_import()
    errors += test_generate_remediation()
    errors += test_format_for_display()
    errors += test_followup_question()
    errors += test_full_session()
    errors += test_caching()
    errors += test_fallback_remediation()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 11 CHECKS PASSED - Ready for Phase 12")
    print("="*45 + "\n")