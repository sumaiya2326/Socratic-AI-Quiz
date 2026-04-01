import sys
import os
sys.path.insert(0, os.getcwd())

from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"))


def test_import():
    print("\n[1] Import SocraticEngine:")
    try:
        from modules.socratic.socratic_engine import SocraticEngine
        engine = SocraticEngine()
        print("  OK   SocraticEngine imported")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["import"]


def test_generate_socratic_questions():
    print("\n[2] Generate Socratic Questions:")
    try:
        from modules.socratic.socratic_engine import SocraticEngine
        engine = SocraticEngine()

        questions = engine.generate_socratic_questions(
            original_question="What is acceleration?",
            correct_answer="Acceleration is the rate of change of velocity over time.",
            student_answer="Acceleration is speed.",
            concept_term="acceleration",
            bloom_level="understand",
            context=(
                "Acceleration is defined as the rate of change of "
                "velocity over time. It is a vector quantity."
            ),
        )

        print(f"  Questions generated: {len(questions)}")
        for q in questions:
            print(f"\n  Hint {q.hint_level}:")
            print(f"    Question : {q.question_text}")
            print(f"    Purpose  : {q.purpose}")

        assert len(questions) == 3
        assert all(q.question_text for q in questions)
        print("\n  OK   Socratic question generation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["generate_questions"]


def test_start_session():
    print("\n[3] Start Socratic Session:")
    try:
        from modules.socratic.socratic_engine import SocraticEngine
        engine = SocraticEngine()

        session = engine.start_session(
            original_question="What is Newton's second law?",
            correct_answer="Force equals mass times acceleration. F = ma.",
            student_answer="Newton's law is about gravity.",
            concept_term="Newton second law",
            bloom_level="understand",
        )

        print(f"  Session ID      : {session.session_id}")
        print(f"  Concept         : {session.concept_term}")
        print(f"  Bloom Level     : {session.bloom_level}")
        print(f"  Questions ready : {len(session.socratic_questions)}")
        print(f"  Resolved        : {session.resolved}")

        assert session.session_id
        assert len(session.socratic_questions) > 0
        assert not session.resolved
        print("  OK   Session start works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["start_session"]


def test_hint_progression():
    print("\n[4] Hint Progression (Wrong -> Wrong -> Correct):")
    try:
        from modules.socratic.socratic_engine import SocraticEngine
        engine = SocraticEngine()

        session = engine.start_session(
            original_question="What is acceleration?",
            correct_answer=(
                "Acceleration is the rate of change of velocity over time."
            ),
            student_answer="Acceleration is speed.",
            concept_term="acceleration",
            bloom_level="understand",
        )

        session_id = session.session_id
        print(f"  Session: {session_id}")

        print("\n  --- Hint 1 (no response yet) ---")
        hint1 = engine.get_next_hint(session_id, "")
        print(f"  Hint level      : {hint1.hint_level}")
        print(f"  Question        : {hint1.socratic_question}")
        print(f"  Encouragement   : {hint1.encouragement}")
        print(f"  Is final        : {hint1.is_final_hint}")
        print(f"  Should remediate: {hint1.should_remediate}")

        print("\n  --- Hint 2 (weak response) ---")
        hint2 = engine.get_next_hint(
            session_id,
            "I think acceleration has something to do with movement.",
        )
        print(f"  Hint level      : {hint2.hint_level}")
        print(f"  Question        : {hint2.socratic_question}")
        print(f"  Similarity      : {hint2.similarity_to_correct}")
        print(f"  Understanding   : {hint2.understanding_improved}")

        print("\n  --- Hint 3 (improved response) ---")
        hint3 = engine.get_next_hint(
            session_id,
            "Acceleration is how velocity changes over time.",
        )
        print(f"  Hint level      : {hint3.hint_level}")
        print(f"  Question        : {hint3.socratic_question}")
        print(f"  Similarity      : {hint3.similarity_to_correct}")
        print(f"  Understanding   : {hint3.understanding_improved}")
        print(f"  Should remediate: {hint3.should_remediate}")

        assert hint1.hint_level == 1
        print("\n  OK   Hint progression works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["hint_progression"]


def test_evaluate_final_response():
    print("\n[5] Evaluate Final Response:")
    try:
        from modules.socratic.socratic_engine import SocraticEngine
        engine = SocraticEngine()

        session = engine.start_session(
            original_question="What is inertia?",
            correct_answer=(
                "Inertia is the resistance of an object "
                "to change in its state of motion."
            ),
            student_answer="Inertia is a force.",
            concept_term="inertia",
            bloom_level="understand",
        )

        result = engine.evaluate_final_response(
            session_id=session.session_id,
            final_response=(
                "Inertia is the tendency of an object to resist "
                "changes in its motion or rest state."
            ),
        )

        print(f"  Understood      : {result['understood']}")
        print(f"  Similarity      : {result['similarity']}")
        print(f"  Understanding   : {result['final_understanding']}")
        print(f"  Hints used      : {result['total_hints_used']}")

        assert "understood" in result
        assert "similarity" in result
        print("  OK   Final response evaluation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["final_response"]


def test_session_summary():
    print("\n[6] Session Summary:")
    try:
        from modules.socratic.socratic_engine import SocraticEngine
        engine = SocraticEngine()

        session = engine.start_session(
            original_question="What is gravitational force?",
            correct_answer=(
                "Gravitational force is the attractive force "
                "between two masses."
            ),
            student_answer="Gravity is what makes things fall.",
            concept_term="gravitational force",
            bloom_level="understand",
        )

        engine.get_next_hint(session.session_id, "")
        engine.get_next_hint(
            session.session_id,
            "Gravity pulls objects toward each other.",
        )

        summary = engine.get_session_summary(session.session_id)

        print(f"  Session ID      : {summary['session_id']}")
        print(f"  Concept         : {summary['concept_term']}")
        print(f"  Hints given     : {summary['hints_given']}")
        print(f"  Responses       : {len(summary['student_responses'])}")
        print(f"  Resolved        : {summary['resolved']}")

        assert summary["session_id"]
        assert summary["concept_term"] == "gravitational force"
        print("  OK   Session summary works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["summary"]


def test_fallback_questions():
    print("\n[7] Fallback Questions (no LLM):")
    try:
        from modules.socratic.socratic_engine import SocraticEngine
        engine = SocraticEngine()

        for level in ["remember", "understand", "apply", "analyze"]:
            questions = engine._get_fallback_questions(
                original_question="test question",
                concept_term="velocity",
                bloom_level=level,
            )
            print(
                f"  {level:<12}: "
                f"{len(questions)} fallback questions"
            )
            assert len(questions) == 3

        print("  OK   Fallback questions work for all levels")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["fallback"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 10 — SOCRATIC ENGINE TESTS")
    print("="*45)

    errors = []
    errors += test_import()
    errors += test_generate_socratic_questions()
    errors += test_start_session()
    errors += test_hint_progression()
    errors += test_evaluate_final_response()
    errors += test_session_summary()
    errors += test_fallback_questions()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 10 CHECKS PASSED - Ready for Phase 11")
    print("="*45 + "\n")