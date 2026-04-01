import sys
import os
sys.path.insert(0, os.getcwd())

from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"))


def test_mcq_correct():
    print("\n[1] MCQ Correct Answer:")
    try:
        from modules.quiz.answer_evaluator import AnswerEvaluator
        evaluator = AnswerEvaluator()

        result = evaluator.evaluate_mcq(
            question_id="q_test_001",
            question_text="What is acceleration?",
            options={
                "A": "Rate of change of velocity",
                "B": "Rate of change of position",
                "C": "Constant speed",
                "D": "Distance traveled",
            },
            correct_answer="A",
            student_answer="A",
            explanation="Acceleration is the rate of change of velocity over time.",
            concept_term="acceleration",
            bloom_level="understand",
        )

        print(f"  Is correct      : {result.is_correct}")
        print(f"  Similarity      : {result.similarity_score}")
        print(f"  Confidence      : {result.confidence}")
        print(f"  Needs Socratic  : {result.needs_socratic}")
        print(f"  Feedback        : {result.feedback[:80]}...")

        assert result.is_correct
        assert result.similarity_score == 1.0
        assert not result.needs_socratic
        print("  OK   Correct MCQ evaluation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["mcq_correct"]


def test_mcq_incorrect():
    print("\n[2] MCQ Incorrect Answer:")
    try:
        from modules.quiz.answer_evaluator import AnswerEvaluator
        evaluator = AnswerEvaluator()

        result = evaluator.evaluate_mcq(
            question_id="q_test_002",
            question_text="What is acceleration?",
            options={
                "A": "Rate of change of velocity",
                "B": "Rate of change of position",
                "C": "Constant speed",
                "D": "Distance traveled",
            },
            correct_answer="A",
            student_answer="C",
            explanation="Acceleration is the rate of change of velocity over time.",
            concept_term="acceleration",
            bloom_level="understand",
        )

        print(f"  Is correct      : {result.is_correct}")
        print(f"  Similarity      : {result.similarity_score}")
        print(f"  Confidence      : {result.confidence}")
        print(f"  Needs Socratic  : {result.needs_socratic}")
        print(f"  Needs Remediate : {result.needs_remediation}")
        print(f"  Feedback        : {result.feedback[:80]}...")

        assert not result.is_correct
        assert result.needs_socratic
        print("  OK   Incorrect MCQ evaluation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["mcq_incorrect"]


def test_open_ended_correct():
    print("\n[3] Open Ended Correct Answer:")
    try:
        from modules.quiz.answer_evaluator import AnswerEvaluator
        evaluator = AnswerEvaluator()

        result = evaluator.evaluate_open_ended(
            question_id="q_test_003",
            question_text="Explain what acceleration is.",
            correct_answer=(
                "Acceleration is the rate of change of velocity over time. "
                "It is a vector quantity measured in meters per second squared."
            ),
            student_answer=(
                "Acceleration means how quickly the velocity of "
                "an object changes with time."
            ),
            bloom_level="understand",
        )

        print(f"  Is correct      : {result.is_correct}")
        print(f"  Similarity      : {result.similarity_score}")
        print(f"  Confidence      : {result.confidence}")
        print(f"  Feedback        : {result.feedback[:100]}...")

        assert result.similarity_score > 0
        print("  OK   Open ended correct evaluation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["open_ended_correct"]


def test_open_ended_incorrect():
    print("\n[4] Open Ended Incorrect Answer:")
    try:
        from modules.quiz.answer_evaluator import AnswerEvaluator
        evaluator = AnswerEvaluator()

        result = evaluator.evaluate_open_ended(
            question_id="q_test_004",
            question_text="Explain what acceleration is.",
            correct_answer=(
                "Acceleration is the rate of change of velocity over time."
            ),
            student_answer="Acceleration is related to speed somehow.",
            bloom_level="understand",
        )

        print(f"  Is correct      : {result.is_correct}")
        print(f"  Similarity      : {result.similarity_score}")
        print(f"  Needs Socratic  : {result.needs_socratic}")
        print(f"  Feedback        : {result.feedback[:100]}...")

        assert not result.is_correct
        assert result.needs_socratic
        print("  OK   Open ended incorrect evaluation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["open_ended_incorrect"]


def test_session_evaluation():
    print("\n[5] Full Session Evaluation:")
    try:
        from modules.quiz.answer_evaluator import AnswerEvaluator
        from modules.quiz.rag_pipeline import RAGPipeline
        from modules.vectordb.pipeline import KnowledgeBasePipeline

        pipeline = KnowledgeBasePipeline()
        if pipeline.vector_store.count() < 3:
            pipeline.process_text(
                "Acceleration is defined as the rate of change of velocity. "
                "Newton second law states force equals mass times acceleration. "
                "Velocity is a vector quantity with magnitude and direction. "
                "Gravitational force is the attractive force between two masses. "
                "Inertia is the resistance of an object to change in motion.",
                source_name="test",
            )

        rag = RAGPipeline()
        questions = rag.generate_quiz(
            num_questions=3,
            bloom_level="understand",
            difficulty="medium",
            question_type="mcq",
        )

        if not questions:
            print("  SKIP: No questions generated")
            return []

        student_answers = []
        for i, q in enumerate(questions):
            if i == 0:
                student_answers.append(q.correct_answer)
            elif i == 1:
                wrong = [
                    k for k in q.options.keys()
                    if k != q.correct_answer
                ]
                student_answers.append(wrong[0] if wrong else "A")
            else:
                student_answers.append(q.correct_answer)

        evaluator = AnswerEvaluator()
        session = evaluator.evaluate_session(questions, student_answers)

        print(f"  Session ID      : {session.session_id}")
        print(f"  Total questions : {session.total_questions}")
        print(f"  Correct         : {session.correct_count}")
        print(f"  Incorrect       : {session.incorrect_count}")
        print(f"  Accuracy        : {session.accuracy:.1%}")
        print(f"  Weak concepts   : {session.weak_concepts}")
        print(f"  Strong concepts : {session.strong_concepts}")
        print(f"\n  Bloom Performance:")
        for level, perf in session.bloom_performance.items():
            print(
                f"    {level:<12} "
                f"{perf['correct']}/{perf['total']} "
                f"({perf['accuracy']:.0%})"
            )

        assert session.total_questions == 3
        assert session.correct_count + session.incorrect_count == 3
        print("\n  OK   Session evaluation works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["session"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 9 — ANSWER EVALUATION TESTS")
    print("="*45)

    errors = []
    errors += test_mcq_correct()
    errors += test_mcq_incorrect()
    errors += test_open_ended_correct()
    errors += test_open_ended_incorrect()
    errors += test_session_evaluation()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 9 CHECKS PASSED - Ready for Phase 10")
    print("="*45 + "\n")