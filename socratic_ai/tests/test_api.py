import sys
import os
sys.path.insert(0, os.getcwd())

from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"))


def test_api_startup():
    print("\n[1] API Startup:")
    try:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        response = client.get("/")
        print(f"  GET /           : {response.status_code}")
        assert response.status_code == 200

        response = client.get("/health")
        print(f"  GET /health     : {response.status_code}")
        assert response.status_code == 200

        print("  OK   API startup works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["startup"]


def test_ingestion_routes():
    print("\n[2] Ingestion Routes:")
    try:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        response = client.get("/api/ingest/status")
        print(f"  GET /api/ingest/status : {response.status_code}")
        assert response.status_code == 200

        response = client.get("/api/ingest/list")
        print(f"  GET /api/ingest/list   : {response.status_code}")
        assert response.status_code == 200

        response = client.get("/api/ingest/knowledge-base/stats")
        print(f"  GET /api/ingest/knowledge-base/stats : {response.status_code}")
        data = response.json()
        print(f"  Total concepts: {data.get('total_concepts', 0)}")
        assert response.status_code == 200

        print("  OK   Ingestion routes work")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["ingestion_routes"]


def test_ingest_text():
    print("\n[3] Ingest Raw Text via API:")
    try:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        response = client.post(
            "/api/ingest/text",
            data={
                "text": (
                    "Acceleration is defined as the rate of change "
                    "of velocity over time. Newton second law states "
                    "that force equals mass times acceleration. "
                    "Velocity is a vector quantity with both magnitude "
                    "and direction. Gravitational force is the "
                    "attractive force between two masses. Inertia is "
                    "the resistance of an object to change in motion."
                ),
                "source_name": "api_test",
                "index_content": "true",
                "top_n_concepts": "5",
            },
        )

        print(f"  POST /api/ingest/text : {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"  Word count      : {data.get('word_count', 0)}")
            kb = data.get("knowledge_base", {})
            print(
                f"  Concepts stored : "
                f"{kb.get('concepts_stored', 0)}"
            )

        assert response.status_code == 200
        print("  OK   Text ingestion via API works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["ingest_text"]


def test_quiz_routes():
    print("\n[4] Quiz Routes:")
    try:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        response = client.get("/api/quiz/status")
        print(f"  GET /api/quiz/status : {response.status_code}")
        assert response.status_code == 200

        response = client.post(
            "/api/quiz/question",
            json={
                "bloom_level": "understand",
                "difficulty": "medium",
                "question_type": "mcq",
                "concept_term": "acceleration",
            },
        )
        print(
            f"  POST /api/quiz/question : {response.status_code}"
        )
        if response.status_code == 200:
            data = response.json()
            q = data.get("question", {})
            print(f"  Question: {q.get('question_text', '')[:60]}...")
            print(f"  Options : {list(q.get('options', {}).keys())}")

        assert response.status_code == 200
        print("  OK   Quiz routes work")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["quiz_routes"]


def test_evaluate_route():
    print("\n[5] Evaluate Answer Route:")
    try:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        response = client.post(
            "/api/quiz/evaluate",
            json={
                "question_id": "q_test_001",
                "question_text": "What is acceleration?",
                "question_type": "mcq",
                "options": {
                    "A": "Rate of change of velocity",
                    "B": "Rate of change of position",
                    "C": "Constant speed",
                    "D": "Distance traveled",
                },
                "correct_answer": "A",
                "student_answer": "A",
                "explanation": (
                    "Acceleration is the rate of change "
                    "of velocity over time."
                ),
                "concept_term": "acceleration",
                "bloom_level": "understand",
            },
        )

        print(
            f"  POST /api/quiz/evaluate : {response.status_code}"
        )
        if response.status_code == 200:
            data = response.json()
            ev = data.get("evaluation", {})
            print(f"  Is correct      : {ev.get('is_correct')}")
            print(f"  Similarity      : {ev.get('similarity_score')}")
            print(f"  Feedback        : {ev.get('feedback', '')[:60]}...")

        assert response.status_code == 200
        print("  OK   Evaluate route works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["evaluate_route"]


def test_learner_routes():
    print("\n[6] Learner Routes:")
    try:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        response = client.get("/api/learner/status")
        print(
            f"  GET /api/learner/status : {response.status_code}"
        )
        assert response.status_code == 200

        response = client.post(
            "/api/learner/create?learner_id=test_student_api"
        )
        print(
            f"  POST /api/learner/create : {response.status_code}"
        )
        assert response.status_code == 200

        response = client.post(
            "/api/learner/update",
            json={
                "learner_id": "test_student_api",
                "concept_term": "acceleration",
                "bloom_level": "understand",
                "is_correct": True,
                "difficulty": "medium",
            },
        )
        print(
            f"  POST /api/learner/update : {response.status_code}"
        )
        if response.status_code == 200:
            data = response.json()
            upd = data.get("update", {})
            print(
                f"  P(Knowledge): "
                f"{upd.get('p_knowledge_before', 0):.3f} -> "
                f"{upd.get('p_knowledge_after', 0):.3f}"
            )

        response = client.get(
            "/api/learner/summary/test_student_api"
        )
        print(
            f"  GET /api/learner/summary : {response.status_code}"
        )
        assert response.status_code == 200

        print("  OK   Learner routes work")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["learner_routes"]


def test_docs_available():
    print("\n[7] API Docs:")
    try:
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)

        response = client.get("/docs")
        print(f"  GET /docs  : {response.status_code}")
        assert response.status_code == 200

        response = client.get("/openapi.json")
        print(f"  GET /openapi.json : {response.status_code}")
        data = response.json()
        routes = list(data.get("paths", {}).keys())
        print(f"  Total routes: {len(routes)}")

        print("  OK   API docs available")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["docs"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 13 — API INTEGRATION TESTS")
    print("="*45)

    errors = []
    errors += test_api_startup()
    errors += test_ingestion_routes()
    errors += test_ingest_text()
    errors += test_quiz_routes()
    errors += test_evaluate_route()
    errors += test_learner_routes()
    errors += test_docs_available()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 13 CHECKS PASSED - Ready for Phase 14")
    print("="*45 + "\n")