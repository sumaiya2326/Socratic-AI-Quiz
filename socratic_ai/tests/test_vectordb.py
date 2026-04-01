import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


PHYSICS_TEXT = """
Velocity is defined as the rate of change of displacement with respect to time.
Velocity is a vector quantity with both magnitude and direction.
The SI unit of velocity is meters per second.
Acceleration is defined as the rate of change of velocity over time.
Acceleration is also a vector quantity with both magnitude and direction.
The SI unit of acceleration is meters per second squared.
Newton's first law states that an object at rest stays at rest.
An object continues in motion unless acted upon by a net external force.
This property is known as inertia.
Newton's second law states that force equals mass times acceleration.
The net force equals mass multiplied by acceleration expressed as F equals ma.
Newton's third law states for every action there is an equal and opposite reaction.
Gravitational force is the attractive force between two masses.
Weight is defined as the gravitational force acting on an object.
On Earth gravitational acceleration is approximately 9.8 meters per second squared.
"""


def test_embedder():
    print("\n[1] Embedder:")
    try:
        from modules.embeddings.embedder import Embedder
        embedder = Embedder()

        result = embedder.embed_text("acceleration is the rate of change of velocity")
        print(f"  OK   Single embed: dim={result.dimensions}, hash={result.text_hash}")

        texts = [
            "velocity is speed with direction",
            "force equals mass times acceleration",
            "gravitational force attracts masses",
        ]
        results = embedder.embed_batch(texts)
        print(f"  OK   Batch embed: {len(results)} embeddings")

        sim = embedder.compute_similarity(
            "acceleration", "rate of change of velocity"
        )
        print(f"  OK   Similarity (acceleration vs definition): {sim}")
        assert 0.0 <= sim <= 1.0

        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["embedder"]


def test_vector_store():
    print("\n[2] VectorStore:")
    try:
        from modules.vectordb.vector_store import VectorStore
        from modules.embeddings.embedder import Embedder

        store = VectorStore()
        embedder = Embedder()

        store.reset_collection()
        print(f"  OK   Collection reset")

        emb = embedder.embed_text("acceleration rate of change velocity").embedding
        success = store.add_concept(
            concept_id="test_con_001",
            term="acceleration",
            definition="rate of change of velocity",
            context="acceleration is the rate of change of velocity over time",
            bloom_level="understand",
            bloom_level_number=2,
            relevance_score=1.0,
            source_segment_id="seg_test",
            source_hash="testhash001",
            extraction_method="test",
            embedding=emb,
        )
        assert success
        print(f"  OK   Single concept added")

        emb2 = embedder.embed_text("newton force mass law").embedding
        store.add_concept(
            concept_id="test_con_002",
            term="Newton second law",
            definition="force equals mass times acceleration",
            context="Newton second law F equals ma",
            bloom_level="apply",
            bloom_level_number=3,
            relevance_score=0.9,
            source_segment_id="seg_test",
            source_hash="testhash001",
            extraction_method="test",
            embedding=emb2,
        )

        count = store.count()
        print(f"  OK   Total in store: {count}")
        assert count >= 2

        results = store.search_by_text(
            query_text="what is acceleration",
            embedder=embedder,
            top_n=2,
        )
        print(f"  OK   Search results: {len(results)}")
        for r in results:
            print(
                f"       Rank {r.rank}: '{r.term}' "
                f"sim={r.similarity_score} "
                f"bloom={r.bloom_level}"
            )

        stats = store.get_stats()
        print(f"  OK   Stats: {stats}")

        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["vector_store"]


def test_full_pipeline():
    print("\n[3] Full Knowledge Base Pipeline:")
    try:
        from modules.vectordb.pipeline import KnowledgeBasePipeline

        pipeline = KnowledgeBasePipeline()

        pipeline.vector_store.reset_collection()
        print("  OK   Collection reset for clean test")

        result = pipeline.process_text(
            PHYSICS_TEXT,
            source_name="physics_test",
            top_n_concepts=6,
        )

        print(f"  OK   Pipeline result:")
        print(f"       Source          : {result['source']}")
        print(f"       Sentences       : {result['sentences']}")
        print(f"       Segments        : {result['segments']}")
        print(f"       Concepts found  : {result['concepts_extracted']}")
        print(f"       Concepts stored : {result['concepts_stored']}")
        print(f"       Total in DB     : {result['total_in_db']}")
        print(f"       Bloom dist      :")
        for level, pct in result["bloom_distribution"].items():
            print(f"         {level:<12} {pct:.1%}")

        assert result["concepts_extracted"] > 0
        assert result["concepts_stored"] > 0

        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["pipeline"]


def test_search():
    print("\n[4] Semantic Search:")
    try:
        from modules.vectordb.pipeline import KnowledgeBasePipeline

        pipeline = KnowledgeBasePipeline()

        queries = [
            ("what is acceleration", None, None),
            ("how does gravity work", None, None),
            ("calculate force", None, "medium"),
            ("define velocity", "remember", None),
        ]

        for query, bloom, diff in queries:
            results = pipeline.search(
                query=query,
                top_n=3,
                bloom_level=bloom,
                difficulty=diff,
            )
            print(
                f"  Query: '{query}' "
                f"[bloom={bloom}, diff={diff}] "
                f"=> {len(results)} results"
            )
            for r in results:
                print(
                    f"    {r.rank}. '{r.term}' "
                    f"sim={r.similarity_score} "
                    f"bloom={r.bloom_level} "
                    f"diff={r.difficulty}"
                )

        print("  OK   Semantic search works")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return ["search"]


def test_stats():
    print("\n[5] Database Stats:")
    try:
        from modules.vectordb.pipeline import KnowledgeBasePipeline

        pipeline = KnowledgeBasePipeline()
        stats = pipeline.get_stats()

        print(f"  Total concepts    : {stats['total_concepts']}")
        print(f"  By Bloom level    :")
        for level, count in stats.get("by_bloom_level", {}).items():
            print(f"    {level:<12} : {count}")
        print(f"  By difficulty     :")
        for diff, count in stats.get("by_difficulty", {}).items():
            print(f"    {diff:<12} : {count}")

        assert stats["total_concepts"] >= 0
        print("  OK   Stats work")
        return []
    except Exception as e:
        print(f"  FAIL: {e}")
        return ["stats"]


if __name__ == "__main__":
    print("\n" + "="*45)
    print("  PHASE 7 — EMBEDDING + VECTOR DB TESTS")
    print("="*45)

    errors = []
    errors += test_embedder()
    errors += test_vector_store()
    errors += test_full_pipeline()
    errors += test_search()
    errors += test_stats()

    print("\n" + "="*45)
    if errors:
        print(f"  {len(errors)} issue(s): {errors}")
    else:
        print("  ALL PHASE 7 CHECKS PASSED - Ready for Phase 8")
    print("="*45 + "\n")