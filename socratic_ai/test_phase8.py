import sys
import os
sys.path.insert(0, os.getcwd())

# Load .env manually
from dotenv import load_dotenv
load_dotenv(os.path.join(os.getcwd(), ".env"))
print("Step 1: Testing settings...")
from config.settings import settings
print("Groq API Key:", settings.groq_api_key[:15] if settings.groq_api_key else "NOT SET")

print("Step 2: Testing knowledge base...")
from modules.vectordb.pipeline import KnowledgeBasePipeline
pipeline = KnowledgeBasePipeline()
count = pipeline.vector_store.count()
print("Concepts in DB:", count)

if count < 3:
    print("Loading knowledge base...")
    result = pipeline.process_text(
        "Acceleration is defined as the rate of change of velocity. Newton second law states force equals mass times acceleration. Velocity is a vector quantity with magnitude and direction. Gravitational force is the attractive force between two masses. Inertia is the resistance of an object to change in motion.",
        source_name="test"
    )
    print("Stored:", result["concepts_stored"])

print("Step 3: Generating question...")
from modules.quiz.rag_pipeline import RAGPipeline
rag = RAGPipeline()
q = rag.generate_question(
    bloom_level="understand",
    difficulty="medium",
    question_type="mcq",
    concept_term="acceleration",
)

if q:
    print("Question:", q.question_text)
    print("Options:", q.options)
    print("Correct:", q.correct_answer)
    print("Explanation:", q.explanation)
    print("PHASE 8 PASSED")
else:
    print("Question generation returned None")