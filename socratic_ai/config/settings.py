from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # API
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = True

    # Paths
    upload_dir: str = "data/uploads"
    transcript_dir: str = "data/transcripts"
    processed_dir: str = "data/processed"
    vector_dir: str = "data/vectors"

    # Models
    whisper_model: str = "base"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_collection: str = "socratic_concepts"

    # Quiz defaults
    default_difficulty: str = "medium"
    default_bloom_level: str = "understand"
    default_question_type: str = "mcq"
    default_time_per_question: int = 60

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()

# Ensure directories exist
for dir_path in [
    settings.upload_dir,
    settings.transcript_dir,
    settings.processed_dir,
    settings.vector_dir,
]:
    Path(dir_path).mkdir(parents=True, exist_ok=True)