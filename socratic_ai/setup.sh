#!/bin/bash
set -e

echo "=== Setting up Socratic AI System ==="

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
"

# Check ffmpeg
if ! command -v ffmpeg &> /dev/null; then
    echo "WARNING: ffmpeg not found. Install it with: sudo apt install ffmpeg"
else
    echo "ffmpeg found: $(ffmpeg -version | head -1)"
fi

# Check tesseract
if ! command -v tesseract &> /dev/null; then
    echo "WARNING: Tesseract not found. Install it with: sudo apt install tesseract-ocr"
else
    echo "Tesseract found: $(tesseract --version | head -1)"
fi

# Create .env from example
if [ ! -f .env ]; then
    cp .env.example .env
    echo ".env created. Fill in your API keys."
fi

echo "=== Setup Complete ==="
echo "Activate environment: source venv/bin/activate"
echo "Start the server: uvicorn api.main:app --reload"
```

---

## Step 4: `.env.example`
```
# Anthropic API Key (for LLM question generation)
ANTHROPIC_API_KEY=ANTHROPIC_API_KEY=your_api_key_here

# App settings
APP_HOST=0.0.0.0
APP_PORT=8000
DEBUG=true

# Data paths
UPLOAD_DIR=data/uploads
TRANSCRIPT_DIR=data/transcripts
PROCESSED_DIR=data/processed
VECTOR_DIR=data/vectors

# Model settings
WHISPER_MODEL=base
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_COLLECTION=socratic_concepts

# Quiz defaults
DEFAULT_DIFFICULTY=medium
DEFAULT_BLOOM_LEVEL=understand
DEFAULT_QUESTION_TYPE=mcq
DEFAULT_TIME_PER_QUESTION=60