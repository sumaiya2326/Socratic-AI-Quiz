# 🧠 AI-Powered Socratic Assessment System

An intelligent, multimodal education platform that ingests learning content (video, audio, PDF, text), extracts key concepts, generates adaptive quizzes, and teaches through Socratic dialogue when a student answers incorrectly.

---

## 🏗️ Project Architecture

```
project-root/
│
├── api/
│   ├── main.py                  # FastAPI app entry point
│   └── routes/
│       ├── ingestion_routes.py  # Upload & process content
│       ├── quiz_routes.py       # Quiz generation, evaluation, Socratic & remediation
│       └── learner_routes.py    # BKT learner profile management
│
├── modules/
│   ├── ingestion/
│   │   ├── video_processor.py   # Whisper transcription + concept timestamp lookup
│   │   ├── audio_processor.py   # Audio transcription
│   │   ├── pdf_processor.py     # PDF extraction (direct + OCR fallback)
│   │   └── text_processor.py    # Plain text / markdown ingestion
│   │
│   ├── preprocessing/
│   │   └── text_cleaner.py      # Noise removal, sentence segmentation, chunking
│   │
│   ├── segmentation/
│   │   └── topic_segmenter.py   # Semantic topic boundary detection
│   │
│   ├── extraction/
│   │   └── concept_extractor.py # KeyBERT + spaCy concept extraction
│   │
│   ├── taxonomy/
│   │   └── bloom_classifier.py  # Bloom's Taxonomy level classification
│   │
│   ├── embeddings/
│   │   └── embedder.py          # SentenceTransformer embeddings with caching
│   │
│   ├── vectordb/
│   │   ├── vector_store.py      # ChromaDB vector store (singleton)
│   │   └── pipeline.py          # End-to-end knowledge base pipeline
│   │
│   ├── quiz/
│   │   ├── rag_pipeline.py      # RAG-based quiz generation via Groq (LLaMA 3.3)
│   │   └── answer_evaluator.py  # MCQ + open-ended answer evaluation
│   │
│   ├── socratic/
│   │   └── socratic_engine.py   # 3-hint Socratic tutoring engine
│   │
│   ├── remediation/
│   │   └── remediation_engine.py # Concept remediation + follow-up questions
│   │
│   └── learner/
│       └── bkt_model.py         # Bayesian Knowledge Tracing per learner
│
├── config/
│   └── settings.py              # Pydantic settings (env-driven)
│
├── ui/
│   └── static/
│       └── index.html           # Frontend UI
│
├── data/                        # Auto-created at runtime
│   ├── uploads/                 # Uploaded media files
│   ├── processed/               # Cached embeddings, transcripts, concepts
│   └── vector_db/               # ChromaDB persistent storage
│
├── logs/                        # Application logs (auto-created)
├── .env                         # Environment variables (create this)
├── requirements.txt
└── README.md
```

---

## ✨ Key Features

| Feature                  | Description |

| **Multimodal Ingestion** | Upload videos, audio, PDFs, or raw text |
| **Video Transcription** | Whisper ASR with FFmpeg audio extraction |
| **Concept Extraction** | KeyBERT + spaCy with definition pattern matching |
| **Bloom's Taxonomy** | Auto-classifies concepts into remember/understand/apply/analyze |
| **Vector Search** | ChromaDB with cosine similarity for RAG |
| **Quiz Generation** | MCQ, True/False, Fill-in-the-blank via Groq LLaMA 3.3 |
| **Socratic Tutoring** | 3-level hint system when a student answers incorrectly |
| **Remediation** | Simplified explanations, analogies, examples on repeated failure |
| **Learner Tracking** | Bayesian Knowledge Tracing (BKT) per concept per student |
| **Video Timestamps** | Links wrong answers back to the exact video segment |

---

## ⚙️ Prerequisites

Make sure you have the following installed:

- **Python 3.10+**
- **FFmpeg** (required for video/audio processing)
  - Windows: `choco install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org)`
- **PyMuPDF** — used for PDF text extraction, installed automatically via pip
- **Groq API key** — get one free at [console.groq.com](https://console.groq.com)

> **Optional (only if you need scanned PDF support via OCR):**
> - **Poppler** — Windows: `choco install poppler`
> - **Tesseract OCR** — Windows: [Download here](https://github.com/UB-Mannheim/tesseract/wiki)

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Activate it:
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### 5. Create your `.env` file

Create a file named `.env` in the project root with the following content:

```env
# Required
GROQ_API_KEY=your_groq_api_key_here

# Optional - defaults shown below
APP_HOST=0.0.0.0
APP_PORT=8000
DEBUG=false

UPLOAD_DIR=data/uploads
PROCESSED_DIR=data/processed
TRANSCRIPT_DIR=data/processed
VECTOR_DIR=data/vector_db
CHROMA_COLLECTION=concepts

EMBEDDING_MODEL=all-MiniLM-L6-v2
WHISPER_MODEL=base
```

> **Note:** The `data/` and `logs/` directories are created automatically on first run.

---

## ▶️ Running the Application

```bash
python api/main.py
```

Or with uvicorn directly:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

The server will start at **http://localhost:8000**

- **Interactive API Docs (Swagger UI):** http://localhost:8000/docs
- **Alternative API Docs (ReDoc):** http://localhost:8000/redoc
- **Frontend UI:** http://localhost:8000/ui
- **Health Check:** http://localhost:8000/health

---

## 📡 API Endpoints

### Ingestion (`/api/ingest`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/ingest/status` | Check ingestion module status |
| `POST` | `/api/ingest/upload` | Upload and process a file (video/audio/PDF/text) |
| `POST` | `/api/ingest/text` | Ingest raw text directly |
| `GET` | `/api/ingest/list` | List all uploaded files |
| `GET` | `/api/ingest/knowledge-base/stats` | Get knowledge base statistics |
| `DELETE` | `/api/ingest/knowledge-base/reset` | Clear the knowledge base |

### Quiz (`/api/quiz`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/quiz/status` | Check quiz module status |
| `POST` | `/api/quiz/generate` | Generate a full quiz |
| `POST` | `/api/quiz/question` | Generate a single question |
| `POST` | `/api/quiz/evaluate` | Evaluate a student's answer |
| `POST` | `/api/quiz/socratic/start` | Start a Socratic tutoring session |
| `POST` | `/api/quiz/socratic/hint` | Get the next Socratic hint |
| `POST` | `/api/quiz/remediation/start` | Start a remediation session |
| `POST` | `/api/quiz/remediation/evaluate` | Evaluate remediation follow-up |

### Learner (`/api/learner`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/learner/status` | Check learner module status |
| `POST` | `/api/learner/create` | Create a learner profile |
| `POST` | `/api/learner/update` | Update learner after answering a question |
| `GET` | `/api/learner/summary/{learner_id}` | Get full learner summary |
| `GET` | `/api/learner/mastery/{learner_id}/{concept}` | Get mastery level for a concept |
| `POST` | `/api/learner/adaptive-config` | Get adaptive difficulty config for learner |
| `DELETE` | `/api/learner/reset/{learner_id}` | Reset learner profile |

---

## 🔄 Typical Usage Flow

```
1. Upload content → POST /api/ingest/upload
         ↓
2. Generate quiz → POST /api/quiz/generate
         ↓
3. Student answers → POST /api/quiz/evaluate
         ↓ (if wrong)
4. Start Socratic session → POST /api/quiz/socratic/start
         ↓ (if still stuck)
5. Get Socratic hints → POST /api/quiz/socratic/hint
         ↓ (if still wrong after 3 hints)
6. Start remediation → POST /api/quiz/remediation/start
         ↓
7. Update learner BKT → POST /api/learner/update
         ↓
8. Get adaptive config → POST /api/learner/adaptive-config
```

---

## 🧪 Example API Calls

### Upload a video file
```bash
curl -X POST http://localhost:8000/api/ingest/upload \
  -F "file=@lecture.mp4" \
  -F "index_content=true" \
  -F "top_n_concepts=10"
```

### Generate a quiz
```bash
curl -X POST http://localhost:8000/api/quiz/generate \
  -H "Content-Type: application/json" \
  -d '{
    "num_questions": 5,
    "bloom_level": "understand",
    "difficulty": "medium",
    "question_type": "mcq"
  }'
```

### Update learner knowledge
```bash
curl -X POST http://localhost:8000/api/learner/update \
  -H "Content-Type: application/json" \
  -d '{
    "learner_id": "student_001",
    "concept_term": "neural network",
    "bloom_level": "understand",
    "is_correct": true,
    "difficulty": "medium"
  }'
```

---

## 🧰 Tech Stack

| Component          |   Technology                              |

| Web Framework      | FastAPI + Uvicorn                         |
| LLM Backend        | Groq API (LLaMA 3.3 70B)                  |
| Speech-to-Text     | OpenAI Whisper                            |
| Embeddings         | SentenceTransformers (`all-MiniLM-L6-v2`) |
| Vector Database    | ChromaDB                                  |
| Keyword Extraction | KeyBERT                                   |
| NLP                | spaCy (`en_core_web_sm`)                  |
| PDF Processing     | PyMuPDF                                   |
| Video Processing   | FFmpeg (via ffmpeg-python)                |
| Logging            | Loguru                                    |






