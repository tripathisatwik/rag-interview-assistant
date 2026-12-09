# RAG Interview Assistant

A backend application built with FastAPI that supports document ingestion, vector-based retrieval, conversational question answering, and interview booking through a confirmation-based chat workflow.

## Features

### 1. Document Ingestion
- Upload PDF and TXT documents.
- Extract text from uploaded files.
- Select between fixed-size and recursive chunking strategies.
- Generate text embeddings using FastEmbed.
- Store document chunks and metadata in Qdrant.
- Store document metadata and processing information in SQLite.
- Enforce a 10 MB upload limit.

### 2. Conversational RAG
- Retrieve relevant document chunks using semantic similarity search.
- Generate contextual answers using Google Gemini.
- Support retrieval across uploaded documents.
- Optionally restrict retrieval to a specific document.
- Return source chunks with responses.
- Implement the retrieval and generation workflow manually rather than using a prebuilt RetrievalQAChain.

### 3. Conversation Memory
- Store conversation history in Redis.
- Maintain separate conversation sessions.
- Retain recent messages with configurable limits and expiration.
- Store temporary interview booking information between messages.

### 4. Conversational Interview Booking
- Collect the candidate's full name and email address.
- Collect the preferred interview date and time.
- Support collecting missing information across multiple messages.
- Present a booking summary before confirmation.
- Require explicit confirmation before saving a booking.
- Persist confirmed bookings in SQLite.
- Return a booking ID and confirmation status.
- Prevent repeated sequential confirmations from creating duplicate bookings within the same completed session.

## Technology Stack

| Component | Technology |
|---|---|
| API framework | FastAPI |
| Language | Python |
| LLM | Google Gemini |
| Embeddings | FastEmbed |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | Qdrant |
| Conversation memory | Redis |
| Relational database | SQLite |
| ORM | SQLAlchemy |
| Validation | Pydantic |
| PDF extraction | PyMuPDF |
| Testing | pytest, HTTPX |
| Containerization | Docker |

## Architecture

```text
                 Client
                   |
                   v
              FastAPI API
                   |
          +--------+--------+
          |                 |
          v                 v
   Document API          Chat API
          |                 |
          v                 v
  Ingestion Service   Conversation Service
          |                 |
    +-----+------+     +----+------+------+
    |     |      |     |           |      |
    v     v      v     v           v      v
 Extract Chunk Embed Redis      Retrieval Gemini
          |      |                 |
          v      v                 v
       SQLite  Qdrant          RAG Response
                                  |
                                  v
                            Booking Service
                                  |
                                  v
                                SQLite
```

## Prerequisites

- Python 3.11 or newer (the project was developed and tested with Python 3.13).
- Docker Desktop.
- A Google Gemini API key.
- Redis.
- Qdrant.

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd rag-interview-assistant
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file based on `.env.example`.

Configure your Gemini API key and the required service URLs.

Do not commit your `.env` file or expose API keys.

### 5. Start Redis and Qdrant

Run the following Docker commands:

```powershell
docker run -d --name rag-redis -p 6379:6379 redis:7-alpine
```

```powershell
docker run -d --name rag-qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest
```

If the containers already exist, start them with:

```powershell
docker start rag-redis rag-qdrant
```

### 6. Start the application

```powershell
uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

Health check:

`http://127.0.0.1:8000/health`

## API Endpoints

### Health Check

`GET /health`

Returns the application health status.

### Upload a Document

`POST /api/v1/documents/upload`

Multipart form fields:

- `file`: PDF or TXT document.
- `chunking_strategy`: `fixed` or `recursive`.

Example using curl:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/documents/upload" \
  -F "file=@sample_documents/interview_process.txt" \
  -F "chunking_strategy=recursive"
```

### List Documents

`GET /api/v1/documents/`

Returns the uploaded document records.

### Chat

`POST /api/v1/chat`

Example request:

```json
{
  "session_id": "candidate-session-001",
  "message": "What topics are covered in the technical interview?",
  "document_id": null,
  "top_k": 5
}
```

Example response structure:

```json
{
  "session_id": "candidate-session-001",
  "answer": "The technical interview covers Python, SQL, problem-solving, and API development.",
  "sources": [],
  "booking_id": null,
  "booking_status": null
}
```

The `sources` array contains the retrieved document chunks used to generate the answer.

The optional `document_id` field restricts retrieval to a particular uploaded document.

### Booking Conversation

Start by sending a booking request:

```json
{
  "session_id": "candidate-session-002",
  "message": "I want to schedule an interview.",
  "document_id": null,
  "top_k": 5
}
```

The assistant collects the candidate's details through subsequent messages, presents a summary, and waits for explicit confirmation.

A confirmed booking response includes:

```json
{
  "session_id": "candidate-session-002",
  "answer": "Your interview booking has been confirmed.",
  "sources": [],
  "booking_id": "generated-booking-id",
  "booking_status": "confirmed"
}
```

Use the same `session_id` throughout a conversation.

## Testing

Run the automated test suite:

```powershell
python -m pytest -q
```

The current test suite contains 52 passing tests.

## Sample Documents

The `sample_documents/` directory contains example TXT documents that can be uploaded through the document ingestion API to test extraction, chunking, indexing, and retrieval.

## Project Structure

```text
rag-interview-assistant/
│
├── app/
│   ├── api/
│   │   └── routes/
│   │       ├── chat.py
│   │       └── documents.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── db/
│   │   ├── base.py
│   │   ├── database.py
│   │   ├── init_db.py
│   │   ├── qdrant.py
│   │   └── redis.py
│   │
│   ├── models/
│   │   ├── booking.py
│   │   └── document.py
│   │
│   ├── repositories/
│   │   ├── booking_repository.py
│   │   ├── document_repository.py
│   │   └── vector_repository.py
│   │
│   ├── schemas/
│   │   ├── booking.py
│   │   ├── chat.py
│   │   └── document.py
│   │
│   ├── services/
│   │   ├── booking_service.py
│   │   ├── chunking_service.py
│   │   ├── conversation_service.py
│   │   ├── embedding_service.py
│   │   ├── extraction_service.py
│   │   ├── ingestion_service.py
│   │   ├── llm_service.py
│   │   ├── memory_service.py
│   │   └── retrieval_service.py
│   │
│   └── main.py
│
├── sample_documents/
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```