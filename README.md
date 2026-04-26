# Multi-Modal RAG Chatbot with Groq

A production-ready multi-modal Retrieval-Augmented Generation (RAG) chatbot using Groq LLMs, supporting text, images, audio, video, PDF, and DOCX files. Built with FastAPI, LangChain, FAISS, and Sentence Transformers.

## Features

- **Multi-modal document ingestion:** Supports `.txt`, `.pdf`, `.docx`, `.jpg`, `.jpeg`, `.png`, `.mp3`, `.mp4`, `.wav`
- **Vector search with FAISS:** Efficient retrieval of relevant document chunks
- **Image captioning:** Uses BLIP for image understanding
- **Audio/video transcription:** Uses Whisper for speech-to-text
- **LLM-powered answers:** Integrates Groq LLMs for high-quality responses
- **Async API:** FastAPI endpoints for chat and document upload
- **Kubernetes & Docker ready:** Includes manifests and Dockerfile for deployment
- **Redis caching:** Conversation history and stats

## Getting Started

### Prerequisites

- Python 3.12+
- Docker (optional, for containerized deployment)
- Groq API key

### Installation

1. **Clone the repository:**
   ```sh
   git clone https://github.com/VTG03/rag-multi-modal.git
   cd rag-multi-modal
   ```

2. **Install dependencies:**
   ```sh
   uv sync
   ```

3. **Set up environment variables:**
   - Copy `.env` and fill in your Groq API key and other settings.

    #### Sample env
   ```text
    GROQ_API_KEY= ""
    GROQ_MODEL="llama3-70b-8192"
    REDIS_URL="redis://localhost:6379"
    VECTOR_STORE_PATH="data/faiss_index"
    EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
    MAX_TOKENS=8000
    TEMPERATURE=0.1
    MAX_FILE_SIZE=104857600
    CHUNK_SIZE=1000
    CHUNK_OVERLAP=200
    TOP_K_RESULTS=5
   ```

4. **Run the application:**
   ```sh
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

   Or with Docker:
   ```sh
   docker-compose up --build
   ```

### API Endpoints

- `POST /chat`  
  Chat with the RAG bot.  
  **Request:**  
  ```json
  {
    "message": "What is machine learning?",
    "conversation_id": "user-123"
  }
  ```

- `POST /upload`  
  Upload documents for ingestion (supports multiple files).

- `GET /health`  
  Health check endpoint.

- `GET /stats`  
  Service statistics.


## Architecture

- **FastAPI**: REST API server
- **LangGraph**: Workflow orchestration
- **FAISS**: Vector similarity search
- **Redis**: Conversation caching
- **Docker**: Containerization
- **Kubernetes**: Orchestration


### Project Structure

```
core/         # Configuration and logging
data/         # Uploaded files and FAISS index
k8s/          # Kubernetes manifests
models/       # Pydantic schemas and state
services/     # RAG, vector store, document processing
main.py       # FastAPI app entrypoint
Dockerfile    # Container build
docker-compose.yaml
```

### Configuration

All settings can be managed via `.env` or environment variables. See [core/config.py](core/config.py) for details.

### Deployment

- **Docker Compose:**  
  `docker-compose up --build`
- **Kubernetes:**  
  Apply manifests in `k8s/` directory.

### Example

![Swagger UI](image-2.png)
![Image Upload](image.png)
![Sample RAG response](image-1.png)

---

## License

MIT License

---

## Acknowledgements

- [LangChain](https://github.com/langchain-ai/langchain)
- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Groq](https://groq.com/)
