from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import List, Optional
import uvicorn
from contextlib import asynccontextmanager
import os
from dotenv import load_dotenv
from loguru import logger

from services.rag_service import RAGService
from models.schemas import ChatRequest, ChatResponse, DocumentUploadResponse
from core.config import settings
from core.logging import logger
load_dotenv()

# Global RAG service instance
rag_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan"""
    global rag_service
    logger.info("Starting RAG Chatbot application...")
    
    # Initialize RAG service
    rag_service = RAGService()
    await rag_service.initialize()
    logger.info("RAG service initialized successfully")
    
    yield
    
    # Cleanup
    logger.info("Shutting down application...")

app = FastAPI(
    title="Multi-Modal RAG Chatbot with Groq",
    version="1.0.0",
    description="A production-ready multi-modal RAG chatbot using Groq LLMs",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint with multi-modal RAG support
    
    Example:
    ```
    POST /chat
    {
        "message": "What is machine learning?",
        "conversation_id": "user-123"
    }
    ```
    """
    try:
        logger.info(f"Processing chat request: {request.message[:100]}...")
        response = await rag_service.process_chat(request)
        logger.info(f"Chat response generated successfully")
        return response
    except Exception as e:
        logger.error(f"Chat error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload", response_model=DocumentUploadResponse)
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...)
):
    """
    Upload and process documents for RAG
    
    Supports: .txt, .pdf, .docx, .jpg, .jpeg, .png, .mp3, .mp4, .wav
    """
    try:
        logger.info(f"Uploading {len(files)} files...")
        
        # Validate file types and sizes
        for file in files:
            if not any(file.filename.lower().endswith(ext) for ext in settings.supported_file_types):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type: {file.filename}"
                )
        
        file_paths = []
        for file in files:
            # Save uploaded file
            file_path = f"data/uploads/{file.filename}"
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            
            with open(file_path, "wb") as buffer:
                content = await file.read()
                if len(content) > settings.max_file_size:
                    raise HTTPException(
                        status_code=400,
                        detail=f"File too large: {file.filename}"
                    )
                buffer.write(content)
            
            file_paths.append(file_path)
            logger.info(f"Saved file: {file.filename}")
        
        # Process documents in background
        background_tasks.add_task(rag_service.process_documents, file_paths)
        
        return DocumentUploadResponse(
            message="Documents uploaded successfully",
            file_count=len(files),
            status="processing"
        )
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint for Kubernetes"""
    try:
        # Check if services are running
        if rag_service is None:
            return {"status": "unhealthy", "reason": "RAG service not initialized"}
        
        # Check vector store
        stats = await rag_service.get_stats()
        
        return {
            "status": "healthy",
            "service": "rag-chatbot",
            "model": settings.groq_model,
            "documents": stats.get("total_documents", 0),
            "timestamp": stats.get("timestamp")
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {"status": "unhealthy", "error": str(e)}

@app.get("/stats")
async def get_stats():
    """Get detailed service statistics"""
    try:
        stats = await rag_service.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Stats error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Multi-Modal RAG Chatbot with Groq",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
