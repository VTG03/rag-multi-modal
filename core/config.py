from pydantic_settings import BaseSettings
from typing import Optional, List

import os
from dotenv import load_dotenv
load_dotenv()
class Settings(BaseSettings):
    # Groq API Configuration
    groq_api_key: str = os.getenv('')
    groq_model: str = "llama3-70b-8192"  # Best Groq model for RAG
    
    # Alternative models available:
    # "llama3-8b-8192" - Faster, good for simple tasks
    # "mixtral-8x7b-32768" - Good balance of speed and quality
    # "gemma-7b-it" - Good for instruction following
    
    # Vector Store
    vector_store_path: str = "data/faiss_index"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Redis
    redis_url: str = "redis://localhost:6379"
    
    # File Processing
    max_file_size: int = 100 * 1024 * 1024  # 100MB
    supported_file_types: List[str] = [".txt", ".pdf", ".docx", ".jpg", ".jpeg", ".png", ".mp3", ".mp4", ".wav"]
    
    # LLM Settings
    max_tokens: int = 8000  # Groq supports up to 8192 tokens
    temperature: float = 0.1  # Lower for more consistent answers
    
    # Processing Settings
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_results: int = 5
    
    class Config:
        env_file = ".env"

settings = Settings()
