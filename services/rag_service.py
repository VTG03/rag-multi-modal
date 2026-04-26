import uuid
import redis
import json
from typing import List, Dict, Any
from services.rag_workflow import RAGWorkflow
from services.document_processor import DocumentProcessor
from models.schemas import ChatRequest, ChatResponse
from core.config import settings

class RAGService:
    def __init__(self):
        self.workflow = RAGWorkflow()
        self.document_processor = DocumentProcessor()
        self.redis_client = redis.from_url(settings.redis_url)
        
    async def initialize(self):
        """Initialize the RAG service"""
        # Initialize vector store
        self.workflow.vector_store.initialize_index(settings.vector_store_path)
        
    async def process_chat(self, request: ChatRequest) -> ChatResponse:
        """Process a chat request"""
        conversation_id = request.conversation_id or str(uuid.uuid4())
        
        # Process the query
        result = await self.workflow.process_query(request.message, conversation_id)
        
        # Cache the conversation
        await self._cache_conversation(conversation_id, request.message, result["answer"])
        
        return ChatResponse(
            response=result["answer"],
            conversation_id=conversation_id,
            sources=result["sources"],
            metadata=result["metadata"]
        )
    
    async def process_documents(self, file_paths: List[str]):
        """Process uploaded documents"""
        documents = []
        metadata = []
        
        for file_path in file_paths:
            processed = await self.document_processor.process_file(file_path)
            documents.append(processed["content"])
            metadata.append(processed["metadata"])
        
        # Add to vector store
        self.workflow.vector_store.add_documents(documents, metadata)
        
        # Save the updated index
        self.workflow.vector_store.save_index(settings.vector_store_path)
    
    async def _cache_conversation(self, conversation_id: str, question: str, answer: str):
        """Cache conversation in Redis"""
        try:
            conversation_data = {
                "question": question,
                "answer": answer,
                "timestamp": str(uuid.uuid4())
            }
            self.redis_client.lpush(f"conversation:{conversation_id}", json.dumps(conversation_data))
            self.redis_client.expire(f"conversation:{conversation_id}", 3600)  # 1 hour TTL
        except Exception as e:
            print(f"Cache error: {e}")
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get service statistics"""
        return {
            "total_documents": len(self.workflow.vector_store.documents),
            "vector_store_size": self.workflow.vector_store.index.ntotal if self.workflow.vector_store.index else 0,
            "service_status": "operational"
        }

