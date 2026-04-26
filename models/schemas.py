from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from enum import Enum

class MessageType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

class Message(BaseModel):
    type: MessageType
    content: str
    metadata: Optional[Dict[str, Any]] = None

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    files: Optional[List[str]] = None
    context: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    sources: List[str] = []
    metadata: Dict[str, Any] = {}

class DocumentUploadResponse(BaseModel):
    message: str
    file_count: int
    status: str
    document_ids: Optional[List[str]] = None
