from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict

class RAGState(TypedDict):
    question: str
    conversation_id: str
    documents: List[Dict[str, Any]]
    retrieved_context: str
    multimodal_context: Dict[str, Any]
    generated_answer: str
    sources: List[str]
    metadata: Dict[str, Any]
    error: Optional[str]