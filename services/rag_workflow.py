from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from typing import Dict, Any
import json
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from loguru import logger

from models.state import RAGState
from services.vector_store import FAISSVectorStore
from services.document_processor import DocumentProcessor
from core.config import settings

class RAGWorkflow:
    def __init__(self):
        self.vector_store = FAISSVectorStore()
        self.document_processor = DocumentProcessor()
        
        # Initialize Groq LLM
        self.llm = ChatGroq(
            groq_api_key=settings.groq_api_key,
            model_name=settings.groq_model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            streaming=False,
        )
        
        # Initialize the workflow graph
        self.workflow = self._create_workflow()
        
    def _create_workflow(self) -> StateGraph:
        """Create the LangGraph workflow"""
        workflow = StateGraph(RAGState)
        
        # Add nodes
        workflow.add_node("retrieve_documents", self._retrieve_documents)
        workflow.add_node("process_multimodal", self._process_multimodal)
        workflow.add_node("generate_answer", self._generate_answer)
        workflow.add_node("handle_error", self._handle_error)
        
        # Add edges with conditional logic
        workflow.set_entry_point("retrieve_documents")
        workflow.add_edge("retrieve_documents", "process_multimodal")
        workflow.add_edge("process_multimodal", "generate_answer")
        workflow.add_edge("generate_answer", END)
        workflow.add_edge("handle_error", END)
        
        return workflow.compile(checkpointer=MemorySaver())
    
    def _retrieve_documents(self, state: RAGState) -> RAGState:
        """Retrieve relevant documents from vector store"""
        try:
            logger.info(f"Retrieving documents for: {state['question'][:50]}...")
            
            results = self.vector_store.search(state["question"], k=settings.top_k_results)
            
            if not results:
                logger.warning("No documents found in vector store")
                state["documents"] = []
                state["retrieved_context"] = "No relevant documents found."
                state["sources"] = []
            else:
                state["documents"] = results
                state["retrieved_context"] = "\n\n".join([
                    f"Document {i+1}:\n{doc['content']}" 
                    for i, doc in enumerate(results)
                ])
                state["sources"] = [
                    doc["metadata"].get("file_path", f"Document {i+1}") 
                    for i, doc in enumerate(results)
                ]
                logger.info(f"Retrieved {len(results)} documents")
            
            return state
        except Exception as e:
            logger.error(f"Document retrieval error: {str(e)}")
            state["error"] = f"Document retrieval error: {str(e)}"
            return state
    
    def _process_multimodal(self, state: RAGState) -> RAGState:
        """Process any multimodal content"""
        try:
            multimodal_context = {
                "text": [],
                "image": [],
                "audio": [],
                "video": [],
                "pdf": [],
                "docx": []
            }
            
            # Extract different types of content
            for doc in state["documents"]:
                doc_type = doc["metadata"].get("file_type", "text")
                content = doc["content"]
                
                if doc_type in multimodal_context:
                    multimodal_context[doc_type].append(content)
                else:
                    multimodal_context["text"].append(content)
            
            # Remove empty categories
            state["multimodal_context"] = {
                k: v for k, v in multimodal_context.items() if v
            }
            
            logger.info(f"Processed multimodal content: {list(state['multimodal_context'].keys())}")
            return state
        except Exception as e:
            logger.error(f"Multimodal processing error: {str(e)}")
            state["error"] = f"Multimodal processing error: {str(e)}"
            return state
    
    def _generate_answer(self, state: RAGState) -> RAGState:
        """Generate the final answer using Groq LLM"""
        try:
            logger.info("Generating answer with Groq...")
            
            # Create a comprehensive prompt for Groq
            prompt = ChatPromptTemplate.from_template("""
You are an intelligent AI assistant with access to a knowledge base. Your task is to provide accurate, helpful, and detailed answers based on the provided context.

CONTEXT FROM KNOWLEDGE BASE:
{context}

MULTIMODAL CONTENT SUMMARY:
{multimodal_summary}

USER QUESTION: {question}

INSTRUCTIONS:
1. Answer the question using the provided context when possible
2. If the context doesn't contain enough information, clearly state what's missing
3. Be specific and cite relevant parts of the context
4. If you find conflicting information, acknowledge it
5. Provide a comprehensive answer that addresses all aspects of the question
6. If the question cannot be answered from the context, explain why

ANSWER:
""")
            
            # Prepare multimodal summary
            multimodal_summary = ""
            if state["multimodal_context"]:
                for content_type, contents in state["multimodal_context"].items():
                    if contents:
                        multimodal_summary += f"\n{content_type.upper()} CONTENT:\n"
                        # Limit content to avoid token limits
                        for i, content in enumerate(contents[:3]):  # Max 3 items per type
                            multimodal_summary += f"- {content[:500]}...\n"  # Truncate long content
            else:
                multimodal_summary = "No multimodal content available."
            
            # Generate response
            messages = prompt.format_messages(
                context=state["retrieved_context"][:4000],  # Limit context length
                multimodal_summary=multimodal_summary[:2000],  # Limit multimodal summary
                question=state["question"]
            )
            
            response = self.llm.invoke(messages)
            state["generated_answer"] = response.content
            
            logger.info("Answer generated successfully")
            return state
            
        except Exception as e:
            logger.error(f"Answer generation error: {str(e)}")
            state["error"] = f"Answer generation error: {str(e)}"
            return state
    
    def _handle_error(self, state: RAGState) -> RAGState:
        """Handle errors in the workflow"""
        logger.error(f"Workflow error: {state.get('error', 'Unknown error')}")
        state["generated_answer"] = f"I apologize, but I encountered an error while processing your request: {state['error']}"
        return state
    
    async def process_query(self, question: str, conversation_id: str) -> Dict[str, Any]:
        """Process a query through the workflow"""
        try:
            initial_state = {
                "question": question,
                "conversation_id": conversation_id,
                "documents": [],
                "retrieved_context": "",
                "multimodal_context": {},
                "generated_answer": "",
                "sources": [],
                "metadata": {},
                "error": None
            }
            
            config = {"configurable": {"thread_id": conversation_id}}
            result = await self.workflow.ainvoke(initial_state, config)
            
            return {
                "answer": result["generated_answer"],
                "sources": result["sources"],
                "metadata": {
                    "context_length": len(result["retrieved_context"]),
                    "multimodal_types": list(result["multimodal_context"].keys()),
                    "model": settings.groq_model,
                    "documents_found": len(result["documents"])
                }
            }
        except Exception as e:
            logger.error(f"Query processing error: {str(e)}")
            return {
                "answer": f"I apologize, but I encountered an error: {str(e)}",
                "sources": [],
                "metadata": {"error": str(e)}
            }
