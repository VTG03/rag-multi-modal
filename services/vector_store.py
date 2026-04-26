import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter

class FAISSVectorStore:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dimension = 384  # MiniLM embedding dimension
        self.index = None
        self.documents = []
        self.metadata = []
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        
    def initialize_index(self, index_path: str = None):
        """Initialize or load FAISS index"""
        if index_path and os.path.exists(f"{index_path}.index"):
            self.load_index(index_path)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product for cosine similarity
            
    def add_documents(self, documents: List[str], metadata: List[Dict[str, Any]] = None):
        """Add documents to the vector store"""
        if metadata is None:
            metadata = [{}] * len(documents)
            
        # Split documents into chunks
        all_chunks = []
        all_metadata = []
        
        for doc, meta in zip(documents, metadata):
            chunks = self.text_splitter.split_text(doc)
            all_chunks.extend(chunks)
            all_metadata.extend([meta] * len(chunks))
        
        # Generate embeddings
        embeddings = self.model.encode(all_chunks, normalize_embeddings=True)
        
        # Add to index
        self.index.add(embeddings.astype('float32'))
        
        # Store documents and metadata
        self.documents.extend(all_chunks)
        self.metadata.extend(all_metadata)
        
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        if self.index is None or self.index.ntotal == 0:
            return []
            
        query_embedding = self.model.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):
                results.append({
                    "content": self.documents[idx],
                    "score": float(score),
                    "metadata": self.metadata[idx]
                })
        
        return results
    
    def save_index(self, path: str):
        """Save FAISS index and metadata"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, f"{path}.index")
        
        with open(f"{path}.metadata", "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "metadata": self.metadata
            }, f)
    
    def load_index(self, path: str):
        """Load FAISS index and metadata"""
        self.index = faiss.read_index(f"{path}.index")
        
        with open(f"{path}.metadata", "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.metadata = data["metadata"]
