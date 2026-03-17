import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

class RegulatoryRetriever:
    """Handles semantic search against the FSSAI FAISS vector database."""
    
    def __init__(self):
        self.vector_store = None
        self.embeddings = None
        self._initialize()
        
    def _initialize(self):
        """Load the FAISS index if it exists."""
        if not os.path.exists(config.VECTOR_STORE_DIR) or not os.listdir(config.VECTOR_STORE_DIR):
            print(f"Warning: Vector store not found at {config.VECTOR_STORE_DIR}")
            print("Please run `python knowledge_base/builder.py` first.")
            return

        try:
            print("Loading embedding model...")
            self.embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
            
            print("Loading FAISS index...")
            self.vector_store = FAISS.load_local(
                folder_path=str(config.VECTOR_STORE_DIR), 
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True # Required for local loading in newer langchain versions
            )
            print("✅ Vector store loaded successfully.")
        except Exception as e:
            print(f"Error loading FAISS index: {e}")

    def query_ingredient(self, ingredient_name: str) -> List[Dict[str, Any]]:
        """
        Search for regulations regarding a specific ingredient.
        Returns the top matching chunks above the similarity threshold.
        """
        if self.vector_store is None:
            return [{"text": "Database not initialized. Cannot perform search.", "source": "System", "page": 0}]

        # Construct a targeted query
        query = f"Is {ingredient_name} permitted in food according to FSSAI regulations? What are the restrictions for {ingredient_name}?"
        
        # We use similarity_search_with_score which returns (Document, score)
        # Note: FAISS returns L2 distance by default. Lower score = more similar.
        results = self.vector_store.similarity_search_with_score(
            query, 
            k=config.RETRIEVER_K
        )
        
        # Filter and format results
        formatted_results = []
        for doc, score in results:
            # L2 distance check (lower is better, depending on normalization. 
            # We'll include all top K for the LLM to decide if they are actually relevant, 
            # as Langchain's threshold logic varies by distance metric used).
            
            # If score is very high (e.g. > 1.5 for normalized vectors), it might be irrelevant,
            # but we let the LLM do the final filtering.
            
            formatted_results.append({
                "text": doc.page_content,
                "source": doc.metadata.get("source_name", "Unknown PDF"),
                "page": doc.metadata.get("page", 0),
                "distance": float(score)
            })
            
        return formatted_results

# Singleton instance
retriever = RegulatoryRetriever()

def get_regulations_for_ingredient(ingredient: str) -> List[Dict[str, Any]]:
    """Convenience function to get regulations."""
    return retriever.query_ingredient(ingredient)

def get_regulations_for_all(ingredients: List[str]) -> List[Dict[str, Any]]:
    """
    Fetch chunks for all individual ingredients and deduplicate them
    so we can feed one mega-context to the LLM without redundancy.
    """
    all_chunks = []
    seen = set()
    for ing in ingredients:
        chunks = retriever.query_ingredient(ing)
        for c in chunks:
            # Create a unique hash for the chunk based on its text
            chunk_hash = hash(c["text"])
            if chunk_hash not in seen:
                seen.add(chunk_hash)
                all_chunks.append(c)
                
    # Limit total chunks to avoid exceeding context limits (Gemini handles 1M, but let's be safe and avoid massive latency)
    # We'll take the top 30 unique highest-scoring chunks (FAISS returns distance, so lower is better, but since we 
    # aggregated from multiple queries, they form a good diverse set)
    all_chunks.sort(key=lambda x: x["distance"])
    return all_chunks[:40]
