"""
Retriever for Sanskrit RAG System
Retrieves relevant chunks based on query similarity
"""

import numpy as np
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer

class SanskritRetriever:
    """
    Retrieves relevant text chunks based on semantic similarity
    """
    
    def __init__(self, indexer, top_k: int = 3):
        """
        Initialize retriever
        
        Args:
            indexer: SanskritIndexer object with loaded index
            top_k: Number of top results to retrieve
        """
        self.indexer = indexer
        self.top_k = top_k
        self.model = indexer.model
    
    def retrieve(self, query: str) -> List[Dict]:
        """
        Retrieve top-k most relevant chunks for a query
        
        Args:
            query: User query in Sanskrit or transliterated text
            
        Returns:
            List of relevant chunks with scores
        """
        # Create query embedding
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        ).astype('float32')
        
        # Search in FAISS index
        distances, indices = self.indexer.index.search(query_embedding, self.top_k)
        
        # Retrieve corresponding chunks
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            chunk = self.indexer.chunks[idx].copy()
            chunk['score'] = float(distance)
            chunk['rank'] = i + 1
            results.append(chunk)
        
        return results
    
    def format_context(self, results: List[Dict]) -> str:
        """
        Format retrieved chunks into context string
        
        Args:
            results: List of retrieved chunks
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for result in results:
            context_parts.append(
                f"[Source: {result['source_file']}, Chunk {result['chunk_index']}]\n"
                f"{result['text']}\n"
            )
        
        return "\n---\n".join(context_parts)
    
    def retrieve_with_context(self, query: str) -> Tuple[str, List[Dict]]:
        """
        Retrieve chunks and format as context
        
        Args:
            query: User query
            
        Returns:
            Tuple of (formatted_context, raw_results)
        """
        results = self.retrieve(query)
        context = self.format_context(results)
        return context, results

# Example usage
if __name__ == "__main__":
    from indexer import SanskritIndexer
    
    # Load existing index
    indexer = SanskritIndexer()
    indexer.load_index()
    
    # Create retriever
    retriever = SanskritRetriever(indexer, top_k=3)
    
    # Test query
    query = "धर्म क्या है?"  # What is dharma?
    context, results = retriever.retrieve_with_context(query)
    
    print(f"Query: {query}\n")
    print("Retrieved Context:")
    print(context)
    
    print("\n\nResult Scores:")
    for r in results:
        print(f"Rank {r['rank']}: {r['source_file']} (Score: {r['score']:.4f})")