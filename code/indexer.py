"""
Indexer for Sanskrit RAG System
Creates vector embeddings and indexes for efficient retrieval
"""

import numpy as np
import pickle
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss

class SanskritIndexer:
    """
    Creates and manages vector index for Sanskrit text chunks
    """
    
    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Initialize indexer with embedding model
        
        Args:
            model_name: HuggingFace model for embeddings (multilingual for Sanskrit support)
        """
        print(f"Loading embedding model: {model_name}")
        # Use CPU-only inference
        self.model = SentenceTransformer(model_name, device='cpu')
        self.index = None
        self.chunks = []
        self.dimension = None
    
    def create_embeddings(self, chunks: List[Dict]) -> np.ndarray:
        """
        Create embeddings for all text chunks
        
        Args:
            chunks: List of text chunks with metadata
            
        Returns:
            Numpy array of embeddings
        """
        print(f"Creating embeddings for {len(chunks)} chunks...")
        
        # Extract text from chunks
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings (batch processing for efficiency)
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        print(f"Embeddings shape: {embeddings.shape}")
        return embeddings
    
    def build_index(self, chunks: List[Dict]):
        """
        Build FAISS index from text chunks
        
        Args:
            chunks: List of text chunks with metadata
        """
        # Store chunks for later retrieval
        self.chunks = chunks
        
        # Create embeddings
        embeddings = self.create_embeddings(chunks)
        
        # Get embedding dimension
        self.dimension = embeddings.shape[1]
        
        # Create FAISS index (using L2 distance)
        print("Building FAISS index...")
        self.index = faiss.IndexFlatL2(self.dimension)
        
        # Add embeddings to index
        self.index.add(embeddings.astype('float32'))
        
        print(f"Index built with {self.index.ntotal} vectors")
    
    def save_index(self, index_path: str = "./code/index.faiss", 
                   chunks_path: str = "./code/chunks.pkl"):
        """
        Save index and chunks to disk
        
        Args:
            index_path: Path to save FAISS index
            chunks_path: Path to save chunks metadata
        """
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save chunks
        with open(chunks_path, 'wb') as f:
            pickle.dump(self.chunks, f)
        
        print(f"Index saved to {index_path}")
        print(f"Chunks saved to {chunks_path}")
    
    def load_index(self, index_path: str = "./code/index.faiss",
                   chunks_path: str = "./code/chunks.pkl"):
        """
        Load index and chunks from disk
        
        Args:
            index_path: Path to FAISS index
            chunks_path: Path to chunks metadata
        """
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load chunks
        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)
        
        print(f"Index loaded: {self.index.ntotal} vectors")
        print(f"Chunks loaded: {len(self.chunks)}")

# Example usage
if __name__ == "__main__":
    from document_loader import SanskritDocumentLoader
    from preprocessor import SanskritPreprocessor
    
    # Load and preprocess documents
    loader = SanskritDocumentLoader()
    docs = loader.load_all_documents()
    
    preprocessor = SanskritPreprocessor()
    chunks = preprocessor.process_documents(docs)
    
    # Create index
    indexer = SanskritIndexer()
    indexer.build_index(chunks)
    
    # Save for later use
    indexer.save_index()