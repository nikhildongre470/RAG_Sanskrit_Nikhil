"""
Preprocessor for Sanskrit RAG System
Cleans and chunks Sanskrit text for efficient retrieval
"""

import re
from typing import List, Dict

class SanskritPreprocessor:
    """
    Preprocesses Sanskrit documents by cleaning and chunking
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize preprocessor
        
        Args:
            chunk_size: Number of characters per chunk
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def clean_text(self, text: str) -> str:
        """
        Clean the input text
        
        Args:
            text: Raw text content
            
        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters (keep Devanagari, Latin, and common punctuation)
        # Devanagari range: \u0900-\u097F
        text = re.sub(r'[^\u0900-\u097F\w\s.,;:!?()\-\'"।॥]', '', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Cleaned text content
            metadata: Document metadata (filename, source)
            
        Returns:
            List of chunk dictionaries
        """
        chunks = []
        text_length = len(text)
        
        # Calculate starting positions for chunks
        start = 0
        chunk_id = 0
        
        while start < text_length:
            # Define end position
            end = start + self.chunk_size
            
            # Get chunk text
            chunk_text = text[start:end]
            
            # Try to break at sentence boundary (।, ॥, or .)
            if end < text_length:
                # Look for sentence endings in the last 100 characters
                last_part = chunk_text[-100:]
                sentence_markers = ['।', '॥', '.', '!', '?']
                
                best_break = -1
                for marker in sentence_markers:
                    pos = last_part.rfind(marker)
                    if pos > best_break:
                        best_break = pos
                
                if best_break != -1:
                    # Adjust chunk to end at sentence boundary
                    chunk_text = chunk_text[:-(100 - best_break - 1)]
            
            # Create chunk dictionary
            chunk = {
                'chunk_id': f"{metadata['filename']}_chunk_{chunk_id}",
                'text': chunk_text.strip(),
                'source_file': metadata['filename'],
                'source_path': metadata['source'],
                'chunk_index': chunk_id
            }
            
            chunks.append(chunk)
            
            # Move to next chunk with overlap
            start = start + self.chunk_size - self.chunk_overlap
            chunk_id += 1
        
        return chunks
    
    def process_documents(self, documents: List[Dict]) -> List[Dict]:
        """
        Process all documents: clean and chunk
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of processed chunks
        """
        all_chunks = []
        
        for doc in documents:
            print(f"Processing: {doc['filename']}")
            
            # Clean the text
            cleaned_text = self.clean_text(doc['content'])
            
            # Create metadata
            metadata = {
                'filename': doc['filename'],
                'source': doc['source']
            }
            
            # Chunk the text
            chunks = self.chunk_text(cleaned_text, metadata)
            all_chunks.extend(chunks)
            
            print(f"  Created {len(chunks)} chunks")
        
        print(f"\nTotal chunks created: {len(all_chunks)}")
        return all_chunks

# Example usage
if __name__ == "__main__":
    from document_loader import SanskritDocumentLoader
    
    # Load documents
    loader = SanskritDocumentLoader()
    docs = loader.load_all_documents()
    
    # Preprocess
    preprocessor = SanskritPreprocessor(chunk_size=500, chunk_overlap=50)
    chunks = preprocessor.process_documents(docs)
    
    # Display first chunk
    if chunks:
        print(f"\nSample chunk:")
        print(chunks[0])