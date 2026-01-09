"""
Document Loader for Sanskrit RAG System
Loads .txt and .pdf files from the data directory
"""

import os
from typing import List, Dict
import PyPDF2

class SanskritDocumentLoader:
    """
    Loads Sanskrit documents from various file formats
    """
    
    def __init__(self, data_dir: str = "./data/sanskrit_docs"):
        """
        Initialize the document loader
        
        Args:
            data_dir: Path to directory containing Sanskrit documents
        """
        self.data_dir = data_dir
        self.documents = []
    
    def load_txt_file(self, filepath: str) -> Dict[str, str]:
        """
        Load a .txt file
        
        Args:
            filepath: Path to the text file
            
        Returns:
            Dictionary with filename and content
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            return {
                'filename': os.path.basename(filepath),
                'content': content,
                'source': filepath
            }
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None
    
    def load_pdf_file(self, filepath: str) -> Dict[str, str]:
        """
        Load a .pdf file and extract text
        
        Args:
            filepath: Path to the PDF file
            
        Returns:
            Dictionary with filename and content
        """
        try:
            content = ""
            with open(filepath, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    content += page.extract_text()
            
            return {
                'filename': os.path.basename(filepath),
                'content': content,
                'source': filepath
            }
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None
    
    def load_all_documents(self) -> List[Dict[str, str]]:
        """
        Load all documents from the data directory
        
        Returns:
            List of document dictionaries
        """
        self.documents = []
        
        if not os.path.exists(self.data_dir):
            print(f"Error: Directory {self.data_dir} does not exist")
            return self.documents
        
        for filename in os.listdir(self.data_dir):
            filepath = os.path.join(self.data_dir, filename)
            
            if filename.endswith('.txt'):
                doc = self.load_txt_file(filepath)
                if doc:
                    self.documents.append(doc)
                    print(f"Loaded: {filename}")
            
            elif filename.endswith('.pdf'):
                doc = self.load_pdf_file(filepath)
                if doc:
                    self.documents.append(doc)
                    print(f"Loaded: {filename}")
        
        print(f"\nTotal documents loaded: {len(self.documents)}")
        return self.documents

# Example usage
if __name__ == "__main__":
    loader = SanskritDocumentLoader()
    docs = loader.load_all_documents()
    
    # Display first 200 characters of each document
    for doc in docs:
        print(f"\n{doc['filename']}:")
        print(doc['content'][:200] + "...")