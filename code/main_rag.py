"""
Main RAG Pipeline for Sanskrit Document QA
Complete end-to-end system
"""

import os
import time
from typing import Dict, List
import argparse

# Import custom modules
from document_loader import SanskritDocumentLoader
from preprocessor import SanskritPreprocessor
from indexer import SanskritIndexer
from retriever import SanskritRetriever
from generator import SanskritGenerator

class SanskritRAGSystem:
    """
    Complete RAG system for Sanskrit documents
    """
    
    def __init__(self, data_dir: str = "./data/sanskrit_docs",
                 model_path: str = None,
                 rebuild_index: bool = False):
        """
        Initialize RAG system
        
        Args:
            data_dir: Directory containing Sanskrit documents
            model_path: Path to LLM model (GGUF format)
            rebuild_index: Whether to rebuild index from scratch
        """
        self.data_dir = data_dir
        self.model_path = model_path
        self.rebuild_index = rebuild_index
        
        # Components
        self.loader = None
        self.preprocessor = None
        self.indexer = None
        self.retriever = None
        self.generator = None
        
        # Initialize system
        self.setup()
    
    def setup(self):
        """
        Setup all RAG components
        """
        print("="*60)
        print("Initializing Sanskrit RAG System")
        print("="*60)
        
        # Check if index exists
        index_exists = os.path.exists("./code/index.faiss")
        
        if self.rebuild_index or not index_exists:
            print("\n[1/5] Loading documents...")
            self.loader = SanskritDocumentLoader(self.data_dir)
            docs = self.loader.load_all_documents()
            
            if not docs:
                raise ValueError(f"No documents found in {self.data_dir}")
            
            print("\n[2/5] Preprocessing documents...")
            self.preprocessor = SanskritPreprocessor(chunk_size=500, chunk_overlap=50)
            chunks = self.preprocessor.process_documents(docs)
            
            print("\n[3/5] Building index...")
            self.indexer = SanskritIndexer()
            self.indexer.build_index(chunks)
            self.indexer.save_index()
        else:
            print("\n[1/3] Loading existing index...")
            self.indexer = SanskritIndexer()
            self.indexer.load_index()
        
        print(f"\n[{4 if (self.rebuild_index or not index_exists) else 2}/{'5' if (self.rebuild_index or not index_exists) else '3'}] Initializing retriever...")
        self.retriever = SanskritRetriever(self.indexer, top_k=3)
        
        print(f"\n[{5 if (self.rebuild_index or not index_exists) else 3}/{'5' if (self.rebuild_index or not index_exists) else '3'}] Loading generator...")
        self.generator = SanskritGenerator(model_path=self.model_path)
        
        print("\n" + "="*60)
        print("RAG System Ready!")
        print("="*60 + "\n")
    
    def query(self, question: str, top_k: int = 3, verbose: bool = True) -> Dict:
        """
        Process a query through the RAG pipeline
        
        Args:
            question: User question in Sanskrit or transliterated text
            top_k: Number of chunks to retrieve
            verbose: Whether to print detailed information
            
        Returns:
            Dictionary with query results
        """
        if verbose:
            print(f"\nQuery: {question}")
            print("-" * 60)
        
        # Step 1: Retrieve relevant context
        retrieval_start = time.time()
        self.retriever.top_k = top_k
        context, results = self.retriever.retrieve_with_context(question)
        retrieval_time = time.time() - retrieval_start
        
        if verbose:
            print(f"\n[Retrieval] Found {len(results)} relevant chunks ({retrieval_time:.2f}s)")
            for r in results:
                print(f"  - {r['source_file']} (Score: {r['score']:.4f})")
        
        # Step 2: Generate response
        if verbose:
            print(f"\n[Generation] Generating response...")
        
        response_data = self.generator.generate_response(question, context)
        
        # Compile results
        result = {
            'query': question,
            'response': response_data['response'],
            'retrieved_chunks': results,
            'context': context,
            'retrieval_time': retrieval_time,
            'generation_time': response_data['generation_time'],
            'total_time': retrieval_time + response_data['generation_time'],
            'tokens_generated': response_data['tokens_generated']
        }
        
        if verbose:
            print(f"\n[Response]")
            print(result['response'])
            print(f"\n[Performance]")
            print(f"  Retrieval: {result['retrieval_time']:.2f}s")
            print(f"  Generation: {result['generation_time']:.2f}s")
            print(f"  Total: {result['total_time']:.2f}s")
            print(f"  Tokens: {result['tokens_generated']}")
        
        return result
    
    def interactive_mode(self):
        """
        Run interactive query loop
        """
        print("\n" + "="*60)
        print("Interactive Mode - Sanskrit RAG System")
        print("="*60)
        print("Type your questions in Sanskrit or transliterated text")
        print("Type 'exit' or 'quit' to stop")
        print("="*60 + "\n")
        
        while True:
            try:
                question = input("\nYour question: ").strip()
                
                if question.lower() in ['exit', 'quit', 'q']:
                    print("\nExiting... Thank you!")
                    break
                
                if not question:
                    continue
                
                self.query(question, verbose=True)
                
            except KeyboardInterrupt:
                print("\n\nExiting... Thank you!")
                break
            except Exception as e:
                print(f"\nError: {e}")
                print("Please try another question.")

def main():
    """
    Main entry point
    """
    parser = argparse.ArgumentParser(description="Sanskrit RAG System")
    parser.add_argument("--data-dir", type=str, default="./data/sanskrit_docs",
                       help="Directory containing Sanskrit documents")
    parser.add_argument("--model-path", type=str, default=None,
                       help="Path to LLM model file (GGUF format)")
    parser.add_argument("--rebuild-index", action="store_true",
                       help="Rebuild index from scratch")
    parser.add_argument("--query", type=str, default=None,
                       help="Single query to process")
    parser.add_argument("--interactive", action="store_true",
                       help="Run in interactive mode")
    
    args = parser.parse_args()
    
    # Create RAG system
    rag = SanskritRAGSystem(
        data_dir=args.data_dir,
        model_path=args.model_path,
        rebuild_index=args.rebuild_index
    )
    
    # Process query or run interactive mode
    if args.query:
        rag.query(args.query, verbose=True)
    elif args.interactive:
        rag.interactive_mode()
    else:
        # Default: run interactive mode
        rag.interactive_mode()

if __name__ == "__main__":
    main()