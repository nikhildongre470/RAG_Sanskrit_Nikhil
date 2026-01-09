"""
Generator for Sanskrit RAG System
Generates responses using CPU-based LLM (llama-cpp-python)
"""

from typing import Optional
import time

try:
    from llama_cpp import Llama
    LLAMA_AVAILABLE = True
except ImportError:
    LLAMA_AVAILABLE = False
    print("Warning: llama-cpp-python not installed. Install with: pip install llama-cpp-python")

class SanskritGenerator:
    """
    Generates responses using a local CPU-based LLM
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize generator with LLM
        
        Args:
            model_path: Path to GGUF model file (e.g., llama-2-7b.Q4_K_M.gguf)
                       Download from HuggingFace: TheBloke repositories
        """
        self.model_path = model_path
        self.llm = None
        
        if model_path and LLAMA_AVAILABLE:
            print(f"Loading model: {model_path}")
            print("This may take a few minutes...")
            
            # Load model with CPU-optimized settings
            self.llm = Llama(
                model_path=model_path,
                n_ctx=2048,  # Context window
                n_threads=4,  # CPU threads
                n_gpu_layers=0,  # Force CPU only
                verbose=False
            )
            print("Model loaded successfully!")
        elif not LLAMA_AVAILABLE:
            print("Using fallback generator (template-based)")
    
    def create_prompt(self, query: str, context: str) -> str:
        """
        Create prompt for the LLM
        
        Args:
            query: User query
            context: Retrieved context from documents
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""You are a helpful assistant specializing in Sanskrit texts. Answer the question based on the provided context.

Context:
{context}

Question: {query}

Answer: Provide a clear and concise answer based on the context above. If the context doesn't contain relevant information, say so."""
        
        return prompt
    
    def generate_response(self, query: str, context: str, 
                         max_tokens: int = 256, 
                         temperature: float = 0.7) -> dict:
        """
        Generate response using LLM
        
        Args:
            query: User query
            context: Retrieved context
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Dictionary with response and metadata
        """
        prompt = self.create_prompt(query, context)
        
        start_time = time.time()
        
        if self.llm:
            # Generate using llama.cpp
            output = self.llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["Question:", "\n\n\n"],
                echo=False
            )
            
            response_text = output['choices'][0]['text'].strip()
            tokens_generated = output['usage']['completion_tokens']
            
        else:
            # Fallback: Simple template-based response
            response_text = self._fallback_generate(query, context)
            tokens_generated = len(response_text.split())
        
        generation_time = time.time() - start_time
        
        return {
            'response': response_text,
            'generation_time': generation_time,
            'tokens_generated': tokens_generated,
            'query': query
        }
    
    def _fallback_generate(self, query: str, context: str) -> str:
        """
        Fallback generator when LLM is not available
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Simple template response
        """
        # Extract first 300 characters from context
        summary = context[:300] + "..." if len(context) > 300 else context
        
        return f"Based on the Sanskrit documents, here is relevant information:\n\n{summary}\n\nNote: For detailed generation, please configure an LLM model."

# Example usage
if __name__ == "__main__":
    from indexer import SanskritIndexer
    from retriever import SanskritRetriever
    
    # Load index and create retriever
    indexer = SanskritIndexer()
    indexer.load_index()
    retriever = SanskritRetriever(indexer, top_k=3)
    
    # Create generator (without model for demo)
    # To use actual LLM: generator = SanskritGenerator(model_path="path/to/model.gguf")
    generator = SanskritGenerator()
    
    # Test query
    query = "धर्म के बारे में बताओ"
    context, results = retriever.retrieve_with_context(query)
    
    # Generate response
    result = generator.generate_response(query, context)
    
    print(f"Query: {query}\n")
    print(f"Response: {result['response']}\n")
    print(f"Generation time: {result['generation_time']:.2f}s")
    print(f"Tokens generated: {result['tokens_generated']}")