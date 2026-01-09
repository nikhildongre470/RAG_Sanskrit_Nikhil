# Sanskrit Document RAG System

A Retrieval-Augmented Generation (RAG) system for answering queries based on Sanskrit documents using **CPU-only inference**.

## 📋 Overview

This system implements an end-to-end RAG pipeline that:
- Loads Sanskrit documents (.txt, .pdf)
- Preprocesses and chunks text efficiently
- Creates vector embeddings for semantic search
- Retrieves relevant context based on queries
- Generates coherent responses using a CPU-based LLM

## 🏗️ System Architecture

```
User Query
    ↓
[Retriever] → Searches vector index
    ↓
[Retrieved Context] → Top-K relevant chunks
    ↓
[Generator] → LLM generates response
    ↓
Final Answer
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- At least 8GB RAM
- CPU with 4+ cores recommended

### Setup Steps

1. **Clone the repository**
```bash
cd RAG_Sanskrit_<YourName>
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r code/requirements.txt
```

4. **Download LLM model (optional but recommended)**

For CPU inference, download a quantized GGUF model:
```bash
# Example: Download a small model (2-3GB)
# Visit: https://huggingface.co/TheBloke
# Download: llama-2-7b-chat.Q4_K_M.gguf or similar
# Place in: ./models/
```

Recommended models:
- `llama-2-7b-chat.Q4_K_M.gguf` (4GB)
- `mistral-7b-instruct-v0.1.Q4_K_M.gguf` (4GB)

## 📁 Project Structure

```
RAG_Sanskrit_<YourName>/
├── code/
│   ├── 1_document_loader.py      # Document loading
│   ├── 2_preprocessor.py         # Text preprocessing
│   ├── 3_indexer.py              # Vector indexing
│   ├── 4_retriever.py            # Context retrieval
│   ├── 5_generator.py            # Response generation
│   ├── 6_main_rag.py            # Main pipeline
│   ├── requirements.txt          # Dependencies
│   └── config.yaml               # Configuration
├── data/
│   └── sanskrit_docs/            # Your Sanskrit documents
├── report/
│   └── technical_report.pdf      # Final report
└── README.md
```

## 💻 Usage

### 1. Add Sanskrit Documents

Place your Sanskrit documents in `./data/sanskrit_docs/`:
```bash
mkdir -p data/sanskrit_docs
# Add your .txt or .pdf files
```

### 2. Build the Index

First time setup (builds vector index):
```bash
cd code
python 6_main_rag.py --rebuild-index --interactive
```

### 3. Interactive Mode

After index is built:
```bash
python 6_main_rag.py --interactive
```

With LLM model:
```bash
python 6_main_rag.py --model-path ../models/llama-2-7b-chat.Q4_K_M.gguf --interactive
```

### 4. Single Query

```bash
python 6_main_rag.py --query "धर्म क्या है?"
```

### 5. Command Line Options

```bash
python 6_main_rag.py --help

Options:
  --data-dir        Directory with Sanskrit documents
  --model-path      Path to GGUF model file
  --rebuild-index   Rebuild index from scratch
  --query          Single query to process
  --interactive    Run in interactive mode
```

## 🔧 Configuration

Edit `config.yaml` to customize:

- **Chunk size**: Adjust text chunking (default: 500 chars)
- **Top-K retrieval**: Number of chunks to retrieve (default: 3)
- **Model settings**: Temperature, max tokens, etc.

## 📊 Performance Metrics

The system tracks:
- **Retrieval time**: Time to find relevant chunks
- **Generation time**: Time to generate response
- **Total latency**: End-to-end query time
- **Tokens generated**: Number of tokens in response

Example output:
```
[Performance]
  Retrieval: 0.23s
  Generation: 3.45s
  Total: 3.68s
  Tokens: 127
```

## 🧪 Testing Individual Components

Test each component separately:

```bash
# Test document loader
python 1_document_loader.py

# Test preprocessor
python 2_preprocessor.py

# Test indexer
python 3_indexer.py

# Test retriever
python 4_retriever.py

# Test generator
python 5_generator.py
```

## 📝 Example Queries

Try these sample queries (in Sanskrit or transliterated):

- `धर्म क्या है?` (What is dharma?)
- `वेदों में क्या लिखा है?` (What is written in the Vedas?)
- `योग का अर्थ बताओ` (Explain the meaning of yoga)

## 🛠️ Troubleshooting

### Issue: "No documents found"
- Ensure documents are in `./data/sanskrit_docs/`
- Check file extensions (.txt or .pdf)

### Issue: "Model loading failed"
- Verify model path is correct
- Ensure sufficient RAM (8GB+ recommended)
- Use quantized models (Q4_K_M format)

### Issue: "Slow performance"
- Reduce `top_k` in retrieval
- Use smaller chunk sizes
- Reduce `max_tokens` in generation
- Use more quantized models (Q4 instead of Q8)

## 📚 Technical Details

### Embedding Model
- **Model**: `paraphrase-multilingual-MiniLM-L12-v2`
- **Dimension**: 384
- **Languages**: Supports Sanskrit (multilingual)

### Vector Index
- **Library**: FAISS (CPU-optimized)
- **Index type**: IndexFlatL2
- **Similarity**: L2 distance

### LLM
- **Format**: GGUF (quantized)
- **Inference**: llama-cpp-python
- **Device**: CPU only

## 📖 References

- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)

## 🤝 Contributing

For issues or improvements, please contact the project maintainer.

## 📄 License

This project is for educational purposes as part of an internship assignment.

---

**Author**: Nikhil Dongre
**Date**: January 2026  
**Contact**: nikhildongre470@gmail.com
