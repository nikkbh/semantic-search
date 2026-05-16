# Semantic Search using LangChain, HuggingFace and VectorStore

Query documents using natural language by converting text to embeddings and finding semantically similar content.

## What It Does

Load a PDF, split it into chunks, convert text to vector embeddings, and search for answers based on semantic meaning rather than keyword matching.

Example: "How many distribution centers does Nike have outside of the US?" → finds relevant sections from the document.

## Tech Stack

- **LangChain** - Document processing & vector store orchestration
- **HuggingFace** - Sentence transformers for embeddings (`all-mpnet-base-v2`)
- **In-Memory Vector Store** - Stores and searches embeddings
- **PyPDFLoader** - Extracts text from PDFs

## Key Concepts

- **Embeddings**: Converting text into numerical vectors that capture semantic meaning
- **Chunking**: Breaking long documents into overlapping pieces for better retrieval
- **Similarity Search**: Finding vectors closest to the query vector in embedding space

## Architecture

```
PDF Document
    ↓
[PyPDFLoader]
    ↓
Split into Chunks (1000 tokens, 200 overlap)
    ↓
[HuggingFace Embeddings]
    ↓
Vector Representations
    ↓
[In-Memory Vector Store]
    ↓
Similarity Search
    ↓
Results with Scores
```

## Usage

```bash
python main.py
```

Modify the query string in `main.py` to search for different information in the document.

## Requirements

- Python 3.8+
- Dependencies in `requirements.txt`
- PDF file in project directory
