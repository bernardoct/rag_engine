# RAG Engine

A Retrieval-Augmented Generation (RAG) system that integrates with your company's LLM API.

## Features

- **Document Processing**: Automatic chunking of documents with configurable overlap
- **Vector Embedding**: Hash-based embedding system (easily replaceable with neural embeddings)
- **Similarity Search**: Cosine similarity-based document retrieval
- **LLM Integration**: Direct integration with company's `get_answer` API
- **Modular Design**: Easy to extend and customize

## Installation

```bash
pip install -e .
```

For development:
```bash
pip install -e ".[dev]"
```

## Usage

```python
from rag_engine import RAGPipeline

# Your company's LLM API function
def get_answer(messages, model):
    # Your API implementation here
    pass

# Initialize the pipeline
pipeline = RAGPipeline(
    get_answer_func=get_answer,
    model="your-model-name",
    chunk_size=500,
    top_k=3
)

# Index your documents
documents = [
    "Python is a programming language...",
    "Machine learning is...",
]
pipeline.index_documents(documents)

# Query the system
result = pipeline.query("What is Python?")
print(result["answer"])
```

## API Format

The system uses your company's LLM API format with `"text"` instead of `"content"`:

```python
messages = [
    {"role": "user", "text": "Your question here"},
    {"role": "assistant", "text": "Assistant response"}
]
```

## Testing

Run all tests:
```bash
pytest
```

Run with coverage:
```bash
pytest --cov=rag_engine
```

### Test Structure

- `tests/test_components.py`: Unit tests for individual components (uses mocks)
- `tests/test_e2e_pipeline.py`: **End-to-end tests WITHOUT mocks** - tests the complete pipeline

The end-to-end test (`test_e2e_pipeline.py`) is particularly important as it validates that all components work together correctly without any mocking.

## Architecture

```
rag_engine/
├── __init__.py
├── pipeline.py           # Main RAG pipeline
├── document_processor.py # Document chunking
├── embedder.py          # Embedding generation
├── retriever.py         # Document retrieval
└── llm_client.py        # LLM API integration
```

## License

See LICENSE file for details.
