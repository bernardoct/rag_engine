# RAG Engine

A flexible Retrieval Augmented Generation (RAG) system that supports both **Vector RAG** and **Graph RAG** modes using Neo4j. Built for document analysis and intelligent prompting with custom LLM APIs.

## Features

- 🔄 **Dual Mode Support**: Switch between Vector and Graph RAG using environment variables
- 📊 **Neo4j Graph RAG**: Build and query knowledge graphs for enhanced retrieval
- 🔍 **Vector Search**: Fast similarity search using FAISS
- 📝 **Markdown Support**: Process markdown files instead of PDFs
- 🤖 **Custom LLM API**: Use any LLM API endpoint (internal or external)
- 🎯 **Fixed Embeddings**: Uses `all-mpnet-base-v2` for consistent, high-quality embeddings
- 💾 **Persistent Storage**: Vector stores and Neo4j graphs persist across sessions

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd rag_engine

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment variables
cp .env.example .env
# Edit .env with your configuration
```

## Configuration

### Environment Variables

Create a `.env` file with the following variables:

```bash
# RAG Mode: "vector" or "graph"
CONTRACT_RAG_MODE=vector

# Neo4j Configuration (required for graph mode)
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

# Custom LLM API Configuration
LLM_API_URL=https://your-api.com/v1/chat/completions
LLM_API_KEY=your_api_key
LLM_MODEL_NAME=your-model-name

# Document Configuration
DOCUMENTS_PATH=./documents
CHUNK_SIZE=500
CHUNK_OVERLAP=50

# Vector Store Configuration
VECTOR_STORE_PATH=./vector_store
```

### Mode Selection

The RAG mode is determined by the `CONTRACT_RAG_MODE` environment variable:
- `CONTRACT_RAG_MODE=vector` → Use Vector RAG with FAISS
- `CONTRACT_RAG_MODE=graph` → Use Graph RAG with Neo4j

You can also override this in code:

```python
from rag_engine import create_rag_engine

# Use vector mode
rag = create_rag_engine(mode="vector", documents_path="./documents")

# Use graph mode
rag = create_rag_engine(mode="graph", documents_path="./documents")
```

## Quick Start

### 1. Vector RAG Example

```python
from rag_engine import create_rag_engine

# Create engine
rag = create_rag_engine(
    mode="vector",
    documents_path="./documents"
)

# Index documents
rag.index_documents(recursive=True)

# Query (retrieval only)
results = rag.query(
    query="What are the main topics?",
    k=5
)

# Generate response with LLM
response = rag.generate(
    query="Explain the key concepts",
    k=5
)
print(response['answer'])
```

### 2. Graph RAG Example

```python
from rag_engine import create_rag_engine

# Create engine (requires Neo4j and LLM)
rag = create_rag_engine(
    mode="graph",
    documents_path="./documents",
    entities=["Person", "Organization", "Technology"],
    relations=["WORKS_FOR", "USES", "RELATED_TO"]
)

# Index documents (builds knowledge graph)
rag.index_documents(recursive=True)

# Query knowledge graph
results = rag.query(
    query="What relationships exist?",
    k=5,
    return_graph=True
)

# Generate with graph context
response = rag.generate(
    query="How are the entities connected?",
    k=5
)
print(response['answer'])

# Clean up
rag.close()
```

### 3. Using the Unified Interface

```python
from rag_engine import RAGEngine

# Automatically uses mode from CONTRACT_RAG_MODE
with RAGEngine(documents_path="./documents") as rag:
    rag.index_documents(recursive=True)

    result = rag.generate(
        query="What is this about?",
        k=5
    )
    print(result['answer'])
```

## Architecture

### Components

1. **LLM Adapter** (`llm_adapter.py`)
   - Supports any OpenAI-compatible API
   - Handles retries and error handling
   - Both sync and async methods

2. **Embeddings** (`embeddings.py`)
   - Uses `sentence-transformers/all-mpnet-base-v2`
   - Compatible with both LangChain and Neo4j
   - High-quality semantic embeddings

3. **Document Loader** (`document_loader.py`)
   - Processes markdown files
   - Intelligent chunking with overlap
   - Metadata extraction

4. **Vector RAG** (`vector_rag.py`)
   - FAISS-based similarity search
   - Persistent vector storage
   - Fast retrieval

5. **Graph RAG** (`graph_rag.py`)
   - Neo4j knowledge graph construction
   - Entity and relationship extraction
   - Graph-based retrieval

6. **RAG Factory** (`rag_factory.py`)
   - Unified interface
   - Mode switching
   - Configuration management

## Advanced Usage

### Custom Entity and Relation Types

```python
rag = create_rag_engine(
    mode="graph",
    documents_path="./documents",
    entities=[
        "Person", "Company", "Product",
        "Technology", "Location", "Event"
    ],
    relations=[
        "WORKS_FOR", "LOCATED_IN", "PRODUCES",
        "USES", "ACQUIRED", "PARTNERS_WITH"
    ],
    patterns=[
        ("Person", "WORKS_FOR", "Company"),
        ("Company", "PRODUCES", "Product"),
        ("Company", "LOCATED_IN", "Location")
    ]
)
```

### Adding Documents Dynamically

```python
from langchain.schema import Document

# Create new documents
new_docs = [
    Document(
        page_content="Your content here",
        metadata={"source": "custom", "type": "note"}
    )
]

# Add to existing RAG system
rag.add_documents(new_docs)
```

### Async Generation

```python
import asyncio

async def main():
    rag = create_rag_engine(mode="vector", documents_path="./documents")
    rag.index_documents(recursive=True)

    response = await rag.agenerate(
        query="What are the main points?",
        k=5
    )
    print(response['answer'])

asyncio.run(main())
```

## Examples

See the `examples/` directory for detailed examples:

- `basic_usage.py` - Simple examples of both modes
- `vector_rag_example.py` - Detailed Vector RAG usage
- `graph_rag_example.py` - Detailed Graph RAG usage
- `switching_modes.py` - Mode switching demonstrations

Run examples:

```bash
python examples/basic_usage.py
python examples/vector_rag_example.py
python examples/graph_rag_example.py
```

## API Reference

### create_rag_engine()

```python
def create_rag_engine(
    mode: Optional[str] = None,
    documents_path: Optional[str] = None,
    llm_api_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model_name: Optional[str] = None,
    **kwargs
) -> Union[VectorRAG, GraphRAG]
```

### RAGEngine Methods

- `index_documents(**kwargs)` - Index documents into the RAG system
- `add_documents(documents, **kwargs)` - Add new documents
- `retrieve(query, k=5, **kwargs)` - Retrieve relevant documents
- `query(query, k=5, **kwargs)` - Query without LLM generation
- `generate(query, k=5, **kwargs)` - Generate response with LLM
- `agenerate(query, k=5, **kwargs)` - Async generation
- `close()` - Close connections and cleanup

## Requirements

- Python 3.8+
- Neo4j 5.x (for Graph RAG mode)
- See `requirements.txt` for full dependencies

## Testing

```bash
# Run tests
pytest tests/

# Run specific test
pytest tests/test_vector_rag.py
```

## Troubleshooting

### Vector RAG Issues

**Problem**: "No documents found"
- **Solution**: Ensure markdown files exist in `DOCUMENTS_PATH`

**Problem**: Vector store won't load
- **Solution**: Delete the vector store directory and re-index

### Graph RAG Issues

**Problem**: "Neo4j connection failed"
- **Solution**: Check Neo4j is running: `docker ps` or Neo4j Desktop

**Problem**: "LLM required for Graph RAG"
- **Solution**: Set `LLM_API_URL` and `LLM_API_KEY` environment variables

**Problem**: Entity extraction failing
- **Solution**: Check LLM API is responding correctly

## Performance Tips

1. **Vector RAG**:
   - Adjust `chunk_size` and `chunk_overlap` for your use case
   - Larger chunks = more context, smaller chunks = more precise
   - Use `force_reindex=False` to load existing vector stores

2. **Graph RAG**:
   - Start with fewer entity/relation types
   - Index smaller document sets first
   - Use specific entity patterns for better extraction
   - Monitor Neo4j memory usage

## License

See LICENSE file for details.

## References

This project uses:
- [Neo4j GraphRAG Python](https://neo4j.com/docs/neo4j-graphrag-python/current/) - For knowledge graph RAG
- [LangChain](https://python.langchain.com/) - For document processing
- [Sentence Transformers](https://www.sbert.net/) - For embeddings
- [FAISS](https://github.com/facebookresearch/faiss) - For vector search

## Contributing

Contributions welcome! Please open an issue or PR.