"""Tests for the embeddings module."""

import pytest
from rag_engine.embeddings import MPNetEmbeddings, Neo4jEmbeddingAdapter


def test_mpnet_embeddings_initialization():
    """Test that MPNetEmbeddings can be initialized."""
    embeddings = MPNetEmbeddings()
    assert embeddings is not None
    assert embeddings.model is not None


def test_embed_query():
    """Test embedding a single query."""
    embeddings = MPNetEmbeddings()
    query = "What is machine learning?"
    embedding = embeddings.embed_query(query)

    assert isinstance(embedding, list)
    assert len(embedding) == 768  # all-mpnet-base-v2 dimension
    assert all(isinstance(x, float) for x in embedding)


def test_embed_documents():
    """Test embedding multiple documents."""
    embeddings = MPNetEmbeddings()
    documents = [
        "Machine learning is a subset of AI.",
        "Deep learning uses neural networks.",
        "Natural language processing handles text."
    ]

    embeddings_list = embeddings.embed_documents(documents)

    assert isinstance(embeddings_list, list)
    assert len(embeddings_list) == 3
    assert all(len(emb) == 768 for emb in embeddings_list)


def test_embedding_dimension():
    """Test getting the embedding dimension."""
    embeddings = MPNetEmbeddings()
    dimension = embeddings.get_embedding_dimension()

    assert dimension == 768


def test_neo4j_embedding_adapter():
    """Test the Neo4j embedding adapter."""
    adapter = Neo4jEmbeddingAdapter()

    # Test single string
    result = adapter("What is RAG?")
    assert isinstance(result, list)
    assert len(result) == 768

    # Test list of strings
    result = adapter(["RAG combines retrieval and generation", "Embeddings capture semantics"])
    assert isinstance(result, list)
    assert len(result) == 2
    assert all(len(emb) == 768 for emb in result)


@pytest.mark.asyncio
async def test_async_embedding():
    """Test async embedding methods."""
    embeddings = MPNetEmbeddings()

    # Test async query
    query_embedding = await embeddings.aembed_query("Test query")
    assert isinstance(query_embedding, list)
    assert len(query_embedding) == 768

    # Test async documents
    doc_embeddings = await embeddings.aembed_documents(["Doc 1", "Doc 2"])
    assert isinstance(doc_embeddings, list)
    assert len(doc_embeddings) == 2
