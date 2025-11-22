"""Tests for the RAG factory module."""

import os
import tempfile
import pytest
from rag_engine.rag_factory import create_rag_engine, RAGMode, RAGEngine
from rag_engine.vector_rag import VectorRAG
from rag_engine.graph_rag import GraphRAG


@pytest.fixture
def temp_docs_dir():
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


def test_rag_mode_enum():
    """Test RAGMode enum values."""
    assert RAGMode.VECTOR == "vector"
    assert RAGMode.GRAPH == "graph"


def test_create_vector_rag_explicit(temp_docs_dir, monkeypatch):
    """Test creating vector RAG with explicit mode."""
    # Clear environment variable
    monkeypatch.delenv("CONTRACT_RAG_MODE", raising=False)

    rag = create_rag_engine(
        mode="vector",
        documents_path=temp_docs_dir
    )

    assert isinstance(rag, VectorRAG)


def test_create_vector_rag_from_env(temp_docs_dir, monkeypatch):
    """Test creating vector RAG from environment variable."""
    monkeypatch.setenv("CONTRACT_RAG_MODE", "vector")

    rag = create_rag_engine(documents_path=temp_docs_dir)

    assert isinstance(rag, VectorRAG)


def test_create_vector_rag_default(temp_docs_dir, monkeypatch):
    """Test that vector RAG is the default mode."""
    monkeypatch.delenv("CONTRACT_RAG_MODE", raising=False)

    rag = create_rag_engine(documents_path=temp_docs_dir)

    assert isinstance(rag, VectorRAG)


def test_invalid_mode_raises_error(temp_docs_dir):
    """Test that invalid mode raises ValueError."""
    with pytest.raises(ValueError, match="Invalid RAG mode"):
        create_rag_engine(
            mode="invalid_mode",
            documents_path=temp_docs_dir
        )


def test_graph_rag_requires_llm(temp_docs_dir, monkeypatch):
    """Test that graph RAG requires LLM configuration."""
    # Clear LLM environment variables
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Graph RAG mode requires LLM"):
        create_rag_engine(
            mode="graph",
            documents_path=temp_docs_dir
        )


def test_rag_engine_wrapper_vector(temp_docs_dir, monkeypatch):
    """Test RAGEngine wrapper with vector mode."""
    monkeypatch.setenv("CONTRACT_RAG_MODE", "vector")

    engine = RAGEngine(documents_path=temp_docs_dir)

    assert isinstance(engine.engine, VectorRAG)
    assert engine.mode == "vector"


def test_rag_engine_context_manager(temp_docs_dir, monkeypatch):
    """Test RAGEngine as context manager."""
    monkeypatch.setenv("CONTRACT_RAG_MODE", "vector")

    with RAGEngine(documents_path=temp_docs_dir) as engine:
        assert isinstance(engine.engine, VectorRAG)

    # Context manager should close the engine


def test_rag_engine_repr(temp_docs_dir, monkeypatch):
    """Test RAGEngine string representation."""
    monkeypatch.setenv("CONTRACT_RAG_MODE", "vector")

    engine = RAGEngine(documents_path=temp_docs_dir)
    repr_str = repr(engine)

    assert "RAGEngine" in repr_str
    assert "vector" in repr_str
    assert "VectorRAG" in repr_str


def test_case_insensitive_mode(temp_docs_dir):
    """Test that mode is case-insensitive."""
    rag1 = create_rag_engine(mode="VECTOR", documents_path=temp_docs_dir)
    rag2 = create_rag_engine(mode="Vector", documents_path=temp_docs_dir)
    rag3 = create_rag_engine(mode="vector", documents_path=temp_docs_dir)

    assert isinstance(rag1, VectorRAG)
    assert isinstance(rag2, VectorRAG)
    assert isinstance(rag3, VectorRAG)
