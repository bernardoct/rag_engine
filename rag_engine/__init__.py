"""
RAG Engine - A flexible RAG system supporting both vector and graph-based retrieval.
"""

from .rag_factory import create_rag_engine
from .llm_adapter import LLMAdapter
from .embeddings import MPNetEmbeddings

__version__ = "0.1.0"
__all__ = ["create_rag_engine", "LLMAdapter", "MPNetEmbeddings"]
