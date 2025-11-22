"""
Factory for creating RAG engines based on configuration.
Supports both vector and graph-based RAG modes.
"""

import os
from typing import Optional, Union
from enum import Enum

from .vector_rag import VectorRAG
from .graph_rag import GraphRAG
from .embeddings import MPNetEmbeddings
from .llm_adapter import LLMAdapter


class RAGMode(str, Enum):
    """RAG engine modes."""
    VECTOR = "vector"
    GRAPH = "graph"


def create_rag_engine(
    mode: Optional[str] = None,
    documents_path: Optional[str] = None,
    llm_api_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model_name: Optional[str] = None,
    **kwargs
) -> Union[VectorRAG, GraphRAG]:
    """
    Factory function to create a RAG engine based on the specified mode.

    The mode is determined by (in order of priority):
    1. The 'mode' parameter
    2. The CONTRACT_RAG_MODE environment variable
    3. Defaults to 'vector' if neither is set

    Args:
        mode: RAG mode ('vector' or 'graph')
        documents_path: Path to documents directory
        llm_api_url: LLM API endpoint URL
        llm_api_key: LLM API key
        llm_model_name: LLM model name
        **kwargs: Additional configuration options for the RAG engine

    Returns:
        Either a VectorRAG or GraphRAG instance

    Raises:
        ValueError: If an invalid mode is specified

    Examples:
        >>> # Create a vector RAG engine
        >>> rag = create_rag_engine(mode="vector", documents_path="./docs")

        >>> # Create a graph RAG engine (using env var CONTRACT_RAG_MODE=graph)
        >>> rag = create_rag_engine(documents_path="./docs")

        >>> # With LLM configuration
        >>> rag = create_rag_engine(
        ...     mode="graph",
        ...     documents_path="./docs",
        ...     llm_api_url="https://api.example.com/v1/chat",
        ...     llm_api_key="your-key"
        ... )
    """
    # Determine mode
    rag_mode = mode or os.getenv("CONTRACT_RAG_MODE", "vector")
    rag_mode = rag_mode.lower().strip()

    if rag_mode not in [RAGMode.VECTOR, RAGMode.GRAPH]:
        raise ValueError(
            f"Invalid RAG mode: {rag_mode}. Must be 'vector' or 'graph'. "
            f"Set via 'mode' parameter or CONTRACT_RAG_MODE environment variable."
        )

    # Get documents path
    docs_path = documents_path or os.getenv("DOCUMENTS_PATH", "./documents")

    # Initialize shared components
    embeddings = MPNetEmbeddings()

    # Initialize LLM if credentials are provided
    llm = None
    if llm_api_url or os.getenv("LLM_API_URL"):
        try:
            llm = LLMAdapter(
                api_url=llm_api_url,
                api_key=llm_api_key,
                model_name=llm_model_name
            )
        except ValueError as e:
            print(f"Warning: Could not initialize LLM: {e}")
            print("RAG engine will work in retrieval-only mode.")

    # Create appropriate RAG engine
    if rag_mode == RAGMode.VECTOR:
        print(f"Creating Vector RAG engine with documents from: {docs_path}")
        return VectorRAG(
            documents_path=docs_path,
            embeddings=embeddings,
            llm=llm,
            **kwargs
        )
    else:  # RAGMode.GRAPH
        print(f"Creating Graph RAG engine with documents from: {docs_path}")

        # Graph RAG requires LLM for entity extraction
        if llm is None:
            raise ValueError(
                "Graph RAG mode requires LLM configuration. "
                "Please set LLM_API_URL and LLM_API_KEY environment variables or pass them as parameters."
            )

        return GraphRAG(
            documents_path=docs_path,
            embeddings=embeddings,
            llm=llm,
            **kwargs
        )


class RAGEngine:
    """
    Unified RAG engine interface that wraps both VectorRAG and GraphRAG.
    Provides a consistent API regardless of the underlying implementation.
    """

    def __init__(
        self,
        mode: Optional[str] = None,
        documents_path: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the RAG engine.

        Args:
            mode: RAG mode ('vector' or 'graph')
            documents_path: Path to documents directory
            **kwargs: Additional configuration options
        """
        self.engine = create_rag_engine(
            mode=mode,
            documents_path=documents_path,
            **kwargs
        )
        self.mode = mode or os.getenv("CONTRACT_RAG_MODE", "vector")

    def index_documents(self, **kwargs) -> None:
        """Index documents into the RAG engine."""
        self.engine.index_documents(**kwargs)

    def add_documents(self, documents, **kwargs) -> None:
        """Add new documents to the RAG engine."""
        self.engine.add_documents(documents, **kwargs)

    def retrieve(self, query: str, **kwargs):
        """Retrieve relevant information for a query."""
        return self.engine.retrieve(query, **kwargs)

    def query(self, query: str, **kwargs):
        """Query the RAG engine without LLM generation."""
        return self.engine.query(query, **kwargs)

    def generate(self, query: str, **kwargs):
        """Generate a response using RAG (retrieve + generate)."""
        return self.engine.generate(query, **kwargs)

    async def agenerate(self, query: str, **kwargs):
        """Asynchronously generate a response using RAG."""
        return await self.engine.agenerate(query, **kwargs)

    def close(self) -> None:
        """Close connections and cleanup resources."""
        if hasattr(self.engine, 'close'):
            self.engine.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __repr__(self) -> str:
        """String representation."""
        return f"RAGEngine(mode={self.mode}, engine={type(self.engine).__name__})"
