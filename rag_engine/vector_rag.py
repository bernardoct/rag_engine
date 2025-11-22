"""
Vector-based RAG engine using FAISS for document retrieval.
"""

import os
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from langchain.vectorstores import FAISS
from langchain.schema import Document

from .embeddings import MPNetEmbeddings
from .document_loader import MarkdownLoader
from .llm_adapter import LLMAdapter


class VectorRAG:
    """
    Vector-based Retrieval Augmented Generation engine.
    Uses FAISS for efficient similarity search.
    """

    def __init__(
        self,
        documents_path: str,
        vector_store_path: Optional[str] = None,
        embeddings: Optional[MPNetEmbeddings] = None,
        llm: Optional[LLMAdapter] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ):
        """
        Initialize the Vector RAG engine.

        Args:
            documents_path: Path to directory containing markdown documents
            vector_store_path: Path to save/load the vector store
            embeddings: Embeddings model (uses MPNetEmbeddings if None)
            llm: LLM adapter for generation (optional)
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.documents_path = Path(documents_path)
        self.vector_store_path = Path(vector_store_path or os.getenv("VECTOR_STORE_PATH", "./vector_store"))
        self.embeddings = embeddings or MPNetEmbeddings()
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.document_loader = MarkdownLoader(
            documents_path=documents_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        self.vector_store: Optional[FAISS] = None
        self.documents: List[Document] = []

    def index_documents(
        self,
        file_pattern: str = "*.md",
        recursive: bool = True,
        force_reindex: bool = False
    ) -> None:
        """
        Index all markdown documents in the documents path.

        Args:
            file_pattern: Glob pattern for matching files
            recursive: Whether to search recursively
            force_reindex: Force re-indexing even if vector store exists
        """
        # Check if vector store already exists
        if not force_reindex and self._load_vector_store():
            print(f"Loaded existing vector store from {self.vector_store_path}")
            return

        print(f"Indexing documents from {self.documents_path}...")

        # Load and chunk documents
        self.documents = self.document_loader.load_and_chunk(
            file_pattern=file_pattern,
            recursive=recursive
        )

        if not self.documents:
            raise ValueError(f"No documents found to index in {self.documents_path}")

        print(f"Loaded {len(self.documents)} document chunks")

        # Create vector store
        self.vector_store = FAISS.from_documents(
            documents=self.documents,
            embedding=self.embeddings
        )

        # Save vector store
        self._save_vector_store()
        print(f"Vector store saved to {self.vector_store_path}")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Add new documents to the existing vector store.

        Args:
            documents: List of documents to add
        """
        if self.vector_store is None:
            # Create new vector store if it doesn't exist
            self.vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            self.documents = documents
        else:
            # Add to existing vector store
            self.vector_store.add_documents(documents)
            self.documents.extend(documents)

        # Save updated vector store
        self._save_vector_store()

    def retrieve(
        self,
        query: str,
        k: int = 5,
        score_threshold: Optional[float] = None
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Query string
            k: Number of documents to retrieve
            score_threshold: Minimum similarity score (optional)

        Returns:
            List of (document, score) tuples
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call index_documents() first.")

        # Perform similarity search with scores
        results = self.vector_store.similarity_search_with_score(query, k=k)

        # Filter by score threshold if provided
        if score_threshold is not None:
            results = [(doc, score) for doc, score in results if score >= score_threshold]

        return results

    def query(
        self,
        query: str,
        k: int = 5,
        return_context: bool = False
    ) -> Dict[str, Any]:
        """
        Query the RAG system without LLM generation.
        Returns the retrieved documents and their scores.

        Args:
            query: Query string
            k: Number of documents to retrieve
            return_context: Whether to return the full context string

        Returns:
            Dictionary with retrieved documents and metadata
        """
        results = self.retrieve(query, k=k)

        response = {
            "query": query,
            "num_results": len(results),
            "results": [
                {
                    "content": doc.page_content,
                    "score": float(score),
                    "metadata": doc.metadata
                }
                for doc, score in results
            ]
        }

        if return_context:
            context = self._format_context(results)
            response["context"] = context

        return response

    def generate(
        self,
        query: str,
        k: int = 5,
        system_prompt: Optional[str] = None,
        include_sources: bool = True,
        **llm_kwargs
    ) -> Dict[str, Any]:
        """
        Generate a response using RAG (retrieve + generate).

        Args:
            query: User query
            k: Number of documents to retrieve
            system_prompt: Custom system prompt (optional)
            include_sources: Whether to include source documents in response
            **llm_kwargs: Additional arguments for LLM generation

        Returns:
            Dictionary with generated response and metadata
        """
        if self.llm is None:
            raise ValueError("LLM not configured. Cannot generate responses.")

        # Retrieve relevant documents
        results = self.retrieve(query, k=k)

        # Format context
        context = self._format_context(results)

        # Create prompt
        if system_prompt is None:
            system_prompt = (
                "You are a helpful assistant. Use the provided context to answer the user's question. "
                "If the context doesn't contain relevant information, say so clearly."
            )

        prompt = f"""Context:
{context}

Question: {query}

Answer:"""

        # Generate response
        response_text = self.llm.generate_sync(
            prompt=prompt,
            system_prompt=system_prompt,
            **llm_kwargs
        )

        response = {
            "query": query,
            "answer": response_text,
            "num_sources": len(results)
        }

        if include_sources:
            response["sources"] = [
                {
                    "content": doc.page_content,
                    "score": float(score),
                    "metadata": doc.metadata
                }
                for doc, score in results
            ]

        return response

    async def agenerate(
        self,
        query: str,
        k: int = 5,
        system_prompt: Optional[str] = None,
        include_sources: bool = True,
        **llm_kwargs
    ) -> Dict[str, Any]:
        """
        Asynchronously generate a response using RAG.

        Args:
            query: User query
            k: Number of documents to retrieve
            system_prompt: Custom system prompt (optional)
            include_sources: Whether to include source documents in response
            **llm_kwargs: Additional arguments for LLM generation

        Returns:
            Dictionary with generated response and metadata
        """
        if self.llm is None:
            raise ValueError("LLM not configured. Cannot generate responses.")

        # Retrieve relevant documents
        results = self.retrieve(query, k=k)

        # Format context
        context = self._format_context(results)

        # Create prompt
        if system_prompt is None:
            system_prompt = (
                "You are a helpful assistant. Use the provided context to answer the user's question. "
                "If the context doesn't contain relevant information, say so clearly."
            )

        prompt = f"""Context:
{context}

Question: {query}

Answer:"""

        # Generate response asynchronously
        response_text = await self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            **llm_kwargs
        )

        response = {
            "query": query,
            "answer": response_text,
            "num_sources": len(results)
        }

        if include_sources:
            response["sources"] = [
                {
                    "content": doc.page_content,
                    "score": float(score),
                    "metadata": doc.metadata
                }
                for doc, score in results
            ]

        return response

    def _format_context(self, results: List[Tuple[Document, float]]) -> str:
        """Format retrieved documents into a context string."""
        context_parts = []
        for i, (doc, score) in enumerate(results, 1):
            source = doc.metadata.get("file_name", "Unknown")
            context_parts.append(f"[{i}] (Source: {source}, Score: {score:.3f})\n{doc.page_content}")

        return "\n\n".join(context_parts)

    def _save_vector_store(self) -> None:
        """Save the vector store to disk."""
        self.vector_store_path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss_path = self.vector_store_path / "faiss_index"
        self.vector_store.save_local(str(faiss_path))

        # Save documents metadata
        metadata_path = self.vector_store_path / "documents.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.documents, f)

    def _load_vector_store(self) -> bool:
        """
        Load the vector store from disk.

        Returns:
            True if loaded successfully, False otherwise
        """
        faiss_path = self.vector_store_path / "faiss_index"
        metadata_path = self.vector_store_path / "documents.pkl"

        if not faiss_path.exists() or not metadata_path.exists():
            return False

        try:
            # Load FAISS index
            self.vector_store = FAISS.load_local(
                str(faiss_path),
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True
            )

            # Load documents metadata
            with open(metadata_path, 'rb') as f:
                self.documents = pickle.load(f)

            return True
        except Exception as e:
            print(f"Failed to load vector store: {e}")
            return False

    def clear(self) -> None:
        """Clear the vector store and documents."""
        self.vector_store = None
        self.documents = []

        # Remove saved files
        if self.vector_store_path.exists():
            import shutil
            shutil.rmtree(self.vector_store_path)
