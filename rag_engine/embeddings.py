"""
Embedding wrapper using sentence-transformers with all-mpnet-base-v2.
"""

from typing import List, Union, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain.embeddings.base import Embeddings


class MPNetEmbeddings(Embeddings):
    """
    Embeddings using the all-mpnet-base-v2 model from sentence-transformers.
    This model is one of the best performing general-purpose sentence embedding models.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: Optional[str] = None,
        normalize_embeddings: bool = True,
        **kwargs
    ):
        """
        Initialize the MPNet embeddings.

        Args:
            model_name: Name of the sentence-transformers model to use
            device: Device to use for computation ('cuda', 'cpu', or None for auto)
            normalize_embeddings: Whether to normalize embeddings to unit length
            **kwargs: Additional arguments for SentenceTransformer
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.model = SentenceTransformer(model_name, device=device, **kwargs)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents.

        Args:
            texts: List of documents to embed

        Returns:
            List of embeddings, one for each document
        """
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text.

        Args:
            text: Query text to embed

        Returns:
            Embedding for the query
        """
        embedding = self.model.encode(
            [text],
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return embedding[0].tolist()

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Embed a large batch of texts with progress tracking.

        Args:
            texts: List of texts to embed
            batch_size: Batch size for encoding
            show_progress: Whether to show progress bar

        Returns:
            Array of embeddings
        """
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize_embeddings,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings

    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        return self.model.get_sentence_embedding_dimension()

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Asynchronously embed a list of documents.
        Note: This is a wrapper around the synchronous method for compatibility.

        Args:
            texts: List of documents to embed

        Returns:
            List of embeddings
        """
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> List[float]:
        """
        Asynchronously embed a query.
        Note: This is a wrapper around the synchronous method for compatibility.

        Args:
            text: Query text to embed

        Returns:
            Embedding for the query
        """
        return self.embed_query(text)


class Neo4jEmbeddingAdapter:
    """
    Adapter to make MPNetEmbeddings compatible with Neo4j GraphRAG.
    Neo4j GraphRAG expects specific method signatures.
    """

    def __init__(self, embeddings: Optional[MPNetEmbeddings] = None):
        """
        Initialize the Neo4j embedding adapter.

        Args:
            embeddings: MPNetEmbeddings instance (creates new one if None)
        """
        self.embeddings = embeddings or MPNetEmbeddings()

    def embed_query(self, text: str) -> List[float]:
        """Embed a query for Neo4j."""
        return self.embeddings.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for Neo4j."""
        return self.embeddings.embed_documents(texts)

    def __call__(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """
        Allow the adapter to be called directly.
        Handles both single strings and lists of strings.
        """
        if isinstance(text, str):
            return self.embed_query(text)
        else:
            return self.embed_documents(text)
