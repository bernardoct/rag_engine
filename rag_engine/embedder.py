"""Embedding generation for text."""

from typing import List
import hashlib


class Embedder:
    """Generates embeddings for text chunks."""

    def __init__(self, embedding_dim: int = 384):
        """
        Initialize embedder.

        Args:
            embedding_dim: Dimension of embedding vectors
        """
        self.embedding_dim = embedding_dim

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        This is a simple hash-based embedding for demonstration.
        In production, use a proper embedding model.

        Args:
            text: Input text

        Returns:
            Embedding vector
        """
        # Simple deterministic embedding based on text hash
        hash_obj = hashlib.sha256(text.encode())
        hash_bytes = hash_obj.digest()

        # Convert to normalized vector
        embedding = []
        for i in range(self.embedding_dim):
            byte_idx = i % len(hash_bytes)
            value = (hash_bytes[byte_idx] / 255.0) * 2 - 1
            embedding.append(value)

        # Normalize
        magnitude = sum(x**2 for x in embedding) ** 0.5
        if magnitude > 0:
            embedding = [x / magnitude for x in embedding]

        return embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            List of embedding vectors
        """
        return [self.embed_text(text) for text in texts]
