"""Document retrieval using vector similarity."""

from typing import List, Tuple


class Retriever:
    """Retrieves relevant documents based on query."""

    def __init__(self, embedder):
        """
        Initialize retriever.

        Args:
            embedder: Embedder instance for generating embeddings
        """
        self.embedder = embedder
        self.documents = []
        self.embeddings = []

    def index_documents(self, documents: List[str]):
        """
        Index documents for retrieval.

        Args:
            documents: List of document chunks to index
        """
        self.documents = documents
        self.embeddings = self.embedder.embed_batch(documents)

    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Cosine similarity score
        """
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        return dot_product

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Retrieve top-k most relevant documents.

        Args:
            query: Query text
            top_k: Number of documents to retrieve

        Returns:
            List of (document, score) tuples
        """
        if not self.documents:
            return []

        query_embedding = self.embedder.embed_text(query)

        # Calculate similarities
        similarities = []
        for doc, doc_embedding in zip(self.documents, self.embeddings):
            similarity = self.cosine_similarity(query_embedding, doc_embedding)
            similarities.append((doc, similarity))

        # Sort by similarity and return top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
