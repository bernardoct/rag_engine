"""Unit tests for individual components with mocks."""

import unittest
from unittest.mock import Mock, patch
from rag_engine.document_processor import DocumentProcessor
from rag_engine.embedder import Embedder
from rag_engine.retriever import Retriever
from rag_engine.llm_client import LLMClient


class TestDocumentProcessor(unittest.TestCase):
    """Test document processor."""

    def setUp(self):
        self.processor = DocumentProcessor(chunk_size=100, chunk_overlap=20)

    def test_chunk_text(self):
        """Test text chunking."""
        text = "a" * 250
        chunks = self.processor.chunk_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(len(chunks[0]), 100)

    def test_empty_text(self):
        """Test empty text handling."""
        chunks = self.processor.chunk_text("")
        self.assertEqual(chunks, [])

    def test_process_documents(self):
        """Test processing multiple documents."""
        documents = ["doc1" * 50, "doc2" * 50]
        chunks = self.processor.process_documents(documents)
        self.assertGreater(len(chunks), len(documents))


class TestEmbedder(unittest.TestCase):
    """Test embedder."""

    def setUp(self):
        self.embedder = Embedder(embedding_dim=384)

    def test_embed_text(self):
        """Test single text embedding."""
        text = "test document"
        embedding = self.embedder.embed_text(text)
        self.assertEqual(len(embedding), 384)

    def test_embed_deterministic(self):
        """Test that embeddings are deterministic."""
        text = "test document"
        embedding1 = self.embedder.embed_text(text)
        embedding2 = self.embedder.embed_text(text)
        self.assertEqual(embedding1, embedding2)

    def test_embed_batch(self):
        """Test batch embedding."""
        texts = ["doc1", "doc2", "doc3"]
        embeddings = self.embedder.embed_batch(texts)
        self.assertEqual(len(embeddings), 3)
        self.assertEqual(len(embeddings[0]), 384)


class TestRetriever(unittest.TestCase):
    """Test retriever."""

    def setUp(self):
        self.embedder = Embedder(embedding_dim=384)
        self.retriever = Retriever(self.embedder)

    def test_index_documents(self):
        """Test document indexing."""
        documents = ["doc1", "doc2", "doc3"]
        self.retriever.index_documents(documents)
        self.assertEqual(len(self.retriever.documents), 3)
        self.assertEqual(len(self.retriever.embeddings), 3)

    def test_retrieve(self):
        """Test document retrieval."""
        documents = ["Python programming", "Java programming", "Cooking recipes"]
        self.retriever.index_documents(documents)
        results = self.retriever.retrieve("Python code", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0], tuple)

    def test_retrieve_empty(self):
        """Test retrieval with no indexed documents."""
        results = self.retriever.retrieve("test query")
        self.assertEqual(results, [])


class TestLLMClient(unittest.TestCase):
    """Test LLM client."""

    def setUp(self):
        self.mock_get_answer = Mock(return_value="Mocked response")
        self.client = LLMClient(self.mock_get_answer, model="test-model")

    def test_generate_response(self):
        """Test response generation with mock."""
        messages = [{"role": "user", "text": "test query"}]
        response = self.client.generate_response(messages)
        self.assertEqual(response, "Mocked response")
        self.mock_get_answer.assert_called_once_with(messages=messages, model="test-model")

    def test_create_rag_prompt(self):
        """Test RAG prompt creation."""
        query = "What is Python?"
        context = "Python is a programming language."
        messages = self.client.create_rag_prompt(query, context)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertIn("text", messages[0])
        self.assertIn(query, messages[0]["text"])
        self.assertIn(context, messages[0]["text"])


if __name__ == "__main__":
    unittest.main()
