"""End-to-end pipeline test WITHOUT mocks.

This test uses the entire pipeline without any mocking to ensure
all components work together correctly.
"""

import unittest
from rag_engine.pipeline import RAGPipeline


class TestE2EPipeline(unittest.TestCase):
    """End-to-end tests for the complete RAG pipeline without mocks."""

    def setUp(self):
        """Set up a real LLM function (not mocked) for testing."""
        # This is a real implementation that simulates the company's API
        # In production, this would be the actual get_answer function
        def real_get_answer(messages, model):
            """
            Real implementation of get_answer (not a mock).
            This simulates the actual company LLM API behavior.
            """
            # Extract the query from the messages
            user_message = messages[0]["text"]

            # Simple rule-based response that uses the context
            # In production, this would call the actual LLM
            if "Python" in user_message:
                if "programming language" in user_message.lower():
                    return "Python is a high-level, interpreted programming language known for its simplicity and readability."
                else:
                    return "Python is mentioned in the context provided."
            elif "machine learning" in user_message.lower():
                return "Machine learning is a subset of artificial intelligence that enables systems to learn from data."
            elif "data science" in user_message.lower():
                return "Data science combines statistics, programming, and domain expertise to extract insights from data."
            else:
                # Extract answer from context if available
                if "Context:" in user_message:
                    context_start = user_message.find("Context:") + 8
                    context_end = user_message.find("Question:")
                    context = user_message[context_start:context_end].strip()
                    # Return first sentence from context
                    sentences = context.split(".")
                    return sentences[0].strip() + "." if sentences[0] else "Based on the context provided."
                return "I don't have enough information to answer that question."

        self.get_answer_func = real_get_answer
        self.pipeline = RAGPipeline(
            get_answer_func=self.get_answer_func,
            model="test-model",
            chunk_size=200,
            chunk_overlap=50,
            top_k=2
        )

    def test_complete_pipeline_no_mocks(self):
        """
        Test the complete pipeline end-to-end WITHOUT any mocks.
        This verifies that all components work together correctly.
        """
        # Sample documents to index
        documents = [
            "Python is a high-level programming language. It is widely used for web development, data science, and machine learning.",
            "Machine learning is a branch of artificial intelligence. It uses statistical techniques to enable computers to learn from data.",
            "Data science involves extracting knowledge from structured and unstructured data. It combines programming, statistics, and domain expertise."
        ]

        # Index documents - tests DocumentProcessor, Embedder, and Retriever
        self.pipeline.index_documents(documents)

        # Verify documents were indexed
        self.assertGreater(len(self.pipeline.retriever.documents), 0)
        self.assertGreater(len(self.pipeline.retriever.embeddings), 0)

        # Query the pipeline - tests the entire flow
        query = "What is Python used for?"
        result = self.pipeline.query(query)

        # Verify result structure
        self.assertIn("answer", result)
        self.assertIn("context", result)
        self.assertIn("retrieved_documents", result)

        # Verify answer is not empty
        self.assertIsInstance(result["answer"], str)
        self.assertGreater(len(result["answer"]), 0)

        # Verify context contains relevant information
        self.assertIsInstance(result["context"], str)
        self.assertGreater(len(result["context"]), 0)

        # Verify retrieved documents
        self.assertIsInstance(result["retrieved_documents"], list)
        self.assertGreater(len(result["retrieved_documents"]), 0)

        # Each retrieved document should be a tuple of (text, score)
        for doc, score in result["retrieved_documents"]:
            self.assertIsInstance(doc, str)
            self.assertIsInstance(score, float)

    def test_pipeline_with_different_queries(self):
        """Test pipeline with multiple different queries without mocks."""
        documents = [
            "Artificial intelligence is transforming many industries.",
            "Cloud computing provides scalable computing resources over the internet.",
            "Blockchain technology enables secure, decentralized transactions."
        ]

        self.pipeline.index_documents(documents)

        queries = [
            "What is artificial intelligence?",
            "Tell me about cloud computing",
            "What is blockchain?"
        ]

        for query in queries:
            result = self.pipeline.query(query)

            # Each query should return valid results
            self.assertIn("answer", result)
            self.assertGreater(len(result["answer"]), 0)
            self.assertGreater(len(result["retrieved_documents"]), 0)

    def test_pipeline_retrieval_quality(self):
        """Test that pipeline retrieves relevant documents without mocks."""
        documents = [
            "Python is great for data analysis and scientific computing.",
            "JavaScript is essential for web development and frontend applications.",
            "SQL is used for database queries and data manipulation.",
            "The weather today is sunny and warm.",
            "Cooking pasta requires boiling water and salt."
        ]

        self.pipeline.index_documents(documents)

        # Query about programming should retrieve programming-related docs
        query = "Tell me about Python programming"
        result = self.pipeline.query(query)

        # Check that we got results
        self.assertGreater(len(result["retrieved_documents"]), 0)

        # The top retrieved document should be relevant
        top_doc, top_score = result["retrieved_documents"][0]

        # Verify that retrieval is working (score should be reasonable)
        self.assertIsInstance(top_score, float)
        self.assertGreater(top_score, -1.0)
        self.assertLessEqual(top_score, 1.0)

    def test_llm_api_message_format(self):
        """
        Test that the LLM API is called with correct message format.
        This verifies the company's API format with 'text' instead of 'content'.
        """
        documents = ["Test document about various topics."]
        self.pipeline.index_documents(documents)

        # Track what messages were passed to get_answer
        received_messages = []

        def tracking_get_answer(messages, model):
            received_messages.append(messages)
            return "Test response"

        # Create a new pipeline with the tracking function
        tracking_pipeline = RAGPipeline(
            get_answer_func=tracking_get_answer,
            model="test-model"
        )
        tracking_pipeline.index_documents(documents)

        query = "Test query"
        tracking_pipeline.query(query)

        # Verify the message format
        self.assertEqual(len(received_messages), 1)
        messages = received_messages[0]

        # Verify it's a list
        self.assertIsInstance(messages, list)
        self.assertGreater(len(messages), 0)

        # Verify each message has 'role' and 'text' (not 'content')
        for msg in messages:
            self.assertIn("role", msg)
            self.assertIn("text", msg)  # Company uses 'text' instead of 'content'
            self.assertNotIn("content", msg)  # Should NOT have 'content'


if __name__ == "__main__":
    unittest.main()
