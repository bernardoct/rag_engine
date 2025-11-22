"""Main RAG pipeline."""

from typing import List, Dict
from .document_processor import DocumentProcessor
from .embedder import Embedder
from .retriever import Retriever
from .llm_client import LLMClient


class RAGPipeline:
    """End-to-end RAG pipeline."""

    def __init__(
        self,
        get_answer_func,
        model: str = "default",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        embedding_dim: int = 384,
        top_k: int = 3
    ):
        """
        Initialize RAG pipeline.

        Args:
            get_answer_func: Company's get_answer function
            model: LLM model name
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks
            embedding_dim: Dimension of embeddings
            top_k: Number of documents to retrieve
        """
        self.document_processor = DocumentProcessor(chunk_size, chunk_overlap)
        self.embedder = Embedder(embedding_dim)
        self.retriever = Retriever(self.embedder)
        self.llm_client = LLMClient(get_answer_func, model)
        self.top_k = top_k

    def index_documents(self, documents: List[str]):
        """
        Process and index documents.

        Args:
            documents: List of document texts
        """
        chunks = self.document_processor.process_documents(documents)
        self.retriever.index_documents(chunks)

    def query(self, question: str) -> Dict[str, any]:
        """
        Query the RAG system.

        Args:
            question: User's question

        Returns:
            Dictionary with answer, context, and retrieved documents
        """
        # Retrieve relevant documents
        retrieved_docs = self.retriever.retrieve(question, top_k=self.top_k)

        # Combine context
        context = "\n\n".join([doc for doc, score in retrieved_docs])

        # Generate prompt and get answer
        messages = self.llm_client.create_rag_prompt(question, context)
        answer = self.llm_client.generate_response(messages)

        return {
            "answer": answer,
            "context": context,
            "retrieved_documents": retrieved_docs
        }
