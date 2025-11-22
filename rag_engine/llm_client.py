"""LLM client using company's API."""

from typing import List, Dict


class LLMClient:
    """Client for interacting with the company's LLM API."""

    def __init__(self, get_answer_func, model: str = "default"):
        """
        Initialize LLM client.

        Args:
            get_answer_func: The company's get_answer function
            model: Model name to use
        """
        self.get_answer = get_answer_func
        self.model = model

    def generate_response(self, messages: List[Dict[str, str]]) -> str:
        """
        Generate a response using the LLM.

        Args:
            messages: List of messages in format [{"role": "user/assistant", "text": "..."}]

        Returns:
            Generated response text
        """
        response = self.get_answer(messages=messages, model=self.model)
        return response

    def create_rag_prompt(self, query: str, context: str) -> List[Dict[str, str]]:
        """
        Create a RAG prompt with context and query.

        Args:
            query: User's query
            context: Retrieved context

        Returns:
            Messages formatted for the LLM API
        """
        prompt = f"""You are a helpful assistant. Answer the question based on the context provided.

Context:
{context}

Question: {query}

Answer:"""

        return [{"role": "user", "text": prompt}]
