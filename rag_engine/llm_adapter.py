"""
LLM Adapter for custom API endpoints.
Supports any LLM API that follows OpenAI-like chat completion format.
"""

import os
from typing import List, Dict, Any, Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    """Configuration for the LLM API."""
    api_url: str = Field(..., description="The base URL for the LLM API")
    api_key: str = Field(..., description="API key for authentication")
    model_name: str = Field(..., description="Model name to use")
    timeout: int = Field(default=120, description="Request timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum number of retries")
    temperature: float = Field(default=0.7, description="Temperature for generation")
    max_tokens: Optional[int] = Field(default=None, description="Maximum tokens to generate")


class LLMAdapter:
    """
    Adapter for custom LLM APIs.
    Provides a unified interface for interacting with any LLM API endpoint.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the LLM adapter.

        Args:
            api_url: LLM API endpoint URL (defaults to LLM_API_URL env var)
            api_key: API key for authentication (defaults to LLM_API_KEY env var)
            model_name: Model name to use (defaults to LLM_MODEL_NAME env var)
            **kwargs: Additional configuration options
        """
        self.config = LLMConfig(
            api_url=api_url or os.getenv("LLM_API_URL", ""),
            api_key=api_key or os.getenv("LLM_API_KEY", ""),
            model_name=model_name or os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo"),
            **kwargs
        )

        if not self.config.api_url:
            raise ValueError("LLM_API_URL must be set either via parameter or environment variable")
        if not self.config.api_key:
            raise ValueError("LLM_API_KEY must be set either via parameter or environment variable")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    async def _make_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make an HTTP request to the LLM API with retries."""
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        }

        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            response = await client.post(
                self.config.api_url,
                json=payload,
                headers=headers
            )
            response.raise_for_status()
            return response.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10)
    )
    def _make_request_sync(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make a synchronous HTTP request to the LLM API with retries."""
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json"
        }

        with httpx.Client(timeout=self.config.timeout) as client:
            response = client.post(
                self.config.api_url,
                json=payload,
                headers=headers
            )
            response.raise_for_status()
            return response.json()

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a response from the LLM asynchronously.

        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            temperature: Override default temperature
            max_tokens: Override default max tokens
            **kwargs: Additional parameters to pass to the API

        Returns:
            The generated text response
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature or self.config.temperature,
            **kwargs
        }

        if max_tokens or self.config.max_tokens:
            payload["max_tokens"] = max_tokens or self.config.max_tokens

        response = await self._make_request(payload)
        return self._extract_content(response)

    def generate_sync(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Generate a response from the LLM synchronously.

        Args:
            prompt: The user prompt
            system_prompt: Optional system prompt
            temperature: Override default temperature
            max_tokens: Override default max tokens
            **kwargs: Additional parameters to pass to the API

        Returns:
            The generated text response
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature or self.config.temperature,
            **kwargs
        }

        if max_tokens or self.config.max_tokens:
            payload["max_tokens"] = max_tokens or self.config.max_tokens

        response = self._make_request_sync(payload)
        return self._extract_content(response)

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Have a conversation with the LLM asynchronously.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Override default temperature
            max_tokens: Override default max tokens
            **kwargs: Additional parameters to pass to the API

        Returns:
            The generated text response
        """
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature or self.config.temperature,
            **kwargs
        }

        if max_tokens or self.config.max_tokens:
            payload["max_tokens"] = max_tokens or self.config.max_tokens

        response = await self._make_request(payload)
        return self._extract_content(response)

    def chat_sync(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        Have a conversation with the LLM synchronously.

        Args:
            messages: List of message dictionaries with 'role' and 'content'
            temperature: Override default temperature
            max_tokens: Override default max tokens
            **kwargs: Additional parameters to pass to the API

        Returns:
            The generated text response
        """
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature or self.config.temperature,
            **kwargs
        }

        if max_tokens or self.config.max_tokens:
            payload["max_tokens"] = max_tokens or self.config.max_tokens

        response = self._make_request_sync(payload)
        return self._extract_content(response)

    def _extract_content(self, response: Dict[str, Any]) -> str:
        """
        Extract the content from the API response.
        Supports OpenAI-like response format.
        """
        try:
            # Try OpenAI format first
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            # Try alternative formats
            if "content" in response:
                return response["content"]
            elif "text" in response:
                return response["text"]
            elif "output" in response:
                return response["output"]
            else:
                raise ValueError(f"Unable to extract content from response: {response}")

    def __call__(self, prompt: str, **kwargs) -> str:
        """Allow the adapter to be called directly (synchronous)."""
        return self.generate_sync(prompt, **kwargs)
