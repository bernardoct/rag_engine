"""Company LLM shim implemented with the OpenAI Chat Completions API."""
from __future__ import annotations

import base64
from functools import wraps
import json
from typing import Any, Dict, List, Sequence, Union
import time

from cachetools import TTLCache
import requests
import sseclient
import urllib3

from llama_index.core.llms import MessageRole

from config import config


# Initialize a cache with a max size of 1 and a TTL (time-to-live) of 1800 seconds (30 minutes)
cache = TTLCache(maxsize=1, ttl=1800)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that writes concise, structured answers "
    "for water and wastewater contract analysis tasks."
)

def _normalise_messages(payload: Any) -> List[Dict[str, str]]:
    """Convert supported payload formats into OpenAI chat messages."""

    messages: List[Dict[str, str]] = []

    if isinstance(payload, str):
        messages = [{"role": "user", "text": payload}]
    elif isinstance(payload, dict):
        role = str(payload.get("role", "user"))
        content = str(payload.get("text", ""))
        messages = [{"role": role, "text": content}]
    elif isinstance(payload, Sequence):
        has_system = any(message.get("role") == "system" for message in payload)
        for entry in payload:
            if not isinstance(entry, dict):
                raise TypeError("Message entries must be dictionaries with 'role' and 'content'.")
            role = entry.get("role", "user")
            content = entry.get("text", "")
            if role in ["user", "system"]:
                messages.append({"role": MessageRole.USER, "text": content})
            elif role == "assistant":
                messages.append({"role": MessageRole.ASSISTANT, "text": content})
            else:
                raise ValueError("Unsupported message role.")
        if has_system:
            messages.insert(1, {"role": MessageRole.ASSISTANT, "text": "Understood. How can I assist you today?"})
        return messages
    else:
        raise TypeError(
            "Unsupported payload type. Provide a string prompt, a message dict, "
            "or a sequence of message dicts."
        )

    # has_system = any(message.get("role") == "system" for message in messages)
    # if not has_system:
    #     messages.insert(0, {"role": "system", "text": DEFAULT_SYSTEM_PROMPT})
    messages.insert(0, {"role": "user", "text": DEFAULT_SYSTEM_PROMPT})
    messages.insert(1, {"role": "assistant", "text": "Understood. How can I assist you today?"})

    return messages

def get_apigee_token():
    # URL to fetch the Apigee access token
    apigee_access_token = f"https://api.veolia.com/security/v2/oauth/token" #replace with the desired env

    # Check if the token is not in cache or if the cached token has expired
    if f"apigee_access_token" not in cache or time.time() - cache[f"apigee_access_token"][1] > cache.ttl:
        # Client credentials for authentication
        client_id = config.CLIENT_ID
        client_secret = config.CLIENT_SECRET
        # Encode the client credentials in base64
        base64encoded = base64.b64encode(f'{client_id}:{client_secret}'.encode()).decode()

        # Headers for the token request
        headers = {
            'Authorization': f'Basic {base64encoded}',
            'Content-Type': 'application/x-www-form-urlencoded'
        }

        # Data for the token request
        data = {
            'grant_type': 'client_credentials'
        }

        # Make a POST request to get the access token
        response = requests.post(apigee_access_token, headers=headers, data=data)
        if response.status_code == 200:
            # If the request is successful, extract the access token from the response
            access_token = response.json()['access_token']
            # Store the token and the current time in the cache
            cache[f"apigee_access_token"] = (access_token, time.time())
            return access_token
        else:
            # Handle error response
            print("Failed to fetch apigee access token")
    else:
        # If the token is in cache and not expired, return the cached token
        access_token = cache[f"apigee_access_token"][0]
        return access_token
    
def with_urllib3(url, headers, data):
    """Get a streaming response for the given event feed using urllib3."""
    http = urllib3.PoolManager()
    return http.request('POST', url, preload_content=False, headers=headers, body=data)

def count_calls(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        wrapper.call_count += 1
        return func(*args, **kwargs)
    wrapper.call_count = 0
    return wrapper

# Usage
@count_calls
def  get_answer(payload: Union[str, Sequence], model="gpt-5", temperature=0.01, top_p=1.0, max_retries=50, sleep_time=30*60) -> str:
    """
    Get an AI-generated response from Veolia SecureGPT API using server-sent events (SSE).
    
    This function sends messages to various AI models through Veolia's secure GPT API endpoint
    and returns the complete response. It handles authentication, rate limiting with retries,
    and processes streaming responses from the SSE endpoint.
    
    Args:
        messages (str or list): The input message(s) to send to the AI model.
                               - If str: Single user message that will be formatted as {"role": "user", "text": messages}
                               - If list: List of message objects with "role" and "text" keys
        app_name (str): The application name used to retrieve credentials from CREDENTIALS_SECUREGPT.
                       Must be a valid key in the credentials dictionary.
        model (str, optional): The AI model to use for generating responses. Defaults to "gpt-4o".
                              Supported models include:
                              - OpenAI: gpt-35-turbo-16k, gpt-4, gpt-4.1, gpt-4-turbo, gpt-4o, gpt-4o-mini, o1, o3-mini
                              - Amazon: amazon.nova-pro-v1:0, amazon.nova-lite-v1:0
                              - Anthropic: anthropic.claude-v2, anthropic.claude-v3, anthropic.claude-v3.5, anthropic.claude-v3.7-reasoning
                              - Meta: meta.llama2-13b-chat-v1, meta.llama2-70b-chat-v1, meta.llama3-8b-instruct-v1, etc.
                              - Google: gemini-pro, gemini-pro-vision-1.0, gemini-flash-1.5, gemini-2.0-flash, etc.
                              - Mistral: mistral.mistral-7b-instruct-v0:2, mistral.mixtral-8x7b-instruct-v0:1, etc.
                              - Cohere: cohere.command-r-plus-v1:0
        temperature (float, optional): Controls randomness in the response (0.0 to 1.0). 
                                     Lower values make output more deterministic. Defaults to 0.01.
        top_p (float, optional): Controls diversity via nucleus sampling (0.0 to 1.0). 
                               Defaults to 1.0 (no filtering).
        max_retries (int, optional): Maximum number of retry attempts for 429 (rate limit) errors. 
                                   Defaults to 12.
        sleep_time (int, optional): Time to wait in seconds between retries when encountering 429 errors. 
                                  Defaults to 1800 seconds (30 minutes).
    
    Returns:
        str: The complete AI-generated response text with JSON code block markers removed.
             Returns error messages in the following cases:
             - "Error status code: {code}" if API returns non-200 status
             - None if malformed JSON is encountered in SSE stream
             - "Error: Too many retries due to 429 errors. Last answer: {answer}" if max_retries exceeded
    
    Raises:
        ValueError: If the specified model is not in the supported models list, or if messages 
                   parameter is neither a string nor a list.
    
    Example:
        >>> # Single message
        >>> response = get_answer("What is machine learning?", "my_app")
        >>> 
        >>> # Multiple messages (conversation)
        >>> messages = [
        ...     {"role": "user", "text": "Hello"},
        ...     {"role": "assistant", "text": "Hi there!"},
        ...     {"role": "user", "text": "How are you?"}
        ... ]
        >>> response = get_answer(messages, "my_app", model="gpt-4", temperature=0.7)
    
    Note:
        - The function automatically handles authentication token retrieval and caching
        - Rate limiting (429 errors) triggers automatic retries with exponential backoff
        - SSE stream processing concatenates all text chunks into a single response
        - JSON code block markers (```json and ```) are automatically stripped from responses
        - Credentials must be properly configured in CREDENTIALS_SECUREGPT dictionary
    """
    if model not in ["automatic.choice", "gpt-35-turbo-16k", "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini", "gpt-4.1", 
                     "gpt-4.1-mini", "gpt-4.1-nano", "gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5-chat", 
                     "amazon.nova-pro-v1:0", "amazon.nova-lite-v1:0", "anthropic.claude-v2", "anthropic.claude-v3", 
                     "anthropic.claude-v3.5", "anthropic.claude-v3.5-haiku", "anthropic.claude-v3.7", 
                     "anthropic.claude-v4", "anthropic.claude-v4-reasoning", "anthropic.claude-v4.5", 
                     "meta.llama2-13b-chat-v1", "meta.llama2-70b-chat-v1", "meta.llama3-8b-instruct-v1", 
                     "meta.llama3-8b-instruct-v1:0", "meta.llama3-70b-instruct-v1", "meta.llama3-70b-instruct-v1:0", 
                     "meta.llama3-1-70b-instruct-v1:0", "meta.llama3-1-405b-instruct-v1:0", 
                     "us.meta.llama3-3-70b-instruct-v1:0", "llama-3.1-sonar-huge-128k-online", 
                     "llama-3.1-sonar-large-128k-online", "gemini-pro", "gemini-pro-vision-1.0", 
                     "gemini-pro-vision-1.5", "gemini-flash-1.5", "gemini-2.0-flash", "gemini-2.5-pro", 
                     "gemini-2.5-flash", "gemini-2.5-flash-lite", "mistral-medium-latest", 
                     "mistral.mistral-7b-instruct-v0:2", "mistral.mixtral-8x7b-instruct-v0:1", 
                     "mistral.mistral-large-2402-v1:0", "mistral.mistral-large-2407-v1:0", "mistral.mistral-small", 
                     "mistral.pixtral-large", "o1", "o1-mini", "o3", "o3-mini", "o4-mini", 
                     "anthropic.claude-v3.7-reasoning"]:
        raise ValueError(f"Model {model} is not supported.")

    messages_secgpt = _normalise_messages(payload)
    
    retries = 0
    answer = ""
    while retries < max_retries:
        access_token = get_apigee_token()

        url = 'https://api.veolia.com/llm/flex/veoliasecuregpt/v1/sse_answer'
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json"
        }

        encoded_body = json.dumps({
            "useremail": f"{config.EMAIL}",
            "model": model,
            "temperature": f"{temperature:.1f}",
            "top_p": f"{top_p:.1f}",
            "messages": messages_secgpt
        })

        response = with_urllib3(url, headers, encoded_body)
        if response.status not in (200, 429):
            return 'Error status code: {}'.format(response.status)
        
        if response.status == 429:
            print(f'Received 429 error, waiting {sleep_time // 60} minutes before retrying...')
            time.sleep(sleep_time)  # Wait for the specified sleep time
            retries += 1
            continue

        # Wrap with sseclient
        client = sseclient.SSEClient(response)

        # Read and concatenate the 'text' fields
        full_text = ''
        for event in client.events():
            if event.data:
                try:
                    data = json.loads(event.data)
                    full_text += data.get("text", "")
                except json.JSONDecodeError:
                    return None  # Ignore malformed events
    
        return full_text.replace('```json\n', '').replace('\n```', '')
    return f"Error: Too many retries due to 429 errors. Last answer: {answer}"

__all__ = ["get_answer"]
