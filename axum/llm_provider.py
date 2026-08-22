"""
Ollama Cloud chat client.

Communicates with Ollama Cloud (or local) via the /api/chat endpoint.
Supports tool calling, thinking tokens, and token usage tracking.
Retry with exponential backoff + jitter matching Go callLLMWithRetry.
"""
import json
import random
import time
import requests
from typing import Optional, Dict, List, Any


class ContextLengthExceededError(Exception):
    """Raised when the model's context window is exceeded.
    Maps to Ollama's 400 status with a context-length error message.
    Distinct from transient network errors."""
    pass


class QueueRejectedError(Exception):
    """Raised when the concurrency queue is full.
    Distinct from a timeout; log separately."""
    pass


class OllamaProvider:
    def __init__(self, model: str = "gemma4:31b-cloud", endpoint: str = "https://ollama.com",
                 api_key: str = "", num_ctx: int = 8192, thinking_level: str = "low", timeout: int = 120):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.num_ctx = num_ctx
        # thinking_level can be: "high", "medium", "low", or "none"
        # When not "none", we send it as a string to Ollama's API (not boolean True),
        # so models that support thinking levels get the correct intensity.
        # The Ollama API accepts: think: true | false | "high" | "medium" | "low"
        self.thinking_level = thinking_level
        self.timeout = timeout
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def send(self, messages: List[Dict], tools: Optional[List[Dict]] = None) -> Dict:
        body: Dict[str, Any] = {"model": self.model, "stream": False,
                                 "messages": self._build_messages(messages)}
        if self.num_ctx > 0:
            body["options"] = {"num_ctx": self.num_ctx}
        if self.thinking_level != "none":
            # Send the thinking level as a string so Ollama applies the
            # correct intensity. "high" gives maximum reasoning depth for
            # models like Gemma 4 and GLM 5.2 that support it.
            if self.thinking_level in ("high", "medium", "low"):
                body["think"] = self.thinking_level
            else:
                body["think"] = True
        if tools:
            body["tools"] = self._build_tools(tools)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.endpoint}/api/chat"

        # Patient exponential backoff with jitter. Handles transient internet
        # drops and Ollama Cloud hiccups. Up to 10 retries, max 120s between.
        max_retries = 10
        base_backoff = 5.0  # start at 5s
        max_backoff = 120.0  # cap at 2 minutes between retries
        last_error = None

        for attempt in range(max_retries + 1):
            if attempt > 0:
                delay = min(base_backoff * (2 ** (attempt - 1)), max_backoff)
                jitter = delay * 0.25 * (random.random() * 2 - 1)
                delay += jitter
                print(f"  [retry] attempt {attempt}/{max_retries} after {delay:.1f}s (last error: {last_error})", flush=True)
                time.sleep(delay)

            start_time = time.time()
            try:
                resp = requests.post(url, json=body, headers=headers, timeout=self.timeout)

                # Context-length-exceeded detection
                if resp.status_code == 400:
                    body_text = resp.text.lower()
                    if "context" in body_text and "length" in body_text:
                        raise ContextLengthExceededError(
                            f"Context length exceeded: {resp.text[:200]}"
                        )
                    # Other 400 errors are non-retryable
                    raise RuntimeError(f"HTTP 400: {resp.text[:200]}")

                # Queue-full rejection detection
                if resp.status_code == 429:
                    body_text = resp.text.lower()
                    if "queue" in body_text or "capacity" in body_text:
                        raise QueueRejectedError(
                            f"Queue full rejected: {resp.text[:200]}"
                        )
                    # Rate limiting, retryable
                    retry_after = resp.headers.get("Retry-After", "")
                    if retry_after:
                        try:
                            delay = float(retry_after)
                        except ValueError:
                            delay = min(2 ** attempt * 2, 30)
                    else:
                        delay = min(2 ** attempt * 2, 30)
                    time.sleep(delay)
                    last_error = f"HTTP 429: {resp.text[:200]}"
                    continue

                if resp.status_code >= 500:
                    delay = min(2 ** attempt * 2, 30)
                    time.sleep(delay)
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    continue

                resp.raise_for_status()
                latency_ms = int((time.time() - start_time) * 1000)
                parsed = self._parse_response(resp.json())
                parsed["latency_ms"] = latency_ms

                # Debug: log raw response when tokens are 0 (Ollama Cloud issue)
                if parsed.get("input_tokens", 0) == 0 and parsed.get("output_tokens", 0) == 0:
                    raw_body = resp.json()
                    print(f"  [OLLAMA-DEBUG] model={self.model} tokens=0/0 "
                          f"status={resp.status_code} latency={latency_ms}ms "
                          f"raw_keys={list(raw_body.keys())} "
                          f"message={str(raw_body.get('message', {}))[:300]}", flush=True)

                return parsed
            except (ContextLengthExceededError, QueueRejectedError):
                raise  # non-retryable, let caller handle
            except requests.exceptions.Timeout:
                last_error = "timeout"
                continue
            except requests.exceptions.ConnectionError:
                last_error = "connection_error"
                continue

        raise RuntimeError(f"Ollama provider failed after {max_retries} retries: {last_error}")

    def _build_messages(self, messages: List[Dict]) -> List[Dict]:
        result = []
        for msg in messages:
            out: Dict[str, Any] = {"role": msg.get("role", "user")}
            content = msg.get("content", "")
            if content:
                out["content"] = content
            if msg.get("tool_calls"):
                # Ollama expects tool_calls with arguments as an OBJECT, not a string.
                # Our internal format stores arguments as a JSON string (from _parse_response).
                # Convert back to object for the API.
                ollama_tool_calls = []
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    args = func.get("arguments", "{}")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except (json.JSONDecodeError, ValueError):
                            args = {}
                    ollama_tool_calls.append({
                        "function": {
                            "name": func.get("name", ""),
                            "arguments": args,
                        }
                    })
                out["tool_calls"] = ollama_tool_calls
            if msg.get("role") == "tool":
                out["content"] = msg.get("content", "")
            result.append(out)
        return result

    def _build_tools(self, tools: List[Dict]) -> List[Dict]:
        result = []
        for tool in tools:
            if tool.get("type") == "function":
                func = tool["function"]
                result.append({"type": "function", "function": {
                    "name": func["name"], "description": func.get("description", ""),
                    "parameters": func.get("parameters", {}),
                }})
            else:
                result.append(tool)
        return result

    def _parse_response(self, raw: Dict) -> Dict:
        msg = raw.get("message", {})
        text = msg.get("content", "")
        thinking = msg.get("thinking", "")

        tool_calls = []
        for i, tc in enumerate(msg.get("tool_calls", [])):
            func = tc.get("function", {})
            args = func.get("arguments", {})
            args_str = json.dumps(args) if isinstance(args, dict) else str(args)
            tool_calls.append({
                "id": f"ollama_{func.get('name', 'unknown')}_{i}_{int(time.time() * 1000)}",
                "function": {"name": func.get("name", ""), "arguments": args_str},
            })

        input_tokens = raw.get("prompt_eval_count", 0)
        output_tokens = raw.get("eval_count", 0)
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        return {"text": text, "tool_calls": tool_calls, "input_tokens": input_tokens,
                "output_tokens": output_tokens, "thinking_content": thinking,
                "stop_reason": raw.get("done_reason", "")}

    def complete(self, model: str = "", messages: list = None) -> str:
        """Simple completion interface used by the extraction engine.

        Returns just the text content (no tool calls, no usage tracking).
        This is the interface that extraction.engine.extract_moves_from_code
        expects from an llm_provider.
        """
        if messages is None:
            messages = []
        saved_model = self.model
        if model:
            self.model = model
        try:
            result = self.send(messages)
            return result.get("text", "")
        finally:
            self.model = saved_model

    def get_token_usage(self) -> Dict:
        return {"input_tokens": self.total_input_tokens, "output_tokens": self.total_output_tokens}
