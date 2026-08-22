"""
HTTP proxy that injects high thinking into CLI harness API calls.

Problem:
  ollama launch <harness> --model <model> doesn't accept a --think flag, and
  CLI tools (claude, codex, opencode) make their own API calls to Ollama
  without sending a think/reasoning field. So thinking is not consistently
  enabled across harnesses.

Solution:
  A lightweight HTTP proxy that sits between the CLI tool and the Ollama
  server. It intercepts every request, injects the correct thinking field
  into the request body per endpoint, then forwards to the real Ollama
  server. The CLI tool's OLLAMA_HOST is set to point at this proxy.

  Endpoint mapping:
    /api/chat                    -> data["think"] = level
    /v1/chat/completions         -> data["reasoning_effort"] = "high"
    /v1/responses                -> data["reasoning"] = {"effort": "high"}
    /v1/messages  (Anthropic)    -> data["thinking"] = {"type":"enabled",
                                                         "budget_tokens": N}

  This ensures Axum and all CLI harnesses use the SAME thinking level for the
  SAME model, so the comparison is harness-vs-harness, not
  harness+thinking-vs-harness+no-thinking.

Usage:
  from axum.harness_runners.thinking_proxy import ThinkingProxy

  proxy = ThinkingProxy(model_tag="gemma4:31b-cloud")
  proxy.start()   # runs in a background thread
  os.environ["OLLAMA_HOST"] = proxy.proxy_url
  # ... CLI tool runs with OLLAMA_HOST=http://127.0.0.1:<proxy_port> ...
  proxy.stop()

  Or use the context manager:
  with thinking_proxy_env(model_tag):
      # os.environ["OLLAMA_HOST"] is set to the proxy while inside
      run_harness(...)
"""
import json
import os
import socket
import threading
import time
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from contextlib import contextmanager
from typing import Optional

from axum.model_config import get_model_config

DEFAULT_TARGET = "http://127.0.0.1:11434"
DEFAULT_BUDGET_TOKENS = 16384


def _find_free_port() -> int:
    """Find a free TCP port for the proxy to listen on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class ThinkingProxy:
    """A background HTTP proxy that injects thinking into Ollama API calls."""

    def __init__(
        self,
        target_url: str = DEFAULT_TARGET,
        api_key: str = "",
        thinking_level: str = "high",
        model_tag: str = "",
        budget_tokens: int = DEFAULT_BUDGET_TOKENS,
        log_file: str = "",
    ):
        self.target_url = target_url.rstrip("/")
        self.api_key = api_key
        if model_tag and not thinking_level:
            cfg = get_model_config(model_tag)
            thinking_level = cfg.thinking_level
        self.thinking_level = thinking_level
        self.budget_tokens = budget_tokens
        self.port = _find_free_port()
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.log_file = log_file

    @property
    def proxy_url(self) -> str:
        """The URL CLI tools should connect to instead of the real Ollama."""
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        """Start the proxy in a background thread."""
        proxy_self = self

        class ProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _inject_thinking(self, path: str, body: bytes) -> bytes:
                """Return the (possibly modified) request body."""
                if not body:
                    return body
                try:
                    data = json.loads(body)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    return body
                if not isinstance(data, dict):
                    return body

                if path.rstrip("/") in ("/api/chat", "/api/generate"):
                    if "think" not in data and self._level_is_valid():
                        data["think"] = proxy_self.thinking_level
                elif path.startswith("/v1/chat/completions"):
                    if "reasoning_effort" not in data and self._level_is_valid():
                        data["reasoning_effort"] = proxy_self.thinking_level
                elif path.startswith("/v1/responses"):
                    if "reasoning" not in data and self._level_is_valid():
                        data["reasoning"] = {"effort": proxy_self.thinking_level}
                elif path.startswith("/v1/messages"):
                    if "thinking" not in data and self._level_is_valid():
                        data["thinking"] = {
                            "type": "enabled",
                            "budget_tokens": proxy_self.budget_tokens,
                        }
                return json.dumps(data).encode()

            def _level_is_valid(self) -> bool:
                return proxy_self.thinking_level in ("high", "medium", "low", "true", "max")

            def _forward(self, method: str):
                if proxy_self.log_file:
                    with open(proxy_self.log_file, "a") as lf:
                        lf.write(f"{time.time():.1f} {method} {self.path} "
                                 f"CL={self.headers.get('Content-Length', '0')}\n")
                # Handle Expect: 100-continue. The client waits for a 100
                # response before sending the body; without this we deadlock.
                if self.headers.get("Expect", "").lower() == "100-continue":
                    self.send_response(100)
                    self.end_headers()
                    self._send_continue = True
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length) if content_length > 0 else b""

                if proxy_self.log_file:
                    with open(proxy_self.log_file, "a") as lf:
                        lf.write(f"{time.time():.1f} {method} {self.path} "
                                 f"ORIG={body!r}\n")
                body = self._inject_thinking(self.path, body)

                if proxy_self.log_file:
                    with open(proxy_self.log_file, "a") as lf:
                        lf.write(f"{time.time():.1f} {method} {self.path} "
                                 f"INJECTED={body!r}\n")

                body = self._inject_thinking(self.path, body)

                # Build target URL pieces
                target = proxy_self.target_url
                scheme, _, rest = target.partition("://")
                hostport, _, _path = rest.partition("/")
                host, _, port = hostport.partition(":")
                port = int(port) if port else (443 if scheme == "https" else 80)

                headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in ("host", "content-length",
                                                "connection", "transfer-encoding")}
                if proxy_self.api_key and "Authorization" not in {k for k in headers}:
                    headers["Authorization"] = f"Bearer {proxy_self.api_key}"
                headers["Content-Length"] = str(len(body)) if body else "0"

                conn = http.client.HTTPConnection(host, port, timeout=1800)
                try:
                    conn.request(method, self.path, body=body if body else None, headers=headers)
                    resp = conn.getresponse()
                    resp_body = resp.read()
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() in ("transfer-encoding", "connection",
                                         "keep-alive", "content-length"):
                            continue
                        self.send_header(k, v)
                    # Always close the client connection so the caller knows the
                    # body is complete even when Content-Length is unknown.
                    self.send_header("Connection", "close")
                    self.send_header("Content-Length", str(len(resp_body)))
                    self.end_headers()
                    self.close_connection = True
                    if method != "HEAD":
                        self.wfile.write(resp_body)
                        self.wfile.flush()
                finally:
                    conn.close()

            def do_POST(self):
                self._forward("POST")

            def do_GET(self):
                self._forward("GET")

            def do_HEAD(self):
                self._forward("HEAD")

            def do_PUT(self):
                self._forward("PUT")

            def do_DELETE(self):
                self._forward("DELETE")

            def log_message(self, format, *args):
                pass  # suppress access logging

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), ProxyHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the proxy."""
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None


@contextmanager
def thinking_proxy_env(model_tag: str, target_url: str = DEFAULT_TARGET, log_file: str = ""):
    """Start a proxy for the model and set OLLAMA_HOST to it for the block.

    Restores the previous OLLAMA_HOST and stops the proxy on exit.
    """
    proxy = ThinkingProxy(target_url=target_url, model_tag=model_tag, log_file=log_file)
    proxy.start()
    old = os.environ.get("OLLAMA_HOST")
    os.environ["OLLAMA_HOST"] = proxy.proxy_url
    try:
        yield proxy
    finally:
        if old is None:
            os.environ.pop("OLLAMA_HOST", None)
        else:
            os.environ["OLLAMA_HOST"] = old
        proxy.stop()
