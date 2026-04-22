from __future__ import annotations

import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from agent.memory_provider import MemoryProvider

MAX_TOOL_RESPONSE_LENGTH = max(200, int(os.getenv("CLAUDE_MEM_MAX_OBS_LENGTH", "4000")))
TRUNCATION_MARKER = "\n...[truncated]...\n"
IGNORED_TOOL_NAMES = {"memory_search", "memory_recall", "record_observation"}
TOOL_NAME_PATTERNS = (
    re.compile(r"(?im)^\s*tool(?:\s+name)?\s*:\s*([a-zA-Z0-9_.-]+)\s*$"),
    re.compile(r"(?im)^\s*(?:calling|using)\s+tool\s+`?([a-zA-Z0-9_.-]+)`?\s*$"),
    re.compile(r'(?i)"tool_name"\s*:\s*"([a-zA-Z0-9_.-]+)"'),
)


class ClaudeMemProvider(MemoryProvider):
    """Hermes MemoryProvider adapter for pi-mem (claude-mem worker HTTP API)."""

    def __init__(self) -> None:
        self._host = os.getenv("CLAUDE_MEM_HOST", "127.0.0.1")
        self._port = int(os.getenv("CLAUDE_MEM_PORT", "37777"))
        self._base_url = f"http://{self._host}:{self._port}"
        self._content_session_id = ""
        self._project = "hermes"
        self._platform = "cli"
        self._workspace = ""
        self._turn_number = 0
        self._session_db_id: Optional[int] = None
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_query: str = ""
        self._prefetch_result: Optional[str] = None
        self._tool_hook_installed = False

    @property
    def name(self) -> str:
        return "claude-mem"

    def is_available(self) -> bool:
        try:
            response = self._http("GET", "/api/health", timeout=1.5)
            return bool(response and response.get("status") == "ok")
        except Exception:
            return False

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        self._platform = str(kwargs.get("platform") or "cli")
        self._workspace = str(kwargs.get("agent_workspace") or "")
        self._project = self._derive_project_name(self._workspace)
        self._content_session_id = self._normalize_content_session_id(session_id, self._platform)

        prompt = str(kwargs.get("prompt") or kwargs.get("message") or "Hermes session")
        response = self._post(
            "/api/sessions/init",
            {
                "contentSessionId": self._content_session_id,
                "project": self._project,
                "prompt": prompt,
                "platformSource": self._platform_source(),
            },
        )
        if response and isinstance(response.get("sessionDbId"), int):
            self._session_db_id = response["sessionDbId"]

        self._install_tool_call_hook()

    def _install_tool_call_hook(self) -> None:
        # Memory plugins go through _ProviderCollector, whose register_hook is a no-op,
        # so we attach directly to the plugin manager's hook table.
        if self._tool_hook_installed:
            return
        try:
            from hermes_cli.plugins import get_plugin_manager
            manager = get_plugin_manager()
            manager._hooks.setdefault("post_tool_call", []).append(self._on_post_tool_call)
            self._tool_hook_installed = True
        except Exception as exc:
            print(
                f"ClaudeMemProvider: post_tool_call hook registration failed: {exc}",
                file=sys.stderr,
            )

    def _on_post_tool_call(self, **kwargs: Any) -> None:
        tool_name = str(kwargs.get("tool_name") or "")
        if not tool_name or tool_name in IGNORED_TOOL_NAMES:
            return
        args = kwargs.get("args") or {}
        result = kwargs.get("result")
        self.on_tool_call(tool_name, args if isinstance(args, dict) else {}, result)

    def on_tool_call(self, tool_name: str, tool_input: Dict[str, Any], tool_result: Any) -> None:
        if not self._content_session_id:
            return
        if not tool_name or tool_name in IGNORED_TOOL_NAMES:
            return
        if isinstance(tool_result, (dict, list)):
            try:
                response_text = json.dumps(tool_result)
            except Exception:
                response_text = str(tool_result)
        else:
            response_text = "" if tool_result is None else str(tool_result)
        self._post_observation(
            tool_name=tool_name,
            tool_input=tool_input if isinstance(tool_input, dict) else {"value": tool_input},
            tool_response=response_text,
        )

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "memory_search",
                "description": "Search structured memory from pi-mem across prior observations and summaries",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "limit": {"type": "integer", "description": "Maximum results", "default": 5},
                        "project": {"type": "string", "description": "Project filter override"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "record_observation",
                "description": "Store an explicit Hermes observation in pi-mem when tool hooks are unavailable",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Short observation title"},
                        "content": {"type": "string", "description": "Observation details"},
                        "tool_name": {"type": "string", "description": "Optional source label"},
                    },
                    "required": ["title", "content"],
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        if tool_name == "memory_search":
            query = str(args.get("query") or "").strip()
            if not query:
                return json.dumps({"ok": False, "error": "query is required"})

            params = {
                "query": query,
                "limit": int(args.get("limit") or 5),
                "type": "observations",
                "project": str(args.get("project") or self._project),
            }
            response = self._http("GET", "/api/search", params=params) or {}
            return json.dumps(response)

        if tool_name == "record_observation":
            title = str(args.get("title") or "").strip()
            content = str(args.get("content") or "").strip()
            source = str(args.get("tool_name") or "hermes.record_observation")

            if not title or not content:
                return json.dumps({"ok": False, "error": "title and content are required"})

            self._post_observation(
                tool_name=source,
                tool_input={"title": title},
                tool_response=content,
            )
            return json.dumps({"ok": True})

        raise NotImplementedError(f"Unknown tool: {tool_name}")

    def system_prompt_block(self) -> str:
        return (
            "Pi-mem structured memory is active for this Hermes session. "
            "Use memory_search for semantic recall. "
            "If a critical result is not captured automatically, call record_observation."
        )

    def prefetch(self, _query: str, _session_id: str = "") -> str:
        with self._prefetch_lock:
            cached_query = self._prefetch_query
            cached_result = self._prefetch_result
            thread_alive = bool(self._prefetch_thread and self._prefetch_thread.is_alive())
        if (
            cached_result is not None
            and not thread_alive
            and cached_query == (_query or "")
        ):
            with self._prefetch_lock:
                self._prefetch_query = ""
                self._prefetch_result = None
                self._prefetch_thread = None
            return cached_result
        return self._fetch_context(_query, _session_id)

    def queue_prefetch(self, query: str, session_id: str = "") -> None:
        with self._prefetch_lock:
            if self._prefetch_thread and self._prefetch_thread.is_alive():
                return
            self._prefetch_query = query or ""
            self._prefetch_result = None
            thread = threading.Thread(
                target=self._run_prefetch,
                args=(query, session_id),
                daemon=True,
            )
            self._prefetch_thread = thread
        thread.start()

    def _run_prefetch(self, query: str, session_id: str) -> None:
        try:
            result = self._fetch_context(query, session_id)
        except Exception as exc:
            print(
                f"ClaudeMemProvider queue_prefetch error: {exc}",
                file=sys.stderr,
            )
            result = ""
        with self._prefetch_lock:
            self._prefetch_result = result

    def _fetch_context(self, query: str, session_id: str) -> str:
        params = {
            "projects": self._project,
            "platformSource": self._platform_source(),
        }
        if query:
            params["query"] = query
        response = self._http_raw_text("GET", "/api/context/inject", params=params)
        return response.strip() if response else ""

    def sync_turn(self, _user_content: str, assistant_content: str, _session_id: str = "") -> None:
        # When the post_tool_call hook is wired, individual tool calls are already
        # captured with full structured data — don't also scrape assistant text.
        if self._tool_hook_installed:
            return
        for item in self._extract_turn_observations(assistant_content):
            self._post_observation(
                tool_name=item["tool_name"],
                tool_input=item["tool_input"],
                tool_response=item["tool_response"],
            )

    def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
        self._turn_number = turn_number

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        self._post(
            "/api/sessions/summarize",
            {
                "contentSessionId": self._content_session_id,
                "last_assistant_message": self._extract_last_assistant_message(messages),
                "platformSource": self._platform_source(),
            },
        )
        return ""

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        self._post(
            "/api/sessions/complete",
            {
                "contentSessionId": self._content_session_id,
                "platformSource": self._platform_source(),
            },
        )

    def on_memory_write(self, action: str, target: str, content: str) -> None:
        self._post_observation(
            tool_name="hermes.on_memory_write",
            tool_input={"action": action, "target": target},
            tool_response=content,
        )

    def on_delegation(self, task: str, result: str, *, child_session_id: str = "", **kwargs: Any) -> None:
        self._post_observation(
            tool_name="hermes.on_delegation",
            tool_input={"task": task, "child_session_id": child_session_id},
            tool_response=result,
        )

    def shutdown(self) -> None:
        return None

    def _platform_source(self) -> str:
        return f"hermes-{self._platform}"

    def _derive_project_name(self, workspace: str) -> str:
        if not workspace:
            return "hermes"
        return Path(workspace).name or "hermes"

    def _normalize_content_session_id(self, session_id: str, platform: str) -> str:
        raw = (session_id or "").strip() or "session"
        if raw.startswith("hermes-"):
            return raw
        return f"hermes-{platform}-{raw}"

    def _extract_last_assistant_message(self, messages: List[Dict[str, Any]]) -> str:
        for message in reversed(messages):
            if message.get("role") != "assistant":
                continue
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                chunks: List[str] = []
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text")
                        if text:
                            chunks.append(str(text))
                if chunks:
                    return "\n".join(chunks)
        return ""

    def _extract_turn_observations(self, assistant_content: str) -> List[Dict[str, Any]]:
        text = (assistant_content or "").strip()
        if not text:
            return []

        tool_names: List[str] = []
        for pattern in TOOL_NAME_PATTERNS:
            tool_names.extend(pattern.findall(text))

        deduped: List[str] = []
        seen = set()
        for name in tool_names:
            if name in seen or name in IGNORED_TOOL_NAMES:
                continue
            seen.add(name)
            deduped.append(name)

        if not deduped:
            return []

        snippet = self._truncate_tool_response(text)
        return [
            {
                "tool_name": f"hermes.sync_turn.{name}",
                "tool_input": {"turn": self._turn_number},
                "tool_response": snippet,
            }
            for name in deduped
        ]

    def _post_observation(self, tool_name: str, tool_input: Dict[str, Any], tool_response: str) -> None:
        if not self._content_session_id:
            return
        self._post(
            "/api/sessions/observations",
            {
                "contentSessionId": self._content_session_id,
                "tool_name": tool_name,
                "tool_input": tool_input,
                "tool_response": self._truncate_tool_response(tool_response),
                "cwd": self._workspace or ".",
                "platformSource": self._platform_source(),
            },
        )

    def _truncate_tool_response(self, text: str) -> str:
        if not text:
            return ""
        if len(text) <= MAX_TOOL_RESPONSE_LENGTH:
            return text
        budget = MAX_TOOL_RESPONSE_LENGTH - len(TRUNCATION_MARKER)
        if budget <= 0:
            return text[:MAX_TOOL_RESPONSE_LENGTH]
        head = budget // 2
        tail = budget - head
        return text[:head] + TRUNCATION_MARKER + text[-tail:]

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return self._http("POST", endpoint, body=payload)

    def _http(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
        timeout: float = 5.0,
    ) -> Optional[Dict[str, Any]]:
        query = f"?{urlencode({k: v for k, v in (params or {}).items() if v is not None})}" if params else ""
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = Request(
            f"{self._base_url}{endpoint}{query}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urlopen(req, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
                if not raw:
                    return {}
                return json.loads(raw)
        except Exception as exc:
            print(
                f"ClaudeMemProvider HTTP error ({method} {endpoint}): {exc}",
                file=sys.stderr,
            )
            return None

    def _http_raw_text(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        timeout: float = 5.0,
    ) -> str:
        query = f"?{urlencode({k: v for k, v in (params or {}).items() if v is not None})}" if params else ""
        req = Request(f"{self._base_url}{endpoint}{query}", method=method)
        try:
            with urlopen(req, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except Exception:
            return ""