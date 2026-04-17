"""ELISA Memory Provider for Hermes Agent v0.8.0.

Implements the MemoryProvider ABC from Hermes Agent v0.8.0,
bridging Hermes to the Rust-based ELISA semantic memory via PyO3.

ELISA never reads nor writes to MEMORY.md or USER.md managed by Hermes.
All memory operations go through LanceDB via the elisa_rs native module.
"""

from __future__ import annotations

import logging
import sys
import os
from typing import Any, Dict, List

sys.path.append(os.path.dirname(__file__))
import elisa_rs

logger = logging.getLogger("elisa")

try:
    from agent.memory_provider import MemoryProvider  # type: ignore[import-untyped]
except ImportError:
    # Fallback ABC for standalone testing without Hermes installed
    from abc import ABC, abstractmethod

    class MemoryProvider(ABC):  # type: ignore[no-redef]
        """Minimal stub of MemoryProvider for standalone use."""

        @property
        @abstractmethod
        def name(self) -> str: ...

        @abstractmethod
        def is_available(self) -> bool: ...

        @abstractmethod
        def initialize(self, session_id: str, **kwargs) -> None: ...

        @abstractmethod
        def get_tool_schemas(self) -> list[dict[str, Any]]: ...


class ElisaProvider(MemoryProvider):
    """Hermes MemoryProvider backed by ELISA (Rust/LanceDB).

    Implements the v0.8.0 lifecycle:
    - prefetch(): semantic recall before each turn
    - sync_turn(): persist user+assistant content per turn
    - on_session_end(): final extraction at session close
    - system_prompt_block(): inject ELISA status into system prompt

    All calls go directly to the elisa_rs native module —
    zero subprocess, zero IPC overhead.
    """

    def __init__(self) -> None:
        """Initialize the ELISA memory provider."""
        self._initialized = False
        self._session_id: str = ""
        self._turn_count: int = 0

    @property
    def name(self) -> str:
        return "elisa"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        """Initialize for a Hermes session.

        Called once at agent startup. Opens the LanceDB store.
        """
        logger.info("ELISA initializing for session %s", session_id)
        self._session_id = session_id
        self._turn_count = 0
        try:
            elisa_rs.initialize()
            self._initialized = True
            logger.info("ELISA memory store ready")
        except Exception:
            logger.exception("Failed to initialize ELISA memory store")
            self._initialized = False

    def system_prompt_block(self) -> str:
        """Inject ELISA status into the system prompt."""
        if not self._initialized:
            return ""
        try:
            # Quick check: retrieve with empty query to count entries
            entries = elisa_rs.retrieve("", 1)
            count = len(entries)
            if count == 0:
                return (
                    "# ELISA Semantic Memory\n"
                    "Active. Empty memory store — sessions will be recorded automatically.\n"
                    "Long-term semantic recall via LanceDB + nomic-embed-text-v2-moe (768d)."
                )
            return (
                "# ELISA Semantic Memory\n"
                "Active. Semantic memory with long-term session recall.\n"
                "Previous sessions are automatically recalled by relevance."
            )
        except Exception:
            return ""

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Recall relevant past sessions for the upcoming turn.

        Called before each API call. Embeds the query via Ollama and
        performs cosine similarity search in LanceDB.
        """
        if not self._initialized or not query:
            return ""
        try:
            entries = elisa_rs.retrieve(query, 5)
            if not entries:
                return ""
            lines = []
            for entry in entries:
                lines.append(
                    f"- [query=\"{entry.query}\"] {entry.content}"
                )
            return "## ELISA — Relevant Past Sessions\n" + "\n".join(lines)
        except Exception as e:
            logger.debug("ELISA prefetch failed: %s", e)
            return ""

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        """Persist a completed turn to the memory store.

        Saves the user query with the assistant's response as content.
        Only saves turns with meaningful content to avoid noise.
        """
        if not self._initialized:
            return
        self._turn_count += 1

        # Skip trivially short content (greetings, "ok", etc.)
        if len(user_content) < 20 or len(assistant_content) < 50:
            return

        try:
            # Build a summary combining user intent and assistant response
            summary = assistant_content[:2000]  # Truncate very long responses
            elisa_rs.save(user_content, summary)
            logger.debug(
                "ELISA sync_turn: saved turn %d (query_len=%d, content_len=%d)",
                self._turn_count, len(user_content), len(summary),
            )
        except Exception:
            logger.exception("ELISA sync_turn failed for turn %d", self._turn_count)

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """Called when a session ends. Optional final extraction.

        Currently a no-op since sync_turn persists each turn individually.
        Could be extended to generate a session summary.
        """
        if not self._initialized:
            return
        logger.info(
            "ELISA session %s ended after %d turns",
            self._session_id, self._turn_count,
        )

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """ELISA is context-only — no explicit tools exposed."""
        return []

    def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("ELISA shutting down")
        self._initialized = False


# ---------------------------------------------------------------------------
# Plugin entry point — required by Hermes plugin discovery
# ---------------------------------------------------------------------------

def register(ctx) -> None:
    """Register the ELISA memory provider with the plugin system."""
    provider = ElisaProvider()
    ctx.register_memory_provider(provider)
