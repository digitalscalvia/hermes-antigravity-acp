"""PlanC components 5-8: per-conversation turn state, interrupt/deadline/abandonment, liveness.

One ``Conversation`` per Hermes conversation key (process-global registry). It owns one warm agy child (through
the account mux) and, per ACP session, one parked MCP endpoint. ``run()`` serves one ``chat.completions.create``:
it classifies the request with ``matcher.classify`` and either answers parked MCP calls and keeps reading the same
prompt (``resume_held``), sends a delta on the same idle session (``continue``), or retires the session and starts
a fresh one with a full text replay (``replay``). The plugin never executes a tool: a parked ``tools/call`` is
returned to Hermes as ``tool_calls`` and answered with the tool row Hermes sends next.

Concurrency model:
- Every ACP session has a generation number. Events carry it; anything from an older generation is dropped (a
  stale ``tools/call`` is answered ``isError`` at once and never handed to Hermes).
- ``self.lock`` guards state only and is never held while waiting on agy (spawn, session/new and the prompt run
  without it), so ``cancel()`` always gets it quickly.
- Callbacks from the connection reader / MCP threads never take ``self.lock`` except the deadline path, which is
  safe because those threads hold no connection lock.
Rule (plan component 4): a cancelled session is never prompted again; the next request starts a fresh session.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import queue
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeGuard

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

from . import plugin_config as _plugin_config
from ._hermes_seam import (
    get_auxiliary_call_task,
    get_current_write_origin,
    get_runtime_session_env,
    is_delegated_child_context,
)
from ._upstream import _AUTH_RE, _RATE_LIMIT_RE, get_hermes_home
from .acp_connection import AcpConnection, AcpError, AcpProcessExit
from .usage_contract import (
    estimate_tokens,
    estimated_completion_usage,
    image_estimate_tokens,
    usage_update_valid,
)
from .usage_store import (
    delete_parked_checkpoint,
    load_parked_checkpoint,
    parked_resume_enabled,
    parked_resume_ttl_seconds,
    record_in_turn_usage_delta,
    save_parked_checkpoint,
)
from .matcher import (
    TurnView,
    IMAGE_PART_TYPES,
    _text,
    canonical_args,
    classify,
    explain_mismatch,
    fingerprint,
    images,
    project,
    trailing_tool_round,
    view_after,
)
from .parked_mcp import DEFAULT_DEADLINE_SECONDS, ParkedCall, ParkedMcpServer
from .permission import PermissionGate
from .session import AcpSession, new_session, resume_session, switch_model

logger = logging.getLogger(__name__)

STEP_DEADLINE_SECONDS = 300.0  # per model step (no ACP activity); covers long xhigh thinking steps (< 900s watchdog)
COLLECT_WINDOW_SECONDS = 0.3  # gather near-simultaneous tools/call into one tool_calls (agy is sequential: S1b)
IDLE_TTL_SECONDS = 1800.0  # an idle conversation's warm agy child is reaped after this
MAX_IDLE_WARM = 4  # process-wide cap on idle conversations that still hold a warm agy child (LRU beyond it)
# agy_acp_server 1.5.2 spawns a localharness_external (~180 MiB) per session/new and session/close does not reap it.
# Recycling the warm child after a few session opens bounds RSS while normal continue/resume_held stays on 1 child.
MAX_SESSIONS_PER_CONN = 3
DEFAULT_MAX_FAILOVERS = 1
STEP_DEADLINE_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_STEP_DEADLINE_SECONDS"
IDLE_TTL_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_IDLE_TTL_SECONDS"
MAX_IDLE_WARM_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_IDLE_WARM"
MAX_SESSIONS_PER_CONN_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_SESSIONS_PER_CONN"
MAX_FAILOVERS_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_FAILOVERS"
OPEN_LOCK_FILE_ENV = "HERMES_ANTIGRAVITY_ACP_OPEN_LOCK_FILE"
_ISOLATED_HOME_ENV = "HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME"

# Process-wide lock serializing agy child spawn + session/new so concurrent conversations
# (e.g. main chat + auxiliary compression/review) do not race on shared Keychain/OAuth state.
_GLOBAL_ACP_OPEN_LOCK = threading.Lock()


@contextlib.contextmanager
def _acp_open_guard():
    """Serialize ACP child spawn + session/new across threads (always) and processes (opt-in lockfile).

    Reads process-level ``HERMES_ANTIGRAVITY_ACP_OPEN_LOCK_FILE`` (or ``.acp-open.lock`` inside an
    existing ``HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME`` directory) when present; set to ``off`` to
    keep in-process thread serialization only.
    """
    raw_lock = str(os.environ.get(OPEN_LOCK_FILE_ENV) or "").strip()
    lock_file: Path | None = None
    if raw_lock.lower() in ("0", "false", "none", "off"):
        lock_file = None
    elif raw_lock:
        lock_file = Path(raw_lock).expanduser()
    else:
        iso = str(os.environ.get(_ISOLATED_HOME_ENV) or "").strip()
        if iso:
            iso_path = Path(iso).expanduser()
            if iso_path.is_dir():
                lock_file = iso_path / ".acp-open.lock"

    with _GLOBAL_ACP_OPEN_LOCK:
        fd: int | None = None
        if lock_file is not None and _fcntl is not None:
            try:
                lock_file.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
                _fcntl.flock(fd, _fcntl.LOCK_EX)
            except OSError:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    fd = None
        try:
            yield
        finally:
            if fd is not None:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass

# Issue #170: the dedicated per-conversation working directory used to be created under
# TMPDIR, which Hermes points at the pruned ``cache/scratch`` tree. An empty directory that
# is never written to reads as idle after SCRATCH_MAX_IDLE_HOURS, so the host pruner deletes
# the entry and SIGTERMs the ACP child rooted in it -- permanently breaking the parked
# conversation (every retry respawns on the deleted path). The directory now lives under the
# Hermes home's cache tree, which nothing prunes, and ``_connection()`` recreates it on the
# spawn path if it is nevertheless removed externally.
ACP_CWD_PREFIX = "acp-mcp-cwd-"


def _acp_cwd_root() -> Path:
    """``<hermes home>/cache/acp-cwd`` -- the unpruned root for conversation working dirs."""
    root = get_hermes_home() / "cache" / "acp-cwd"
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return root


def _make_acp_cwd() -> str:
    """Create one empty dedicated working directory for a conversation (contract H1)."""
    return tempfile.mkdtemp(prefix=ACP_CWD_PREFIX, dir=str(_acp_cwd_root()))


def default_max_failovers() -> int:
    """Resolve bounded in-turn failover limit (env > config.yaml > default), clamped 0..2."""
    value = _plugin_config.resolve_int("max_failovers", MAX_FAILOVERS_ENV, DEFAULT_MAX_FAILOVERS)
    return max(0, min(value, 2))
GUARD_TEXT = "already executed; its result is in the conversation above"
NUDGE_TEXT = ("Your last reply was only {reply!r}, which looks cut off. Reply again with your complete answer to the "
              "user's latest request.")
GUARD_LOOP_TEXT = "The result of the last step is already in the conversation above; send 'continue' to proceed."
REPLAY_BUSY_TEXT = "context replay in progress; no tool calls yet"
_SYS_MSG_RE = re.compile(r"<system-message>\n(.*?)\n</system-message>", re.DOTALL)
_SYS_MSG_DEDUPE_MIN_CHARS = 200
_SYS_MSG_OMITTED = "<system-message>(unchanged from earlier in this session)</system-message>"
_SYS_MSG_LATER = "<system-message>(same text is repeated in full later in this prompt)</system-message>"


def _sys_digests(text: str) -> set[str]:
    return {hashlib.sha256(m.group(1).encode("utf-8")).hexdigest() for m in _SYS_MSG_RE.finditer(text)
            if len(m.group(1)) >= _SYS_MSG_DEDUPE_MIN_CHARS}


def dedupe_system_messages(text: str, seen: set[str] | None, later: set[str] | frozenset[str] = frozenset()) -> str:
    """Replace large ``<system-message>`` blocks already sent in this ACP session with a one-line placeholder.

    ``later``: digests whose full copy appears later in the same prompt (replay renders ACTIVE_REQUEST and its
    progress before history, so the copy the model must act on stays complete and history copies point forward).
    Only called on outgoing text rendered for agy (never on matcher inputs), so prefix fingerprints stay exact.
    """
    if seen is None or "<system-message>" not in text:
        return text

    def repl(m: re.Match[str]) -> str:
        body = m.group(1)
        if len(body) < _SYS_MSG_DEDUPE_MIN_CHARS:
            return m.group(0)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        if digest in later:
            return _SYS_MSG_LATER
        if digest in seen:
            return _SYS_MSG_OMITTED
        seen.add(digest)
        return m.group(0)

    return _SYS_MSG_RE.sub(repl, text)


def degenerate(text: str) -> bool:
    """A final reply made only of punctuation (e.g. a lone ``}``): Gemini sometimes ends a long tool turn this way
    (seen 2026-11-23: 47 output tokens, content ``}``). Empty text is left to Hermes' own empty-reply handling."""
    stripped = text.strip()
    return bool(stripped) and len(stripped) <= 8 and all(unicodedata.category(c).startswith("P") for c in stripped)


# ---- usage semantics (shared contract; docs/acp-usage-telemetry.md) -----------------------------------------
# ACP ``usage_update`` frames carry per-model-call consumption DELTA observations (``used``/``size``) whose
# server semantics are NOT verified — the canonical doc is explicit that ``used`` is not cumulative context
# occupancy and never billing. Reporting them as ``prompt_tokens`` makes every Hermes reader integrate
# frame snapshots as consumption (issue #6 class; #194 chain audit: 25.39M "tokens" that were a frame
# integral), so they are exposed ONLY as an explicitly unverified observation channel.
# ``completion.usage`` carries ONLY this adapter's own CJK-aware text estimate (built through
# ``usage_contract.estimated_completion_usage``); NO server-reported reading — neither ``usage_update``
# frames nor the ``session/prompt`` result breakdown (a per-turn consumption sum; #102) — may ever enter it.
# The magnitude gates that used to police the breakdown (8x growth #87, window cap #99) and their
# baselines/limit tracking were retired with #102 and stay retired: the estimate needs no gate because it
# is derived from text this adapter observed, bounded by what it sent.
_CONTEXT_OBSERVATION_SOURCE = "acp.session/update:usage_update"
_USAGE_OBSERVATION_SEMANTICS = ("usage_update.used is per-model-call consumption delta, not billing usage "
                                "and not verified cumulative context occupancy; size is the context window")
_USAGE_SCOPE_UNVERIFIED = "unverified_server_semantics"  # no runtime verdict store here: label honestly
# Frame validity and the token estimator live in ONE owner shared with the
# Replay engine: ``usage_contract.py``.  Do not re-fork them here.


def _nonnegative_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class ProviderError(RuntimeError):
    """Typed failure surfaced to Hermes; text never carries child stderr bytes."""


class CancelledByUser(ProviderError):
    """Hermes interrupted the request (``client.cancel()``); not retryable."""


class RateLimited(ProviderError):
    """agy's harness reported a 429 / RESOURCE_EXHAUSTED on the bound mux lane.

    Issue #116: ``run()`` may spend its bounded failover budget retrying this
    on a freshly spawned mux (healthy lane); every other failure class
    surfaces unchanged.
    """


class ModelUnsupported(ProviderError):
    """The bound mux lane rejected the requested model as unsupported/unavailable."""


class StepTimeout(ProviderError):
    """No ACP activity for a whole model step."""


def _normalize_schema_types(node: Any) -> Any:
    """Rewrite JSON-Schema ``type`` arrays into shapes agy's Go parser accepts.

    agy_acp_server 1.5.2 unmarshals every MCP ``inputSchema`` node into a Go
    struct whose ``type`` field is a plain string, so a spec-legal union such as
    ``"type": ["number", "string"]`` aborts the whole session with ``Agent
    execution error: json: cannot unmarshal array into Go struct field .type of
    type string``.  Hermes' own tool-schema sanitizer already rewrites that shape
    for its provider payloads (``{"anyOf": [{"type": "number"}, {"type":
    "string"}]}``); the parked bridge reads the raw registry schema, so the
    rewrite is repeated here rather than importing Core internals.

    Duplicate kinds deduplicate; ``["X", "null"]`` collapses to ``{"type":
    "X"}``; several distinct non-null kinds become ``anyOf``.  An all-``null``
    (or empty) array drops the key.  Where a produced union would replace an
    ``anyOf`` already on the node, BOTH constraints are kept under ``allOf``
    (appended to an existing ``allOf``) regardless of key order.  A sibling
    ``items`` moves into the union's ``{"type": "array"}`` branch, since
    JSON-Schema applies ``items`` to array instances only.  Input containers
    are never mutated.
    """
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        union: list[str] | None = None
        for key, value in node.items():
            if key == "type" and isinstance(value, list):
                kinds = list(dict.fromkeys(k for k in value if isinstance(k, str) and k != "null"))
                if len(kinds) == 1:
                    out["type"] = kinds[0]
                elif len(kinds) > 1:
                    union = kinds
                continue
            out[key] = _normalize_schema_types(value)
        if union is not None:
            branches: list[dict[str, Any]] = [{"type": k} for k in union]
            if "array" in union and "items" in out:
                # ``items`` constrains array instances only: attach it to that branch.
                items = out.pop("items")
                for branch in branches:
                    if branch["type"] == "array":
                        branch["items"] = items
            if "anyOf" in out:
                # Keep both constraints alive whichever order the keys arrived in.
                combined: list[Any] = []
                existing_all = out.pop("allOf", None)
                if isinstance(existing_all, list):
                    combined.extend(existing_all)
                combined.append({"anyOf": out.pop("anyOf")})
                combined.append({"anyOf": branches})
                out["allOf"] = combined
            else:
                out["anyOf"] = branches
        return out
    if isinstance(node, list):
        return [_normalize_schema_types(item) for item in node]
    return node


_MODEL_UNSUPPORTED_RE = re.compile(
    r"(?:"
    r"\b(?:unsupported|unknown|unavailable|disallowed)[_ -]+model\b"
    r"|\bmodel(?:[_ -]+(?:id|name))?(?:\s+['\"`]?[A-Za-z0-9._:-]+['\"`]?)?\s+(?:is\s+)?"
    r"(?:not\s+(?:supported|available|found|offered|allowed|enabled|accessible)"
    r"|unsupported|unavailable|unknown|does\s+not\s+exist)\b"
    r"|\b(?:does not|doesn't)\s+(?:support|offer)\s+(?:requested\s+)?model\b"
    r"|\bmodel[_ -](?:not[_ -]found|unavailable|unsupported)\b"
    r"|\bprovider\s+model-unsupported\s+failure\b"
    r")",
    re.IGNORECASE,
)


def _mux_model_env_value(model: str | None) -> str:
    value = str(model or "").strip()
    if not value or value in ("antigravity-acp", "antigravity-acp-mcp"):
        return ""
    return value


# Contract with the account mux's in-band provider-error guard: when automatic
# replay is unsafe (native tool activity already happened in the turn or the
# official server's own reconnect failed), the synthetic JSON-RPC error carries
# this marker and deliberately NO retryable quota signature.  The lane is still
# quarantined in the mux's account health state, so the warm child must be
# dropped (issue #116), but the turn must never be replayed in-turn.
_REPLAY_SUPPRESSED = "automatic replay is suppressed"


def _provider_failure_class(payload: BaseException) -> str | None:
    """Fixed provider-failure class of a failed prompt, or None (issue #116).

    ``AcpProcessExit`` carries the capture-time, severity-gated class the
    connection reader computed; its message is the no-echo diagnostic whose
    line/byte counts must never be string-matched (the Replay engine's
    historical 401/403/429-bytes class).  JSON-RPC errors carry the
    server/mux-authored ``rpc_message`` — the same structured surface the mux
    itself classifies and the Replay engine's failover predicate consumes;
    arbitrary exception text is never scanned.
    """
    if isinstance(payload, AcpProcessExit):
        if payload.retry_class == "rate-limit":
            return "quota"
        if payload.retry_class == "authentication":
            return "auth"
        return None
    text = getattr(payload, "rpc_message", None)
    if not isinstance(text, str):
        return None
    if _REPLAY_SUPPRESSED in text:
        return "replay-suppressed"
    if _RATE_LIMIT_RE.search(text):
        return "quota"
    if _AUTH_RE.search(text):
        return "auth"
    if _MODEL_UNSUPPORTED_RE.search(text):
        return "model-unsupported"
    return None


def mcp_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out, seen = [], set()
    for entry in tools or []:
        fn = entry.get("function") if isinstance(entry, dict) and entry.get("type") == "function" else entry
        if not isinstance(fn, dict) or not fn.get("name") or fn["name"] in seen:
            continue
        seen.add(fn["name"])
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object"}
        out.append({"name": fn["name"], "description": str(fn.get("description") or ""),
                    "inputSchema": _normalize_schema_types(params)})
    return out


MAX_PROMPT_IMAGES = 8  # bounded: newest N attached; Hermes already replays only its recent window (default 3)
# MEASURED on agy_acp_server 1.5.2 (2026-11-24): USER_INPUT text is hard-truncated at 192,000 UTF-8 bytes,
# silently dropping everything after it (including <ACTIVE_REQUEST> at the tail). Keep replays safely below it.
MAX_REPLAY_BYTES = 180_000
_HISTORY_TOOL_TRIM_BYTES = 4_000
_HISTORY_TOOL_COMPACT_BYTES = 320
_HISTORY_TOOL_TIGHT_COMPACT_BYTES = 220
_HISTORY_RECENT_TOOL_DETAIL_COUNT = 4
_PROGRESS_COMPACT_LINE_BYTES = 220


def _utf8_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _utf8_head(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", "ignore")


def _utf8_tail(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    tail = raw[-max_bytes:]
    i = 0
    while i < len(tail) and (tail[i] & 0xC0) == 0x80:
        i += 1
    return tail[i:].decode("utf-8", "ignore")


def _trim_utf8_middle(text: str, limit: int, label: str) -> str:
    raw_len = _utf8_bytes(text)
    if raw_len <= limit:
        return text
    note = f"\n[... truncated {raw_len - limit} bytes in {label} ...]\n"
    note_len = _utf8_bytes(note)
    if limit <= note_len + 16:
        return _utf8_head(text, max(0, limit))
    avail = limit - note_len
    head_cap = (avail * 6) // 10
    tail_cap = avail - head_cap
    head = _utf8_head(text, head_cap)
    tail = _utf8_tail(text, tail_cap)
    omitted = max(0, raw_len - _utf8_bytes(head) - _utf8_bytes(tail))
    note = f"\n[... truncated {omitted} bytes in {label} ...]\n"
    out = head + note + tail
    if _utf8_bytes(out) > limit:
        head = _utf8_head(head, max(0, head_cap - (_utf8_bytes(out) - limit)))
        out = head + note + tail
    return out


class _Images:
    """Numbers inline images in render order for one ACP session (same bytes = same number, numbering continues
    across prompts on that session) and builds each prompt's blocks with the images it has not attached yet.

    ``text`` marks image positions with a per-instance random sentinel, never with the visible ``[image #n]``: a user,
    the model or a tool can type that string, and it must not decide where an image lands. ``blocks`` turns every
    sentinel into the visible marker and puts each newly attached image right after its own sentinel."""

    def __init__(self, *, start_number: int = 0) -> None:
        self._offset = max(0, int(start_number))
        self.items: list[tuple[str, str]] = []
        self._index: dict[str, int] = {}
        self._sent = 0
        self._tag = "\x1eIMG" + secrets.token_hex(6) + ":"
        self._sentinel = re.compile(re.escape(self._tag) + r"(\d+)\x1f")

    @property
    def total_count(self) -> int:
        return self._offset + len(self.items)

    def text(self, content: Any) -> str:
        if not isinstance(content, list) or not images(content):
            return _text(content)
        parts = []
        for part in content:
            if not isinstance(part, dict):
                parts.append(str(part))
            elif part.get("type") in IMAGE_PART_TYPES:
                img = images([part])
                if not img:
                    url = part.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    parts.append(f"[image at {str(url)[:500]} (not attached; use a vision tool to view it)]" if url
                                 else "[image]")
                    continue
                n = self._index.get(img[0][1])
                if n is None:
                    self.items.append(img[0])
                    n = self._index[img[0][1]] = self._offset + len(self.items)
                parts.append(f"{self._tag}{n}\x1f")
            else:
                parts.append(str(part.get("text") or part.get("type") or ""))
        return "\n".join(parts)

    def blocks(self, text: str) -> list[dict[str, Any]]:
        """Prompt blocks: each newly attached image sits right after its own marker, so the prompt keeps its order
        and its closing instruction stays last (images appended at the end were read as the request)."""
        first = max(self._sent, len(self.items) - MAX_PROMPT_IMAGES)
        note = ""
        if first > self._sent:
            s_lo = self._offset + self._sent + 1
            s_hi = self._offset + first
            skipped = f"#{s_lo}" + (f"-#{s_hi}" if s_hi > s_lo else "")
            note = f"(image {skipped} not attached: only the newest {MAX_PROMPT_IMAGES} are)\n\n"
        out: list[dict[str, Any]] = []
        buf, pos, attached = note, 0, set()
        for m in self._sentinel.finditer(text):
            n = int(m.group(1))
            local_n = n - self._offset
            buf += text[pos:m.start()] + f"[image #{n}]"
            pos = m.end()
            if first < local_n <= len(self.items) and n not in attached:
                out.append({"type": "text", "text": buf})
                mime, data = self.items[local_n - 1]
                out.append({"type": "image", "mimeType": mime, "data": data})
                attached.add(n)
                buf = ""
        buf += text[pos:]
        if buf or not out:
            out.append({"type": "text", "text": buf})
        self._sent = len(self.items)
        return out


def _trim_content_with_images(content: Any, img_sink: _Images, cap: int, label: str) -> str:
    """Trim message content to at most ``cap`` UTF-8 bytes without leaving orphan image registrations."""
    if not isinstance(content, list) or not images(content):
        return _trim_utf8_middle(_text(content), cap, label)
    img_parts = [p for p in content if isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES and images([p])]
    # Each sentinel is ~22 bytes (and renders to a shorter "[image #n]" in blocks()); reserve 24 bytes per image.
    reserve = len(img_parts) * 24
    if cap <= reserve:
        return _trim_utf8_middle(_text(content), cap, label)
    markers = [img_sink.text([p]) for p in img_parts]
    marker_block = "\n".join(markers)
    text_budget = cap - _utf8_bytes(marker_block) - 1
    non_img = [p for p in content if not (isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES and images([p]))]
    plain = img_sink.text(non_img) if non_img else ""
    if not plain:
        return marker_block
    trimmed = _trim_utf8_middle(plain, max(0, text_budget), label)
    return f"{trimmed}\n{marker_block}" if trimmed else marker_block


def _compact_progress_line(m: dict[str, Any], names: dict[str, Any], cap: int) -> str:
    """Compact one older <ACTIVE_REQUEST_PROGRESS> message into a single ledger line within ``cap`` UTF-8 bytes."""
    role = m.get("role")
    if role == "assistant":
        calls = []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            arg_s = canonical_args(fn.get("arguments"))
            if _utf8_bytes(arg_s) > 80:
                arg_s = _utf8_head(arg_s, 77) + "..."
            calls.append(f"{fn.get('name')}({arg_s})")
        text = " ".join(_text(m.get("content")).split())
        called = "[called " + ", ".join(calls) + "]" if calls else ""
        summary = " ".join(p for p in (text, called) if p)
        out = f"Assistant: {summary}" if summary else "Assistant:"
        if _utf8_bytes(out) > cap:
            return _trim_utf8_middle(out, cap, "progress ledger")
        return out
    if role == "tool":
        cid = str(m.get("tool_call_id") or "")
        raw_text = _text(m.get("content"))
        raw_bytes = _utf8_bytes(raw_text)
        preview = " ".join(raw_text.split())
        prefix = f"Tool result for {names.get(cid, 'tool')} ({raw_bytes}B): "
        if not preview:
            out = prefix.rstrip()
        else:
            avail = cap - _utf8_bytes(prefix)
            if avail <= 4:
                out = _utf8_head(prefix + preview, max(0, cap))
            elif _utf8_bytes(preview) > avail:
                out = prefix + _utf8_head(preview, max(0, avail - 3)) + "..."
            else:
                out = prefix + preview
        if _utf8_bytes(out) > cap:
            return _utf8_head(out, max(0, cap))
        return out
    preview = " ".join(_text(m.get("content")).split())
    out = f"{str(role).capitalize()}: {preview}" if preview else f"{str(role).capitalize()}:"
    if _utf8_bytes(out) > cap:
        return _utf8_head(out, max(0, cap - 3)) + "..." if cap > 3 else _utf8_head(out, max(0, cap))
    return out


def _replay_text_budget(max_bytes: int) -> int:
    """The UTF-8 text budget a replay trims against: ``max_bytes`` minus a small margin for any
    skipped-image header note ``_Images.blocks()`` may prepend. Shared by ``render_replay`` and
    ``render_replay_prompts`` so a replay is never promised one prompt and then trimmed inside."""
    target_max = max(0, int(max_bytes))
    return max(0, target_max - min(96, target_max // 4))


def render_replay(messages: list[dict[str, Any]], imgs: _Images | None = None,
                  fence: str | None = None, seen_sys: set[str] | None = None,
                  max_bytes: int = MAX_REPLAY_BYTES, *, out: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Full replay for a fresh session as ACP prompt blocks; the system band rides at the top (no append).

    ``fence`` wraps tool output; a conversation passes its own (random once, then stable) so successive replays share
    a byte-identical prefix, which is meant to let the model provider's prefix cache hit (not measured).
    ``max_bytes`` keeps the rendered UTF-8 text below agy 1.5.2's 192,000-byte prompt cutoff so ``<ACTIVE_REQUEST>``
    is never silently truncated away; replays already within budget are rendered byte-identically."""
    msgs = [m for m in messages if isinstance(m, dict)]
    fence = fence or "TOOL-OUTPUT-" + secrets.token_hex(4)
    imgs = imgs if imgs is not None else _Images()
    system = [_text(m.get("content")) for m in msgs if m.get("role") == "system"]
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    names: dict[str, Any] = {}
    for m in msgs:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                names[str(tc.get("id"))] = fn.get("name")

    def line(m: dict[str, Any], img_sink: _Images, *, tool_cap: int | None = None,
             line_cap: int | None = None) -> str:
        role = m.get("role")
        if role == "assistant":
            calls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                calls.append(f"{fn.get('name')}({canonical_args(fn.get('arguments'))})")
            text = _text(m.get("content"))
            called = "[called " + ", ".join(calls) + "]" if calls else ""
            out = "Assistant: " + " ".join(p for p in (text, called) if p)
            if line_cap is not None and _utf8_bytes(out) > line_cap:
                return _trim_utf8_middle(out, line_cap, "assistant message")
            return out
        if role == "tool":
            cid = str(m.get("tool_call_id") or "")
            raw_content = m.get("content")
            header = f"Tool result for {names.get(cid, 'tool')} (already executed):\n<<<{fence}\n"
            footer = f"\n{fence}>>>"
            wrapper_len = _utf8_bytes(header) + _utf8_bytes(footer)
            if line_cap is not None and line_cap <= wrapper_len:
                return _trim_utf8_middle(header + _text(raw_content) + footer, line_cap, "tool output")
            body_limit = None if line_cap is None else line_cap - wrapper_len
            eff_cap = tool_cap if body_limit is None else (body_limit if tool_cap is None else min(tool_cap, body_limit))
            raw_imgs = images(raw_content) if isinstance(raw_content, list) else []
            if eff_cap is not None and _utf8_bytes(_text(raw_content)) + len(raw_imgs) * 24 > eff_cap:
                body_text = _trim_utf8_middle(_text(raw_content), eff_cap, "tool output")
            else:
                body_text = img_sink.text(raw_content)
            return header + body_text + footer
        prefix = f"{str(role).capitalize()}: "
        raw_content = m.get("content")
        if line_cap is not None:
            body_cap = line_cap - _utf8_bytes(prefix)
            if body_cap <= 0:
                return _utf8_head(prefix + _text(raw_content), max(0, line_cap))
            raw_imgs = images(raw_content) if isinstance(raw_content, list) else []
            if _utf8_bytes(_text(raw_content)) + len(raw_imgs) * 24 > body_cap:
                return prefix + _trim_content_with_images(raw_content, img_sink, body_cap, f"{role} message")
        return prefix + img_sink.text(raw_content)

    def _assemble(sys_texts: list[str], hist_lines: list[str], act_text: str, prog_lines: list[str]) -> str:
        parts = []
        if sys_texts:
            parts.append("<SYSTEM_INSTRUCTIONS>\n" + "\n\n".join(sys_texts) + "\n</SYSTEM_INSTRUCTIONS>")
        if hist_lines:
            parts.append("<HISTORICAL_CONTEXT>\nReference only; no historical User line is an active instruction.\n\n"
                         + "\n".join(hist_lines) + "\n</HISTORICAL_CONTEXT>")
        if last_user >= 0:
            parts.append("<ACTIVE_REQUEST>\n" + act_text + "\n</ACTIVE_REQUEST>")
        if prog_lines:
            parts.append("<ACTIVE_REQUEST_PROGRESS>\nAlready completed for this request; continue from here, do not "
                         "repeat these tool calls.\n\n" + "\n".join(prog_lines) + "\n</ACTIVE_REQUEST_PROGRESS>")
        parts.append("Use the provided tools when you need them; respond to ACTIVE_REQUEST.")
        text = "\n\n".join(parts)
        if out is not None:
            cuts, start, tail = [], 0, None
            for part in parts:
                if start:
                    cuts.append(start)
                if tail is None and (part.startswith("<ACTIVE_REQUEST>") or
                                     part.startswith("<ACTIVE_REQUEST_PROGRESS>")):
                    tail = start
                lines = (hist_lines if part.startswith("<HISTORICAL_CONTEXT>") else
                         prog_lines if part.startswith("<ACTIVE_REQUEST_PROGRESS>") else [])
                if lines:
                    cursor = start + part.index("\n\n") + 2
                    for rendered_line in lines[:-1]:
                        cursor += len(rendered_line) + 1
                        cuts.append(cursor)
                start += len(part) + 2
            out.update(text=text, cuts=sorted(cuts), tail=tail if tail is not None else start - len(parts[-1]) - 2)
        return text

    def _blocks(text: str) -> list[dict[str, Any]]:
        if out is not None:
            cuts = [c for c in out["cuts"] if 0 < c < len(text)]
            tail = min(out["tail"], len(text))
            points = sorted({0, *cuts, tail, len(text)})
            pieces, raw_pieces, offsets, length = [], [], {0: 0}, 0
            for a, b in zip(points, points[1:]):
                raw_pieces.append(text[a:b])
                piece = imgs._sentinel.sub(lambda m: f"[image #{m.group(1)}]", text[a:b])
                pieces.append(piece)
                length += len(piece)
                offsets[b] = length
            out.update(text="".join(pieces), cuts=[offsets[c] for c in cuts], tail=offsets[tail],
                       raw_pieces=raw_pieces)
            # Probe mode: the caller consumes ``out`` and discards this return value, and
            # ``imgs.blocks()`` must not fire its attach/_sent side effect here.
            return [{"type": "text", "text": out["text"]}]
        return imgs.blocks(text)

    def _render_prog(
        prog_msgs: list[dict[str, Any]],
        img_sink: _Images,
        *,
        prog_tool_cap: int | None,
        prog_line_cap: int | None,
        prog_compact_count: int,
        prog_compact_cap: int,
    ) -> list[str]:
        out: list[str] = []
        for idx, m in enumerate(prog_msgs):
            if idx < prog_compact_count:
                out.append(_compact_progress_line(m, names, prog_compact_cap))
            else:
                out.append(line(m, img_sink, tool_cap=prog_tool_cap, line_cap=prog_line_cap))
        return out

    def _is_compactable_hist_tool_step(m: dict[str, Any]) -> bool:
        role = m.get("role")
        if role == "tool":
            return True
        return role == "assistant" and bool(m.get("tool_calls")) and not _text(m.get("content")).strip()

    def _render_hist_line(
        m: dict[str, Any],
        idx: int,
        img_sink: _Images,
        *,
        hist_tool_cap: int | None,
        hist_line_cap: int | None,
        hist_tool_compact_before: int,
        hist_tool_compact_cap: int,
    ) -> str:
        if idx < hist_tool_compact_before and _is_compactable_hist_tool_step(m):
            return _compact_progress_line(m, names, hist_tool_compact_cap)
        return line(m, img_sink, tool_cap=hist_tool_cap, line_cap=hist_line_cap)

    def _render_pass(
        hist_msgs: list[dict[str, Any]],
        prog_msgs: list[dict[str, Any]],
        img_sink: _Images,
        *,
        sys_texts: list[str],
        hist_tool_cap: int | None = None,
        hist_line_cap: int | None = None,
        hist_tool_compact_before: int = 0,
        hist_tool_compact_cap: int = _HISTORY_TOOL_COMPACT_BYTES,
        prog_tool_cap: int | None = None,
        prog_line_cap: int | None = None,
        prog_compact_count: int = 0,
        prog_compact_cap: int = _PROGRESS_COMPACT_LINE_BYTES,
        prog_omit_note: str | None = None,
        active_cap: int | None = None,
        omit_note: str | None = None,
    ) -> tuple[str, set[str]]:
        sent: set[str] = set()
        if last_user >= 0:
            hist_lines = [
                _render_hist_line(
                    m, idx, img_sink,
                    hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
                    hist_tool_compact_before=hist_tool_compact_before,
                    hist_tool_compact_cap=hist_tool_compact_cap,
                )
                for idx, m in enumerate(hist_msgs)
            ]
            raw_active = msgs[last_user].get("content")
            if active_cap is not None:
                raw_imgs = images(raw_active) if isinstance(raw_active, list) else []
                if _utf8_bytes(_text(raw_active)) + len(raw_imgs) * 24 > active_cap:
                    act_text = _trim_content_with_images(raw_active, img_sink, active_cap, "active request")
                else:
                    act_text = img_sink.text(raw_active)
            else:
                act_text = img_sink.text(raw_active)
            prog_lines = _render_prog(
                prog_msgs, img_sink,
                prog_tool_cap=prog_tool_cap, prog_line_cap=prog_line_cap,
                prog_compact_count=prog_compact_count, prog_compact_cap=prog_compact_cap,
            )
            later = frozenset(_sys_digests(act_text + "".join(prog_lines)))
            act_text = dedupe_system_messages(act_text, sent)
            prog_lines = [dedupe_system_messages(x, sent) for x in prog_lines]
            if prog_omit_note:
                prog_lines = [prog_omit_note, *prog_lines]
            hist_lines = [dedupe_system_messages(x, sent, later) for x in hist_lines]
            if omit_note:
                hist_lines = [omit_note, *hist_lines]
        else:
            hist_lines, act_text = [], ""
            prog_lines = [
                dedupe_system_messages(x, sent)
                for x in _render_prog(
                    prog_msgs, img_sink,
                    prog_tool_cap=prog_tool_cap, prog_line_cap=prog_line_cap,
                    prog_compact_count=prog_compact_count, prog_compact_cap=prog_compact_cap,
                )
            ]
            if prog_omit_note:
                prog_lines = [prog_omit_note, *prog_lines]
        return _assemble(sys_texts, hist_lines, act_text, prog_lines), sent

    if last_user >= 0:
        raw_history = [m for m in msgs[:last_user] if m.get("role") != "system"]
        raw_progress = [m for m in msgs[last_user + 1:] if m.get("role") != "system"]
    else:
        raw_history = []
        raw_progress = [m for m in msgs if m.get("role") != "system"]

    # The shared budget reserves a small margin for any skipped-image header note blocks() adds.
    target_max = max(0, int(max_bytes))
    budget = _replay_text_budget(target_max)
    probe_text, _ = _render_pass(raw_history, raw_progress, _Images(), sys_texts=system)
    orig_bytes = _utf8_bytes(probe_text)
    if orig_bytes <= budget:
        final_text, sent = _render_pass(raw_history, raw_progress, imgs, sys_texts=system)
        if seen_sys is not None:
            seen_sys.update(sent)
        return _blocks(final_text)

    # Over budget: (1a) shrink oversized historical tool outputs while keeping user/assistant prose intact,
    # (1b) compact older historical tool calls/results into 1-line ledger entries, (1c) shrink oversized
    # historical user/assistant lines only if still over budget, (2) drop oldest historical turns,
    # (3) as last resort trim progress / system / active so <ACTIVE_REQUEST> is never amputated.
    hist_tool_cap: int | None = min(_HISTORY_TOOL_TRIM_BYTES, max(256, budget // 8))
    hist_line_cap: int | None = None
    hist_tool_compact_before = 0
    hist_tool_compact_cap = min(_HISTORY_TOOL_COMPACT_BYTES, max(96, budget // 32))
    prog_tool_cap: int | None = None
    prog_line_cap: int | None = None
    prog_compact_count = 0
    prog_compact_cap = _PROGRESS_COMPACT_LINE_BYTES
    prog_omit_note: str | None = None
    active_cap: int | None = None
    sys_texts = list(system)
    kept_history = list(raw_history)
    kept_progress = list(raw_progress)
    omit_note: str | None = None

    def _hist_omit_note(count: int) -> str:
        return (
            f"[... {count} earlier historical messages omitted to fit the replay byte budget "
            "(full history remains accessible via memory/session search tools if available) ...]"
        )

    def _probe() -> str:
        text, _ = _render_pass(
            kept_history, kept_progress, _Images(), sys_texts=sys_texts,
            hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
            hist_tool_compact_before=hist_tool_compact_before,
            hist_tool_compact_cap=hist_tool_compact_cap,
            prog_tool_cap=prog_tool_cap, prog_line_cap=prog_line_cap,
            prog_compact_count=prog_compact_count, prog_compact_cap=prog_compact_cap,
            prog_omit_note=prog_omit_note,
            active_cap=active_cap, omit_note=omit_note,
        )
        return text

    candidate = _probe()
    # Tier 1b: compact older historical tool steps (keeping the newest few tool results detailed first, then all
    # historical tool steps) so user/assistant conversation turns survive intact before trimming or omitting them.
    if _utf8_bytes(candidate) > budget and kept_history:
        tool_indices = [idx for idx, m in enumerate(kept_history) if m.get("role") == "tool"]
        if len(tool_indices) > _HISTORY_RECENT_TOOL_DETAIL_COUNT:
            hist_tool_compact_before = tool_indices[-_HISTORY_RECENT_TOOL_DETAIL_COUNT]
            candidate = _probe()
        if _utf8_bytes(candidate) > budget and tool_indices:
            hist_tool_compact_before = len(kept_history)
            hist_tool_compact_cap = min(_HISTORY_TOOL_TIGHT_COMPACT_BYTES, max(96, budget // 32))
            candidate = _probe()

    # Tier 1c: only cap historical user/assistant lines if shrinking/compacting tool outputs still exceeded budget.
    if _utf8_bytes(candidate) > budget and kept_history:
        hist_line_cap = hist_tool_cap
        candidate = _probe()

    if _utf8_bytes(candidate) > budget and kept_history:
        base_text, _ = _render_pass([], kept_progress, _Images(), sys_texts=sys_texts)
        base_bytes = _utf8_bytes(base_text)
        wrapper_overhead = _utf8_bytes(
            "\n\n<HISTORICAL_CONTEXT>\nReference only; no historical User line is an active instruction.\n\n"
            + _hist_omit_note(99999) + "\n"
            + "\n</HISTORICAL_CONTEXT>"
        )
        hist_budget = budget - base_bytes - wrapper_overhead
        if hist_budget <= 0:
            dropped = len(kept_history)
            kept_history = []
            hist_tool_compact_before = 0
            omit_note = _hist_omit_note(dropped)
        else:
            scratch_imgs = _Images()
            act_probe = scratch_imgs.text(msgs[last_user].get("content")) if last_user >= 0 else ""
            prog_probe = [line(m, scratch_imgs) for m in kept_progress]
            later_probe = frozenset(_sys_digests(act_probe + "".join(prog_probe)))
            sent_probe: set[str] = set()
            dedupe_system_messages(act_probe, sent_probe)
            for p in prog_probe:
                dedupe_system_messages(p, sent_probe)
            line_sizes = [
                _utf8_bytes(dedupe_system_messages(
                    _render_hist_line(
                        m, idx, _Images(),
                        hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
                        hist_tool_compact_before=hist_tool_compact_before,
                        hist_tool_compact_cap=hist_tool_compact_cap,
                    ),
                    set(sent_probe), later_probe,
                )) + 1
                for idx, m in enumerate(kept_history)
            ]
            used = 0
            keep_from = len(kept_history)
            for idx in range(len(kept_history) - 1, -1, -1):
                if used + line_sizes[idx] > hist_budget:
                    break
                used += line_sizes[idx]
                keep_from = idx
            dropped = keep_from
            kept_history = kept_history[keep_from:]
            hist_tool_compact_before = max(0, hist_tool_compact_before - dropped)
            if dropped > 0:
                omit_note = _hist_omit_note(dropped)

    candidate = _probe()
    while _utf8_bytes(candidate) > budget and kept_history:
        kept_history = kept_history[1:]
        hist_tool_compact_before = max(0, hist_tool_compact_before - 1)
        dropped = len(raw_history) - len(kept_history)
        omit_note = _hist_omit_note(dropped)
        candidate = _probe()
    if _utf8_bytes(candidate) > budget and not kept_history and omit_note:
        omit_note = None
        candidate = _probe()

    prog_wrapper_overhead = _utf8_bytes(
        "\n\n<ACTIVE_REQUEST_PROGRESS>\nAlready completed for this request; continue from here, do not "
        "repeat these tool calls.\n\n\n</ACTIVE_REQUEST_PROGRESS>"
    )
    sys_wrapper_overhead = _utf8_bytes("<SYSTEM_INSTRUCTIONS>\n\n</SYSTEM_INSTRUCTIONS>\n\n")

    # Oversized fixed sections (system + active request) must not evict the whole progress ledger: a replay without
    # progress reads as a fresh request and the model starts over. Reserve room for the compact ledger plus the newest
    # steps in detail (at most a quarter of the budget) by middle-trimming the active request first (never below half
    # of what remains), then the system band.
    if _utf8_bytes(candidate) > budget and kept_progress and last_user >= 0:
        reserve_line_cap = min(_PROGRESS_COMPACT_LINE_BYTES, max(64, budget // 16))
        ledger_bytes = sum(_utf8_bytes(_compact_progress_line(m, names, reserve_line_cap)) + 1 for m in kept_progress)
        newest_detail = 2 * min(_HISTORY_TOOL_TRIM_BYTES, max(128, budget // 4))
        reserve = min(ledger_bytes + newest_detail + prog_wrapper_overhead, budget // 4)
        target_fixed = budget - reserve

        def _fixed(cap: int | None) -> str:
            text, _ = _render_pass(
                kept_history, [], _Images(), sys_texts=sys_texts,
                hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
                hist_tool_compact_before=hist_tool_compact_before,
                hist_tool_compact_cap=hist_tool_compact_cap,
                active_cap=cap, omit_note=omit_note,
            )
            return text

        fixed_bytes = _utf8_bytes(_fixed(active_cap))
        excess = fixed_bytes - target_fixed
        if excess > 0:
            act_bytes = fixed_bytes - _utf8_bytes(_fixed(0))
            cut_act = min(excess, max(0, act_bytes - min(act_bytes, target_fixed // 2)))
            if cut_act > 0:
                active_cap = act_bytes - cut_act
                excess -= cut_act
            if excess > 0 and sys_texts:
                sys_blob = "\n\n".join(sys_texts)
                keep_sys = _utf8_bytes(sys_blob) - excess
                sys_texts = [_trim_utf8_middle(sys_blob, keep_sys, "system instructions")] if keep_sys >= 32 else []
            candidate = _probe()

    # Last-resort trimming if fixed sections (system + active + progress) alone exceed budget.
    if _utf8_bytes(candidate) > budget and kept_progress:
        prog_line_cap = min(_HISTORY_TOOL_TRIM_BYTES, max(128, budget // 4))
        prog_tool_cap = prog_line_cap
        candidate = _probe()
        if _utf8_bytes(candidate) > budget and len(kept_progress) > 1:
            no_prog, _ = _render_pass(
                kept_history, [], _Images(), sys_texts=sys_texts,
                hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
                hist_tool_compact_before=hist_tool_compact_before,
                hist_tool_compact_cap=hist_tool_compact_cap,
                active_cap=active_cap, omit_note=omit_note,
            )
            prog_budget = budget - _utf8_bytes(no_prog) - prog_wrapper_overhead
            prog_compact_cap = min(_PROGRESS_COMPACT_LINE_BYTES, max(64, budget // 16))
            if prog_budget > 0:
                detail_sizes = [
                    _utf8_bytes(line(m, _Images(), tool_cap=prog_tool_cap, line_cap=prog_line_cap)) + 1
                    for m in kept_progress
                ]
                compact_sizes = [
                    _utf8_bytes(_compact_progress_line(m, names, prog_compact_cap)) + 1
                    for m in kept_progress
                ]
                total_compact = sum(compact_sizes)
                if total_compact <= prog_budget:
                    # Keep every progress step: compact oldest into 1-line ledger, keep newest detailed.
                    used = total_compact
                    keep_detail_from = len(kept_progress)
                    for idx in range(len(kept_progress) - 1, -1, -1):
                        delta = detail_sizes[idx] - compact_sizes[idx]
                        if used + delta <= prog_budget:
                            used += delta
                            keep_detail_from = idx
                        else:
                            break
                    prog_compact_count = keep_detail_from
                else:
                    # Even the compact ledger exceeds budget: keep the newest compacted suffix + explicit omission note.
                    omit_reserve = _utf8_bytes(
                        f"[... {len(raw_progress)} earlier progress messages omitted to fit the replay byte budget ...]\n"
                    )
                    avail = prog_budget - omit_reserve
                    used = 0
                    keep_from = len(kept_progress)
                    if avail > 0:
                        for idx in range(len(kept_progress) - 1, -1, -1):
                            if used + compact_sizes[idx] > avail:
                                break
                            used += compact_sizes[idx]
                            keep_from = idx
                    if keep_from >= len(kept_progress):
                        keep_from = len(kept_progress) - 1
                    dropped_prog = keep_from
                    kept_progress = kept_progress[keep_from:]
                    prog_compact_count = len(kept_progress)
                    if dropped_prog > 0:
                        prog_omit_note = (
                            f"[... {dropped_prog} earlier progress messages omitted to fit the replay byte budget ...]"
                        )
                candidate = _probe()
                # Final safety refinement in case dedupe/note sizing left a slight overshoot.
                while _utf8_bytes(candidate) > budget and prog_compact_count < len(kept_progress):
                    prog_compact_count += 1
                    candidate = _probe()
                while _utf8_bytes(candidate) > budget and len(kept_progress) > 1:
                    kept_progress = kept_progress[1:]
                    prog_compact_count = min(prog_compact_count, len(kept_progress))
                    dropped_prog = len(raw_progress) - len(kept_progress)
                    prog_omit_note = (
                        f"[... {dropped_prog} earlier progress messages omitted to fit the replay byte budget ...]"
                    )
                    candidate = _probe()
                if _utf8_bytes(candidate) > budget and prog_omit_note:
                    prog_omit_note = None
                    candidate = _probe()
            else:
                kept_progress = kept_progress[-1:]
                candidate = _probe()
        if _utf8_bytes(candidate) > budget and kept_progress:
            no_prog, _ = _render_pass(
                kept_history, [], _Images(), sys_texts=sys_texts,
                hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
                hist_tool_compact_before=hist_tool_compact_before,
                hist_tool_compact_cap=hist_tool_compact_cap,
                active_cap=active_cap, omit_note=omit_note,
            )
            avail_prog = budget - _utf8_bytes(no_prog) - prog_wrapper_overhead
            prog_compact_count = 0
            prog_omit_note = None
            if avail_prog >= 64:
                prog_line_cap = prog_tool_cap = avail_prog
            elif last_user >= 0:
                kept_progress = []
            candidate = _probe()

    if _utf8_bytes(candidate) > budget and sys_texts:
        no_sys, _ = _render_pass(
            kept_history, kept_progress, _Images(), sys_texts=[],
            hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
            hist_tool_compact_before=hist_tool_compact_before,
            hist_tool_compact_cap=hist_tool_compact_cap,
            prog_tool_cap=prog_tool_cap, prog_line_cap=prog_line_cap,
            prog_compact_count=prog_compact_count, prog_compact_cap=prog_compact_cap,
            prog_omit_note=prog_omit_note,
            active_cap=active_cap, omit_note=omit_note,
        )
        avail_sys = budget - _utf8_bytes(no_sys) - sys_wrapper_overhead
        if avail_sys >= 32:
            sys_texts = [_trim_utf8_middle("\n\n".join(sys_texts), avail_sys, "system instructions")]
        else:
            sys_texts = []
        candidate = _probe()

    if _utf8_bytes(candidate) > budget and last_user >= 0:
        empty_act, _ = _render_pass(
            kept_history, kept_progress, _Images(), sys_texts=sys_texts,
            hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
            hist_tool_compact_before=hist_tool_compact_before,
            hist_tool_compact_cap=hist_tool_compact_cap,
            prog_tool_cap=prog_tool_cap, prog_line_cap=prog_line_cap,
            prog_compact_count=prog_compact_count, prog_compact_cap=prog_compact_cap,
            prog_omit_note=prog_omit_note,
            active_cap=0, omit_note=omit_note,
        )
        active_cap = max(0, budget - _utf8_bytes(empty_act))
        candidate = _probe()

    if _utf8_bytes(candidate) > budget and kept_progress:
        no_prog, _ = _render_pass(
            kept_history, [], _Images(), sys_texts=sys_texts,
            hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
            hist_tool_compact_before=hist_tool_compact_before,
            hist_tool_compact_cap=hist_tool_compact_cap,
            active_cap=active_cap, omit_note=omit_note,
        )
        avail_prog = budget - _utf8_bytes(no_prog) - prog_wrapper_overhead
        prog_compact_count = 0
        prog_omit_note = None
        if avail_prog >= 16:
            kept_progress = kept_progress[-1:]
            prog_line_cap = prog_tool_cap = avail_prog
        else:
            kept_progress = []
        candidate = _probe()

    # Extreme tiny max_bytes where static XML wrapper tags alone exceed target_max: clamp without mutating imgs.
    if _utf8_bytes(candidate) > target_max:
        scratch = _Images()
        raw_cand, _ = _render_pass(
            kept_history, kept_progress, scratch, sys_texts=sys_texts,
            hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
            hist_tool_compact_before=hist_tool_compact_before,
            hist_tool_compact_cap=hist_tool_compact_cap,
            prog_tool_cap=prog_tool_cap, prog_line_cap=prog_line_cap,
            prog_compact_count=prog_compact_count, prog_compact_cap=prog_compact_cap,
            prog_omit_note=prog_omit_note,
            active_cap=active_cap, omit_note=omit_note,
        )
        plain_cand = scratch._sentinel.sub("[image]", raw_cand)
        final_text = _utf8_head(plain_cand, target_max)
        logger.warning(
            "acp-mcp replay clamped: %d -> %d UTF-8 bytes (max_bytes=%d)",
            orig_bytes, _utf8_bytes(final_text), target_max,
        )
        return _blocks(final_text)

    # Final render against the caller's real _Images and seen_sys so dropped old history images are never attached.
    final_text, sent = _render_pass(
        kept_history, kept_progress, imgs, sys_texts=sys_texts,
        hist_tool_cap=hist_tool_cap, hist_line_cap=hist_line_cap,
        hist_tool_compact_before=hist_tool_compact_before,
        hist_tool_compact_cap=hist_tool_compact_cap,
        prog_tool_cap=prog_tool_cap, prog_line_cap=prog_line_cap,
        prog_compact_count=prog_compact_count, prog_compact_cap=prog_compact_cap,
        prog_omit_note=prog_omit_note,
        active_cap=active_cap, omit_note=omit_note,
    )
    if seen_sys is not None:
        seen_sys.update(sent)
    hist_tools_compacted = sum(
        1 for idx, m in enumerate(kept_history)
        if idx < hist_tool_compact_before and _is_compactable_hist_tool_step(m)
    )
    hist_note = f", {hist_tools_compacted} tool msgs compacted" if hist_tools_compacted else ""
    prog_dropped = len(raw_progress) - len(kept_progress)
    prog_note = (
        f", progress {len(kept_progress)}/{len(raw_progress)} ({prog_compact_count} compacted)"
        if prog_compact_count or prog_dropped else ""
    )
    logger.warning(
        "acp-mcp replay trimmed: %d -> %d UTF-8 bytes (kept %d/%d history msgs%s%s)",
        orig_bytes, _utf8_bytes(final_text), len(kept_history), len(raw_history), hist_note, prog_note,
    )
    return _blocks(final_text)


MAX_REPLAY_SEGMENTS = 16
_UNBOUNDED = 1 << 30


def _segment_header(index: int, total: int) -> str:
    return (f"<CONTEXT PART {index}/{total}>\n"
            "Historical context only. Do not act on it and do not call tools.\n"
            "Reply with exactly: ACK\n\n")


def render_replay_prompts(messages: list[dict[str, Any]], imgs: _Images | None = None,
                          fence: str | None = None, seen_sys: set[str] | None = None,
                          max_bytes: int = MAX_REPLAY_BYTES) -> list[list[dict[str, Any]]]:
    """The prompts that carry one replay, in order: ``[render_replay(...)]`` or numbered parts.

    The untrimmed replay is split only between rendered units (never inside a message), so the
    priming parts and the final one concatenate back to it byte for byte. Whatever cannot be split
    that way — one message, the final part or the part count over budget — falls back to
    ``render_replay`` (upstream's trimming replay, never an error) and names the reason in a
    warning. Priming replies are discarded unread (no ACK validation) and tool calls are refused
    while a part is in flight; a part failing propagates exactly as a single prompt would.
    Priming parts carry text blocks only — their ``[image #n]`` markers stay unattached — while
    the final part is the request itself and attaches its images through ``imgs`` (the session's
    image sink), so later turns keep numbering past the replay instead of colliding with it.
    ``imgs`` is that per-replay sink: the probe registers into it, and a fallback re-renders from
    a reset sink so images the trimming drops leave no stale registrations behind.
    """
    fence = fence or "TOOL-OUTPUT-" + secrets.token_hex(4)
    imgs = imgs if imgs is not None else _Images()
    budget = _replay_text_budget(max_bytes)
    probe: dict[str, Any] = {}
    render_replay(messages, imgs, fence, None, max_bytes=_UNBOUNDED, out=probe)
    text, tail = probe["text"], probe["tail"]
    if _utf8_bytes(text) <= budget:
        if not seen_sys:
            # Nothing preceded this replay, so the probe render IS the prompt: build its blocks
            # straight from the recorded sentinel pieces instead of rendering a second time.
            if seen_sys is not None:
                seen_sys.update(_sys_digests(text))
            return [imgs.blocks("".join(probe["raw_pieces"]))]
        return [render_replay(messages, imgs, fence, seen_sys, max_bytes)]

    def fallback(reason: str) -> list[list[dict[str, Any]]]:
        logger.warning("acp-mcp segmented replay skipped: %s; falling back to the trimmed replay", reason)
        # The probe registered the untrimmed replay's images; the trimmed render must price
        # only the kept ones, so reset the sink before rendering again.
        imgs.items.clear()
        imgs._index.clear()
        imgs._sent = 0
        return [render_replay(messages, imgs, fence, seen_sys, max_bytes)]

    if _utf8_bytes(text[tail:]) > budget:
        return fallback(f"the final part exceeds the {budget}-byte part budget")
    cap = budget - _utf8_bytes(_segment_header(MAX_REPLAY_SEGMENTS, MAX_REPLAY_SEGMENTS))
    points = sorted({0, *probe["cuts"], tail, len(text)})
    tail_bytes = _utf8_bytes(text[tail:])
    bodies, body, size, body_piece = [], "", 0, 0
    final = False
    for i, (a, b) in enumerate(zip(points, points[1:])):
        unit = text[a:b]
        unit_bytes = _utf8_bytes(unit)
        limit = budget if a >= tail else cap
        if unit_bytes > limit:
            return fallback(f"a single message exceeds the {cap}-byte part budget")
        if a >= tail and not final:
            # Entering the final region: it stays ONE part — close the priming body first when
            # the whole final region cannot ride along inside the budget.
            if body and size + tail_bytes > budget:
                bodies.append(body)
                body, size, body_piece = "", 0, i
            final = True
        elif not final and body and size + unit_bytes > limit:
            bodies.append(body)
            body, size, body_piece = "", 0, i
        body += unit
        size += unit_bytes
    bodies.append(body)
    n = len(bodies)
    if n > MAX_REPLAY_SEGMENTS:
        return fallback(f"{n} parts needed, more than the {MAX_REPLAY_SEGMENTS} allowed")
    if seen_sys is not None:
        seen_sys.update(_sys_digests(text))
    parts = [[{"type": "text", "text": _segment_header(i, n) + body}] for i, body in enumerate(bodies[:-1], 1)]
    # The final part carries the request: attach its images through the session sink. Sentinels
    # (never user-typed marker strings) decide placement, and the sink keeps its numbering in
    # sync, so a later turn continues past the replay's markers instead of restarting at #1.
    parts.append(imgs.blocks("".join(probe["raw_pieces"][body_piece:])))
    return parts


def render_delta(delta: list[dict[str, Any]], imgs: _Images | None = None,
                 seen_sys: set[str] | None = None) -> list[dict[str, Any]]:
    imgs = imgs if imgs is not None else _Images()
    text = "\n\n".join(dedupe_system_messages(imgs.text(m.get("content")), seen_sys)
                       for m in delta if isinstance(m, dict) and m.get("role") == "user")
    return imgs.blocks(text)


def tool_answer(content: Any, seen_sys: set[str] | None = None) -> tuple[str, list[tuple[str, str]]]:
    """A Hermes tool row's content as (text, inline images) for the parked MCP result."""
    return dedupe_system_messages(_text(content), seen_sys), images(content)


_DEFAULT_GET_RUNTIME_SESSION_ENV = get_runtime_session_env


def _gateway_session_context_available() -> bool:
    """True when ``gateway.session_context`` is loaded or importable."""
    sentinel = object()
    loaded = sys.modules.get("gateway.session_context", sentinel)
    if loaded is not sentinel:
        return loaded is not None
    try:
        return importlib.util.find_spec("gateway.session_context") is not None
    except Exception:
        return "gateway" in sys.modules and sys.modules["gateway"] is not None


def _capture_hermes_session_id() -> str:
    """Capture the CURRENT request thread's explicit Hermes session id (fail-closed).

    Called on the request thread at turn start (issue #124). When a live
    ``gateway.session_context`` runtime is available, any lookup failure returns
    ``""`` rather than falling back to process-global ``os.environ`` (which may
    hold another conversation's stale ID); frames then drop as
    ``dropped_no_session_identity``. Genuine standalone runtimes without
    ``gateway.session_context`` retain the seam's explicit env fallback (while
    still failing closed for delegated children).
    """
    if get_runtime_session_env is not _DEFAULT_GET_RUNTIME_SESSION_ENV:
        try:
            session_id, _session_key = get_runtime_session_env()
        except Exception:
            return ""
        return str(session_id or "").strip()

    try:
        import gateway.session_context as sc
    except ImportError:
        if _gateway_session_context_available():
            return ""
        try:
            session_id, _session_key = get_runtime_session_env()
        except Exception:
            return ""
        return str(session_id or "").strip()
    except Exception:
        return ""

    try:
        bound_fn = getattr(sc, "bound_session_env", None)
        if callable(bound_fn):
            return str(bound_fn("HERMES_SESSION_ID") or "").strip()
        bound_value_fn = getattr(sc, "_bound_session_value", None)
        unset = getattr(sc, "_UNSET", None)
        if callable(bound_value_fn) and unset is not None:
            val = bound_value_fn("HERMES_SESSION_ID")
            return "" if val is unset else str(val or "").strip()
        session_id_var = getattr(sc, "_SESSION_ID", None)
        if session_id_var is not None and unset is not None and callable(getattr(session_id_var, "get", None)):
            val = session_id_var.get()
            return "" if val is unset else str(val or "").strip()
        get_fn = getattr(sc, "get_session_env", None)
        if callable(get_fn):
            return str(get_fn("HERMES_SESSION_ID", "") or "").strip()
        return ""
    except Exception:
        return ""


def _inflight_view(messages: list[dict[str, Any]]) -> TurnView:
    msgs = [m for m in messages if isinstance(m, dict)]
    return TurnView(consumed=len(msgs), prefix_fp=fingerprint(msgs), live=True, seen=tuple(project(m) for m in msgs))


class Conversation:
    def __init__(self, key: str, spawn: Callable[..., AcpConnection], *, stateless: bool = False,
                 step_deadline: float | None = None, call_deadline: float = DEFAULT_DEADLINE_SECONDS,
                 terminal_tools: frozenset[str] = frozenset(),
                 collect_window: float = COLLECT_WINDOW_SECONDS,
                 max_failovers: int | None = None, failover_deadline: float | None = None,
                 initial_conn: AcpConnection | None = None, cwd: str | None = None, owns_cwd: bool = False,
                 fence: str | None = None, max_sessions_per_conn: int | None = None,
                 env_source: Mapping[str, str] | None = None,
                 resume_store_path: Path | None = None,
                 resume_scope: str = ""):
        self.key = key
        self._env_source = dict(env_source) if env_source is not None else None
        self._resume_store_path = resume_store_path
        self._resume_scope = str(resume_scope or "").strip()
        self._ckpt_persisted = False
        self._spawn = spawn  # (key, cwd[, model=...]) -> started + initialized AcpConnection
        try:
            sig = inspect.signature(spawn)
            self._spawn_accepts_model = (
                "model" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            self._spawn_accepts_model = False
        self._conn_model = ""
        self.stateless = stateless
        self._step_deadline_override = float(step_deadline) if step_deadline is not None else None
        self.call_deadline = call_deadline
        self.terminal_tools = frozenset(terminal_tools)
        self.collect_window = max(0.0, float(collect_window))
        # Issue #116 bounded in-turn account failover (see run()).  The cap is
        # a hard contract: a mux pool is small and every failover is a full
        # replay (fresh spawn, prompt-cache miss, re-armed duplicate-tool guard).
        # ``failover_deadline`` bounds the TOTAL wall time of one run() across
        # all attempts; it defaults to one step budget per attempt.
        self._max_failovers_override = None if max_failovers is None else max(0, min(int(max_failovers), 2))
        self.failover_deadline = failover_deadline
        # Only a directory this conversation created is deleted on close; a caller's cwd (or initial_conn's) is not.
        # close() deletes the cwd only if this conversation created it, or the caller hands ownership over
        # (owns_cwd=True, e.g. a pool's pre-warmed temp dir); a caller's own workspace is never deleted.
        self.cwd = cwd or (initial_conn.cwd if initial_conn is not None else None)
        self._owns_cwd = self.cwd is None or owns_cwd
        if self.cwd is None:
            self.cwd = _make_acp_cwd()  # empty dedicated dir (H1), outside the pruned scratch tree (#170)
        self.lock = threading.RLock()  # state only; never held while waiting on agy
        self._spawn_lock = threading.Lock()  # serialises child spawn (outside self.lock)
        self.events: queue.Queue[tuple[int, str, Any]] = queue.Queue()
        self.gen = 0
        self.retire_reason = ""
        self.conn: AcpConnection | None = initial_conn
        self._max_sessions_per_conn_override = max_sessions_per_conn
        self._conn_sessions = 0
        self.server: ParkedMcpServer | None = None
        self.session: AcpSession | None = None
        self.prompt_thread: threading.Thread | None = None
        self.tools_fp = ""
        self.model = ""
        # Issue #124: the explicit Hermes session id and requested model captured
        # on the request thread at turn start. usage_update frames are attributed
        # ONLY through this binding (the connection reader thread has no Hermes
        # session context); an empty binding fails closed as dropped_no_session_identity.
        self._turn_session_id = ""
        self._turn_model = ""
        self.view = TurnView()
        self.handed: list[ParkedCall] = []
        self.guard: set[tuple[str, str]] = set()
        self.guard_refusals = 0
        self.owner_token: threading.Event | None = None
        self.text: list[str] = []
        self.reasoning: list[str] = []
        # Adapter-local usage estimate (usage_contract rule 1): estimated tokens of
        # text sent INTO the current native session, and estimated tokens the server
        # has GENERATED in it.  Never server-reported readings; reset on _retire
        # because a new generation starts with an empty server context.
        self._sent_est = 0
        self._gen_output_est = 0
        self.occupancy: dict[str, int | float] | None = None  # usage_update used/size: occupancy reading, never billing
        self.frame_usage: dict[str, int] | None = None  # usage_update token fields: telemetry only
        self.images = _Images()  # image numbering of the current ACP session
        self._seen_sys_msgs: set[str] = set()  # sha256 of large <system-message> blocks already sent in this session
        self.fence = fence or "TOOL-OUTPUT-" + secrets.token_hex(4)  # unguessable to tool output, stable across replays
        self.nudged = False  # one re-ask per user turn after a degenerate final reply
        self._pending_prompts: list[list[dict[str, Any]]] = []
        self.last_activity = time.monotonic()
        self.last_used = time.monotonic()
        self.closed = False

    def _is_detached_or_auxiliary(self) -> bool:
        key = self.key or ""
        if (
            self.stateless
            or "\0auxiliary:" in key
            or ":auxiliary:" in key
            or "\0background_review" in key
            or "\0side_question" in key
            or bool(get_auxiliary_call_task())
        ):
            return True
        try:
            if is_delegated_child_context():
                return True
        except Exception:  # noqa: BLE001 - fail-open outside Hermes runtime
            pass
        try:
            if get_current_write_origin() in ("background_review", "side_question"):
                return True
        except Exception:  # noqa: BLE001 - fail-open outside Hermes runtime
            pass
        return False

    def _disk_resume_eligible(self) -> bool:
        if not self.key or self._resume_store_path is None or self._is_detached_or_auxiliary():
            return False
        return (
            parked_resume_enabled(self._env_source)
            and parked_resume_ttl_seconds(self._env_source) > 0
        )

    def _clear_disk_checkpoint_unlocked(self) -> None:
        if self._resume_store_path is not None and self.key:
            delete_parked_checkpoint(self._resume_store_path, self.key)

    # ---- public ---------------------------------------------------------------------------------------------

    def run(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, model: str | None,
            token: threading.Event | None = None, thinking: str | None = None) -> dict:
        """Serve one create. Returns {"text", "reasoning", "tool_calls": [ParkedCall], "finish_reason"}.

        Issue #116: a retryable ``RateLimited`` means the mux already quarantined
        the lane this conversation's child was bound to; the retired session and
        the dropped connection make the next ``begin`` a full ``render_replay``
        on a freshly spawned mux (healthy lane), carrying
        ``<ACTIVE_REQUEST_PROGRESS>`` and the duplicate-tool guard.  That
        failover is bounded by ``max_failovers`` and ONE shared deadline across
        all attempts.  Every other outcome — replay-suppressed (native tool
        activity), user cancellation, step/parked-call timeouts, open failures
        (e.g. every lane quarantined), exhausted budget or deadline — surfaces
        to Hermes unchanged.
        """
        max_failovers = self.max_failovers
        retries = max_failovers
        deadline = time.monotonic() + (
            self.step_deadline * (1 + max_failovers)
            if self.failover_deadline is None else self.failover_deadline
        )
        while True:
            try:
                started = self.begin(messages, tools, model, token, thinking)
                return started if "guest" in started else self.finish(started)
            except (RateLimited, ModelUnsupported) as exc:
                if (retries <= 0 or time.monotonic() > deadline
                        or (token is not None and token.is_set())):
                    raise
                retries -= 1
                reason = "model-unsupported" if isinstance(exc, ModelUnsupported) else "rate-limited"
                logger.warning("acp-mcp: %s on the bound mux lane; failing over to a "
                               "fresh mux (%d failover(s) left)", reason, retries)

    def begin(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, model: str | None,
              token: threading.Event | None = None, thinking: str | None = None,
              only: tuple[str, ...] | None = None) -> dict:
        """Classify and claim this conversation for one create without waiting on agy.

        Returns a handle for ``finish()``, ``{"guest": True}``, or ``{"declined": kind}`` when ``only`` is given and
        the decision is not in it (no state is touched then). Once a handle is returned the view is live, so a
        concurrent caller classifying this conversation sees it busy (the gateway's branch pool relies on this).
        """
        token = token or threading.Event()
        if token.is_set():
            raise CancelledByUser("request cancelled")
        # Issue #124: capture the durable-usage binding on THIS request thread at
        # turn start; frames are attributed through it, never through whatever
        # context the connection reader thread happens to hold.
        req_session_id = _capture_hermes_session_id()
        req_model = str(model or "").strip()
        tools_fp = json.dumps(mcp_tools(tools), sort_keys=True)
        tools_digest = hashlib.sha256(tools_fp.encode("utf-8")).hexdigest()
        disk_ckpt: dict[str, Any] | None = None
        if only is None and self.view.consumed == 0 and self._disk_resume_eligible():
            disk_ckpt = load_parked_checkpoint(
                self._resume_store_path,
                self.key,
                expected_scope=self._resume_scope,
                ttl_seconds=parked_resume_ttl_seconds(self._env_source),
            )
        need_open = False
        need_switch = False
        need_resume = False
        switch_delta: list[dict[str, Any]] = []
        resume_delta: list[dict[str, Any]] = []
        resume_ckpt: dict[str, Any] | None = None
        invalidate_ckpt = False
        pending_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
        with self.lock:
            decision = classify(messages, self.view, tools)
            why = ""
            if (
                only is None
                and decision.kind == "replay"
                and self.view.consumed == 0
                and not self.view.retired
                and disk_ckpt is not None
                and self._disk_resume_eligible()
            ):
                msgs_clean = [m for m in messages if isinstance(m, dict)]
                ckpt_consumed = int(disk_ckpt["consumed"])
                if (
                    disk_ckpt["tools_fp"] == tools_digest
                    and 0 < ckpt_consumed < len(msgs_clean)
                    and fingerprint(msgs_clean[:ckpt_consumed]) == disk_ckpt["prefix_fp"]
                ):
                    cand_delta = msgs_clean[ckpt_consumed:]
                    if any(m.get("role") == "user" for m in cand_delta):
                        decision.kind = "disk_resume"
                        resume_ckpt = disk_ckpt
                        resume_delta = cand_delta
            if decision.kind == "continue" and tools_fp != self.tools_fp:
                decision.kind, why = "replay", "tool list changed"  # fixed per session
            elif decision.kind == "continue" and f"{model or ''}|{thinking or ''}" != self.model:
                # Issue #180: the official server records mid-session model/thinking selections and
                # rebuilds its agent at the start of the next turn with the persisted trajectory
                # (verified live on agy_acp_server 1.5.2), so attempt the switch in place;
                # _switch_in_place degrades to the replay path on any RPC failure. A tools_fp
                # change above stays an unconditional replay.
                decision.kind, why = "switch", "model or thinking level changed"
            if decision.kind == "resume_held" and self.session is not None and not self.handed and self.view.live:
                # The held calls were already answered and that step is still running: this is a duplicate of the
                # request being served. Never retire the live step for it (that would fail the original request):
                # a pool caller (``only=``) moves it to another branch, a direct caller gets an error.
                if only is not None:
                    return {"declined": "duplicate", "why": "held calls already answered; step still running"}
                raise ProviderError("duplicate tool-result request while the step it answers is still running")
            if decision.kind == "resume_held" and (self.session is None or not self.handed):
                decision.kind = "replay"  # no session, or the held calls were already answered
            if decision.kind == "replay" and self.view.consumed and not why:
                why = ("session retired (" + self.retire_reason + ")" if self.view.retired
                       else explain_mismatch(messages, list(self.view.seen)))
            if only is not None and decision.kind not in only:
                return {"declined": decision.kind, "why": why}
            self.last_used = time.monotonic()
            logger.info("acp-mcp turn: %s%s", decision.kind, f" ({why})" if why else "")
            if decision.kind == "guest":
                return {"guest": True}
            # Clear any persisted idle checkpoint once a new turn goes in flight so a mid-turn
            # crash can never resume a half-written trajectory; a fresh checkpoint is persisted
            # only when the turn finishes cleanly at end_turn.
            if self._ckpt_persisted or disk_ckpt is not None:
                invalidate_ckpt = True
                self._ckpt_persisted = False
            self.owner_token = token
            if decision.kind == "resume_held":
                gen = self.gen
                # Atomically rebind usage attribution and snapshot pre-rebind frames
                # under session._usage_lock so reader admission and handoff never
                # misattribute or reorder session.updates chunks (issue #124).
                prev = self.session
                if prev is not None:
                    _, pending_usage = self._rebind_session_usage(
                        prev,
                        req_session_id,
                        getattr(prev, "effective_model", None) or req_model or "antigravity-acp",
                    )
                self._turn_session_id = req_session_id
                self._turn_model = req_model
                if self.server is not None:
                    self.server.clear_completed(preserve_parked=True)
                steer_msgs = list(getattr(decision, "steer_messages", None) or ())
                if steer_msgs:
                    logger.info(
                        "acp-mcp: absorbing %d out-of-band /steer message(s) into held tool result",
                        len(steer_msgs),
                    )
                last_idx = len(self.handed) - 1
                for idx, call in enumerate(self.handed):
                    answer_text, answer_images = tool_answer(
                        decision.tool_results.get(call.id, ""), self._seen_sys_msgs
                    )
                    if idx == last_idx and steer_msgs:
                        extra_texts: list[str] = []
                        extra_images: list[tuple[str, str]] = list(answer_images or ())
                        for sm in steer_msgs:
                            st = dedupe_system_messages(_text(sm.get("content")), self._seen_sys_msgs).strip()
                            if st:
                                extra_texts.append(st)
                            extra_images.extend(images(sm.get("content")))
                        if extra_texts:
                            joined = "\n\n".join(extra_texts)
                            answer_text = f"{answer_text}\n\n{joined}" if answer_text else joined
                        answer_images = extra_images
                    # The tool result (text AND images) enters the server
                    # context here; _start_prompt is not called on this
                    # branch, so images must be priced at this point too
                    # (round-2 review P1).
                    self._sent_est += (
                        estimate_tokens(answer_text)
                        + image_estimate_tokens(len(answer_images or ()))
                    )
                    call.answer(answer_text, answer_images)
                self.handed = []
                self.last_activity = time.monotonic()
                self.text, self.reasoning = [], []
                self.occupancy, self.frame_usage = None, None
            elif decision.kind == "continue":
                gen = self.gen
                self._turn_session_id = req_session_id
                self._turn_model = req_model
                if self.session is not None:
                    _, pending_usage = self._rebind_session_usage(
                        self.session,
                        req_session_id,
                        getattr(self.session, "effective_model", None) or req_model or "antigravity-acp",
                    )
                self.nudged = False
                self.guard, self.guard_refusals = set(), 0
                self.view = _inflight_view(messages)
                self._start_prompt(gen, render_delta(decision.delta, self.images, self._seen_sys_msgs))
            elif decision.kind == "switch":
                # Issue #180: the switch RPC runs in finish(), OUTSIDE self.lock (the lock contract
                # forbids blocking cancel on I/O); begin() only claims the turn state the continue
                # branch would, minus the prompt start.
                gen = self.gen
                self._turn_session_id = req_session_id
                self._turn_model = req_model
                self.nudged = False
                self.guard, self.guard_refusals = set(), 0
                self.view = _inflight_view(messages)  # busy semantics match the continue branch
                need_switch = True
                switch_delta = decision.delta
            elif decision.kind == "disk_resume":
                gen = self.gen
                self._turn_session_id = req_session_id
                self._turn_model = req_model
                self.nudged = False
                self.guard, self.guard_refusals = set(), 0
                self.view = _inflight_view(messages)  # live while resuming: concurrent /btw is a guest
                need_resume = True
            else:  # supersede / replay
                pending_usage = self._retire("superseded" if decision.kind == "supersede" else "replay")
                gen = self.gen
                self._turn_session_id = req_session_id
                self._turn_model = req_model
                self.nudged = False
                self.view = _inflight_view(messages)  # live while opening: a concurrent /btw is a guest (F2)
                need_open = True
        # Durable usage/checkpoint writes run OUTSIDE self.lock (never file I/O under the
        # conversation lock; the lock contract forbids blocking cancel on I/O).
        self._flush_usage(pending_usage)
        if invalidate_ckpt:
            self._clear_disk_checkpoint_unlocked()
        return {"gen": gen, "need_open": need_open, "need_switch": need_switch, "need_resume": need_resume,
                "switch_delta": switch_delta, "resume_delta": resume_delta, "resume_ckpt": resume_ckpt,
                "messages": messages, "tools": tools, "model": model,
                "tools_fp": tools_fp, "token": token, "thinking": thinking}

    def finish(self, h: dict, on_open: Callable[[], None] | None = None) -> dict:
        """Open the session (or attempt disk-resume / in-place switch) if ``begin`` asked for it, then wait for
        the step result. ``on_open`` runs once the open/resume/switch attempt is over (success or failure); the
        gateway uses it to release its child-cap slot."""
        gen = h["gen"]
        try:
            if h.get("need_resume"):
                self._resume_or_replay(h)
            elif h["need_open"]:
                self._open_interruptibly(gen, h["messages"], h["tools"], h["model"], h["tools_fp"], h["token"],
                                         h["thinking"])
            elif h.get("need_switch"):
                gen = self._switch_in_place(h)
        finally:
            if on_open is not None:
                on_open()
        return self._await(h["messages"], gen, h["token"])

    def _switch_in_place(self, h: dict) -> int:
        """Issue #180: attempt the mid-session model/thinking switch OUTSIDE self.lock.

        The official server (verified live on agy_acp_server 1.5.2) validates the selection
        against the session's offered surface, records it, persists it to the session sidecar,
        and rebuilds its agent at the start of the next turn with the persisted trajectory —
        so a successful switch continues on the same session without a replay. Any RPC failure
        (or state movement during the RPC) degrades to the fail-closed replay path. Returns the
        generation ``finish`` must await.
        """
        session: AcpSession | None = None
        with self.lock:
            if (not self.closed and self.gen == h["gen"] and self.session is not None
                    and not h["token"].is_set()):
                session = self.session
        picked: str | None = None
        if session is not None and ((h["model"] or "").strip() or (h["thinking"] or "").strip()):
            # A switch that expresses nothing (no model, no thinking level) has no wire-observable
            # target; the replay yields creation-time semantics (server defaults) instead.
            try:
                picked = switch_model(session.conn, session, h["model"] or "", h["thinking"])
            except Exception as exc:  # noqa: BLE001 - any RPC failure degrades to replay
                logger.warning("acp-mcp: in-place switch to %s|%s failed (%s: %s); replaying instead",
                               h["model"] or "-", h["thinking"] or "-", type(exc).__name__, exc)
        if picked is not None and session is not None:
            pending_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
            with self.lock:
                if (self.gen == h["gen"] and self.session is session and not self.closed
                        and not h["token"].is_set()):
                    session.effective_model = picked
                    self.model = f"{h['model'] or ''}|{h['thinking'] or ''}"
                    _, pending_usage = self._rebind_session_usage(
                        session, self._turn_session_id,
                        picked or self._turn_model or "antigravity-acp",
                    )
                    self._start_prompt(self.gen,
                                       render_delta(h["switch_delta"], self.images, self._seen_sys_msgs))
            self._flush_usage(pending_usage)
            return h["gen"]
        # The switch is no longer possible (state moved on) or the RPC failed: fail closed into
        # the existing replay path. A moved state leaves the new owner untouched; _await then
        # surfaces the cancel/supersede.
        pending_usage = []
        gen = h["gen"]
        with self.lock:
            if not self.closed and not h["token"].is_set() and self.gen == h["gen"]:
                pending_usage = self._retire("replay")
                gen = self.gen
        self._flush_usage(pending_usage)
        if gen != h["gen"]:
            self._open_interruptibly(gen, h["messages"], h["tools"], h["model"], h["tools_fp"], h["token"],
                                     h["thinking"])
        return gen

    def _open_interruptibly(self, gen: int, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                            model: str | None, tools_fp: str, token: threading.Event,
                            thinking: str | None = None) -> None:
        """Spawn/initialize/session-new can take tens of seconds: run them off-thread so cancel() returns within
        a poll interval (F1). A late-finishing open sees the generation moved on and cleans itself up."""
        done: dict[str, BaseException | None] = {}

        def opener() -> None:
            try:
                self._open_and_prompt(gen, messages, tools, model, tools_fp, token, thinking)
                done["error"] = None
            except BaseException as exc:  # noqa: BLE001 - re-raised on the create thread
                done["error"] = exc

        ctx = contextvars.copy_context()
        th = threading.Thread(target=lambda: ctx.run(opener), name=f"acp-open-{gen}", daemon=True)
        th.start()
        while th.is_alive():
            th.join(0.2)
            if token.is_set():
                raise self._fail(gen, "cancelled", CancelledByUser("request cancelled"))
            if self.gen != gen and th.is_alive():
                raise ProviderError("superseded by a newer request")
        if token.is_set():
            raise self._fail(gen, "cancelled", CancelledByUser("request cancelled"))
        error = done.get("error")
        if error is not None:
            retired_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
            with self.lock:
                if self.gen == gen:
                    retired_usage = self._retire("open-failed")  # not live any more: reapable, no phantom guest window
            self._flush_usage(retired_usage)
            if isinstance(error, ProviderError):
                raise error
            raise ProviderError(f"could not open an Antigravity session: {type(error).__name__}: {error}") from None

    def _resume_or_replay(self, h: dict) -> None:
        """Attempt interruptible off-thread ``session/resume`` from a disk checkpoint; fail closed into replay."""
        gen = h["gen"]
        token: threading.Event = h["token"]
        ckpt = h["resume_ckpt"]
        done: dict[str, Any] = {}

        def resumer() -> None:
            try:
                done["fallback_reason"] = self._resume_and_prompt(
                    gen,
                    ckpt,
                    h["resume_delta"],
                    h["messages"],
                    h["tools"],
                    h["model"],
                    h["tools_fp"],
                    token,
                    h["thinking"],
                )
                done["error"] = None
            except BaseException as exc:  # noqa: BLE001 - re-raised on the create thread
                done["error"] = exc

        ctx = contextvars.copy_context()
        th = threading.Thread(target=lambda: ctx.run(resumer), name=f"acp-resume-{gen}", daemon=True)
        th.start()
        while th.is_alive():
            th.join(0.2)
            if token.is_set():
                raise self._fail(gen, "cancelled", CancelledByUser("request cancelled"))
            if self.gen != gen and th.is_alive():
                raise ProviderError("superseded by a newer request")
        if token.is_set():
            raise self._fail(gen, "cancelled", CancelledByUser("request cancelled"))
        error = done.get("error")
        if error is not None:
            retired_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
            with self.lock:
                if self.gen == gen:
                    retired_usage = self._retire("resume-failed")
            self._flush_usage(retired_usage)
            self._clear_disk_checkpoint_unlocked()
            if isinstance(error, ProviderError):
                raise error
            raise ProviderError(f"could not resume an Antigravity session: {type(error).__name__}: {error}") from None
        fallback_reason = done.get("fallback_reason")
        if fallback_reason:
            logger.warning("acp-mcp: disk-resume failed (%s); falling back to cold-start replay", fallback_reason)
            self._clear_disk_checkpoint_unlocked()
            self._open_interruptibly(
                gen, h["messages"], h["tools"], h["model"], h["tools_fp"], token, h["thinking"]
            )

    def _resume_and_prompt(
        self,
        gen: int,
        ckpt: Mapping[str, Any],
        resume_delta: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        tools_fp: str,
        token: threading.Event,
        thinking: str | None = None,
    ) -> str | None:
        """Resume a persisted ACP session outside ``self.lock``, returning a fallback reason string on soft failure."""
        resume_exc: Exception | None = None
        session: AcpSession | None = None
        server: ParkedMcpServer | None = None
        conn: AcpConnection | None = None
        model_key = f"{model or ''}|{thinking or ''}"
        model_changed = model_key != str(ckpt.get("model") or "")
        with _acp_open_guard():
            with self.lock:
                cancelled = token.is_set() or self.closed
                superseded = self.gen != gen
            if cancelled:
                raise CancelledByUser("request cancelled while waiting for ACP open lock")
            if superseded:
                raise ProviderError("superseded while waiting for ACP open lock")
            conn = self._connection(model)
            if not conn.supports_session_resume:
                return "ACP server does not advertise sessionCapabilities.resume"
            server = ParkedMcpServer(
                mcp_tools(tools),
                lambda call: self._on_call(gen, call),
                deadline=self.call_deadline,
                on_deadline=lambda call: self._on_deadline(gen, call),
            ).start()
            gate = PermissionGate(
                server.server_name,
                server.tool_names,
                on_foreign_tool_call=lambda _u: self.events.put((gen, "foreign", None)),
                on_our_tool_completed=server.mark_completed,
            )
            try:
                session = resume_session(
                    conn,
                    session_id=str(ckpt["session_id"]),
                    mcp_server=server.acp_mcp_server_config(),
                    gate=gate,
                    model=model,
                    thinking=thinking,
                    switch_model_if_needed=model_changed,
                    previous_effective_model=str(ckpt.get("effective_model") or ""),
                )
            except Exception as exc:  # noqa: BLE001 - provider failures surface; resume failures degrade to replay
                resume_exc = exc
        if resume_exc is not None:
            exc = resume_exc
            with self.lock:
                if self.conn is conn:
                    self._conn_sessions += 1
            if server is not None:
                server.close()
            failure = _provider_failure_class(exc)
            if failure == "model-unsupported":
                raise self._fail(
                    gen,
                    "model-unsupported",
                    ModelUnsupported(f"Antigravity ACP model unsupported: {exc}"),
                    drop_conn=True,
                ) from None
            if failure == "quota":
                raise self._fail(
                    gen,
                    "rate-limit",
                    RateLimited(f"Antigravity ACP request failed: {type(exc).__name__}: {exc}"),
                    drop_conn=True,
                ) from None
            if failure in ("auth", "replay-suppressed"):
                raise self._fail(
                    gen,
                    failure,
                    ProviderError(f"Antigravity ACP request failed: {type(exc).__name__}: {exc}"),
                    drop_conn=True,
                ) from None
            return f"{type(exc).__name__}: {exc}"
        assert session is not None and server is not None
        abort: BaseException | None = None
        with self.lock:
            if self.conn is conn:
                self._conn_sessions += 1
            if self.gen != gen or token.is_set() or self.closed:
                abort = (
                    CancelledByUser("request cancelled")
                    if token.is_set()
                    else ProviderError("superseded by a newer request")
                )
            else:
                self.server, self.session = server, session
                self._rebind_session_usage(
                    session,
                    self._turn_session_id,
                    getattr(session, "effective_model", None) or self._turn_model or "antigravity-acp",
                )
                self.tools_fp, self.model = tools_fp, model_key
                self.fence = str(ckpt.get("fence") or self.fence)
                self._sent_est = int(ckpt.get("sent_est") or 0)
                self._gen_output_est = int(ckpt.get("gen_output_est") or 0)
                self.images = _Images(start_number=int(ckpt.get("image_count") or 0))
                self._seen_sys_msgs = set(ckpt.get("seen_sys_msgs") or ())
                self.guard, self.guard_refusals = set(), 0
                self.view = _inflight_view(messages)
                age_s = max(0.0, time.time() - float(ckpt.get("updated_at") or time.time()))
                logger.info(
                    "acp-mcp disk-resume: status=ok session=%s native_sid=%s age_s=%.0f sent_est=%d",
                    self._turn_session_id or "-",
                    session.session_id[:12],
                    age_s,
                    self._sent_est,
                )
                self._start_prompt(gen, render_delta(resume_delta, self.images, self._seen_sys_msgs))
        if abort is not None:
            server.retire()
            server.close()
            session.close()
            raise abort
        return None

    def cancel(self, token: threading.Event | None = None) -> None:
        """Hermes interrupt (request-scoped facade ``cancel()``).

        User stop is TERMINAL for the conversation: the warm agy child is reaped,
        never kept. The vendor's compute stop after ``session/cancel`` is not
        observable here, and Core's request-slot worker may exit before a daemon
        retiree could signal the tree — so the interrupt path itself closes the
        connection (bounded grace for an in-flight ``session/cancel`` flush, then
        owned-tree terminate, kill, and reap). Warm reuse across turns stays for
        supersede/deadline/replay.
        """
        if token is not None:
            token.set()
        conn, cwd, owns_cwd, prompt_thread = None, None, False, None
        retired_session: AcpSession | None = None
        retired_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
        had_owner = False
        with self.lock:
            if token is None or self.owner_token is token:
                had_owner = True
                self._ckpt_persisted = False
                prompt_thread = self.prompt_thread
                retired_session = self.session
                retired_usage = self._retire("cancelled")
                self.closed = True
                conn, self.conn, self._conn_sessions = self.conn, None, 0
                cwd, owns_cwd = self.cwd, self._owns_cwd
        try:
            if conn is not None:
                if prompt_thread is not None and prompt_thread is not threading.current_thread() and not conn.exited:
                    prompt_thread.join(timeout=0.5)
                conn.close()
        finally:
            if retired_session is not None:
                _, post_close_usage = self._drain_session_usage(retired_session, seal=True)
                retired_usage.extend(post_close_usage)
            self._flush_usage(retired_usage)
            if had_owner:
                self._clear_disk_checkpoint_unlocked()
            if owns_cwd and cwd is not None:
                shutil.rmtree(cwd, ignore_errors=True)

    def close(self) -> None:
        with self.lock:
            was_clean_idle = (
                self.session is not None
                and not self.view.live
                and not self.view.retired
                and not self.handed
            )
            if not was_clean_idle:
                self._ckpt_persisted = False
            self.closed = True
            retired_session = self.session
            retired_usage = self._retire("close")
            conn, self.conn, self._conn_sessions = self.conn, None, 0
        try:
            if conn is not None:
                conn.close()
        finally:
            if retired_session is not None:
                _, post_close_usage = self._drain_session_usage(retired_session, seal=True)
                retired_usage.extend(post_close_usage)
            self._flush_usage(retired_usage)
            if not was_clean_idle:
                self._clear_disk_checkpoint_unlocked()
            if self._owns_cwd:
                shutil.rmtree(self.cwd, ignore_errors=True)

    @property
    def step_deadline(self) -> float:
        if self._step_deadline_override is not None:
            return self._step_deadline_override
        return _plugin_config.resolve_float(
            "step_deadline_seconds", STEP_DEADLINE_ENV, STEP_DEADLINE_SECONDS, minimum=1.0
        )

    @step_deadline.setter
    def step_deadline(self, value: float | None) -> None:
        self._step_deadline_override = float(value) if value is not None else None

    @property
    def max_failovers(self) -> int:
        if self._max_failovers_override is not None:
            return self._max_failovers_override
        return default_max_failovers()

    @max_failovers.setter
    def max_failovers(self, value: int | None) -> None:
        self._max_failovers_override = None if value is None else max(0, min(int(value), 2))

    @property
    def live(self) -> bool:
        return self.view.live

    # ---- session lifecycle -----------------------------------------------------------------------------------

    def _max_sessions_per_conn(self) -> int:
        if self._max_sessions_per_conn_override is not None:
            return max(1, int(self._max_sessions_per_conn_override))
        return _plugin_config.resolve_int(
            "max_sessions_per_conn", MAX_SESSIONS_PER_CONN_ENV, MAX_SESSIONS_PER_CONN, minimum=1
        )

    def _connection(self, model: str | None = None) -> AcpConnection:
        req_model = _mux_model_env_value(model) if self._spawn_accepts_model else ""
        with self._spawn_lock:
            max_sessions = self._max_sessions_per_conn()
            with self.lock:
                conn = self.conn
                model_changed = self._spawn_accepts_model and req_model != self._conn_model
                opened = self._conn_sessions
                recycle = (conn is not None and not conn.exited and not model_changed
                           and opened >= max_sessions)
                if recycle:
                    self.conn = None
                    self._conn_sessions = 0
            if conn is not None and not conn.exited and not model_changed and not recycle:
                return conn
            if conn is not None:
                if recycle:
                    logger.info(
                        "acp-mcp: recycling warm agy child after %d session(s) (limit=%d)",
                        opened, max_sessions,
                    )
                with self.lock:
                    if self.conn is conn:
                        self.conn = None
                        self._conn_sessions = 0
                conn.close()
            # Issue #170: the dedicated cwd can be removed while no turn is running (a host
            # scratch pruner used to delete the entry and SIGTERM the child rooted in it).
            # Recreate it before spawning so the turn self-heals instead of failing every
            # retry on the stale path. A caller-provided cwd is never recreated or
            # redirected: only a directory this conversation created is ours to fix.
            if self._owns_cwd and self.cwd is not None and not os.path.isdir(self.cwd):
                missing = self.cwd
                fresh = _make_acp_cwd()
                with self.lock:
                    if self.closed:
                        shutil.rmtree(fresh, ignore_errors=True)
                        raise CancelledByUser("conversation closed while recreating its working directory")
                    self.cwd = fresh
                logger.warning("acp-mcp: working directory %s was removed externally; recreated it as %s",
                               missing, fresh)
            if self._spawn_accepts_model:
                conn = self._spawn(self.key, self.cwd, model=req_model or None)
            else:
                conn = self._spawn(self.key, self.cwd)
            with self.lock:
                if not self.closed:
                    self.conn = conn
                    self._conn_model = req_model
                    self._conn_sessions = 0
                    return conn
            conn.close()  # the conversation was closed while this child was spawning (e.g. a cancelled guest)
            raise CancelledByUser("conversation closed while starting Antigravity")

    def _open_and_prompt(self, gen: int, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                         model: str | None, tools_fp: str, token: threading.Event,
                         thinking: str | None = None) -> None:
        """Open a fresh session for generation ``gen`` without holding self.lock, then install it."""
        open_exc: Exception | None = None
        session: AcpSession | None = None
        with _acp_open_guard():
            with self.lock:
                cancelled = token.is_set() or self.closed
                superseded = self.gen != gen
            if cancelled:
                raise CancelledByUser("request cancelled while waiting for ACP open lock")
            if superseded:
                raise ProviderError("superseded while waiting for ACP open lock")
            conn = self._connection(model)
            server = ParkedMcpServer(mcp_tools(tools), lambda call: self._on_call(gen, call), deadline=self.call_deadline,
                                     on_deadline=lambda call: self._on_deadline(gen, call)).start()
            gate = PermissionGate(server.server_name, server.tool_names,
                                  on_foreign_tool_call=lambda _u: self.events.put((gen, "foreign", None)),
                                  on_our_tool_completed=server.mark_completed)
            try:
                session = new_session(conn, mcp_server=server.acp_mcp_server_config(), gate=gate, model=model,
                                      thinking=thinking)
            except Exception as exc:
                open_exc = exc
        if open_exc is not None:
            exc = open_exc
            with self.lock:
                if self.conn is conn:
                    self._conn_sessions += 1
            server.close()
            failure = _provider_failure_class(exc)
            if failure == "model-unsupported":
                raise self._fail(
                    gen,
                    "model-unsupported",
                    ModelUnsupported(f"Antigravity ACP model unsupported: {exc}"),
                    drop_conn=True,
                ) from None
            if failure == "quota":
                raise self._fail(
                    gen,
                    "rate-limit",
                    RateLimited(f"Antigravity ACP request failed: {type(exc).__name__}: {exc}"),
                    drop_conn=True,
                ) from None
            if failure in ("auth", "replay-suppressed"):
                raise self._fail(
                    gen,
                    failure,
                    ProviderError(f"Antigravity ACP request failed: {type(exc).__name__}: {exc}"),
                    drop_conn=True,
                ) from None
            raise open_exc
        assert session is not None
        abort: BaseException | None = None
        with self.lock:
            if self.conn is conn:
                self._conn_sessions += 1
            if self.gen != gen or token.is_set():  # cancelled or superseded while opening
                abort = CancelledByUser("request cancelled") if token.is_set() else ProviderError(
                    "superseded by a newer request")
            else:
                self.server, self.session = server, session
                self._rebind_session_usage(
                    session,
                    self._turn_session_id,
                    getattr(session, "effective_model", None) or self._turn_model or "antigravity-acp",
                )
                self.tools_fp, self.model = tools_fp, f"{model or ''}|{thinking or ''}"
                self.guard, self.guard_refusals = trailing_tool_round(messages), 0
                self.view = _inflight_view(messages)
                self.images = _Images()
                self._seen_sys_msgs = set()
                prompts = render_replay_prompts(messages, self.images, self.fence, self._seen_sys_msgs)
                self._pending_prompts = prompts[1:]
                logger.info("acp-mcp open: model=%s thinking=%s images=%d", model or "-", thinking or "-",
                            sum(1 for part in prompts for b in part if b.get("type") == "image"))
                self._start_prompt(gen, prompts[0])
        if abort is not None:
            server.retire()
            server.close()
            session.close()  # outside self.lock: session/close may wait on agy
            raise abort

    def _start_prompt(self, gen: int, blocks: list[dict[str, Any]]) -> None:  # lock held
        session = self.session
        assert session is not None
        if self.server is not None:
            self.server.clear_completed()
        # Sent-context estimate for completion.usage (contract rule 1): text
        # blocks plus image blocks priced at Core's current per-image cost —
        # a valid anchor makes Core skip its own image-aware rough estimate,
        # so under-counting images here would suppress needed compaction.
        self._sent_est += sum(
            estimate_tokens(str(b.get("text") or "")) for b in blocks if isinstance(b, dict)
        )
        self._sent_est += image_estimate_tokens(
            sum(1 for b in blocks if isinstance(b, dict) and b.get("type") == "image")
        )
        self.text, self.reasoning = [], []
        self.occupancy, self.frame_usage = None, None
        self.last_activity = time.monotonic()

        def worker() -> None:
            try:
                self.events.put((gen, "end", session.prompt(blocks, timeout=None)))
            except Exception as exc:  # noqa: BLE001 - surfaced to the waiting create as a typed error
                self.events.put((gen, "error", exc))

        self.prompt_thread = threading.Thread(target=worker, name=f"acp-prompt-{gen}", daemon=True)
        self.prompt_thread.start()

    def _retire(self, reason: str) -> list[tuple[dict[str, Any], str, str, str, int]]:
        """Retire the current session without blocking (lock held). Always starts a new generation."""
        session, server, thread = self.session, self.server, self.prompt_thread
        self.session, self.server, self.prompt_thread = None, None, None
        self.gen += 1
        self._sent_est = self._gen_output_est = 0  # a fresh native session starts with empty server context
        self.retire_reason = reason
        self.handed = []
        self._pending_prompts = []
        self.guard, self.guard_refusals = set(), 0
        self.view = replace(self.view, live=False, handed_out=(), retired=True)
        if session is None:
            return []
        _, retired_usage = self._drain_session_usage(session)
        logger.info("acp-mcp: retiring session (%s)", reason)
        if server is not None:
            server.retire()
        try:
            session.cancel()
        except (AcpError, OSError):
            pass

        def release() -> None:  # M4: parked calls are released only after the prompt ended
            if thread is not None:
                thread.join(10.0)
            if server is not None:
                server.release_parked(reason, drop_connection=True)
                server.close()
            session.close()
            _, straggler_usage = self._drain_session_usage(session, seal=True)
            self._flush_usage(straggler_usage)

        threading.Thread(target=release, name="acp-retire", daemon=True).start()
        return retired_usage

    # ---- callbacks (connection reader / MCP HTTP threads) -----------------------------------------------------

    def _on_call(self, gen: int, call: ParkedCall) -> None:
        if gen != self.gen:
            call.answer("session retired", is_error=True)  # straggler from a retired session (M1)
            return
        refusal, guard_loop = "", False
        with self.lock:
            # Re-check generation under the lock (round-2 review P2):
            # _retire may have advanced gen and reset the counters
            # between the fast-path check and this acquisition — a stale
            # callback must not charge or increment the NEW session.
            if gen != self.gen:
                refusal = "session retired"
            elif self._pending_prompts:
                # A priming part is in flight. Refuse BEFORE self.guard: a
                # guarded call issued twice during priming must not end the
                # replay via guard-loop. The server GENERATED this call and
                # will see the refusal text: charge both to the turn's output
                # estimate exactly like the guard refusal below.
                self._gen_output_est += (
                    estimate_tokens(str(call.name or ""))
                    + estimate_tokens(canonical_args(call.arguments))
                    + estimate_tokens(REPLAY_BUSY_TEXT)
                )
                refusal = REPLAY_BUSY_TEXT
            elif (call.name, canonical_args(call.arguments)) in self.guard:
                self.guard_refusals += 1
                # The server GENERATED this call and will see the
                # GUARD_TEXT tool result: both occupy the native context
                # even though the adapter never hands the call to Hermes.
                # Charge them to the turn's output estimate so later
                # resumes do not under-count.
                self._gen_output_est += (
                    estimate_tokens(str(call.name or ""))
                    + estimate_tokens(canonical_args(call.arguments))
                    + estimate_tokens(GUARD_TEXT)
                )
                refusal = GUARD_TEXT
                guard_loop = self.guard_refusals >= 2
        if refusal:
            call.answer(refusal, is_error=True)
            if guard_loop:
                self.events.put((gen, "guard-loop", None))
            return
        self.last_activity = time.monotonic()
        self.events.put((gen, "call", call))

    def _on_deadline(self, gen: int, call: ParkedCall) -> None:  # before agy sees the isError (M4 order)
        retired_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
        clear_ckpt = False
        with self.lock:
            if gen == self.gen:
                clear_ckpt = self._ckpt_persisted
                self._ckpt_persisted = False
                retired_usage = self._retire("deadline")
        self._flush_usage(retired_usage)
        if clear_ckpt:
            self._clear_disk_checkpoint_unlocked()

    # ---- waiting ---------------------------------------------------------------------------------------------

    def _observe_usage_frame(self, u: dict[str, Any]) -> None:
        # Frames feed the OCCUPANCY and telemetry channels only; server-reported
        # readings never feed ``completion.usage`` (usage_contract rule 1 — that
        # channel carries only this adapter's own text estimate).
        if usage_update_valid(u):
            occ: dict[str, int | float] = dict(self.occupancy or {})
            for key in ("used", "size"):
                if key in u:
                    val = u[key]
                    occ[key] = (
                        int(val)
                        if isinstance(val, int) or float(val).is_integer()
                        else val
                    )
            if occ:
                self.occupancy = occ
        fu: dict[str, int] = dict(self.frame_usage or {})
        for src_k, dst_k in (("inputTokens", "input_tokens"), ("outputTokens", "output_tokens"),
                             ("input_tokens", "input_tokens"), ("output_tokens", "output_tokens")):
            val = u.get(src_k)
            if _nonnegative_int(val):
                fu[dst_k] = int(val)
        if fu:
            self.frame_usage = fu

    @staticmethod
    def _rebind_session_usage(
        session: Any, hermes_session_id: str, model: str
    ) -> tuple[int, list[tuple[dict[str, Any], str, str, str, int]]]:
        rebind: Any = getattr(session, "rebind_usage", None)
        if callable(rebind):
            return rebind(hermes_session_id, model)
        return (0, [])

    @staticmethod
    def _drain_session_usage(
        session: Any, *, seal: bool = False
    ) -> tuple[int, list[tuple[dict[str, Any], str, str, str, int]]]:
        drain: Any = getattr(session, "drain_usage", None)
        if callable(drain):
            if seal:
                try:
                    result: Any = drain(seal=True)
                    return result
                except TypeError:
                    pass
            result_unsealed: Any = drain()
            return result_unsealed
        return (0, [])

    @staticmethod
    def _flush_usage(entries: list[tuple[dict[str, Any], str, str, str, int]]) -> None:
        # Must run OUTSIDE self.lock and outside any connection/session lock.
        for frame, bound_session_id, bound_model, native_session_id, _step_seq in entries:
            if "used" in frame:
                record_in_turn_usage_delta(
                    frame,
                    hermes_session_id=bound_session_id,
                    model=bound_model,
                    native_session_id=native_session_id,
                )

    def _drain_updates(self, gen: int) -> None:
        with self.lock:
            session = self.session if self.gen == gen else None
        if session is None:
            return
        while True:
            try:
                u = session.updates.get_nowait()
            except queue.Empty:
                break
            self.last_activity = time.monotonic()
            kind = u.get("sessionUpdate")
            content = u.get("content") or {}
            if kind == "agent_message_chunk" and content.get("type", "text") == "text":
                self.text.append(str(content.get("text") or ""))
            elif kind == "agent_thought_chunk" and content.get("type", "text") == "text":
                self.reasoning.append(str(content.get("text") or ""))
        current_step_seq, usage_entries = self._drain_session_usage(session)
        if usage_entries:
            self.last_activity = time.monotonic()
            for frame, _sid, _model, _nid, step_seq in usage_entries:
                if step_seq == current_step_seq:
                    self._observe_usage_frame(frame)
            self._flush_usage(usage_entries)

    def _usage_observation(self) -> dict[str, Any] | None:
        """Latest ``usage_update`` frame readings as ONE explicitly-unverified observation channel.

        Never billing: the canonical doc labels these per-call deltas semantically unverified, and this
        adapter holds no runtime verdict store to promote them.
        """
        if not self.occupancy and not self.frame_usage:
            return None
        obs: dict[str, Any] = {"source": _CONTEXT_OBSERVATION_SOURCE, "scope": _USAGE_SCOPE_UNVERIFIED,
                               "semantics": _USAGE_OBSERVATION_SEMANTICS, "is_billing_usage": False}
        obs.update(self.occupancy or {})
        if self.frame_usage:
            obs["frame_tokens"] = dict(self.frame_usage)
        return obs

    def _fail(self, gen: int, reason: str, exc: ProviderError, *, drop_conn: bool = False) -> ProviderError:
        prompt_thread = None
        retired_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
        clear_ckpt = False
        with self.lock:
            if self.gen == gen:
                clear_ckpt = self._ckpt_persisted
                self._ckpt_persisted = False
                prompt_thread = self.prompt_thread
                retired_usage = self._retire(reason)
            conn = None
            if drop_conn or (self.conn is not None and self.conn.exited):
                conn, self.conn, self._conn_sessions = self.conn, None, 0
        if conn is not None:
            if prompt_thread is not None and prompt_thread is not threading.current_thread() and not conn.exited:
                prompt_thread.join(timeout=0.5)
            conn.close()  # a fresh child next time (clears a sticky rate-limit flag, a dead process)
        self._flush_usage(retired_usage)
        if clear_ckpt:
            self._clear_disk_checkpoint_unlocked()
        return exc

    def _turn_usage(self, calls: list[Any]) -> Any:  # lock held
        """Adapter-local usage estimate for the turn being returned (contract rule 1).

        ``prompt_tokens`` = everything this adapter has sent into the current
        native session plus everything the server has generated in it;
        ``completion_tokens`` = this turn's text + reasoning + handed-out tool
        calls.  Server-reported readings are never consulted here — the
        estimate is built solely from text this adapter observed.
        """
        reasoning_est = estimate_tokens("".join(self.reasoning))
        output_est = estimate_tokens("".join(self.text)) + reasoning_est
        for call in calls:
            output_est += (estimate_tokens(str(getattr(call, "name", "") or ""))
                           + estimate_tokens(canonical_args(getattr(call, "arguments", None))))
        usage = estimated_completion_usage(
            self._sent_est + self._gen_output_est, output_est, reasoning_est
        )
        self._gen_output_est += output_est  # the server keeps this output in context for later turns
        return usage

    def _await(self, messages: list[dict[str, Any]], gen: int, token: threading.Event) -> dict:
        step_deadline = self.step_deadline
        while True:
            if token.is_set():
                raise self._fail(gen, "cancelled", CancelledByUser("request cancelled"))
            with self.lock:
                retired = self.gen != gen
                retire_reason = self.retire_reason
            if retired:
                raise ProviderError(f"Antigravity session ended ({retire_reason})")
            self._drain_updates(gen)
            conn = self.conn
            if conn is not None and conn.saw_rate_limit:
                raise self._fail(gen, "rate-limit", RateLimited("Antigravity reported 429 RESOURCE_EXHAUSTED"),
                                 drop_conn=True)
            try:
                egen, kind, payload = self.events.get(timeout=0.2)
            except queue.Empty:
                if time.monotonic() - self.last_activity > step_deadline:
                    raise self._fail(gen, "step-timeout", StepTimeout(
                        f"no Antigravity activity for {step_deadline:.0f}s")) from None
                continue
            if egen != gen:
                if kind == "call":
                    payload.answer("session retired", is_error=True)
                continue
            if token.is_set():
                if kind == "call":
                    payload.answer("session retired", is_error=True)
                raise self._fail(gen, "cancelled", CancelledByUser("request cancelled"))
            with self.lock:
                retired = self.gen != gen
                retire_reason = self.retire_reason
            if retired:
                if kind == "call":
                    payload.answer("session retired", is_error=True)
                raise ProviderError(f"Antigravity session ended ({retire_reason})")
            if kind == "call":
                calls = [payload] if payload.state == "parked" else []
                until = time.monotonic() + self.collect_window
                while (left := until - time.monotonic()) > 0:
                    try:
                        g2, k2, p2 = self.events.get(timeout=left)
                    except queue.Empty:
                        break
                    if g2 == gen and k2 == "call":
                        if p2.state == "parked":
                            calls.append(p2)
                    elif g2 == gen:
                        self.events.put((g2, k2, p2))
                        break
                if not calls:
                    continue
                self._drain_updates(gen)
                retired_usage: list[tuple[dict[str, Any], str, str, str, int]] = []
                with self.lock:
                    if self.gen != gen or token.is_set():
                        continue  # retired/cancelled meanwhile: the loop top raises
                    self.handed = calls
                    self.view = view_after(messages, handed_out=tuple(c.id for c in calls), live=True)
                    turn_usage = self._turn_usage(calls)
                    if self.stateless:
                        retired_usage = self._retire("stateless-handout")  # children continue through replay (component 9)
                    elif self.terminal_tools and all(c.name in self.terminal_tools for c in calls):
                        retired_usage = self._retire("terminal-handout")  # caller ends on this tool (e.g. SubagentHandback)
                self._flush_usage(retired_usage)
                return {"text": "".join(self.text), "reasoning": "".join(self.reasoning), "tool_calls": calls,
                        "finish_reason": "tool_calls", "usage": turn_usage,
                        "usage_observation": self._usage_observation()}
            if kind == "end":
                self._drain_updates(gen)
                if payload.stop_reason == "cancelled":
                    raise self._fail(gen, "prompt-cancelled", CancelledByUser("prompt cancelled"))
                with self.lock:
                    if self.gen != gen:
                        continue
                    if self._pending_prompts:
                        # The part's reply AND its reasoning stay in the server
                        # context: charge both before the next part's
                        # _start_prompt resets the turn text (same rule as
                        # the nudge path below), so segmented replay cannot
                        # under-estimate session occupancy and delay compaction.
                        self._gen_output_est += (
                            estimate_tokens("".join(self.text)) + estimate_tokens("".join(self.reasoning))
                        )
                        nxt = self._pending_prompts.pop(0)
                        logger.info("acp-mcp: sending next replay part (%d pending)", len(self._pending_prompts))
                        self._start_prompt(gen, nxt)
                        continue
                    reply = "".join(self.text)
                    if not self.nudged and payload.stop_reason == "end_turn" and degenerate(reply):
                        self.nudged = True
                        logger.info("acp-mcp: degenerate final reply (%d chars); asking once more", len(reply))
                        # The degenerate reply AND that attempt's reasoning stay
                        # in the server context: charge both before the nudge's
                        # _start_prompt resets the turn text.
                        self._gen_output_est += (
                            estimate_tokens(reply) + estimate_tokens("".join(self.reasoning))
                        )
                        self._start_prompt(gen, [{"type": "text", "text": NUDGE_TEXT.format(reply=reply.strip())}])
                        continue
                    self.guard, self.guard_refusals = set(), 0
                    self.view = view_after(messages)
                    if self.server is not None:
                        self.server.clear_completed()
                    # completion.usage carries the adapter-local estimate
                    # (usage_contract rule 1); the prompt-result breakdown is a
                    # per-turn consumption sum and never enters it. The
                    # breakdown stays visible only in the raw prompt result
                    # (frames) for the live canary's telemetry report.
                    turn_usage = self._turn_usage([])
                    ckpt_to_save: dict[str, Any] | None = None
                    ckpt_ttl = 0.0
                    if self._disk_resume_eligible() and self.session is not None and not self.closed:
                        ckpt_ttl = parked_resume_ttl_seconds(self._env_source)
                        ckpt_to_save = {
                            "session_id": self.session.session_id,
                            "scope": self._resume_scope,
                            "consumed": self.view.consumed,
                            "prefix_fp": self.view.prefix_fp,
                            "tools_fp": hashlib.sha256(self.tools_fp.encode("utf-8")).hexdigest(),
                            "model": self.model,
                            "effective_model": self.session.effective_model,
                            "fence": self.fence,
                            "sent_est": self._sent_est,
                            "gen_output_est": self._gen_output_est,
                            "image_count": self.images.total_count,
                            "seen_sys_msgs": sorted(self._seen_sys_msgs)[:256],
                            "updated_at": time.time(),
                        }
                        self._ckpt_persisted = True
                if ckpt_to_save is not None:
                    save_parked_checkpoint(self._resume_store_path, self.key, ckpt_to_save, ttl_seconds=ckpt_ttl)
                return {"text": "".join(self.text), "reasoning": "".join(self.reasoning), "tool_calls": [],
                        "finish_reason": payload.finish_reason, "usage": turn_usage,
                        "usage_observation": self._usage_observation()}
            if kind == "guard-loop":
                self._drain_updates(gen)
                retired_usage = []
                turn_usage = None
                with self.lock:
                    if self.gen == gen:
                        turn_usage = self._turn_usage([])  # before _retire resets the accumulators
                        retired_usage = self._retire("guard-loop")
                    self.view = replace(view_after(messages), retired=True)
                self._flush_usage(retired_usage)
                return {"text": GUARD_LOOP_TEXT, "reasoning": "", "tool_calls": [], "finish_reason": "stop",
                        "usage": turn_usage,
                        "usage_observation": self._usage_observation()}
            if kind == "foreign":
                raise self._fail(gen, "native-tool", ProviderError("agy attempted a native tool; session cancelled"),
                                 drop_conn=True)
            # error — a provider failure the mux (or the official server) reported
            # as a JSON-RPC error, or a dead child with a classified stderr.  A
            # quota/auth class means the mux already quarantined the bound lane,
            # so the warm child must be dropped even when stderr carried no 429
            # line (issue #116): otherwise the next turn stays pinned to the
            # quarantined lane.  A replay-suppressed failure quarantines the lane
            # the same way but must never be replayed.
            failure = _provider_failure_class(payload)
            detail = f"Antigravity ACP request failed: {type(payload).__name__}: {payload}"
            if failure == "model-unsupported":
                raise self._fail(gen, "model-unsupported", ModelUnsupported(detail), drop_conn=True)
            if failure == "quota":
                raise self._fail(gen, "rate-limit", RateLimited(detail), drop_conn=True)
            if failure == "auth":
                raise self._fail(gen, "auth", ProviderError(detail), drop_conn=True)
            if failure == "replay-suppressed":
                raise self._fail(gen, "replay-suppressed", ProviderError(detail), drop_conn=True)
            raise self._fail(gen, "error", ProviderError(detail))


class Registry:
    """Process-global conversations keyed by the Hermes conversation key; idle ones are reaped.

    Every conversation keeps one warm agy child between turns. Without a process-wide bound, every distinct
    Hermes conversation (each cron run, each delegated child, each chat) parked its own child for the whole
    idle TTL, and a busy gateway accumulated them until the cgroup OOM-killed it. Idle conversations are
    therefore reaped after the TTL and, beyond ``max_idle_warm`` children, least-recently-used first. A
    conversation in the middle of a turn (``live``: a step running or tool calls handed to Hermes) is never
    reaped. Reaping happens on the next ``get()``, so it bounds accumulation, not simultaneous activity.
    """

    def __init__(self, spawn: Callable[[str, str], AcpConnection], idle_ttl: float | None = None,
                 max_idle_warm: int | None = None, max_failovers: int | None = None,
                 env_source: Mapping[str, str] | None = None,
                 resume_store_path: Path | None = None,
                 resume_scope: str = ""):
        self._spawn = spawn
        self._idle_ttl = idle_ttl
        self._max_idle_warm = max_idle_warm
        self._max_failovers = max_failovers
        self._env_source = dict(env_source) if env_source is not None else None
        self._resume_store_path = resume_store_path
        self._resume_scope = str(resume_scope or "").strip()
        self._lock = threading.Lock()
        self._conversations: dict[str, Conversation] = {}

    def _limits(self) -> tuple[float, int]:
        ttl = self._idle_ttl if self._idle_ttl is not None else _plugin_config.resolve_float(
            "idle_ttl_seconds", IDLE_TTL_ENV, IDLE_TTL_SECONDS, minimum=0.0, source_env=self._env_source)
        cap = self._max_idle_warm if self._max_idle_warm is not None else _plugin_config.resolve_int(
            "max_idle_warm", MAX_IDLE_WARM_ENV, MAX_IDLE_WARM, minimum=0, source_env=self._env_source)
        return ttl, max(0, cap)

    def get(self, key: str) -> Conversation:
        if not key:
            return Conversation("", self._spawn, stateless=True, max_failovers=self._max_failovers)
        now = time.monotonic()
        ttl, cap = self._limits()
        with self._lock:
            idle = [k for k, c in self._conversations.items()
                    if k != key and not c.live and not c.closed and now - c.last_used > ttl]
            reaped = [self._conversations.pop(k) for k in idle]
            warm_idle = sorted(
                ((c.last_used, k) for k, c in self._conversations.items()
                 if k != key and not c.live and not c.closed and c.conn is not None),
            )
            # At most ``cap`` idle warm children besides the conversation being served now.
            for _, k in warm_idle[:max(0, len(warm_idle) - cap)]:
                reaped.append(self._conversations.pop(k))
            conv = self._conversations.get(key)
            if conv is not None and conv.closed:
                # A cancelled conversation is terminal: its warm child is already
                # reaped; the next turn gets a fresh one carrying the same fence so
                # the rendered replay prefix stays byte-identical across the stop.
                conv = Conversation(key, self._spawn, fence=conv.fence,
                                  max_failovers=self._max_failovers, env_source=self._env_source,
                                  resume_store_path=self._resume_store_path,
                                  resume_scope=self._resume_scope)
                self._conversations[key] = conv
            elif conv is None:
                conv = self._conversations[key] = Conversation(key, self._spawn,
                                                            max_failovers=self._max_failovers,
                                                            env_source=self._env_source,
                                                            resume_store_path=self._resume_store_path,
                                                            resume_scope=self._resume_scope)
            elif self._env_source is not None:
                conv._env_source = dict(self._env_source)
        if reaped:
            logger.info("acp-mcp: reaping %d idle warm conversation(s) (ttl=%.0fs, max_idle_warm=%d)",
                        len(reaped), ttl, cap)
        for c in reaped:
            c.close()
        return conv

    def guest(self) -> Conversation:
        return Conversation("", self._spawn, stateless=True, max_failovers=self._max_failovers)

    def close_all(self) -> None:
        with self._lock:
            convs, self._conversations = list(self._conversations.values()), {}
        for conv in convs:
            conv.close()
