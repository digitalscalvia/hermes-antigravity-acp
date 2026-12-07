"""Low-level ACP subprocess, JSON-RPC, permission, FS, media, and prompt transport.

Extracted from ``client.py`` as Phase 4 of issue #164 so ``client.py`` can stay a
thin public ``AntigravityACPClient`` facade and usage-ledger coordinator while
preserving all external contracts and test monkeypatch seams.
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import contextvars
import hashlib
import itertools
import json
import logging
import os
import queue
import re
import secrets
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .. import cgroup_containment
from ..bridge import render_tool_bridge_sections
from ..conversation_state import conversation_registry
from ..hermes_compat import (
    apply_subprocess_home_env,
    build_hermes_subprocess_env,
    get_file_read_safety,
    get_hermes_home,
    get_hermes_home_for_video,
    get_nt_namespace_error,
    get_runtime_session_env,
    hermes_runtime_present,
    resolve_agent_cwd,
    windows_hide_flags,
)
from ..native_limit_state import native_limit_registry
from ..parked.usage_contract import nonnegative_usage_number, usage_update_valid
from ..process_teardown import (
    proc_dead_unreaped,
    proc_exit_status_unreaped,
)
from ..request_trace import silence_seconds
from .model_surface import (
    _model_selection_request,
    _mux_model_env_value,
    _session_current_model,
    _session_model_ids,
    _thinking_level_config_option,
    _thinking_level_selection,
)
from .stderr_classifier import (
    _AcpEarlyExitError,
    _acp_stderr_diagnostic,
    _acp_stderr_retry_class,
    _is_failover_error,
    _redact_acp_error_detail,
)
from .tool_postprocess import (
    _latest_tool_result_failed,
    _redact_inline_image_payloads,
    _render_message_content,
)

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 900.0
_ROLE_LABELS = {
    "system": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool",
    "context": "Context",
}
_PROMPT_PREAMBLE = (
    "You are being used as the active ACP agent backend for Hermes.",
    "Use ACP capabilities to complete tasks.",
    "For read-only evidence paths under the Hermes scratch/cache area that are outside the ACP session cwd, "
    "prefer an available Hermes file-read tool (for example read_file) so Hermes can enforce policy and record evidence. "
    "If no Hermes file-read tool is available, use the ACP client fs/read_text_file capability. "
    "Never use shell/cat/execute to bypass workspace boundaries, and do not use this exception for writes.",
    "For shell commands, builds, tests, and GitHub CLI work, use an available Hermes terminal tool via "
    "the Hermes <tool_call> bridge. ACP-native run_command is disabled in Hermes model-provider mode. "
    "If the Hermes tool is unavailable or denies the action, report that outcome without attempting a bypass.",
    "IMPORTANT: If you take an action with a Hermes tool, you MUST output tool calls using "
    "<tool_call>{...}</tool_call> blocks with JSON exactly in OpenAI function-call shape.",
    "If no Hermes tool is needed, answer normally.",
)
_TOOL_HISTORY_CONTINUATION_NOTE = (
    "Continuation rule: tool calls and tool responses in the conversation transcript are completed past actions. "
    "Use their returned content as current evidence. Do not repeat an identical tool call merely because a standing "
    "system instruction says to call that tool first, orient, initialize, or inspect state. Repeat a completed call "
    "only when new evidence makes a fresh read necessary. If a tool response says the state/result is unchanged or "
    "that repeating the call makes no progress, continue with the result already present instead of calling it again."
)

_INITIALIZE_PARAMS = {
    "protocolVersion": 1,
    "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": False}},
    "clientInfo": {
        "name": "hermes-antigravity-acp",
        "title": "Hermes Antigravity ACP",
        "version": "1.0.0",
    },
}


class _ResumeIdentityMismatchError(RuntimeError):
    """session/resume reported a DIFFERENT session id (round-4 review P1).

    Raised ONLY by the local pre-prompt identity check in ``_session`` —
    never derived from server error text — so the bounded rebuild machinery
    may classify it as a resume miss with no risk of replaying after native
    side effects: the rejected attempt never reached session/prompt.
    ``_resume_session_missing`` deliberately does NOT match free text for
    this condition, so an unrelated server error naming this phrase can
    never arm an unsafe full replay.
    """


class _AcpCancelledError(RuntimeError):
    """Hermes interrupt cancelled this request (issue #23).

    Raised on the owner thread when ``AntigravityACPClient.cancel()`` (called
    by Hermes Core's stranger-thread abort hook) lands while a session is in
    flight. Deliberately never a failover class: a user stop must not spawn a
    fresh ACP session or replay the prompt, and the message carries no
    rate-limit/auth/resume-miss signature.
    """


# In-band digests (mux-synthesized or client-suppressed) exhaust the quota
# at the provider already, so their failover allowance is a single replay,
# independent of the transport retry budget (default 2, configurable to 8).
_INBAND_DIGEST_REPLAY_LIMIT = 1
_INBAND_DIGEST_RE = re.compile(
    r"provider (?:quota|connection) failure \(resource_exhausted"
)


def _is_inband_digest_error(exc: BaseException) -> bool:
    return bool(_INBAND_DIGEST_RE.search(str(exc)))


# 1.2.1 renders some provider failures as an assistant-message digest followed
# by a successful prompt response (contract doc D3).  Anchored at the very
# start of the turn text, these signatures are vendor digests, not answers.
_VENDOR_QUOTA_SIGNATURE = (
    "Usage Limit Reached\n\n"
    "You have reached your current quota for this period."
)
_VENDOR_CONNECTION_PREFIX = (
    "Agent connection was lost and could not be re-established:"
)


def _vendor_turn_digest(answer: str) -> str | None:
    """Classify a turn whose entire text is a vendor failure digest."""
    if answer.startswith(_VENDOR_QUOTA_SIGNATURE):
        return "quota"
    if answer.startswith(_VENDOR_CONNECTION_PREFIX):
        return "connection-lost"
    return None


def _resolve_home_dir() -> str:
    if home := os.environ.get("HOME", "").strip():
        return home
    if (expanded := os.path.expanduser("~")) and expanded != "~":
        return expanded
    try:
        import pwd

        return pwd.getpwuid(os.getuid()).pw_dir.strip() or tempfile.gettempdir()
    except Exception:
        return tempfile.gettempdir()


# ACP child minimum-environment contract (historical reference rework rounds 2-3).
_ACP_CHILD_ENV_ALLOW_EXACT = {
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "TERM",
    "TMPDIR",
    "TEMP",
    "TMP",
    "PYTHONUTF8",
    "HERMES_REAL_HOME",
    "HERMES_HOME",
    "GEMINI_HOME",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_COLLATE",
    "LC_MONETARY",
    "LC_NUMERIC",
    "LC_TIME",
    "SYSTEMROOT",
    "WINDIR",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
}
_ACP_CHILD_ENV_ALLOW_XDG_DIRS = {
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
}


def _is_acp_child_env_key(key: str) -> bool:
    folded = key.upper()
    return folded in _ACP_CHILD_ENV_ALLOW_EXACT or folded in _ACP_CHILD_ENV_ALLOW_XDG_DIRS


def _xdg_dir_is_profile_scoped(value: str, profile_home: Path) -> bool:
    """True only when an XDG base resolves inside the child's own profile home."""
    candidate = (value or "").strip()
    if not candidate:
        return False
    try:
        expanded = os.path.expandvars(candidate)
        if expanded.startswith("~") or "$HOME" in candidate or "${HOME}" in candidate:
            expanded = expanded.replace("$HOME", str(profile_home))
            expanded = expanded.replace("${HOME}", str(profile_home))
        resolved = Path(expanded).expanduser().resolve()
        root = profile_home.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    resolved_key = os.path.normcase(str(resolved))
    root_key = os.path.normcase(str(root))
    return resolved_key == root_key or resolved_key.startswith(root_key + os.sep)


def _acp_child_env_filter(
    env: dict[str, str], *, profile_home: str | Path | None = None
) -> dict[str, str]:
    """Narrow any candidate environment to the ACP child minimum contract."""
    home = Path(profile_home) if profile_home is not None else Path(_resolve_home_dir())
    narrowed: dict[str, str] = {}
    for key, value in env.items():
        folded = key.upper()
        if folded in _ACP_CHILD_ENV_ALLOW_EXACT:
            narrowed[key] = value
        elif folded in _ACP_CHILD_ENV_ALLOW_XDG_DIRS and _xdg_dir_is_profile_scoped(
            value, home
        ):
            narrowed[key] = value
    return narrowed


ISOLATED_HOME_ENV = "HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME"


def _configured_isolated_home(source_env: Mapping[str, str] | None = None) -> str | None:
    """Return the validated absolute directory from ``HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME``.

    When *source_env* is explicitly provided (profile-scoped Hermes env), read
    ONLY from *source_env* so a sibling or launch profile's ``os.environ`` value
    can never bleed in. Fails closed if configured to a relative or missing path.
    """
    env_view = source_env if source_env is not None else os.environ
    raw = str(env_view.get(ISOLATED_HOME_ENV, "") or "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        raise RuntimeError(f"{ISOLATED_HOME_ENV} must be an absolute directory path: {raw!r}")
    if not candidate.is_dir():
        raise RuntimeError(f"{ISOLATED_HOME_ENV} points to a missing or non-directory path: {candidate}")
    return str(candidate.resolve())


def build_subprocess_env(
    raw_env: Mapping[str, str] | None = None,
    *,
    build_hermes_env_fn: Callable[[], dict[str, str] | None] = build_hermes_subprocess_env,
) -> dict[str, str]:
    """Build the ACP child environment under the ACP minimum contract."""
    if raw_env is not None:
        resolved_raw = dict(raw_env)
    else:
        hermes_env = build_hermes_env_fn()
        resolved_raw = hermes_env if hermes_env is not None else dict(os.environ)
    isolated_home = _configured_isolated_home(resolved_raw)
    child_home = isolated_home or _resolve_home_dir()
    env = _acp_child_env_filter(resolved_raw, profile_home=child_home)
    if hermes_runtime_present():
        env["HERMES_HOME"] = str(get_hermes_home())
    env["HOME"] = child_home
    apply_subprocess_home_env(env)
    if isolated_home is not None:
        env["HOME"] = isolated_home
        env["GEMINI_HOME"] = str(Path(isolated_home) / ".gemini")
    return env


def _windows_hide_flags() -> int:
    return windows_hide_flags()


_MUX_COMPONENT_BASENAME_RE = re.compile(r"(?:^|[-_])mux(?:\.py)?$", re.IGNORECASE)


def _acp_launch_is_mux(command: str, args: Sequence[str]) -> bool:
    """True only when the launch target is named as a mux entry point."""

    def _is_mux(name: object) -> bool:
        base = str(name).replace("\\", "/").rsplit("/", 1)[-1]
        return bool(_MUX_COMPONENT_BASENAME_RE.search(base))

    if _is_mux(command):
        return True
    interpreter_base = str(command).replace("\\", "/").rsplit("/", 1)[-1]
    is_python = re.fullmatch(
        r"python(?:\d+(?:\.\d+)?)?(?:\.exe)?", interpreter_base, re.IGNORECASE
    )
    return bool(is_python and args and _is_mux(args[0]))


def _jsonrpc_result(message_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "result": result}


def _jsonrpc_error(message_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "error": {"code": code, "message": message},
    }


def _render_prompt_message(message: dict[str, Any], role: str) -> str:
    """Render a history row while retaining call/result identity."""
    content = _render_message_content(message.get("content"))
    if role == "assistant":
        parts = [content] if content else []
        for tool_call in message.get("tool_calls") or []:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if not isinstance(function, dict) or not str(function.get("name") or "").strip():
                continue
            payload = {
                "id": str(tool_call.get("id") or ""),
                "type": str(tool_call.get("type") or "function"),
                "function": {
                    "name": str(function.get("name") or ""),
                    "arguments": function.get("arguments", "{}"),
                },
            }
            parts.append(
                f"<tool_call>\n{json.dumps(payload, ensure_ascii=False, default=str)}\n</tool_call>"
            )
        return "\n".join(parts).strip()
    if role == "tool" and message.get("tool_call_id"):
        result: Any = content
        if content.lstrip().startswith(("{", "[")):
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                pass
        if isinstance(result, dict) and result.get("_multimodal") is True:
            result = _render_message_content(result)
        elif isinstance(result, (dict, list)):
            result = _redact_inline_image_payloads(result)
        payload: dict[str, Any] = {
            "tool_call_id": str(message["tool_call_id"]),
            "content": result,
        }
        if message.get("name"):
            payload["name"] = str(message["name"])
        return (
            f"<tool_response>\n{json.dumps(payload, ensure_ascii=False, default=str)}\n"
            "</tool_response>"
        )
    return content


def _has_completed_tool_history(messages: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(message, dict)
        and str(message.get("role") or "").strip().lower() == "tool"
        and bool(str(message.get("tool_call_id") or "").strip())
        for message in messages
    )


def _format_labeled_messages(messages: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for message in (item for item in messages if isinstance(item, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        if rendered := _render_prompt_message(message, role):
            rows.append(f"{_ROLE_LABELS.get(role, 'Context')}:\n{rendered}")
    return "\n\n".join(rows)


_PRIMER_MAX_CHARS = 2000
_PRIMER_TRIM_MARKER = "\n…(preview truncated; the complete request is in the ACTIVE_REQUEST section below)"

_BAND_TAGS = (
    "SYSTEM_INSTRUCTIONS",
    "ACTIVE_REQUEST_PRIMER",
    "HISTORICAL_CONTEXT",
    "MEMORY_CONTEXT",
    "ACTIVE_REQUEST",
    "ACTIVE_REQUEST_PROGRESS",
    "UNRESOLVED_DENIED_REQUEST_CONTEXT",
    "ACTIVE_REQUEST_ANCHOR",
    "UNRESOLVED_USER_OBJECTIVE",
    "LATEST_USER_FOLLOW_UP",
)


def _neutralize_section_tags(text: str) -> str:
    """Keep literal section names inside a copied primer from breaking section parsing."""
    for tag in _BAND_TAGS:
        text = text.replace(f"<{tag}>", f"⟨{tag}⟩").replace(f"</{tag}>", f"⟨/{tag}⟩")
    return text


def _active_request_primer(active_text: str) -> str:
    body = _neutralize_section_tags(active_text.strip())
    if not body:
        return ""
    if len(body) > _PRIMER_MAX_CHARS:
        body = body[: _PRIMER_MAX_CHARS - len(_PRIMER_TRIM_MARKER)] + _PRIMER_TRIM_MARKER
    return body


_REPLAY_BAND_TAGS = _BAND_TAGS


def _prompt_section_diagnostics(prompt_text: str) -> tuple[list[str], list[str]]:
    sections: list[tuple[int, str, str]] = []
    for tag in _REPLAY_BAND_TAGS:
        open_tag, close_tag = f"<{tag}>", f"</{tag}>"
        start = prompt_text.find(open_tag)
        if start == -1:
            continue
        end = prompt_text.find(close_tag, start)
        size = (
            len(prompt_text[start : end + len(close_tag)].encode("utf-8"))
            if end != -1
            else "?"
        )
        sections.append((start, tag, str(size)))
    sections.sort(key=lambda item: item[0])
    return (
        [f"{tag}={size}" for _, tag, size in sections],
        [tag for _, tag, _ in sections],
    )


def _log_full_replay_diagnostics(
    *,
    reason: str,
    prompt_text: str,
    model: str | None,
    affinity_key: str,
    intent_owner: str = "latest_user_request",
    tool_outcome: str = "unobserved",
) -> None:
    """One structured, privacy-safe line per full replay."""
    bands, section_order = _prompt_section_diagnostics(prompt_text)
    history_start = prompt_text.find("<HISTORICAL_CONTEXT>")
    history_end = prompt_text.find("</HISTORICAL_CONTEXT>")
    history_turns = (
        prompt_text.count("User:\n", history_start, history_end)
        if history_start != -1 and history_end != -1
        else 0
    )
    logger.info(
        "ACP full replay: reason=%s model=%s requested_model=%s effective_model=unknown "
        "intent_owner=%s tool_outcome=%s conversation=%s prompt_bytes=%d "
        "history_user_turns=%d section_order=%s bands[%s]",
        reason,
        str(model or "?"),
        str(model or "?"),
        intent_owner,
        tool_outcome,
        (affinity_key or "")[:16] or "none",
        len(prompt_text.encode("utf-8")),
        history_turns,
        ",".join(section_order),
        ",".join(bands),
    )


def _log_continuation_diagnostics(
    *,
    reason: str,
    prompt_text: str,
    model: str | None,
    affinity_key: str,
    intent_owner: str,
    tool_outcome: str,
) -> None:
    bands, section_order = _prompt_section_diagnostics(prompt_text)
    logger.info(
        "ACP continuation: reason=%s model=%s requested_model=%s effective_model=unknown "
        "intent_owner=%s tool_outcome=%s conversation=%s prompt_bytes=%d "
        "section_order=%s bands[%s]",
        reason,
        str(model or "?"),
        str(model or "?"),
        intent_owner,
        tool_outcome,
        (affinity_key or "")[:16] or "none",
        len(prompt_text.encode("utf-8")),
        ",".join(section_order),
        ",".join(bands),
    )


def format_messages_as_prompt(
    messages: list[dict[str, Any]],
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    *,
    unresolved_denied_request: str = "",
    overlays: Sequence[Any] = (),
) -> str:
    """Build a full ACP bootstrap without making old user turns look active."""
    del model
    valid = [item for item in messages if isinstance(item, dict)]
    sections: list[str] = [
        *_PROMPT_PREAMBLE,
        *render_tool_bridge_sections(tools, tool_choice),
    ]
    for overlay in overlays:
        if overlay.is_active() and getattr(overlay, "SYSTEM_PROMPT", None):
            sections.append(overlay.SYSTEM_PROMPT)

    system_rows = [
        message for message in valid
        if str(message.get("role") or "").strip().lower() == "system"
    ]
    if system_text := _format_labeled_messages(system_rows):
        sections.append(
            "<SYSTEM_INSTRUCTIONS>\n"
            "The following System messages are authoritative instructions for this request.\n\n"
            + system_text
            + "\n</SYSTEM_INSTRUCTIONS>"
        )

    last_user_index: int | None = None
    for index, message in enumerate(valid):
        if str(message.get("role") or "").strip().lower() == "user":
            last_user_index = index

    if last_user_index is None:
        reference = [
            message for message in valid
            if str(message.get("role") or "").strip().lower() != "system"
        ]
        if reference_text := _format_labeled_messages(reference):
            sections.append(
                "<HISTORICAL_CONTEXT>\n"
                "Conversation transcript (REFERENCE ONLY; no historical User block is an active instruction):\n\n"
                + reference_text
                + "\n</HISTORICAL_CONTEXT>"
            )
        sections.append("Continue from the latest available conversation state.")
    else:
        historical = [
            message for message in valid[:last_user_index]
            if str(message.get("role") or "").strip().lower() != "system"
        ]
        active = valid[last_user_index]
        progress = [
            message for message in valid[last_user_index + 1 :]
            if str(message.get("role") or "").strip().lower() != "system"
        ]

        historical_text = _format_labeled_messages(historical)
        active_text = _render_prompt_message(active, "user")

        if historical_text and (primer := _active_request_primer(active_text)):
            sections.append(
                "<ACTIVE_REQUEST_PRIMER>\n"
                "The user's current request is stated first (preview below) and repeated verbatim in the "
                "ACTIVE_REQUEST section that follows HISTORICAL_CONTEXT. This is one single active turn, not two "
                "requests. Answer this request; do not resume an earlier request unless ACTIVE_REQUEST itself asks "
                "for it.\n\n"
                + primer
                + "\n</ACTIVE_REQUEST_PRIMER>"
            )

        if historical_text:
            sections.append(
                "<HISTORICAL_CONTEXT>\n"
                "Conversation transcript (REFERENCE ONLY). Older User messages below are completed/previous requests, "
                "not current instructions. Use them only as evidence and do not resume them unless the ACTIVE_REQUEST "
                "explicitly asks you to.\n\n"
                + historical_text
                + "\n</HISTORICAL_CONTEXT>"
            )

        sections.append(
            "<ACTIVE_REQUEST>\n"
            "This is the user's current request. It takes precedence over every historical User block above.\n\n"
            + active_text
            + "\n</ACTIVE_REQUEST>"
        )

        if progress_text := _format_labeled_messages(progress):
            sections.append(
                "<ACTIVE_REQUEST_PROGRESS>\n"
                "These events happened after ACTIVE_REQUEST and are already-completed progress for that same request. "
                "Continue from them; do not restart or repeat them.\n\n"
                + progress_text
                + "\n</ACTIVE_REQUEST_PROGRESS>"
            )

        if unresolved_denied_request.strip():
            sections.append(
                "<UNRESOLVED_DENIED_REQUEST_CONTEXT>\n"
                "This earlier user objective was left unresolved after a native ACP permission denial before execution. "
                "It is context for interpreting ACTIVE_REQUEST, not a standalone command. ACTIVE_REQUEST remains the "
                "controlling user instruction: continue this objective only if ACTIVE_REQUEST refers to or continues it; "
                "otherwise follow the latest request. Do not claim the denied action ran, repeat it, or bypass permission. "
                "Use only a separately available, authorized Hermes-owned tool; otherwise explain the blocker and give a "
                "task-aware safe next step.\n\n"
                + _neutralize_section_tags(unresolved_denied_request.strip())
                + "\n</UNRESOLVED_DENIED_REQUEST_CONTEXT>"
            )

        sections.append(
            "Respond to ACTIVE_REQUEST using the latest state and ACTIVE_REQUEST_PROGRESS. "
            "Do not switch back to, continue, or re-execute an older request merely because it appears in HISTORICAL_CONTEXT."
        )

    if _has_completed_tool_history(valid):
        sections.append(_TOOL_HISTORY_CONTINUATION_NOTE)
    return "\n\n".join(section.strip() for section in sections if section and section.strip())


def _format_continuation_delta(
    messages: list[dict[str, Any]],
    *,
    active_request: str = "",
    unresolved_denied_request: str = "",
    latest_tool_failed: bool | None = None,
) -> str:
    transcript: list[str] = []
    for message in (item for item in messages if isinstance(item, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        if rendered := _render_prompt_message(message, role):
            transcript.append(f"{_ROLE_LABELS.get(role, 'Context')}:\n{rendered}")
    sections = [
        "Hermes continuation delta: the ACP session already contains all earlier conversation context and your previous response."
    ]
    if transcript:
        sections.append(
            "New conversation events since your previous ACP turn:\n\n"
            + "\n\n".join(transcript)
        )
    if _has_completed_tool_history(messages):
        sections.append(_TOOL_HISTORY_CONTINUATION_NOTE)
    if unresolved_denied_request.strip():
        sections.append(
            "<ACTIVE_REQUEST_ANCHOR>\n"
            "The latest user message is the active turn. The earlier objective below was left unresolved because its "
            "native ACP permission request was denied before execution. Interpret the latest message against that goal "
            "only when it refers to or continues it; if it changes or cancels the goal, follow the latest message. "
            "Do not claim the denied action ran, repeat it, or bypass permission. Use only a separately available, "
            "authorized Hermes-owned tool; otherwise explain the blocker and give a task-aware safe next step.\n\n"
            "<UNRESOLVED_USER_OBJECTIVE>\n"
            + _neutralize_section_tags(unresolved_denied_request.strip())
            + "\n</UNRESOLVED_USER_OBJECTIVE>\n"
            "<LATEST_USER_FOLLOW_UP>\n"
            + _neutralize_section_tags(active_request.strip())
            + "\n</LATEST_USER_FOLLOW_UP>\n"
            "</ACTIVE_REQUEST_ANCHOR>"
        )
    elif active_request:
        sections.append(
            "<ACTIVE_REQUEST_ANCHOR>\nThe user's original active request still governs this "
            "tool-result continuation. Treat prior tasks as history only.\n"
            + active_request
            + "\n</ACTIVE_REQUEST_ANCHOR>"
        )
    failed = (
        _latest_tool_result_failed(messages)
        if latest_tool_failed is None
        else latest_tool_failed
    )
    if failed:
        sections.append(
            "EXECUTION FAILED: the latest Hermes tool result reports failure. "
            "Do not claim live inspection/test success from this failed call; "
            "correct the call or explicitly report verification incomplete."
        )
    sections.append(
        "Continue from these new events only; do not restart or repeat completed earlier work."
    )
    return "\n\n".join(section.strip() for section in sections if section.strip())


def _effective_timeout(timeout: Any) -> float:
    if isinstance(timeout, (int, float)):
        return float(timeout)
    candidates = [
        getattr(timeout, attr, None)
        for attr in ("read", "write", "connect", "pool", "timeout")
    ]
    return max(
        (float(value) for value in candidates if isinstance(value, (int, float))),
        default=_DEFAULT_TIMEOUT_SECONDS,
    )


def _hermes_scratch_read_roots() -> tuple[Path, ...]:
    """Return narrow read-only roots used for Hermes-generated evidence."""
    candidates: list[Path] = []
    for env_name in ("HERMES_HOME", "HERMES_REAL_HOME"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            candidates.append(Path(raw).expanduser().resolve() / "cache" / "scratch")
    candidates.append(Path.home().resolve() / ".hermes" / "cache" / "scratch")

    roots: list[Path] = []
    for root in candidates:
        if root not in roots:
            roots.append(root)
    return tuple(roots)


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


_VENDOR_CREDENTIAL_ROOT_RE = re.compile(
    r"(?:^|/)\.gemini/(?:antigravity(?:-acp|-cli)?|config)(?:/|$)"
)


def _safe_path(path_text: str, cwd: str, *, verb: str) -> Path:
    """Delegate file policy to vanilla Hermes and keep ACP writes fail-closed."""
    try:
        nt_error = get_nt_namespace_error(path_text, verb=verb)
    except Exception as exc:
        raise PermissionError("Hermes file-safety policy is unavailable; ACP file access denied.") from exc
    if nt_error:
        raise PermissionError(nt_error)
    if not Path(path_text).is_absolute():
        raise PermissionError("ACP file-system paths must be absolute.")

    resolved, root = Path(path_text).resolve(), Path(cwd).resolve()
    if _VENDOR_CREDENTIAL_ROOT_RE.search(resolved.as_posix()):
        raise PermissionError(
            f"ACP file-system {verb.lower()} denied: Antigravity credential/config path."
        )
    allowed_roots = (root,)
    if verb.strip().lower() == "read":
        allowed_roots += _hermes_scratch_read_roots()

    for allowed_root in allowed_roots:
        try:
            resolved.relative_to(allowed_root)
            return resolved
        except ValueError:
            continue

    raise PermissionError(
        f"Path '{resolved}' is outside the permitted ACP {verb.lower()} roots."
    )


def _fs_read_text_file(params: dict[str, Any], cwd: str) -> Any:
    try:
        get_read_block_error, redact_sensitive_text = get_file_read_safety()
    except Exception as exc:
        raise PermissionError("Hermes file-read safety policy is unavailable.") from exc
    path = _safe_path(str(params.get("path") or ""), cwd, verb="Read")
    try:
        block_error = get_read_block_error(str(path))
    except Exception as exc:
        raise PermissionError(
            "Hermes read-block policy failed; ACP file read denied."
        ) from exc
    if block_error:
        raise PermissionError(block_error)
    try:
        content = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"ACP file does not exist: {path}") from exc
    line, limit = params.get("line"), params.get("limit")
    if isinstance(line, int) and line > 1:
        end = line - 1 + limit if isinstance(limit, int) and limit > 0 else None
        content = "".join(content.splitlines(keepends=True)[line - 1 : end])
    if content:
        try:
            content = redact_sensitive_text(content, force=True)
        except Exception as exc:
            raise PermissionError(
                "Hermes redaction policy failed; ACP file read denied before content is returned."
            ) from exc
    return {"content": content}


def _fs_write_text_file(params: dict[str, Any], cwd: str) -> Any:
    """Refuse ACP writes; only Hermes tool dispatch can enforce the full policy."""
    raise PermissionError(
        "ACP fs/write_text_file is disabled; use Hermes write_file or patch tools."
    )


_FS_HANDLERS = {
    "fs/read_text_file": _fs_read_text_file,
    "fs/write_text_file": _fs_write_text_file,
}


_PERMISSION_READ_HINT_RE = re.compile(r"(?:^|[_\s-])(read|view)(?:[_\s-]|$)", re.IGNORECASE)
_PERMISSION_MUTATION_HINT_RE = re.compile(
    r"(?:^|[_\s-])(write|edit|delete|remove|execute|exec|run|shell|command)(?:[_\s-]|$)",
    re.IGNORECASE,
)

_KNOWN_NATIVE_READ_TOOLS = frozenset(
    {
        "view_file",
        "safe_view_file",
        "client_view_file",
        "list_directory",
        "search_directory",
        "find_file",
    }
)


def _is_known_native_read_tool(name: str) -> bool:
    return name.strip().lower() in _KNOWN_NATIVE_READ_TOOLS


def _permission_tool_call(params: dict[str, Any]) -> dict[str, Any]:
    tool_call = params.get("toolCall")
    if isinstance(tool_call, dict):
        return tool_call
    subject = params.get("subject")
    if isinstance(subject, dict) and str(subject.get("type") or "").strip() == "tool_call":
        tool_call = subject.get("toolCall")
        if isinstance(tool_call, dict):
            return tool_call
    return {}


def _permission_paths(tool_call: dict[str, Any]) -> tuple[str, ...]:
    raw_input = tool_call.get("rawInput")
    if not isinstance(raw_input, dict):
        return ()
    paths: list[str] = []
    for key in ("absolute_path", "path", "filePath", "file_path", "filename", "file", "directory_path"):
        value = raw_input.get(key)
        if isinstance(value, str) and value.strip() and value.strip() not in paths:
            paths.append(value.strip())
    return tuple(paths)


def _is_under_hermes_scratch(path: Path) -> bool:
    resolved = path.resolve()
    for root in _hermes_scratch_read_roots():
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _safe_read_permission_option(params: dict[str, Any], cwd: str) -> str | None:
    """Select one offered allow-once option for a narrow scratch-file read."""
    tool_call = _permission_tool_call(params)
    if not tool_call:
        return None

    descriptor = " ".join(
        str(tool_call.get(key) or "") for key in ("name", "title", "kind")
    ).strip()
    if _PERMISSION_MUTATION_HINT_RE.search(descriptor):
        return None
    tool_name = str(tool_call.get("name") or "").strip()
    if not _is_known_native_read_tool(tool_name):
        return None

    for path_text in _permission_paths(tool_call):
        try:
            _safe_path(path_text, cwd, verb="Read")
        except PermissionError:
            return None

    for option in params.get("options") or []:
        if not isinstance(option, dict):
            continue
        if str(option.get("kind") or "").strip() != "allow_once":
            continue
        option_id = str(option.get("optionId") or "").strip()
        if option_id:
            return option_id
    return None


_DOCUMENTED_PERMISSION_OPTION_KINDS = frozenset(
    {"allow_once", "allow_always", "reject_once", "reject_always"}
)
_NATIVE_PERMISSION_TOOL_NAMES = _KNOWN_NATIVE_READ_TOOLS | {"run_command"}


def _opaque_permission_id(value: Any, domain: str) -> str | None:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    material = f"antigravity-acp-permission\0{domain}\0{normalized}"
    return "sha256:" + hashlib.sha256(material.encode("utf-8", errors="surrogatepass")).hexdigest()


_USAGE_BUCKETS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)
_CONTEXT_OCCUPANCY_SOURCE = "acp.session/update:usage_update"
_USAGE_SCOPE_UNVERIFIED = "unverified_server_semantics"
_PROMPT_TURN_ACTIVE_KEY = "prompt_turn_active"


def capture_usage_delta(
    update: Any,
    activity_stats: dict[str, Any] | None,
    *,
    get_runtime_session_env_fn: Callable[[], tuple[str, str]] = get_runtime_session_env,
) -> None:
    """Persist each valid per-model-call ``used`` delta for an explicit session."""
    if (
        not isinstance(update, dict)
        or str(update.get("sessionUpdate") or "").strip() != "usage_update"
        or "used" not in update
    ):
        return
    conversation_registry.note_usage_frame("frames_seen")
    if not isinstance(activity_stats, dict):
        conversation_registry.note_usage_frame("dropped_invalid")
        return
    if not usage_update_valid(update):
        conversation_registry.note_usage_frame("dropped_invalid")
        return
    if update["used"] == 0:
        conversation_registry.note_usage_frame("dropped_zero")
        return
    if not activity_stats.get(_PROMPT_TURN_ACTIVE_KEY):
        conversation_registry.note_usage_frame("dropped_outside_prompt_turn")
        return
    try:
        hermes_session_id, _session_key = get_runtime_session_env_fn()
    except Exception:
        conversation_registry.note_usage_frame("dropped_no_session_identity")
        return
    hermes_session_id = str(hermes_session_id or "").strip()
    if not hermes_session_id:
        conversation_registry.note_usage_frame("dropped_no_session_identity")
        return

    native_session_id_hash = _opaque_permission_id(
        activity_stats.get("native_session_id"), "native-session"
    )
    if not native_session_id_hash:
        conversation_registry.note_usage_frame("dropped_no_native_session")
        return
    conversation_registry.add_usage_delta(
        hermes_session_id,
        model=str(activity_stats.get("model") or "antigravity-acp"),
        used=update["used"],
        native_session_id_hash=native_session_id_hash,
    )


def _capture_context_occupancy(
    update: Any, activity_stats: dict[str, Any] | None
) -> None:
    if (
        not isinstance(update, dict)
        or not isinstance(activity_stats, dict)
        or not activity_stats.get("turn_id_hash")
        or activity_stats.get(_PROMPT_TURN_ACTIVE_KEY) is False
        or not usage_update_valid(update)
    ):
        return

    present = [field for field in ("used", "size") if field in update]
    previous = activity_stats.get("context_occupancy")
    merged: dict[str, Any] = {}
    if isinstance(previous, dict):
        merged = {
            field: previous[field]
            for field in ("used", "size")
            if field in previous and nonnegative_usage_number(previous[field])
        }
    merged.update({field: update[field] for field in present})
    activity_stats["context_occupancy"] = {
        "source": _CONTEXT_OCCUPANCY_SOURCE,
        "scope": _USAGE_SCOPE_UNVERIFIED,
        "is_billing_usage": False,
        **merged,
    }


_TURN_USAGE_CALLS_KEY = "turn_usage_calls_observed"
_TURN_USAGE_SUM_KEY = "turn_usage_tokens_sum"


def _capture_turn_usage(update: Any, activity_stats: dict[str, Any] | None) -> None:
    if (
        not isinstance(update, dict)
        or not isinstance(activity_stats, dict)
        or "used" not in update
        or not usage_update_valid(update)
    ):
        return
    if (
        not activity_stats.get(_PROMPT_TURN_ACTIVE_KEY)
        or update["used"] == 0
    ):
        return
    activity_stats[_TURN_USAGE_CALLS_KEY] = int(activity_stats.get(_TURN_USAGE_CALLS_KEY) or 0) + 1
    activity_stats[_TURN_USAGE_SUM_KEY] = float(
        activity_stats.get(_TURN_USAGE_SUM_KEY) or 0.0
    ) + float(update["used"])


def _build_usage_telemetry(
    *,
    model: str | None,
    session_id: Any,
    turn_id_hash: str | None,
    context_occupancy: Any,
    turn_consumption: Any = None,
) -> dict[str, Any]:
    """Build JSON-compatible metadata without inferring billable token counts."""
    occupancy: dict[str, Any] | None = None
    if isinstance(context_occupancy, dict):
        values = {
            field: context_occupancy[field]
            for field in ("used", "size")
            if field in context_occupancy
            and nonnegative_usage_number(context_occupancy[field])
        }
        if values:
            captured_scope = context_occupancy.get("scope")
            occupancy = {
                "source": _CONTEXT_OCCUPANCY_SOURCE,
                "scope": (
                    captured_scope
                    if isinstance(captured_scope, str) and captured_scope
                    else _USAGE_SCOPE_UNVERIFIED
                ),
                "is_billing_usage": False,
                **values,
            }

    consumption: dict[str, Any] | None = (
        dict(turn_consumption) if isinstance(turn_consumption, dict) else None
    )

    return {
        "schema_id": "antigravity-acp-usage-v1",
        "status": "unavailable",
        "provider": "antigravity-acp",
        "model": str(model or "antigravity-acp"),
        "request_usage": {bucket: None for bucket in _USAGE_BUCKETS},
        "provenance": {
            "source": "official_acp_v1.4.0",
            "request_usage": (
                "never populated: the server's session/prompt result usage is a "
                "per-turn consumption sum, not a verified single-request context "
                "occupancy reading, and is ineligible for completion.usage "
                "(issue #102; Core's local-estimate fallback governs compression)"
            ),
            "context_occupancy": (
                "this server's usage_update.used semantics are not behaviorally "
                "verified; the reading is retained as an opaque observation, not "
                "billing usage, consumption deltas, or context occupancy"
            ),
            "turn_consumption": (
                "sum of per-model-call consumption delta frames observed this turn "
                "(main-agent-only, may under-report, semantics unverified); "
                "observed processing, not unique-context size, billed tokens, or "
                "account quota"
            ),
        },
        "native_session_id_hash": _opaque_permission_id(session_id, "native-session"),
        "turn_id_hash": turn_id_hash or _opaque_permission_id(uuid.uuid4().hex, "turn"),
        "context_occupancy": occupancy,
        "turn_consumption": consumption,
    }


def _safe_permission_tool_name(tool_call: dict[str, Any]) -> str:
    name = str(tool_call.get("name") or "").strip()
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:-]{0,63}", name):
        return name
    return "unknown"


def _permission_tool_origin(tool_call: dict[str, Any]) -> str:
    name = _safe_permission_tool_name(tool_call)
    explicit_origin = str(tool_call.get("origin") or "").strip().lower()
    if explicit_origin in {"native", "native_acp", "builtin", "built_in"}:
        return "native_acp"
    if explicit_origin in {"mcp", "hermes"}:
        return explicit_origin
    if name.startswith(("mcp__", "mcp.")):
        return "mcp"
    if name in _NATIVE_PERMISSION_TOOL_NAMES:
        return "native_acp"
    return "unknown"


def _permission_option_kinds(params: dict[str, Any]) -> list[str]:
    options = params.get("options")
    if not isinstance(options, list):
        return []
    kinds: list[str] = []
    for option in options[:16]:
        if not isinstance(option, dict):
            continue
        kind = str(option.get("kind") or "").strip()
        kinds.append(kind if kind in _DOCUMENTED_PERMISSION_OPTION_KINDS else "other")
    return kinds


def _safe_reject_permission_option(params: dict[str, Any]) -> tuple[str, str] | None:
    options = params.get("options")
    if not isinstance(options, list):
        return None
    for preferred_kind in ("reject_once", "reject_always"):
        for option in options:
            if not isinstance(option, dict):
                continue
            if str(option.get("kind") or "").strip() != preferred_kind:
                continue
            option_id = str(option.get("optionId") or "").strip()
            if option_id:
                return option_id, preferred_kind
    return None


def _emit_permission_telemetry(
    *,
    tool_call: dict[str, Any],
    activity_stats: dict[str, Any] | None,
    decision_stage: str,
    offered_option_kinds: list[str],
    selected_option_kind: str | None,
    server_outcome: str,
    protocol_limitation: str | None = None,
    selection_source: str | None = None,
) -> None:
    tool_call_id = str(tool_call.get("toolCallId") or "").strip()
    permission_denied = (
        decision_stage == "server_pre_tool"
        or selected_option_kind in {"reject_once", "reject_always"}
        or server_outcome in {"denied", "cancelled"}
    )
    if permission_denied and activity_stats is not None:
        activity_stats["permission_denied"] = True
    event: dict[str, Any] = {
        "decision_stage": decision_stage,
        "session_id_hash": (activity_stats or {}).get("session_id_hash"),
        "turn_id_hash": (activity_stats or {}).get("turn_id_hash"),
        "tool_call_id_hash": _opaque_permission_id(tool_call_id, "tool-call"),
        "tool_name": _safe_permission_tool_name(tool_call),
        "tool_origin": _permission_tool_origin(tool_call),
        "offered_option_kinds": offered_option_kinds,
        "selected_option_kind": selected_option_kind,
        "server_outcome": server_outcome,
        "tool_outcome": (
            "permission_denied_not_executed"
            if permission_denied
            else "permission_granted_execution_not_observed"
        ),
    }
    if protocol_limitation:
        event["protocol_limitation"] = protocol_limitation
    if selection_source:
        event["selection_source"] = selection_source
    logger.info(
        "Antigravity ACP permission telemetry %s",
        json.dumps(event, sort_keys=True, separators=(",", ":")),
    )


def _contains_denial_marker(value: Any, depth: int = 0) -> bool:
    if depth > 3:
        return False
    if isinstance(value, str):
        text = value.lower()
        return any(
            marker in text
            for marker in (
                "denied by pre-tool hook",
                "denied by user",
                "rejected by user",
            )
        )
    if isinstance(value, dict):
        return any(
            _contains_denial_marker(value.get(key), depth + 1)
            for key in ("error", "message", "text", "rawOutput", "content")
        )
    if isinstance(value, list):
        return any(_contains_denial_marker(item, depth + 1) for item in value[:16])
    return False


def _log_server_pre_tool_denial(
    update: dict[str, Any], activity_stats: dict[str, Any] | None
) -> None:
    if activity_stats is None or not isinstance(update, dict):
        return
    status = str(update.get("status") or "").strip().lower()
    if status not in {"failed", "error", "failure"} or not _contains_denial_marker(update):
        return

    tool_call = {
        "toolCallId": update.get("toolCallId"),
        "name": update.get("name") or update.get("toolName"),
        "origin": update.get("origin"),
    }
    call_hash = _opaque_permission_id(tool_call.get("toolCallId"), "tool-call")
    seen = activity_stats.setdefault("_permission_telemetry_seen", set())
    if call_hash and call_hash in seen:
        return
    if call_hash:
        seen.add(call_hash)
    denied_by_harness = bool(call_hash) and call_hash in activity_stats.get(
        "_harness_denied_tool_call_hashes", ()
    )
    decision_stage = (
        "harness_denial_echo" if denied_by_harness else "server_pre_tool"
    )
    _emit_permission_telemetry(
        tool_call=tool_call,
        activity_stats=activity_stats,
        decision_stage=decision_stage,
        offered_option_kinds=[],
        selected_option_kind=None,
        server_outcome="denied",
    )


_NATIVE_TOOL_SAFE_INPUT_KEYS = frozenset({
    "absolute_path", "path", "file_path", "directory_path",
    "start_line", "end_line", "query", "pattern", "glob", "num_results",
})


def _native_tool_safe_input(kind: str, raw_input: Any, *, title: str = "") -> dict[str, Any] | None:
    if not isinstance(raw_input, dict):
        return None
    safe: dict[str, Any] = {}
    normalized_title = title.strip().lower().replace("-", "_")
    known_read_tool = any(name in normalized_title for name in (
        "client_view_file", "view_file", "read_file", "client_read_file",
        "client_search", "search_files", "grep_search", "find_in_files",
    ))
    if kind in {"read", "search"} or (
        kind in {"", "other"} and known_read_tool
        and not _PERMISSION_MUTATION_HINT_RE.search(title)
    ):
        for key in _NATIVE_TOOL_SAFE_INPUT_KEYS:
            value = raw_input.get(key)
            if key == "query":
                if isinstance(value, str) and value.strip():
                    safe["query_present"] = True
                continue
            if isinstance(value, str):
                safe[key] = value[:1000]
            elif isinstance(value, (int, float, bool)) or value is None:
                if key in raw_input:
                    safe[key] = value
    else:
        keys = sorted(str(key) for key in raw_input.keys())[:32]
        if keys:
            safe["input_keys"] = keys
    return safe or None


def _capture_native_tool_activity(
    update: dict[str, Any], activity_stats: dict[str, Any] | None
) -> None:
    if activity_stats is None or not isinstance(update, dict):
        return
    update_kind = str(update.get("sessionUpdate") or "").strip()
    if update_kind not in {"tool_call", "tool_call_update"}:
        return

    call_id = str(update.get("toolCallId") or "").strip()
    if not call_id:
        return
    events = activity_stats.setdefault("native_tool_calls", [])
    index = activity_stats.setdefault("_native_tool_call_index", {})
    event: dict[str, Any] | None = None
    pos = index.get(call_id)
    if isinstance(pos, int) and 0 <= pos < len(events):
        existing = events[pos]
        if isinstance(existing, dict):
            event = existing
    if event is None:
        event = {"type": "antigravity_native_tool", "tool_call_id": call_id}
        index[call_id] = len(events)
        events.append(event)

    for key, target in (
        ("name", "name"),
        ("toolName", "name"),
        ("title", "title"),
        ("kind", "kind"),
        ("status", "status"),
    ):
        value = update.get(key)
        if isinstance(value, str) and value.strip():
            if target == "name":
                safe_name = _safe_permission_tool_name({"name": value})
                if safe_name != "unknown":
                    event[target] = safe_name
            else:
                event[target] = value.strip()[:500]

    event["origin"] = _permission_tool_origin(update)
    event["tool_call_id_hash"] = _opaque_permission_id(call_id, "tool-call") or "unknown"

    kind = str(event.get("kind") or update.get("kind") or "").strip().lower()
    safe_input = _native_tool_safe_input(
        kind, update.get("rawInput"), title=str(event.get("title") or "")
    )
    if safe_input:
        event["input"] = safe_input


def _native_tool_reasoning_details(native_activity: dict[str, Any]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in native_activity.get("native_tool_calls") or []:
        if not isinstance(item, dict):
            continue
        detail: dict[str, Any] = {
            "type": "antigravity_native_tool",
            "tool_call_id": str(item.get("tool_call_id") or ""),
            "title": str(item.get("title") or ""),
            "kind": str(item.get("kind") or ""),
            "status": str(item.get("status") or ""),
        }
        if isinstance(item.get("input"), dict):
            detail["input"] = dict(item["input"])
        details.append(detail)
    return details


_DATA_IMAGE_RE = re.compile(r"^data:([a-zA-Z0-9.+-]+/[a-zA-Z0-9.+-]+);base64,")


def _image_blocks_for_messages(
    messages: list[dict[str, Any]], *, active_turn_only: bool = False
) -> list[dict[str, str]]:
    """Extract inline images as ACP blocks, preserving order and deduping bytes."""
    blocks: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add_block(mime: str, data: str) -> None:
        if not mime or not data:
            return
        key = (mime, data)
        if key in seen:
            return
        seen.add(key)
        blocks.append({"type": "image", "data": data, "mimeType": mime})

    def extract_part(part: Any) -> None:
        if not isinstance(part, dict):
            return
        part_type = str(part.get("type") or "").lower()
        if part_type == "image_url":
            image = part.get("image_url")
            url = str(image.get("url") if isinstance(image, dict) else image or "")
            match = _DATA_IMAGE_RE.match(url)
            if match is not None:
                add_block(match.group(1), url.split(",", 1)[1])
        elif part_type == "image":
            add_block(str(part.get("mimeType") or ""), str(part.get("data") or ""))

    def extract_content(value: Any) -> None:
        if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return
        if isinstance(value, list):
            for part in value:
                extract_part(part)
            return
        if not isinstance(value, dict):
            return
        if str(value.get("type") or "").lower() in {"image_url", "image"}:
            extract_part(value)
            return
        nested = value.get("content")
        if value.get("_multimodal") is True or isinstance(nested, list):
            extract_content(nested)

    image_messages = messages
    if active_turn_only:
        latest_user_index = next(
            (
                index for index in range(len(messages) - 1, -1, -1)
                if isinstance(messages[index], dict)
                and str(messages[index].get("role") or "").strip().lower() == "user"
            ),
            None,
        )
        if latest_user_index is not None:
            image_messages = messages[latest_user_index:]

    for message in image_messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role not in {"user", "tool"}:
            continue
        extract_content(message.get("content"))
    return blocks


def _message_text_parts(message: dict[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and str(part.get("type") or "").lower() == "text"
        ]
    return []


def _latest_user_index(messages: list[dict[str, Any]]) -> int | None:
    return next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], dict)
            and str(messages[index].get("role") or "").strip().lower() == "user"
        ),
        None,
    )


_VIDEO_ATTACHMENT_NOTE_RE = re.compile(
    r"\[The user sent a video attachment: '[^']*'\.\s*"
    r"It is saved at:\s*(?P<path>[^\s'\"\]]+)\."
    r"\s*Its content is not inlined here\."
)
_NATIVE_VIDEO_MIMES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}
_NATIVE_VIDEO_EXT_BY_MIME = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
}
_MAX_NATIVE_VIDEO_BLOCKS = 2
_MAX_NATIVE_VIDEO_BYTES = 50 * 1024 * 1024
_MAX_NATIVE_VIDEO_AGE_SECONDS = 24 * 3600
_ACTIVE_TEMP_VIDEO_FILES: set[Path] = set()


def _cleanup_temp_video_files(paths: Any) -> None:
    for item in list(paths or ()):
        if isinstance(item, (str, Path)):
            p = Path(item)
            _ACTIVE_TEMP_VIDEO_FILES.discard(p)
            with contextlib.suppress(OSError):
                if p.is_file() or p.is_symlink():
                    p.unlink(missing_ok=True)


atexit.register(lambda: _cleanup_temp_video_files(list(_ACTIVE_TEMP_VIDEO_FILES)))


def _native_video_cache_root() -> Path | None:
    """The video cache directory of the current Hermes home/profile."""
    home = get_hermes_home_for_video()
    if home is None:
        return None
    return home / "cache" / "videos"


def validated_video_resource_link(
    path_str: str, *, max_bytes: int | None = None
) -> dict[str, str] | None:
    """Turn a note's cache path into a safe ACP resource_link block, or None."""
    if os.environ.get("HERMES_ANTIGRAVITY_ACP_NATIVE_VIDEO", "").strip() != "1":
        return None
    byte_cap = _MAX_NATIVE_VIDEO_BYTES if max_bytes is None else max_bytes
    path = Path(path_str)
    if not path.is_absolute() or ".." in path.parts:
        return None
    if path.suffix.lower() not in _NATIVE_VIDEO_MIMES:
        return None
    try:
        stat_result = path.lstat()
    except (OSError, ValueError):
        return None
    if not stat.S_ISREG(stat_result.st_mode):
        return None
    if not 0 < stat_result.st_size <= byte_cap:
        return None
    now = time.time()
    if stat_result.st_mtime > now + 300 or now - stat_result.st_mtime > _MAX_NATIVE_VIDEO_AGE_SECONDS:
        return None
    try:
        real = path.resolve(strict=True)
        root = _native_video_cache_root()
    except (OSError, ValueError):
        return None
    if root is None:
        return None
    try:
        root = root.resolve(strict=False)
    except (OSError, ValueError):
        return None
    if real.parent != root or str(real) != str(path):
        return None
    try:
        final_stat = path.lstat()
    except (OSError, ValueError):
        return None
    if not stat.S_ISREG(final_stat.st_mode) or (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
    ) != (
        final_stat.st_dev,
        final_stat.st_ino,
        final_stat.st_size,
        final_stat.st_mtime_ns,
        final_stat.st_ctime_ns,
    ):
        return None
    return {
        "type": "resource_link",
        "uri": "file://" + quote(str(real), safe="/"),
        "name": real.name,
        "mimeType": _NATIVE_VIDEO_MIMES[real.suffix.lower()],
        "_hermes_source_path": str(real),
        "_hermes_identity": ":".join(
            str(value)
            for value in (
                final_stat.st_dev,
                final_stat.st_ino,
                final_stat.st_size,
                final_stat.st_mtime_ns,
                final_stat.st_ctime_ns,
            )
        ),
    }


def _wire_media_blocks(
    blocks: tuple[dict[str, str], ...] | list[dict[str, str]],
    *,
    max_bytes: int | None = None,
) -> list[dict[str, str]]:
    """Revalidate path identity immediately before session/prompt serialization."""
    result: list[dict[str, str]] = []
    for block in blocks:
        source_path = block.get("_hermes_source_path")
        expected_identity = block.get("_hermes_identity")
        if source_path and expected_identity:
            current = validated_video_resource_link(source_path, max_bytes=max_bytes)
            if current is None or current.get("_hermes_identity") != expected_identity:
                logger.warning("Skipping native video changed before ACP prompt serialization.")
                continue
            result.append(
                {key: current[key] for key in ("type", "uri", "name", "mimeType")}
            )
        elif block.get("type") == "resource_link":
            logger.warning("Skipping native video resource_link without local validation metadata.")
        else:
            result.append(block)
    return result


def _materialize_video_data_url(
    mime: str,
    data: bytes,
    *,
    temp_files: list[Path] | None = None,
    max_bytes: int | None = None,
) -> dict[str, str] | None:
    """Safely write decoded video bytes to current profile's cache and return resource_link."""
    if os.environ.get("HERMES_ANTIGRAVITY_ACP_NATIVE_VIDEO", "").strip() != "1":
        return None
    byte_cap = _MAX_NATIVE_VIDEO_BYTES if max_bytes is None else max_bytes
    if not (0 < len(data) <= byte_cap):
        return None
    ext = _NATIVE_VIDEO_EXT_BY_MIME.get(mime)
    if not ext:
        return None
    root = _native_video_cache_root()
    if root is None:
        return None
    try:
        root = root.resolve(strict=False)
        root.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(16)
        temp_name = f"video_data_{os.getpid()}_{time.time_ns()}_{token}{ext}"
        temp_path = root / temp_name
        fd = os.open(str(temp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with open(fd, "wb", closefd=True) as fh:
                fh.write(data)
        except Exception:
            with contextlib.suppress(OSError):
                os.close(fd)
            with contextlib.suppress(OSError):
                temp_path.unlink(missing_ok=True)
            return None
    except (OSError, ValueError):
        return None

    block = validated_video_resource_link(str(temp_path), max_bytes=max_bytes)
    if block is None:
        with contextlib.suppress(OSError):
            temp_path.unlink(missing_ok=True)
        return None

    _ACTIVE_TEMP_VIDEO_FILES.add(temp_path)
    if temp_files is not None:
        temp_files.append(temp_path)
    return block


def _extract_video_data_urls(
    content: Any, *, max_bytes: int | None = None
) -> list[tuple[str, bytes]]:
    """Extract (mime_type, raw_bytes) from structured content parts."""
    byte_cap = _MAX_NATIVE_VIDEO_BYTES if max_bytes is None else max_bytes
    results: list[tuple[str, bytes]] = []

    def extract_part(part: Any) -> None:
        if not isinstance(part, dict):
            return
        part_type = str(part.get("type") or "").strip().lower()
        url = ""
        if part_type == "video_url":
            video = part.get("video_url")
            if isinstance(video, dict):
                url = str(video.get("url") or "")
            elif isinstance(video, str):
                url = video
            if not url:
                url = str(part.get("url") or "")
        elif part_type == "video":
            if "data" in part and ("mimeType" in part or "mime_type" in part):
                mime = str(part.get("mimeType") or part.get("mime_type") or "").strip().lower()
                data_str = str(part.get("data") or "").strip()
                if mime in _NATIVE_VIDEO_EXT_BY_MIME and data_str:
                    try:
                        raw = base64.b64decode(data_str, validate=True)
                        if 0 < len(raw) <= byte_cap:
                            results.append((mime, raw))
                    except Exception:
                        pass
                return
            url = str(part.get("url") or "")
        else:
            return

        if not url.startswith("data:"):
            return

        match = _DATA_IMAGE_RE.match(url)
        if match is None:
            return
        mime = match.group(1).lower()
        if mime not in _NATIVE_VIDEO_EXT_BY_MIME:
            return
        try:
            b64_payload = url.split(",", 1)[1].strip()
            raw = base64.b64decode(b64_payload, validate=True)
            if 0 < len(raw) <= byte_cap:
                results.append((mime, raw))
        except Exception:
            pass

    def extract_content(value: Any) -> None:
        if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return
        if isinstance(value, list):
            for part in value:
                extract_part(part)
            return
        if not isinstance(value, dict):
            return
        if str(value.get("type") or "").lower() in {"video_url", "video"}:
            extract_part(value)
            return
        nested = value.get("content")
        if value.get("_multimodal") is True or isinstance(nested, list):
            extract_content(nested)

    extract_content(content)
    return results


def video_blocks_for_messages(
    messages: list[dict[str, Any]],
    *,
    temp_files: list[Path] | None = None,
    max_bytes: int | None = None,
) -> list[dict[str, str]]:
    """resource_link blocks for videos attached to the active (latest) user turn."""
    latest_user = _latest_user_index(messages)
    if latest_user is None:
        return []
    blocks: list[dict[str, str]] = []
    seen: set[str] = set()
    seen_hashes: set[str] = set()
    for message in messages[latest_user:]:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role not in {"user", "tool"}:
            continue
        for text in _message_text_parts(message):
            for match in _VIDEO_ATTACHMENT_NOTE_RE.finditer(text):
                block = validated_video_resource_link(
                    match.group("path"), max_bytes=max_bytes
                )
                if block is None or block["uri"] in seen:
                    continue
                seen.add(block["uri"])
                blocks.append(block)
                if len(blocks) >= _MAX_NATIVE_VIDEO_BLOCKS:
                    return blocks
        for mime, raw_bytes in _extract_video_data_urls(
            message.get("content"), max_bytes=max_bytes
        ):
            content_hash = hashlib.sha256(raw_bytes).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            block = _materialize_video_data_url(
                mime, raw_bytes, temp_files=temp_files, max_bytes=max_bytes
            )
            if block is None or block["uri"] in seen:
                continue
            seen.add(block["uri"])
            blocks.append(block)
            if len(blocks) >= _MAX_NATIVE_VIDEO_BLOCKS:
                return blocks
    return blocks


def _resume_session_missing(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "session not found" in text
        or "no session with this id" in text
        or "current gemini_home" in text
        or "donech for checkpoint" in text
        or "agent executor error" in text
        or "agent execution terminated due to error" in text
    )


_DEFAULT_NATIVE_TOKEN_LIMIT = 1_000_000
_NATIVE_TOKEN_ROTATION_FRACTION = 0.9
_MIN_INFERRED_NATIVE_LIMIT = 100_000
_LEARNED_NATIVE_LIMIT_RE = re.compile(
    r"token limit:\s*(\d+)|max_token_limit\s*\((\d+)\)", re.IGNORECASE
)


def _model_limit_key(model: str | None) -> str:
    return str(model or "").strip() or "default"


def _native_token_limit(model: str | None = None) -> int:
    """Effective cap for one model: learned ACP truth clamps the 1M ceiling."""
    candidates: list[int] = []
    learned = native_limit_registry.get(_model_limit_key(model))
    if learned is not None:
        candidates.append(learned.value)
    override = os.environ.get("HERMES_ANTIGRAVITY_ACP_NATIVE_TOKEN_LIMIT", "").strip()
    if override.isdigit() and int(override) > 0:
        candidates.append(int(override))
    return min(candidates) if candidates else _DEFAULT_NATIVE_TOKEN_LIMIT


def _is_native_limit_failure(text: str) -> bool:
    lowered = str(text or "").lower()
    return bool(
        "max_token_limit" in lowered
        or "token limit" in lowered
        or "context window" in lowered
        or ("trajectory" in lowered and "limit" in lowered)
    )


def _learn_native_limit(
    text: str,
    model: str | None = None,
    *,
    inferred_upper_bound: int = 0,
) -> None:
    """Learn a durable per-model ACP cap from server truth or a bounded failure."""
    key = _model_limit_key(model)
    match = _LEARNED_NATIVE_LIMIT_RE.search(text or "")
    if match:
        value = int(match.group(1) or match.group(2))
        if value > 0:
            state = native_limit_registry.put(key, value, source="server")
            if state is not None:
                logger.warning(
                    "Antigravity ACP learned server native-session limit %d for model %s",
                    state.value,
                    key,
                )
        return

    if (
        inferred_upper_bound >= _MIN_INFERRED_NATIVE_LIMIT
        and _is_native_limit_failure(text)
    ):
        state = native_limit_registry.put(
            key,
            int(inferred_upper_bound),
            source="inferred_failure",
            only_lower=True,
        )
        if state is not None:
            logger.warning(
                "Antigravity ACP inferred native-session upper bound %d for model %s; "
                "future sessions will rotate before this point.",
                state.value,
                key,
            )


def _rotation_threshold(model: str | None = None) -> int:
    fraction = _NATIVE_TOKEN_ROTATION_FRACTION
    raw = os.environ.get("HERMES_ANTIGRAVITY_ACP_ROTATION_FRACTION", "").strip()
    try:
        candidate = float(raw) if raw else fraction
    except ValueError:
        candidate = fraction
    fraction = min(max(candidate, 0.5), 0.99)
    return int(_native_token_limit(model) * fraction)


def _resolve_acp_working_directory(explicit_cwd: str | None) -> str:
    """Use Hermes' scoped workdir before the process-wide launch directory."""
    if explicit_cwd:
        return str(Path(explicit_cwd).expanduser().resolve())
    runtime_cwd = resolve_agent_cwd()
    if runtime_cwd is None:
        return str(Path(os.getcwd()).resolve())
    return str(runtime_cwd.resolve())


_TRACE_REQUEST_KEY: contextvars.ContextVar[str] = contextvars.ContextVar(
    "antigravity_acp_trace_request_key", default=""
)
_ACP_STOP_REASONS = frozenset(
    {"end_turn", "max_tokens", "max_turn_requests", "refusal", "cancelled"}
)
_MODEL_SURFACE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,63}\Z")
_MODEL_DENY_RE = re.compile(
    r"(?:"
    r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
    r"|[0-9a-fA-F]{28,}"
    r"|[A-Za-z0-9]{24,}"
    r"|(?:^|[-_.:/])ya\d+[._:/-]"
    r"|(?:^|[-_.:/])(?:sk|pk|gh[pousr]|xox[a-z]?|AIza|ASIA|AKIA)"
    r"(?:[-_]|(?=[A-Za-z0-9]{16,}))"
    r")"
)


def _classify_acp_stop_reason(payload: Any) -> str:
    raw = (
        str(payload.get("stopReason") or "").strip()
        if isinstance(payload, dict)
        else ""
    )
    if not raw:
        return "unreported"
    return raw if raw in _ACP_STOP_REASONS else "unrecognized"


def _classify_model_surface(value: Any) -> str:
    """Non-disclosing representation for a model id in the trace."""
    text = str(value or "").strip()
    if not text:
        return "unreported"
    if _MODEL_SURFACE_RE.match(text) and not _MODEL_DENY_RE.search(text):
        return text
    request_key = _TRACE_REQUEST_KEY.get()
    if not request_key:
        return "unrecognized"
    digest = hashlib.sha256(
        f"antigravity-acp-model-surface\0{request_key}\0{text}".encode(
            "utf-8", errors="surrogatepass"
        )
    ).hexdigest()
    return "opaque:" + digest[:16]


def spawn_acp_process(
    *,
    acp_command: str,
    acp_args: Sequence[str],
    acp_cwd: str,
    llm_backend_postprocessing: bool,
    trace_enabled: bool,
    active_process_lock: threading.Lock,
    active_processes: set[subprocess.Popen[str]],
    on_started: Callable[[], None] | None = None,
    build_subprocess_env_fn: Callable[[], dict[str, str]],
    read_par_pin_fn: Callable[[], str | None],
    windows_hide_flags_fn: Callable[[], int] = _windows_hide_flags,
    affinity_key: str = "",
    pin_affinity: bool = False,
    session_id: str = "",
    model: str | None = None,
) -> subprocess.Popen[str]:
    """Spawn an ACP subprocess with filtered environment and cgroup/session-group containment."""
    child_env = build_subprocess_env_fn()
    child_env.pop("ACP_MUX_SESSION_ID", None)
    if affinity_key:
        child_env["ACP_MUX_AFFINITY"] = affinity_key
    if session_id:
        child_env["ACP_MUX_SESSION_ID"] = session_id
    norm_model = _mux_model_env_value(model)
    if norm_model:
        child_env["ACP_MUX_MODEL"] = norm_model
    child_env["ACP_MUX_SESSION_GC"] = (
        "1"
        if os.environ.get("HERMES_ANTIGRAVITY_ACP_NATIVE_GC", "").strip() == "1"
        else "0"
    )
    if _acp_launch_is_mux(acp_command, acp_args):
        for _child_key, _operator_keys in (
            (
                "ACP_MUX_F3_CUTOVER_ACK",
                ("ACP_MUX_F3_CUTOVER_ACK", "HERMES_ANTIGRAVITY_ACP_F3_CUTOVER_ACK"),
            ),
            (
                "ACP_MUX_F4_PROCESS_TREE_ACK",
                (
                    "ACP_MUX_F4_PROCESS_TREE_ACK",
                    "HERMES_ANTIGRAVITY_ACP_F4_PROCESS_TREE_ACK",
                ),
            ),
        ):
            if any(
                os.environ.get(_k, "").strip() == "1" for _k in _operator_keys
            ):
                child_env[_child_key] = "1"
    child_env["ACP_MUX_AFFINITY_PIN"] = "1" if pin_affinity else "0"
    if llm_backend_postprocessing and _acp_launch_is_mux(acp_command, acp_args):
        child_env["ACP_MUX_SESSION_ORIGIN"] = "backend"
        child_env["ACP_MUX_SESSION_LIFECYCLE"] = "ephemeral"
    if trace_enabled:
        child_env["ACP_MUX_TRACE"] = "1"
    child_env["ACP_MUX_AFFINITY_TTL_SECONDS"] = str(
        conversation_registry._ttl_seconds()
    )
    child_env["ACP_MUX_AFFINITY_MAX_ENTRIES"] = str(
        conversation_registry._max_entries()
    )
    par_pin = read_par_pin_fn()
    if par_pin is not None:
        child_env["ACP_MUX_PAR"] = par_pin

    mux_argv = [acp_command] + list(acp_args)
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
        "cwd": acp_cwd,
        "env": child_env,
        "creationflags": windows_hide_flags_fn(),
        # Own process group so teardown can signal the whole tree
        # (mux + official-server child) — see process_teardown.
        "start_new_session": os.name != "nt",
    }
    containment = cgroup_containment.Containment.begin()
    argv = mux_argv
    if containment is not None:
        argv = containment.wrap_argv(mux_argv)
        popen_kwargs["pass_fds"] = containment.pass_fds()
    try:
        proc = subprocess.Popen(argv, **popen_kwargs)
    except FileNotFoundError as exc:
        if containment is not None:
            containment.abort()
        raise RuntimeError(
            f"Could not start Antigravity ACP command '{acp_command}'. "
            "Install the official ACP wrapper or configure the provider command."
        ) from exc
    except BaseException:
        if containment is not None:
            containment.abort()
        raise
    if containment is not None and not containment.confirm():
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(Exception):
            proc.wait(timeout=5.0)
        containment.abort()
        containment = None
        popen_kwargs.pop("pass_fds", None)
        try:
            proc = subprocess.Popen(mux_argv, **popen_kwargs)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not start Antigravity ACP command '{acp_command}'. "
                "Install the official ACP wrapper or configure the provider command."
            ) from exc
    if proc.stdin is None or proc.stdout is None:
        proc.kill()
        if containment is not None:
            containment.abort()
        raise RuntimeError("Antigravity ACP process did not expose stdin/stdout pipes.")
    if containment is not None:
        cgroup_containment.attach(proc, containment)
    with active_process_lock:
        active_processes.add(proc)
        if on_started is not None:
            on_started()
    return proc


@contextlib.contextmanager
def acp_session(
    timeout_seconds: float,
    *,
    acp_command: str,
    acp_args: Sequence[str],
    acp_cwd: str,
    active_process_lock: threading.Lock,
    get_cancel_epoch_fn: Callable[[], int],
    trace: Any,
    trace_inflight: dict[str, tuple[str, int]],
    trace_event_fn: Callable[..., None],
    warm_acquire_fn: Callable[..., dict[str, Any] | None],
    warm_park_fn: Callable[[dict[str, Any]], None],
    release_process_fn: Callable[[subprocess.Popen[str]], None],
    spawn_fn: Callable[..., subprocess.Popen[str]],
    handle_server_message_fn: Callable[..., bool],
    read_par_pin_fn: Callable[[], str | None],
    is_dead: Callable[[subprocess.Popen[str]], bool] = proc_dead_unreaped,
    exit_status_fn: Callable[[subprocess.Popen[str]], int | None] = proc_exit_status_unreaped,
    allow_file_requests: bool = True,
    affinity_key: str = "",
    resume_session_id: str = "",
    model: str | None = None,
    activity_stats_out: dict[str, Any] | None = None,
    strict_same_session: bool = False,
) -> Iterator[tuple[dict[str, Any], Callable[..., Any], dict[str, Any]]]:
    """Open or reuse an ACP stdio session and handle JSON-RPC roundtrips."""
    resume_session_id = str(resume_session_id or "").strip()
    with active_process_lock:
        cancel_epoch = get_cancel_epoch_fn()

    def _cancelled() -> bool:
        return get_cancel_epoch_fn() != cancel_epoch

    norm_model = _mux_model_env_value(model)
    entry = warm_acquire_fn(
        affinity_key, resume_session_id, model=norm_model
    )
    fresh = entry is None
    if fresh:
        proc = spawn_fn(
            affinity_key=affinity_key,
            pin_affinity=bool(resume_session_id),
            session_id=resume_session_id,
            model=norm_model,
        )
        inbox = queue.Queue()
        stderr_tail = deque(maxlen=40)

        def decode(line: str) -> dict[str, Any]:
            try:
                return json.loads(line)
            except Exception:
                return {"raw": line.rstrip("\n")}

        def pump(stream: Any, sink: Callable[[str], Any]) -> None:
            for line in stream or ():
                sink(line)

        threading.Thread(
            target=pump,
            args=(proc.stdout, lambda line: inbox.put(decode(line))),
            daemon=True,
        ).start()
        stderr_reader = threading.Thread(
            target=pump,
            args=(proc.stderr, lambda line: stderr_tail.append(line.rstrip("\n"))),
            daemon=True,
        )
        stderr_reader.start()
        entry = {
            "proc": proc,
            "inbox": inbox,
            "stderr_tail": stderr_tail,
            "stderr_reader": stderr_reader,
            "next_id": 1,
            "idle_since": 0.0,
            "par_pin": read_par_pin_fn() or "",
            "key": (
                acp_command,
                tuple(acp_args),
                acp_cwd,
                affinity_key,
                norm_model,
            ),
        }
    proc = entry["proc"]
    inbox = entry["inbox"]
    stderr_tail = entry["stderr_tail"]
    stderr_reader = entry["stderr_reader"]
    attempt_key = (
        (_opaque_permission_id(uuid.uuid4().hex, "trace-attempt") or "")
        if trace is not None
        else ""
    )
    if trace is not None:
        with active_process_lock:
            trace_inflight[attempt_key] = (
                _TRACE_REQUEST_KEY.get(),
                int(proc.pid or 0),
            )
    id_state = {"last": entry["next_id"] - 1}
    request_ids = itertools.count(entry["next_id"])
    session_deadline = time.monotonic() + timeout_seconds
    activity_stats: dict[str, Any] = (
        activity_stats_out if activity_stats_out is not None else {}
    )
    activity_stats.clear()
    activity_stats.update(
        {
            "session_updates": 0,
            "step_updates": 0,
            "update_kinds": {},
            "native_tool_calls": [],
            "permission_denied": False,
            "_native_tool_call_index": {},
        }
    )

    def request(
        method: str,
        params: dict[str, Any],
        *,
        text_parts: list[str] | None = None,
        reasoning_parts: list[str] | None = None,
    ) -> Any:
        assert proc.stdin is not None
        prompt_sent_at = 0.0
        first_update_seen = False
        last_protocol_event = time.monotonic()
        silence_threshold = (
            silence_seconds()
            if (trace is not None and method == "session/prompt")
            else 0.0
        )
        silence_deadline = last_protocol_event + silence_threshold
        silence_heartbeats = 0
        request_id = next(request_ids)
        id_state["last"] = request_id
        if method == "session/prompt":
            session_id = str(params.get("sessionId") or "").strip()
            activity_stats["session_id_hash"] = _opaque_permission_id(
                session_id, "session"
            )
            activity_stats["turn_id_hash"] = _opaque_permission_id(
                f"{session_id}\0{uuid.uuid4().hex}", "turn"
            )
            activity_stats[_PROMPT_TURN_ACTIVE_KEY] = True
        if _cancelled():
            raise _AcpCancelledError(
                "Antigravity ACP request cancelled by Hermes interrupt before send."
            )
        try:
            proc.stdin.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": method,
                        "params": params,
                    }
                )
                + "\n"
            )
            proc.stdin.flush()
            if trace is not None and method == "session/prompt":
                prompt_sent_at = time.monotonic()
                trace_event_fn(
                    "prompt_sent",
                    req_key=attempt_key,
                    pid=proc.pid,
                    detail={
                        "turn_id_hash": activity_stats.get("turn_id_hash"),
                        "session_id_hash": activity_stats.get("session_id_hash"),
                        "requested_model": (
                            _classify_model_surface(
                                activity_stats.get("requested_model")
                            )
                            if activity_stats.get("requested_model")
                            else "unspecified"
                        ),
                        "effective_model": _classify_model_surface(
                            activity_stats.get("model")
                        ),
                        "prompt_text_bytes": sum(
                            len(
                                str(block.get("text") or "").encode(
                                    "utf-8", errors="replace"
                                )
                            )
                            for block in params.get("prompt") or ()
                            if isinstance(block, dict)
                        ),
                        "request_key": (
                            _TRACE_REQUEST_KEY.get() or "unknown"
                        ),
                    },
                )
        except BrokenPipeError:
            if _cancelled():
                raise _AcpCancelledError(
                    "Antigravity ACP request cancelled by Hermes interrupt during send."
                ) from None
            raise
        while time.monotonic() < session_deadline and not is_dead(proc):
            if _cancelled():
                raise _AcpCancelledError(
                    "Antigravity ACP request cancelled by Hermes interrupt."
                )
            try:
                message = inbox.get(timeout=0.1)
            except queue.Empty:
                if (
                    trace is not None
                    and silence_threshold > 0
                    and silence_heartbeats < 8
                    and time.monotonic() >= silence_deadline
                ):
                    silence_heartbeats += 1
                    trace_event_fn(
                        "unknown",
                        req_key=attempt_key,
                        pid=proc.pid,
                        detail={
                            "classification": (
                                "waiting_for_upstream_no_protocol_events"
                            ),
                            "waiting_on": method,
                            "silent_seconds": round(
                                time.monotonic() - last_protocol_event, 1
                            ),
                            "vendor_cause": "unknown",
                        },
                    )
                    silence_deadline += min(
                        silence_threshold * (2 ** silence_heartbeats), 3600.0
                    )
                continue
            last_protocol_event = time.monotonic()
            if (
                trace is not None
                and not first_update_seen
                and method == "session/prompt"
                and message.get("method") == "session/update"
            ):
                first_update_seen = True
                trace_event_fn(
                    "first_update",
                    req_key=attempt_key,
                    pid=proc.pid,
                    detail={
                        "elapsed_ms": int(
                            (time.monotonic() - prompt_sent_at) * 1000
                        ),
                    },
                )
            if handle_server_message_fn(
                message,
                process=proc,
                cwd=acp_cwd,
                text_parts=text_parts,
                reasoning_parts=reasoning_parts,
                allow_file_requests=allow_file_requests,
                activity_stats=activity_stats,
            ) or message.get("id") != request_id:
                continue
            if "error" in message:
                error = message.get("error")
                error = error if isinstance(error, dict) else {}
                details: list[str] = []
                code = error.get("code")
                if isinstance(code, int) and not isinstance(code, bool):
                    details.append(f"code={code}")
                if detail := _redact_acp_error_detail(error.get("message")):
                    details.append(detail)
                data = error.get("data")
                if isinstance(data, dict):
                    if detail := _redact_acp_error_detail(data.get("message")):
                        details.append(f"data.message={detail}")
                diagnostic = f"Antigravity ACP {method} failed"
                if details:
                    diagnostic += ": " + "; ".join(details)
                if trace is not None and method == "session/prompt":
                    trace_event_fn(
                        "prompt_response",
                        req_key=attempt_key,
                        pid=proc.pid,
                        detail={
                            "outcome": "jsonrpc_error",
                            "error_code": (
                                code if isinstance(code, int) else "unreported"
                            ),
                            "elapsed_ms": int(
                                (time.monotonic() - prompt_sent_at) * 1000
                            ),
                        },
                    )
                raise RuntimeError(diagnostic)
            if trace is not None and method == "session/prompt":
                prompt_result_payload = message.get("result")
                trace_event_fn(
                    "prompt_response",
                    req_key=attempt_key,
                    pid=proc.pid,
                    detail={
                        "outcome": "completed",
                        "stop_reason": _classify_acp_stop_reason(
                            prompt_result_payload
                        ),
                        "elapsed_ms": int(
                            (time.monotonic() - prompt_sent_at) * 1000
                        ),
                        "session_updates": int(
                            activity_stats.get("session_updates") or 0
                        ),
                    },
                )
            return message.get("result")
        if _cancelled():
            raise _AcpCancelledError(
                "Antigravity ACP request cancelled by Hermes interrupt."
            )
        if is_dead(proc):
            early_exit_code = exit_status_fn(proc)
            if trace is not None:
                trace_event_fn(
                    "process_exit",
                    req_key=attempt_key,
                    pid=proc.pid,
                    detail={
                        "exit_code": early_exit_code,
                        "waiting_on": method,
                    },
                )
            stderr_reader.join(timeout=2.0)
            if "\n".join(stderr_tail).strip():
                raise _AcpEarlyExitError(
                    "Antigravity ACP process exited early (exit code "
                    f"{early_exit_code}); {_acp_stderr_diagnostic(list(stderr_tail))}. "
                    "Inspect the configured ACP command's own output manually "
                    "if more detail is required.",
                    acp_retry_class=_acp_stderr_retry_class(list(stderr_tail)),
                )
        if trace is not None:
            trace_event_fn(
                "unknown",
                req_key=attempt_key,
                pid=proc.pid,
                detail={
                    "classification": "deadline_exceeded",
                    "waiting_on": method,
                    "vendor_cause": "unknown",
                },
            )
        raise TimeoutError(
            f"Timed out waiting for Antigravity ACP response to {method}."
        )

    poisoned = False
    try:
        if fresh:
            initialize_started = time.monotonic()
            request("initialize", _INITIALIZE_PARAMS)
            trace_event_fn(
                "initialize",
                req_key=attempt_key,
                pid=proc.pid,
                detail={
                    "elapsed_ms": int(
                        (time.monotonic() - initialize_started) * 1000
                    ),
                    "request_key": _TRACE_REQUEST_KEY.get() or "unknown",
                },
            )
        session_meta = {"agy": {"disabledTools": ["run_command"]}}
        if resume_session_id:
            resume_params: dict[str, Any] = {
                "sessionId": resume_session_id,
                "cwd": acp_cwd,
                "mcpServers": [],
            }
            if session_meta is not None:
                resume_params["_meta"] = session_meta
            session = request("session/resume", resume_params) or {}
            session = dict(session)
            reported_session_id = str(session.get("sessionId") or "").strip()
            if reported_session_id and reported_session_id != resume_session_id:
                if strict_same_session:
                    raise RuntimeError(
                        "Antigravity ACP strict same-session recovery refused: "
                        f"session/resume reported session "
                        f"{reported_session_id[:12]!r} instead of the pinned "
                        f"{resume_session_id[:12]!r}; refusing to send "
                        "session/prompt to an unconfirmed session."
                    )
                raise _ResumeIdentityMismatchError(
                    "Antigravity ACP resume refused: session/resume reported "
                    f"session {reported_session_id[:12]!r} instead of the "
                    f"requested {resume_session_id[:12]!r}; the requested "
                    "session is unavailable (resume identity mismatch)."
                )
            session.setdefault("sessionId", resume_session_id)
            session["_hermes_resumed"] = True
        else:
            new_params: dict[str, Any] = {
                "cwd": acp_cwd,
                "mcpServers": [],
            }
            if session_meta is not None:
                new_params["_meta"] = session_meta
            session = request("session/new", new_params) or {}
        if not str(session.get("sessionId") or "").strip():
            raise RuntimeError("Antigravity ACP did not return a sessionId.")
        if trace is not None:
            trace_event_fn(
                "session_new_or_resume",
                req_key=attempt_key,
                pid=proc.pid,
                detail={
                    "branch": "resume" if resume_session_id else "new",
                    "session_id_hash": _opaque_permission_id(
                        session.get("sessionId"), "session"
                    ),
                    "request_key": _TRACE_REQUEST_KEY.get() or "unknown",
                },
            )
        yield session, request, activity_stats
    except (TimeoutError, _AcpEarlyExitError, BrokenPipeError, OSError):
        poisoned = True
        raise
    except Exception:
        poisoned = True
        raise
    finally:
        if trace is not None:
            with active_process_lock:
                trace_inflight.pop(attempt_key, None)
        entry["next_id"] = id_state["last"] + 1
        if poisoned or is_dead(proc):
            release_process_fn(proc)
        else:
            warm_park_fn(entry)


def run_prompt_traced(
    prompt_text: str,
    *,
    timeout_seconds: float,
    rate_limit_retries: int,
    run_prompt_once_fn: Callable[..., tuple[str, str]],
    trace_event_fn: Callable[..., None],
    model: str | None = None,
    affinity_key: str = "",
    resume_session_id: str = "",
    full_prompt_text: str | None = None,
    session_result: dict[str, Any] | None = None,
    native_token_hint: int = 0,
    image_blocks: tuple[dict[str, str], ...] = (),
    replay_image_blocks: tuple[dict[str, str], ...] = (),
    thinking_level: str | None = None,
    thinking_level_source: str = "request",
    strict_same_session: bool = False,
    sent_anchor: list[str] | None = None,
) -> tuple[str, str]:
    """Run a prompt with native resume, resume-miss replay, and bounded failover."""
    deadline = time.monotonic() + timeout_seconds
    replay_text = full_prompt_text or prompt_text
    next_text = prompt_text
    next_resume = str(resume_session_id or "").strip()
    if strict_same_session and not next_resume:
        raise RuntimeError(
            "Antigravity ACP strict same-session recovery refused: no session id "
            "was supplied to pin the regeneration to."
        )
    next_image_blocks = image_blocks
    resume_miss_replayed = False
    failovers = 0
    inband_digest_replays = 0

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out before Antigravity ACP prompt could complete.")
        attempt_activity: dict[str, Any] = {}
        attempt_established_session = not next_resume
        try:
            outcome = run_prompt_once_fn(
                next_text,
                timeout_seconds=remaining,
                model=model,
                thinking_level=thinking_level,
                thinking_level_source=thinking_level_source,
                affinity_key=affinity_key,
                resume_session_id=next_resume,
                session_result=session_result,
                activity_out=attempt_activity,
                image_blocks=next_image_blocks,
                strict_same_session=strict_same_session,
            )
        except RuntimeError as exc:
            if isinstance(exc, _AcpCancelledError):
                raise
            checkpoint_error = "donech for checkpoint" in str(exc).lower()
            prompt_started = (session_result or {}).get("phase") == "session/prompt"
            if checkpoint_error and next_resume and affinity_key:
                previous = conversation_registry.get(affinity_key)
                if previous is not None and previous.session_id == next_resume:
                    conversation_registry.delete(affinity_key)
            if checkpoint_error and prompt_started:
                native_events = (
                    (session_result or {}).get("native_activity") or {}
                ).get("native_tool_calls") or []
                raise RuntimeError(
                    "Antigravity ACP checkpoint failed after session/prompt began; "
                    "execution outcome is UNKNOWN and automatic replay was refused "
                    "to prevent duplicate side effects. Reconcile external state "
                    f"before explicitly retrying (observed native events: {len(native_events)})."
                ) from exc
            _learn_native_limit(
                str(exc),
                model,
                inferred_upper_bound=native_token_hint if next_resume else 0,
            )
            if strict_same_session:
                raise RuntimeError(
                    "Antigravity ACP strict same-session recovery refused: the "
                    "regeneration turn failed on the pinned session and neither "
                    "resume-miss replay nor fresh-session failover is permitted "
                    "for malformed tool-call correction; refusing to replay the "
                    "prompt outside the original session."
                ) from exc
            if (
                next_resume
                and not resume_miss_replayed
                and (
                    isinstance(exc, _ResumeIdentityMismatchError)
                    or _resume_session_missing(exc)
                )
            ):
                logger.info(
                    "Antigravity ACP session %s is unavailable; rebuilding with one full replay.",
                    next_resume[:12],
                )
                _log_full_replay_diagnostics(
                    reason="resume_miss", prompt_text=replay_text, model=model, affinity_key=affinity_key
                )
                trace_event_fn(
                    "retry_attempt",
                    detail={"reason": "resume_miss", "attempt": 1},
                )
                next_text = replay_text
                next_resume = ""
                next_image_blocks = replay_image_blocks
                resume_miss_replayed = True
                continue
            if failovers >= rate_limit_retries or not _is_failover_error(exc):
                raise
            if attempt_activity.get("native_tool_calls"):
                logger.warning(
                    "Antigravity ACP failover refused: the failed attempt executed %d "
                    "native tool call(s); replaying could duplicate their effects.",
                    len(attempt_activity["native_tool_calls"]),
                )
                raise
            if inband_digest_replays >= _INBAND_DIGEST_REPLAY_LIMIT:
                raise
            if _is_inband_digest_error(exc):
                inband_digest_replays += 1
            failovers += 1
            trace_event_fn(
                "retry_attempt",
                detail={"reason": "transport_failover", "attempt": failovers},
            )
            logger.warning(
                "Antigravity ACP failover attempt %d/%d; starting a fresh ACP session.",
                failovers,
                rate_limit_retries,
            )
            next_text = replay_text
            next_resume = ""
            next_image_blocks = replay_image_blocks
            continue
        if strict_same_session:
            issued_session_id = str(
                (session_result or {}).get("session_id") or ""
            ).strip()
            if issued_session_id != next_resume:
                raise RuntimeError(
                    "Antigravity ACP strict same-session recovery refused: the "
                    f"regeneration reported session {issued_session_id[:12]!r} "
                    f"instead of the pinned session {next_resume[:12]!r}; refusing "
                    "to trust a response from an unconfirmed session."
                )
        if session_result is not None and (
            resume_miss_replayed or failovers
        ):
            session_result["session_rebuilt"] = True
        if attempt_established_session and sent_anchor is not None:
            sent_anchor[:] = [next_text]
        return outcome


def run_prompt_once(
    prompt_text: str,
    *,
    timeout_seconds: float,
    session_ctx_fn: Callable[..., Any],
    wire_media_blocks_fn: Callable[[tuple[dict[str, str], ...] | list[dict[str, str]]], list[dict[str, str]]] = _wire_media_blocks,
    model: str | None = None,
    affinity_key: str = "",
    resume_session_id: str = "",
    session_result: dict[str, Any] | None = None,
    activity_out: dict[str, Any] | None = None,
    image_blocks: tuple[dict[str, str], ...] = (),
    thinking_level: str | None = None,
    thinking_level_source: str = "request",
    strict_same_session: bool = False,
) -> tuple[str, str]:
    """Execute one ACP prompt turn against a session context."""
    requested_model = str(model or "").strip()
    with session_ctx_fn(
        timeout_seconds,
        affinity_key=affinity_key,
        resume_session_id=resume_session_id,
        model=requested_model,
        activity_stats_out=activity_out,
        strict_same_session=strict_same_session,
    ) as (session, request, activity_stats):
        session_id = str(session.get("sessionId") or "").strip()
        resumed = bool(session.get("_hermes_resumed"))
        persisted_model = ""
        if resumed and affinity_key:
            prior_state = conversation_registry.get(affinity_key)
            if prior_state is not None and prior_state.session_id == session_id:
                persisted_model = prior_state.effective_model
        current_model = _session_current_model(session)
        if resumed and not (current_model or persisted_model):
            offered_for_guard = _session_model_ids(session)
            if not (
                requested_model
                and requested_model != "antigravity-acp"
                and offered_for_guard
                and requested_model in offered_for_guard
            ):
                raise RuntimeError(
                    "Antigravity ACP cannot determine the active model for this resumed session; "
                    "the server did not report it and no effective model is persisted for this "
                    "exact sessionId, so refusing to claim a requested model."
                )
        effective_model = (
            current_model or persisted_model or requested_model or "antigravity-acp"
        )
        model_selection_outcome = (
            "resumed_session_model_reported"
            if resumed and current_model
            else "resumed_session_model_persisted"
            if resumed and persisted_model
            else "resumed_session_model_unreported"
            if resumed
            else "session_default_reported"
            if current_model
            else "session_default_unreported"
        )
        if requested_model and requested_model != "antigravity-acp":
            if resumed:
                offered_models = _session_model_ids(session)
                if offered_models and requested_model not in offered_models:
                    if not (current_model or persisted_model):
                        raise RuntimeError(
                            f"Antigravity ACP does not offer requested model {requested_model!r} "
                            "and does not report the active session model; refusing to claim "
                            "the requested model."
                        )
                    effective_model = current_model or persisted_model
                    model_selection_outcome = "requested_model_unoffered"
                    logger.warning(
                        "Antigravity ACP does not offer model %r; using the session default %r "
                        "(effective model).",
                        requested_model,
                        effective_model,
                    )
                elif current_model != requested_model and (
                    current_model or offered_models
                ):
                    reselection = _model_selection_request(session, requested_model)
                    if reselection is not None:
                        try:
                            request(*reselection)
                        except RuntimeError as exc:
                            if not current_model and not persisted_model:
                                raise RuntimeError(
                                    f"Antigravity ACP could not re-select requested model "
                                    f"{requested_model!r} for a resumed session that reports "
                                    f"no current model; refusing to claim a model: {exc}"
                                ) from exc
                            effective_model = (
                                current_model or persisted_model or "antigravity-acp"
                            )
                            model_selection_outcome = (
                                "resumed_reselect_failed_session_default"
                                if current_model
                                else "resumed_reselect_failed_unreported"
                            )
                            logger.warning(
                                "Antigravity ACP resumed-session reselection of %r failed; "
                                "continuing with %r: %s",
                                requested_model,
                                current_model or persisted_model or "the unreported model",
                                exc,
                            )
                        else:
                            effective_model = requested_model
                            model_selection_outcome = "resumed_session_reselected"
                    else:
                        effective_model = (
                            current_model or persisted_model or "antigravity-acp"
                        )
                elif current_model:
                    effective_model = current_model
            else:
                selection = _model_selection_request(session, requested_model)
                if selection is None:
                    model_selection_outcome = "requested_model_unoffered"
                    if not current_model:
                        raise RuntimeError(
                            f"Antigravity ACP does not offer requested model {requested_model!r} "
                            "and does not report the active session model; refusing to claim "
                            "the requested model."
                        )
                    effective_model = current_model
                    logger.warning(
                        "Antigravity ACP does not offer model %r; using the session default %r "
                        "(effective model).",
                        requested_model,
                        effective_model,
                    )
                else:
                    try:
                        request(*selection)
                    except RuntimeError as exc:
                        model_selection_outcome = "selection_failed_session_default"
                        if not current_model:
                            raise RuntimeError(
                                f"Antigravity ACP model selection for {requested_model!r} failed "
                                "without a reported active session model; refusing to claim the "
                                f"requested model: {exc}"
                            ) from exc
                        effective_model = current_model
                        logger.warning(
                            "Antigravity ACP model selection for %r failed; continuing with "
                            "session default %r (effective model): %s",
                            requested_model,
                            effective_model,
                            exc,
                        )
                    else:
                        effective_model = requested_model
                        model_selection_outcome = "requested_option_accepted"
        logger.info(
            "ACP model selection: conversation=%s requested_model=%s "
            "effective_model=%s outcome=%s",
            (affinity_key or "")[:16] or "none",
            requested_model or "?",
            effective_model or "unknown",
            model_selection_outcome,
        )
        if thinking_level and not resumed:
            thinking_option = _thinking_level_config_option(session)
            if thinking_option is not None:
                selection = _thinking_level_selection(session, thinking_level)
                if selection is None:
                    logger.warning(
                        "Antigravity ACP does not offer thinking level %r (source %s); "
                        "using the session default %r.",
                        thinking_level,
                        thinking_level_source or "request",
                        thinking_option.get("currentValue") or "unreported",
                    )
                else:
                    try:
                        request(*selection)
                    except RuntimeError as exc:
                        logger.warning(
                            "Antigravity ACP thinking-level selection for %r failed; "
                            "continuing with the session default: %s",
                            thinking_level,
                            exc,
                        )
                    else:
                        logger.info(
                            "ACP thinking level: conversation=%s level=%s outcome=accepted",
                            (affinity_key or "")[:16] or "none",
                            thinking_level,
                        )
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        activity_stats["native_session_id"] = session_id
        activity_stats["model"] = str(
            effective_model or requested_model or model or "antigravity-acp"
        )
        activity_stats["requested_model"] = requested_model
        if session_result is not None:
            session_result.update(
                phase="session/prompt",
                session_id=session_id,
                resumed=resumed,
                requested_model=requested_model or None,
                effective_model=effective_model,
            )
        wire_media_blocks = wire_media_blocks_fn(image_blocks)
        try:
            prompt_result = request(
                "session/prompt",
                {
                    "sessionId": session_id,
                    "prompt": [
                        *wire_media_blocks,
                        {"type": "text", "text": prompt_text},
                    ],
                },
                text_parts=text_parts,
                reasoning_parts=reasoning_parts,
            )
        finally:
            activity_stats[_PROMPT_TURN_ACTIVE_KEY] = False
            if session_result is not None:
                session_result.update(
                    session_id=session_id,
                    resumed=resumed,
                    turn_id_hash=activity_stats.get("turn_id_hash"),
                    native_activity={
                        "session_id_hash": activity_stats.get("session_id_hash"),
                        "turn_id_hash": activity_stats.get("turn_id_hash"),
                        "session_updates": int(activity_stats.get("session_updates") or 0),
                        "step_updates": int(activity_stats.get("step_updates") or 0),
                        "update_kinds": dict(activity_stats.get("update_kinds") or {}),
                        "permission_denied": bool(activity_stats.get("permission_denied")),
                        "native_tool_calls": [
                            dict(item)
                            for item in activity_stats.get("native_tool_calls") or []
                            if isinstance(item, dict)
                        ],
                    },
                    permission_denied=bool(activity_stats.get("permission_denied")),
                )
        if activity_stats.get("session_updates"):
            logger.info(
                "Antigravity ACP native activity: updates=%s step_updates=%s kinds=%s",
                activity_stats.get("session_updates"),
                activity_stats.get("step_updates"),
                activity_stats.get("update_kinds"),
            )
        answer = "".join(text_parts)
        stop_reason = str((prompt_result or {}).get("stopReason") or "").strip().lower()
        if stop_reason in ("refusal", "cancelled"):
            raise RuntimeError(
                f"Antigravity ACP turn ended with stopReason={stop_reason}; "
                "partial output suppressed."
            )
        digest = _vendor_turn_digest(answer)
        if digest == "quota":
            raise RuntimeError(
                "Antigravity provider quota failure (resource_exhausted): "
                "vendor turn digest suppressed."
            )
        if digest == "connection-lost":
            raise RuntimeError(
                "Antigravity provider connection-lost failure: turn aborted "
                "after a failed reconnect; automatic replay is suppressed."
            )
        if session_result is not None:
            occupancy = activity_stats.get("context_occupancy")
            session_result["context_occupancy"] = (
                dict(occupancy) if isinstance(occupancy, dict) else None
            )
            _turn_calls = int(activity_stats.get(_TURN_USAGE_CALLS_KEY) or 0)
            _turn_sum = activity_stats.get(_TURN_USAGE_SUM_KEY)
            session_result["turn_consumption"] = (
                {
                    "source": _CONTEXT_OCCUPANCY_SOURCE,
                    "scope": _USAGE_SCOPE_UNVERIFIED,
                    "is_billing_usage": False,
                    "model_calls_observed": _turn_calls,
                    "total_tokens": (
                        int(_turn_sum)
                        if _turn_calls
                        and _turn_sum is not None
                        and nonnegative_usage_number(_turn_sum)
                        else None
                    ),
                }
                if _turn_calls
                else None
            )
        return answer, "".join(reasoning_parts)


def handle_server_message(
    msg: dict[str, Any],
    *,
    process: subprocess.Popen[str],
    cwd: str,
    text_parts: list[str] | None,
    reasoning_parts: list[str] | None,
    allow_file_requests: bool = True,
    activity_stats: dict[str, Any] | None = None,
    capture_usage_delta_fn: Callable[[Any, dict[str, Any] | None], None] = capture_usage_delta,
) -> bool:
    """Handle one server-originated JSON-RPC notification or request."""
    method = msg.get("method")
    if not isinstance(method, str):
        return False
    if method == "session/update":
        update = (msg.get("params") or {}).get("update") or {}
        if activity_stats is not None:
            activity_stats["session_updates"] = int(activity_stats.get("session_updates") or 0) + 1
            update_kind = str(update.get("sessionUpdate") or "").strip()
            if not update_kind and isinstance(update.get("stepUpdate"), dict):
                update_kind = "step_update"
                activity_stats["step_updates"] = int(activity_stats.get("step_updates") or 0) + 1
            if not update_kind:
                update_kind = "unknown"
            kinds = activity_stats.setdefault("update_kinds", {})
            kinds[update_kind] = int(kinds.get(update_kind) or 0) + 1
        capture_usage_delta_fn(update, activity_stats)
        _capture_turn_usage(update, activity_stats)
        _capture_context_occupancy(update, activity_stats)
        _capture_native_tool_activity(update, activity_stats)
        _log_server_pre_tool_denial(update, activity_stats)
        content = update.get("content") or {}
        chunk_text = str(content.get("text") or "") if isinstance(content, dict) else ""
        sinks = {
            "agent_message_chunk": text_parts,
            "agent_thought_chunk": reasoning_parts,
        }
        sink = sinks.get(str(update.get("sessionUpdate") or "").strip())
        if chunk_text and sink is not None:
            sink.append(chunk_text)
        return True
    if process.stdin is None:
        return True
    message_id = msg.get("id")
    if method == "session/request_permission":
        params = msg.get("params") or {}
        if not isinstance(params, dict):
            params = {}
        allow_option_id = _safe_read_permission_option(params, cwd)
        selected_option_kind = "allow_once" if allow_option_id else None
        selection_source = "read_only_scratch" if allow_option_id else None
        reject_option = None if allow_option_id else _safe_reject_permission_option(params)
        offered_kinds = _permission_option_kinds(params)
        tool_call = _permission_tool_call(params)
        protocol_limitation = None
        if allow_option_id:
            selected_option_id = allow_option_id
            server_outcome = "selected"
            logger.info(
                "Antigravity ACP approved one read-only Hermes scratch permission request."
            )
            outcome = {"outcome": "selected", "optionId": selected_option_id}
        elif reject_option:
            selected_option_id, selected_option_kind = reject_option
            server_outcome = "selected"
            outcome = {"outcome": "selected", "optionId": selected_option_id}
        else:
            selected_option_kind = None
            server_outcome = "cancelled"
            protocol_limitation = "no_reject_option_offered"
            logger.warning(
                "ACP permission policy denial failed closed: no documented reject option "
                "was offered, so the request was cancelled."
            )
            outcome = {"outcome": "cancelled"}
        if (
            selected_option_kind in {"reject_once", "reject_always"}
            or server_outcome == "cancelled"
        ) and activity_stats is not None:
            denied_hash = _opaque_permission_id(
                tool_call.get("toolCallId"), "tool-call"
            )
            if denied_hash:
                denied_hashes = activity_stats.setdefault(
                    "_harness_denied_tool_call_hashes", set()
                )
                if len(denied_hashes) < 256:
                    denied_hashes.add(denied_hash)
        _emit_permission_telemetry(
            tool_call=tool_call,
            activity_stats=activity_stats,
            decision_stage="harness_permission_response",
            offered_option_kinds=offered_kinds,
            selected_option_kind=selected_option_kind,
            server_outcome=server_outcome,
            protocol_limitation=protocol_limitation,
            selection_source=selection_source,
        )
        response = _jsonrpc_result(message_id, {"outcome": outcome})
    elif method in _FS_HANDLERS:
        if not allow_file_requests:
            response = _jsonrpc_error(
                message_id,
                -32601,
                "File access is unavailable during model discovery.",
            )
        else:
            try:
                response = _jsonrpc_result(
                    message_id, _FS_HANDLERS[method](msg.get("params") or {}, cwd)
                )
            except Exception as exc:
                response = _jsonrpc_error(message_id, -32602, str(exc))
    else:
        response = _jsonrpc_error(
            message_id,
            -32601,
            f"ACP client method '{method}' is not supported by the Antigravity provider.",
        )
    process.stdin.write(json.dumps(response) + "\n")
    process.stdin.flush()
    return True
