"""ACP session layer (PlanC component 2): session/new with parked MCP server and native
tools disabled, model selection, prompt with stopReason mapping, cancel."""

from __future__ import annotations

import collections
import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any

from . import plugin_config as _plugin_config
from .acp_connection import AcpConnection, AcpError
from .permission import PermissionGate

logger = logging.getLogger(__name__)

# MEASURED on agy 1.5.2: ``_meta.antigravity.disabledTools`` disables every native tool in the S1 matrix
# (``_meta.agy.disabledTools`` also disables run_command; only the antigravity key was matrix-tested).
THINKING_LEVELS = ("low", "medium", "high", "xhigh")  # agy composite model-id suffixes, ascending
# agy (1.5.2 source, mcp_servers.py) otherwise loads MCP tools lazily: the model sees only names and must read
# brain/<id>/mcp/<server>/<tool>.json through a tool before using one (an extra model step per new tool, seen live).
# It also spills MCP results above its inline limit to a file the model then has to read back.
MCP_MAX_OUTPUT_BYTES = 256 * 1024
EAGER_MCP = True  # module switch, so measurements can compare eager vs lazy loading
NATIVE_TOOLS = [
    # 1.5.2 matrix list + list_resources/read_resource (S1) + the names agy 1.5.15 reports or embeds (PlanRelay R1);
    # with this list the standalone server 1.5.2 passed the 14-probe canary matrix on the gateway host.
    "view_file", "view_file_outline", "view_code_item", "multimodal_view_file", "list_dir", "list_directory",
    "find_by_name", "grep_search", "code_search", "codebase_search", "write_to_file", "write_file",
    "edit_file", "replace_file_content", "multi_edit", "delete_directory", "run_command", "read_terminal",
    "read_url_content", "read_url", "search_web", "read_browser_page", "fetch_media", "generate_image",
    "execute_notebook", "invoke_subagent", "manage_subagents", "manage_task", "run_workflow", "skill_search",
    "trajectory_search", "list_resources", "read_resource", "read_file", "send_message", "schedule",
    "define_subagent", "swarm", "ask_question", "browser_get_dom", "browser_get_network_request",
    "browser_list_network_requests", "capture_browser_console_logs", "capture_browser_screenshot",
    "list_browser_pages", "command_status", "search_in_file", "view_content_chunk", "read_board",
    "manage_inbox", "notify_user", "list_permissions", "list_plugin_accounts", "search_marketplace",
    "swarm_wait",
]  # fmt: skip

# ACP stopReason -> OpenAI-style finish_reason ("cancelled" has no OpenAI equivalent).
STOP_REASON_FINISH = {
    "end_turn": "stop",
    "max_tokens": "length",
    "max_turn_requests": "length",
    "refusal": "content_filter",
    "cancelled": "cancelled",
}


@dataclass(frozen=True)
class PromptResult:
    stop_reason: str
    finish_reason: str
    result: dict[str, Any]


class AcpSession:
    def __init__(self, conn: AcpConnection, session_id: str, gate: PermissionGate) -> None:
        self.conn = conn
        self.session_id = session_id
        self.gate = gate
        self.updates: queue.Queue[dict[str, Any]] = queue.Queue()  # non-usage session/update payloads
        # Issue #124: usage_update frames are stamped with the active Hermes
        # session binding at admission under this leaf lock (never popped/requeued
        # through self.updates, never blocked on conversation lock or disk I/O).
        self._usage_lock = threading.Lock()
        self._prompt_active = False
        self._usage_sealed = False
        self._usage_hermes_id = ""
        self._usage_model = ""
        self._usage_step_seq = 0
        self._pending_usage: collections.deque[tuple[dict[str, Any], str, str, str, int]] = collections.deque()
        self.effective_model = ""
        # Issue #180: the session/new model surface (models + configOptions), cached so a
        # mid-session switch resolves against the same ids the server authored at creation.
        self.surface: dict[str, Any] = {}

    @property
    def prompt_active(self) -> bool:
        with self._usage_lock:
            return self._prompt_active

    @prompt_active.setter
    def prompt_active(self, active: bool) -> None:
        with self._usage_lock:
            self._prompt_active = bool(active)

    def record_usage_update(self, update: dict[str, Any]) -> None:
        with self._usage_lock:
            if self._usage_sealed or not self._prompt_active:
                return
            self._pending_usage.append((
                dict(update),
                self._usage_hermes_id,
                self._usage_model,
                self.session_id,
                self._usage_step_seq,
            ))

    def rebind_usage(
        self, hermes_session_id: str, model: str
    ) -> tuple[int, list[tuple[dict[str, Any], str, str, str, int]]]:
        with self._usage_lock:
            drained = list(self._pending_usage)
            self._pending_usage.clear()
            self._usage_hermes_id = hermes_session_id
            self._usage_model = model
            self._usage_step_seq += 1
            return self._usage_step_seq, drained

    def drain_usage(
        self, *, seal: bool = False
    ) -> tuple[int, list[tuple[dict[str, Any], str, str, str, int]]]:
        with self._usage_lock:
            if seal:
                self._usage_sealed = True
            drained = list(self._pending_usage)
            self._pending_usage.clear()
            return self._usage_step_seq, drained

    def prompt(self, blocks: str | list[dict[str, Any]], timeout: float | None = None) -> PromptResult:
        if isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks}]
        if not self.conn.supports_images and any(b.get("type") == "image" for b in blocks):
            logger.warning("acp-mcp: agent did not declare image prompts; images dropped from this prompt")
            blocks = [b for b in blocks if b.get("type") != "image"]

        def end_prompt() -> None:
            self.prompt_active = False

        self.prompt_active = True
        try:
            result = self.conn.request(
                "session/prompt",
                {"sessionId": self.session_id, "prompt": blocks},
                timeout=timeout,
                on_response=end_prompt,
            )
        finally:
            self.prompt_active = False
        result = result if isinstance(result, dict) else {}
        stop = result.get("stopReason")
        if stop not in STOP_REASON_FINISH:
            raise AcpError(f"unknown ACP stopReason {stop!r}")
        return PromptResult(stop, STOP_REASON_FINISH[stop], result)

    def cancel(self) -> None:
        self.conn.cancel_session(self.session_id)

    def close(self) -> None:
        self.conn.close_session(self.session_id)


def _reported_session_model(new_result: dict[str, Any]) -> str:
    for option in new_result.get("configOptions") or []:
        if not isinstance(option, dict) or "model" not in (option.get("category"), option.get("id")):
            continue
        current = str(option.get("currentValue") or "").strip()
        if current:
            return current
    models = new_result.get("models")
    if isinstance(models, dict):
        current = str(models.get("currentModelId") or "").strip()
        if current:
            return current
    return ""


def new_session(
    conn: AcpConnection,
    *,
    mcp_server: dict[str, Any],
    gate: PermissionGate,
    model: str | None = None,
    thinking: str | None = None,
) -> AcpSession:
    # Never log these params: mcp_server carries the bearer (L1).
    result = conn.request(
        "session/new",
        {
            "cwd": conn.cwd,
            "mcpServers": [mcp_server],
            "_meta": {"antigravity": {"disabledTools": NATIVE_TOOLS,
                                      **({"eagerMcpServers": [str(mcp_server.get("name") or "")]} if EAGER_MCP else {}),
                                      "mcpMaxOutputBytes": MCP_MAX_OUTPUT_BYTES}},
        },
        timeout=60.0,
    )
    session = AcpSession(conn, str(result["sessionId"]), gate)
    session.surface = {"models": result.get("models") or {},
                       "configOptions": result.get("configOptions") or []}

    def on_update(update: dict[str, Any]) -> None:
        gate.observe_update(update)
        if update.get("sessionUpdate") == "usage_update":
            session.record_usage_update(update)
            return
        session.updates.put(update)

    conn.attach_session(session.session_id, on_update, gate.decide)
    picked = ""
    if model or thinking:
        while True:
            try:
                session.updates.get_nowait()
            except queue.Empty:
                break
        picked = select_model(conn, session.session_id, result, model or "", thinking)
    session.effective_model = picked or _reported_session_model(result)
    logger.info("acp-mcp model selection: requested_model=%s thinking=%s effective_model=%s",
                model or "-", thinking or "-", session.effective_model or "-")
    return session


def resume_session(
    conn: AcpConnection,
    *,
    session_id: str,
    mcp_server: dict[str, Any],
    gate: PermissionGate,
    model: str | None = None,
    thinking: str | None = None,
    switch_model_if_needed: bool = False,
    previous_effective_model: str = "",
) -> AcpSession:
    """Re-attach an existing persisted ACP session to a fresh ParkedMcpServer via ``session/resume``.

    Fail-closed: requires ``sessionCapabilities.resume``, refuses mismatched returned ``sessionId``,
    and re-applies ``disabledTools`` / ``eagerMcpServers`` / ``mcpMaxOutputBytes`` on the resumed lane.
    """
    target_sid = str(session_id or "").strip()
    if not target_sid:
        raise AcpError("session/resume requires a non-empty sessionId")
    if not conn.supports_session_resume:
        raise AcpError("ACP server does not advertise sessionCapabilities.resume")
    # Never log these params: mcp_server carries the bearer (L1).
    result = conn.request(
        "session/resume",
        {
            "sessionId": target_sid,
            "cwd": conn.cwd,
            "mcpServers": [mcp_server],
            "_meta": {"antigravity": {"disabledTools": NATIVE_TOOLS,
                                      **({"eagerMcpServers": [str(mcp_server.get("name") or "")]} if EAGER_MCP else {}),
                                      "mcpMaxOutputBytes": MCP_MAX_OUTPUT_BYTES}},
        },
        timeout=60.0,
    )
    res = result if isinstance(result, dict) else {}
    reported_sid = str(res.get("sessionId") or "").strip()
    if reported_sid and reported_sid != target_sid:
        raise AcpError(
            f"session/resume returned mismatched sessionId ({reported_sid[:12]!r} != {target_sid[:12]!r})"
        )
    session = AcpSession(conn, target_sid, gate)
    session.surface = {"models": res.get("models") or {},
                       "configOptions": res.get("configOptions") or []}

    def on_update(update: dict[str, Any]) -> None:
        gate.observe_update(update)
        if update.get("sessionUpdate") == "usage_update":
            session.record_usage_update(update)
            return
        session.updates.put(update)

    conn.attach_session(session.session_id, on_update, gate.decide)
    picked = ""
    reported_model = _reported_session_model(res)
    if (model or thinking) and (
        switch_model_if_needed or (reported_model and previous_effective_model and reported_model != previous_effective_model)
    ):
        while True:
            try:
                session.updates.get_nowait()
            except queue.Empty:
                break
        try:
            picked = select_model(conn, session.session_id, res, model or "", thinking)
        except Exception:
            session.close()
            raise
    session.effective_model = picked or reported_model or previous_effective_model
    logger.info("acp-mcp resumed model selection: requested_model=%s thinking=%s effective_model=%s",
                model or "-", thinking or "-", session.effective_model or "-")
    return session


def _nearest(thinking: str, offered: list[str]) -> str | None:
    """The offered level closest to ``thinking`` (ties go to the lower level)."""
    if thinking not in THINKING_LEVELS:
        return None
    want = THINKING_LEVELS.index(thinking)
    ranked = sorted((abs(THINKING_LEVELS.index(o) - want), THINKING_LEVELS.index(o), o)
                    for o in offered if o in THINKING_LEVELS)
    return ranked[0][2] if ranked else None


def effort_groups(ids: list[str]) -> dict[str, list[str]]:
    """``{base: [sibling ids in offered order]}`` for every base with 2+ offered ``<base>-<level>`` ids.

    A base the server also offers as its own id is a real model, so its siblings are never grouped under it.
    """
    groups: dict[str, list[str]] = {}
    for model_id in dict.fromkeys(ids):
        base, _, suffix = model_id.rpartition("-")
        if base and suffix in THINKING_LEVELS:
            groups.setdefault(base, []).append(model_id)
    return {base: group for base, group in groups.items() if len(group) > 1 and base not in ids}


def _composite(model: str, thinking: str | None, legacy_ids: list[str], current: str = "") -> str:
    """``<base>-<level>`` nearest to ``thinking`` among the siblings agy offers when ``model`` is a composite id
    (``fake-model-a-medium``), else ``model``.

    With ``collapse_effort_models`` on, a grouped base id (``fake-model-a``) also resolves to a sibling: nearest to
    ``thinking``, or without one ``current`` when it is in the group, else the first offered.
    """
    group = effort_groups(legacy_ids).get(model) if _plugin_config.collapse_effort_models() else None
    if group:
        level = _nearest(thinking or "", [i.rpartition("-")[2] for i in group])
        if level:
            return f"{model}-{level}"
        return current if current in group else group[0]
    base, _, suffix = model.rpartition("-")
    if not thinking or suffix not in THINKING_LEVELS:
        return model
    level = _nearest(thinking, [i.rpartition("-")[2] for i in legacy_ids if i.rpartition("-")[0] == base])
    return f"{base}-{level}" if level else model


def select_model(conn: AcpConnection, session_id: str, new_result: dict[str, Any], model: str,
                 thinking: str | None = None) -> str:
    """Pick the model, then the thinking level.

    An effort-qualified composite id offered in ``availableModels`` is an explicit selection and keeps its own
    suffix over global ``thinking``. Otherwise a composite-looking id maps to the nearest offered sibling if any,
    and ``thought_level`` is set to the nearest offered level when the picked id does not match ``thinking``.
    A picked effort-group sibling clamps that surface to the levels its family offers (issue #191: the
    session-new ``thought_level`` options were authored for the default model).
    """
    models = new_result.get("models") or {}
    legacy = [str(m.get("modelId")) for m in models.get("availableModels") or []
              if isinstance(m, dict)]
    if model and model.rpartition("-")[2] in THINKING_LEVELS and model in legacy:
        # An effort-qualified id the server offers is an explicit choice (live: ``gemini-4-neon-xhigh``): it wins over
        # Hermes' global ``reasoning_effort``, exactly as on the Replay engine. Swapping its suffix silently served
        # ``-medium`` for every ``-xhigh`` request whenever ``agent.reasoning_effort: medium`` was configured.
        _set_model(conn, session_id, new_result, model)
        return model
    picked = _composite(model, thinking, legacy, str(models.get("currentModelId") or "")) if model else ""
    if picked:
        _set_model(conn, session_id, new_result, picked)
    if not thinking or picked.rpartition("-")[2] == thinking:
        return picked  # the composite id carries the requested level itself
    # Issue #191: the thought_level options were authored at session/new for the DEFAULT model and go stale
    # on a switch -- they can over-report (live: xhigh still listed for a carbon family offering none, and
    # the force-send is refused with -32602) or under-report (a narrow default surface dragging a family
    # that offers high back down to medium). _composite already clamped the picked suffix against the
    # family, so clamp against the family's real offered levels instead of the stale surface; singletons
    # and non-group ids keep the surface-only clamp.
    group = effort_groups(legacy).get(picked.rpartition("-")[0])
    family = {i.rpartition("-")[2] for i in group} if group and picked in group else None
    for option in new_result.get("configOptions") or []:
        if isinstance(option, dict) and option.get("category") == "thought_level":
            offered = [str(o.get("value")) for o in option.get("options") or [] if isinstance(o, dict)]
            if family is not None:
                offered = [lvl for lvl in THINKING_LEVELS if lvl in family]
            value = _nearest(thinking, offered)
            if value:
                conn.request("session/set_config_option",
                             {"sessionId": session_id, "configId": option.get("id") or "thinking_level",
                              "value": value}, timeout=30.0)
            return picked
    return picked


def _set_model(conn: AcpConnection, session_id: str, new_result: dict[str, Any], model: str) -> None:
    """set_config_option on the ``model`` option when it offers ``model``, else set_model."""
    for option in new_result.get("configOptions") or []:
        if not isinstance(option, dict) or "model" not in (option.get("category"), option.get("id")):
            continue
        if model in [o.get("value") for o in option.get("options") or [] if isinstance(o, dict)]:
            conn.request(
                "session/set_config_option",
                {"sessionId": session_id, "configId": option.get("id") or "model", "value": model},
                timeout=30.0,
            )
            return
    conn.request("session/set_model", {"sessionId": session_id, "modelId": model}, timeout=30.0)


def switch_model(conn: AcpConnection, session: AcpSession, model: str, thinking: str | None) -> str:
    """Issue #180: re-select model/thinking on a LIVE session against its cached surface.

    Resolution and RPC routing are identical to session creation (``select_model``), so the
    #158 composite-id precedence and the two-surface routing carry over unchanged. The
    official server (verified live on agy_acp_server 1.5.2) validates the selection against
    the session's offered surface, records it, persists it to the session sidecar, and
    rebuilds its agent at the start of the next turn with the persisted trajectory — no
    replay needed. Raises ``AcpError`` on any RPC failure; the caller degrades to the replay
    path (fail-closed).
    """
    return select_model(conn, session.session_id, session.surface, model, thinking)
