"""PlanC component 9: the OpenAI-client facade Hermes calls (``chat.completions.create``, ``cancel()``, ``close()``)."""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import plugin_config as _plugin_config
from ._hermes_seam import _conversation_affinity, _DualModeCompletionCreate, completion_to_stream_chunks
from ._upstream import (
    _acp_launch_is_mux,
    _build_subprocess_env,
    _resolve_isolated_home,
    build_hermes_subprocess_env,
    get_hermes_home,
    hermes_runtime_present,
)
from .acp_connection import AcpConnection
from .conversation import (
    Conversation,
    Registry,
    default_max_failovers,
)
from .usage_store import parked_state_path

ACP_MARKER_BASE_URL = "acp://antigravity-mcp"
THINKING_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_THINKING_LEVEL"  # low|medium|high|xhigh; overrides reasoning_effort
MAX_FAILOVERS_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_MAX_FAILOVERS"  # issue #116; 0..2 (Conversation clamps), default 1
INITIALIZE_TIMEOUT_SECONDS = 60.0  # cold agy startup under host load can exceed 30s (matches discover_models)
INITIALIZE_TIMEOUT_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_INITIALIZE_TIMEOUT_SECONDS"
_EFFORT_TO_THINKING = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high",
                       "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh"}


def max_failovers() -> int:
    """Bounded in-turn mux-lane failovers per turn (issue #116); default 1."""
    return default_max_failovers()


def thinking_level(reasoning_effort: Any, source_env: Mapping[str, str] | None = None) -> str | None:
    """agy thinking level for Hermes' effort; None keeps the model id's own level."""
    env_view = source_env if source_env is not None else os.environ
    override = str(env_view.get(THINKING_ENV, "") or "").strip().lower()
    if override:
        return _EFFORT_TO_THINKING.get(override)
    cfg = _plugin_config.get_setting("thinking_level")
    if isinstance(cfg, str):
        cfg_norm = cfg.strip().lower()
        if cfg_norm and cfg_norm != "auto":
            mapped = _EFFORT_TO_THINKING.get(cfg_norm)
            if mapped is not None:
                return mapped
    return _EFFORT_TO_THINKING.get(str(reasoning_effort or "").strip().lower())


def _default_official_command() -> str:
    """Resolve the user-scoped official launcher without assuming a fixed home."""
    launcher_name = (
        "antigravity-acp-official.cmd" if os.name == "nt" else "antigravity-acp-official"
    )
    launcher = Path.home() / ".local" / "bin" / launcher_name
    if launcher.is_file():
        return str(launcher)
    return shutil.which(launcher_name) or launcher_name


def _configured_command(source_env: Mapping[str, str] | None = None) -> str:
    env_view = source_env if source_env is not None else os.environ
    return (
        str(env_view.get("HERMES_ANTIGRAVITY_ACP_MCP_COMMAND", "") or "").strip()
        or str(env_view.get("HERMES_ANTIGRAVITY_ACP_COMMAND", "") or "").strip()
    )


def _default_command(source_env: Mapping[str, str] | None = None) -> tuple[str, list[str]]:
    return (_configured_command(source_env) or _default_official_command()), []


def _profile_raw_env() -> dict[str, str]:
    """Profile-scoped raw env: Hermes' policy result, else the process env."""
    hermes_env = build_hermes_subprocess_env()
    return hermes_env if hermes_env is not None else dict(os.environ)


def _capture_turn_env(
    command: str = "",
    args: Sequence[str] = (),
    raw_env: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], str, str, dict[str, str]]:
    """Capture profile-scoped raw env, owner home, isolated home, and filtered child env
    on the active turn thread before handing off to any opener thread.

    *command*/*args* name the eventual launch target so the isolated-home policy
    (issue #182) can bypass isolation for mux entry points; *raw_env* accepts the
    caller's already-resolved profile env to avoid a second policy call.
    """
    resolved_raw = dict(raw_env) if raw_env is not None else _profile_raw_env()
    owner_home = str(get_hermes_home().resolve()) if hermes_runtime_present() else ""
    launch_is_mux = _acp_launch_is_mux(command, args) if command else False
    isolated_home = _resolve_isolated_home(resolved_raw, launch_is_mux=launch_is_mux) or ""
    child_env = _build_subprocess_env(raw_env=resolved_raw, launch_is_mux=launch_is_mux)
    return resolved_raw, owner_home, isolated_home, child_env


def _mux_model_env_value(model: str | None) -> str:
    value = str(model or "").strip()
    if not value or value in ("antigravity-acp", "antigravity-acp-mcp"):
        return ""
    return value


def _spawn_factory(
    command: str,
    args: list[str],
    *,
    env_state: dict[str, dict[str, str] | None] | None = None,
    env_lock: threading.Lock | None = None,
    base_env: Mapping[str, str] | None = None,
    source_env: Mapping[str, str] | None = None,
):
    state = env_state if env_state is not None else {
        "base_env": dict(base_env) if base_env is not None else None,
        "source_env": dict(source_env) if source_env is not None else None,
    }
    lock = env_lock or threading.Lock()

    def spawn(key: str, cwd: str, model: str | None = None) -> AcpConnection:
        with lock:
            cur_base = dict(state["base_env"]) if state.get("base_env") is not None else None
            cur_source = dict(state["source_env"]) if state.get("source_env") is not None else None
        mux_env: dict[str, str] = {}
        if key:
            mux_env["ACP_MUX_AFFINITY"] = key
        norm_model = _mux_model_env_value(model)
        if norm_model:
            mux_env["ACP_MUX_MODEL"] = norm_model
        conn_kwargs: dict[str, Any] = {"mux_env": mux_env or None}
        if cur_base is not None:
            conn_kwargs["base_env"] = cur_base
        conn = AcpConnection(command, args, cwd, **conn_kwargs)
        try:
            conn.start()
            conn.initialize(
                timeout=_plugin_config.resolve_float(
                    "initialize_timeout_seconds",
                    INITIALIZE_TIMEOUT_ENV,
                    INITIALIZE_TIMEOUT_SECONDS,
                    minimum=1.0,
                    source_env=cur_source,
                )
            )
        except BaseException:
            conn.close()  # never leak a child whose handshake failed
            raise
        return conn
    return spawn


_registries: dict[tuple[str, str, str, tuple[str, ...]], Registry] = {}
_registry_env_states: dict[tuple[str, str, str, tuple[str, ...]], tuple[dict[str, dict[str, str] | None], threading.Lock]] = {}
_registries_lock = threading.Lock()


def _registry(
    command: str,
    args: list[str],
    *,
    owner_home: str | None = None,
    isolated_home: str | None = None,
    base_env: Mapping[str, str] | None = None,
    source_env: Mapping[str, str] | None = None,
) -> Registry:
    resolved_owner = (
        owner_home
        if owner_home is not None
        else (str(get_hermes_home().resolve()) if hermes_runtime_present() else "")
    )
    resolved_iso = (
        isolated_home
        if isolated_home is not None
        else (
            _resolve_isolated_home(
                source_env, launch_is_mux=_acp_launch_is_mux(command, args)
            )
            or ""
        )
    )
    key = (resolved_owner, resolved_iso, command, tuple(args))
    resume_store = parked_state_path(owner_home=resolved_owner, source_env=source_env)
    resume_scope = hashlib.sha256(
        f"{resolved_iso}\0{command}\0{json.dumps(list(args))}".encode("utf-8")
    ).hexdigest()[:32]
    with _registries_lock:
        reg = _registries.get(key)
        if reg is None:
            env_state: dict[str, dict[str, str] | None] = {
                "base_env": dict(base_env) if base_env is not None else None,
                "source_env": dict(source_env) if source_env is not None else None,
            }
            env_lock = threading.Lock()
            _registry_env_states[key] = (env_state, env_lock)
            reg = _registries[key] = Registry(
                _spawn_factory(command, args, env_state=env_state, env_lock=env_lock),
                env_source=source_env,
                resume_store_path=resume_store,
                resume_scope=resume_scope,
            )
        else:
            pair = _registry_env_states.get(key)
            if pair is not None:
                env_state, env_lock = pair
                with env_lock:
                    if base_env is not None:
                        env_state["base_env"] = dict(base_env)
                    if source_env is not None:
                        env_state["source_env"] = dict(source_env)
            if source_env is not None:
                with reg._lock:
                    reg._env_source = dict(source_env)
        return reg


@atexit.register
def _shutdown_all() -> None:
    with _registries_lock:
        regs = list(_registries.values())
    for reg in regs:
        reg.close_all()


def _completion(result: dict, model: str) -> SimpleNamespace:
    tool_calls = [
        SimpleNamespace(id=c.id, type="function",
                        function=SimpleNamespace(name=c.name, arguments=json.dumps(c.arguments, ensure_ascii=False)))
        for c in result["tool_calls"]
    ] or None
    message = SimpleNamespace(content=result["text"], tool_calls=tool_calls,
                              reasoning=result["reasoning"] or None, reasoning_content=result["reasoning"] or None,
                              reasoning_details=None)
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=result["finish_reason"])],
        # Adapter-local CJK-aware token estimate built by the shared contract
        # (parked/usage_contract.py rule 1). Server-reported readings — the
        # prompt-result consumption sum and usage_update frames (#102) — never
        # enter this channel; Core's occupancy anchor and accounting consume
        # only this adapter's own text estimate (docs/acp-usage-telemetry.md).
        usage=result.get("usage"), model=model)
    # One honest observation channel (never billing): the latest usage_update frame readings, explicitly
    # labelled semantically-unverified per docs/acp-usage-telemetry.md — NOT a verified occupancy claim.
    obs = result.get("usage_observation")
    completion.antigravity_usage_observations = obs
    return completion


class AntigravityAcpMcpClient:
    """OpenAI-client-compatible facade: one ACP prompt per Hermes user turn, tools over a parked MCP endpoint."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None,
                 command: str | None = None, args: list[str] | None = None,
                 acp_command: str | None = None, acp_args: list[str] | None = None, **_: Any) -> None:
        self.api_key = api_key or "antigravity-acp-mcp"
        self.base_url = base_url or ACP_MARKER_BASE_URL
        default_cmd, default_args = _default_command()
        self._command = acp_command or command or default_cmd
        selected = acp_args if acp_args is not None else args
        self._args = list(selected) if selected else default_args
        self._inflight: tuple[Conversation, threading.Event] | None = None
        self._inflight_lock = threading.Lock()
        self.is_closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=_DualModeCompletionCreate(self)))

    def _create_chat_completion(self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
                                tools: list[dict[str, Any]] | None = None, stream: bool = False,
                                reasoning_effort: Any = None, **_: Any) -> Any:
        messages = list(messages or [])
        raw_env = _profile_raw_env()
        command = _configured_command(raw_env) or self._command
        raw_env, owner_home, isolated_home, child_env = _capture_turn_env(
            command=command, args=self._args, raw_env=raw_env
        )
        registry = _registry(
            command,
            self._args,
            owner_home=owner_home,
            isolated_home=isolated_home,
            base_env=child_env,
            source_env=raw_env,
        )
        key = _conversation_affinity(messages, os.getcwd())
        conv = registry.get(key)
        token = threading.Event()  # request-scoped cancel token
        thinking = thinking_level(reasoning_effort, raw_env)
        with self._inflight_lock:
            self._inflight = (conv, token)
        try:
            result = conv.run(messages, tools, model, token, thinking)
            if result.get("guest"):
                guest = registry.guest()
                with self._inflight_lock:
                    self._inflight = (guest, token)
                try:
                    result = guest.run(messages, tools, model, token, thinking)
                finally:
                    guest.close()
        finally:
            with self._inflight_lock:
                self._inflight = None
            if conv.stateless:
                conv.close()
        completion = _completion(result, model or "antigravity-acp-mcp")
        return completion_to_stream_chunks(completion) if stream else completion

    def cancel(self) -> None:
        """Hermes interrupt path (``client_lifecycle._abort_request_slot_client`` prefers ``cancel``)."""
        with self._inflight_lock:
            inflight = self._inflight
        if inflight is not None:
            conv, token = inflight
            conv.cancel(token)

    def close(self) -> None:
        """Lifecycle only: conversations are process-global and stay warm."""
        self.is_closed = True
