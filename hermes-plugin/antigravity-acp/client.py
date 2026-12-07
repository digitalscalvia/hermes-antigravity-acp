"""Standalone OpenAI-compatible client for Google's official Antigravity ACP server.

This module deliberately owns the ACP transport instead of subclassing Hermes'
``agent.copilot_acp_client.CopilotACPClient``.  The only Hermes contract the
provider needs is ``ProviderProfile.create_client()`` returning an object with a
``chat.completions.create`` surface.

The client keeps Antigravity-specific behavior here:
- faithful replay of Hermes tool calls/results,
- completed-tool and no-progress duplicate guards,
- stable per-conversation mux affinity,
- durable ACP ``session/resume`` with append-only delta prompts,
- bounded account failover for quota/auth failures.

Low-level ACP subprocess, JSON-RPC, permission, FS, media, and prompt transport
helpers live in ``.replay.acp_transport`` (issue #164 Phase 4) while this module
stays the thin public ``AntigravityACPClient`` facade and usage-ledger
coordinator, re-exporting all compatibility symbols and monkeypatch seams.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn

from . import cgroup_containment as cgroup_containment
from .bridge import (
    MalformedToolCallError as MalformedToolCallError,
    advertised_tool_names as advertised_tool_names,
    completion_to_stream_chunks,
    extract_tool_calls_from_text as extract_tool_calls_from_text,
    render_tool_bridge_sections as render_tool_bridge_sections,
)
from .conversation_state import (
    ACPConversationState,
    conversation_registry,
)
from .hermes_compat import (
    build_hermes_subprocess_env,
    get_auxiliary_call_task,
    get_current_write_origin,
    get_hermes_home,
    get_runtime_session_env,
    is_delegated_child_context,
)
from .native_limit_state import native_limit_registry as native_limit_registry
from .parked import plugin_config as _plugin_config
# Turn-usage validity contract: ONE owner for both engines.  completion.usage
# carries only the contract-built adapter-local estimate; server-reported
# readings never enter it.  The contract owns frame validity, the local token
# estimator, and the usage builder (docs/acp-usage-telemetry.md).
from .parked.usage_contract import (
    estimate_tokens,
    estimated_completion_usage,
    image_estimate_tokens,
    nonnegative_usage_number as nonnegative_usage_number,
    usage_update_valid as usage_update_valid,
)
from .process_teardown import (
    proc_dead_unreaped,
    proc_exit_status_unreaped,
)
from .replay import acp_transport as _acp_transport
from .replay import warm_pool as _warm_pool_mod
from .replay.acp_transport import (
    _ACP_CHILD_ENV_ALLOW_EXACT as _ACP_CHILD_ENV_ALLOW_EXACT,
    _ACP_CHILD_ENV_ALLOW_XDG_DIRS as _ACP_CHILD_ENV_ALLOW_XDG_DIRS,
    _ACP_STOP_REASONS as _ACP_STOP_REASONS,
    _ACTIVE_TEMP_VIDEO_FILES as _ACTIVE_TEMP_VIDEO_FILES,
    _AcpCancelledError as _AcpCancelledError,
    _BAND_TAGS as _BAND_TAGS,
    _CONTEXT_OCCUPANCY_SOURCE as _CONTEXT_OCCUPANCY_SOURCE,
    _DATA_IMAGE_RE as _DATA_IMAGE_RE,
    _DEFAULT_NATIVE_TOKEN_LIMIT as _DEFAULT_NATIVE_TOKEN_LIMIT,
    _DEFAULT_TIMEOUT_SECONDS as _DEFAULT_TIMEOUT_SECONDS,
    _DOCUMENTED_PERMISSION_OPTION_KINDS as _DOCUMENTED_PERMISSION_OPTION_KINDS,
    _FS_HANDLERS as _FS_HANDLERS,
    _INBAND_DIGEST_RE as _INBAND_DIGEST_RE,
    _INBAND_DIGEST_REPLAY_LIMIT as _INBAND_DIGEST_REPLAY_LIMIT,
    _INITIALIZE_PARAMS as _INITIALIZE_PARAMS,
    _KNOWN_NATIVE_READ_TOOLS as _KNOWN_NATIVE_READ_TOOLS,
    _LEARNED_NATIVE_LIMIT_RE as _LEARNED_NATIVE_LIMIT_RE,
    _MAX_NATIVE_VIDEO_AGE_SECONDS as _MAX_NATIVE_VIDEO_AGE_SECONDS,
    _MAX_NATIVE_VIDEO_BLOCKS as _MAX_NATIVE_VIDEO_BLOCKS,
    _MIN_INFERRED_NATIVE_LIMIT as _MIN_INFERRED_NATIVE_LIMIT,
    _MODEL_DENY_RE as _MODEL_DENY_RE,
    _MODEL_SURFACE_RE as _MODEL_SURFACE_RE,
    _MUX_COMPONENT_BASENAME_RE as _MUX_COMPONENT_BASENAME_RE,
    _NATIVE_PERMISSION_TOOL_NAMES as _NATIVE_PERMISSION_TOOL_NAMES,
    _NATIVE_TOKEN_ROTATION_FRACTION as _NATIVE_TOKEN_ROTATION_FRACTION,
    _NATIVE_TOOL_SAFE_INPUT_KEYS as _NATIVE_TOOL_SAFE_INPUT_KEYS,
    _NATIVE_VIDEO_EXT_BY_MIME as _NATIVE_VIDEO_EXT_BY_MIME,
    _NATIVE_VIDEO_MIMES as _NATIVE_VIDEO_MIMES,
    _PERMISSION_MUTATION_HINT_RE as _PERMISSION_MUTATION_HINT_RE,
    _PERMISSION_READ_HINT_RE as _PERMISSION_READ_HINT_RE,
    _PRIMER_MAX_CHARS as _PRIMER_MAX_CHARS,
    _PRIMER_TRIM_MARKER as _PRIMER_TRIM_MARKER,
    _PROMPT_PREAMBLE as _PROMPT_PREAMBLE,
    _PROMPT_TURN_ACTIVE_KEY as _PROMPT_TURN_ACTIVE_KEY,
    _REPLAY_BAND_TAGS as _REPLAY_BAND_TAGS,
    _ROLE_LABELS as _ROLE_LABELS,
    _ResumeIdentityMismatchError as _ResumeIdentityMismatchError,
    _TOOL_HISTORY_CONTINUATION_NOTE as _TOOL_HISTORY_CONTINUATION_NOTE,
    _TRACE_REQUEST_KEY as _TRACE_REQUEST_KEY,
    _TURN_USAGE_CALLS_KEY as _TURN_USAGE_CALLS_KEY,
    _TURN_USAGE_SUM_KEY as _TURN_USAGE_SUM_KEY,
    _USAGE_BUCKETS as _USAGE_BUCKETS,
    _USAGE_SCOPE_UNVERIFIED as _USAGE_SCOPE_UNVERIFIED,
    _VENDOR_CONNECTION_PREFIX as _VENDOR_CONNECTION_PREFIX,
    _VENDOR_CREDENTIAL_ROOT_RE as _VENDOR_CREDENTIAL_ROOT_RE,
    _VENDOR_QUOTA_SIGNATURE as _VENDOR_QUOTA_SIGNATURE,
    _VIDEO_ATTACHMENT_NOTE_RE as _VIDEO_ATTACHMENT_NOTE_RE,
    _acp_child_env_filter as _acp_child_env_filter,
    _acp_launch_is_mux as _acp_launch_is_mux,
    _active_request_primer as _active_request_primer,
    _build_usage_telemetry as _build_usage_telemetry,
    _capture_context_occupancy as _capture_context_occupancy,
    _capture_native_tool_activity as _capture_native_tool_activity,
    _capture_turn_usage as _capture_turn_usage,
    _classify_acp_stop_reason as _classify_acp_stop_reason,
    _classify_model_surface as _classify_model_surface,
    _cleanup_temp_video_files as _cleanup_temp_video_files,
    _contains_denial_marker as _contains_denial_marker,
    _effective_timeout as _effective_timeout,
    _emit_permission_telemetry as _emit_permission_telemetry,
    _extract_video_data_urls as _extract_video_data_urls,
    _format_continuation_delta as _format_continuation_delta,
    _format_labeled_messages as _format_labeled_messages,
    _fs_read_text_file as _fs_read_text_file,
    _fs_write_text_file as _fs_write_text_file,
    _has_completed_tool_history as _has_completed_tool_history,
    _hermes_scratch_read_roots as _hermes_scratch_read_roots,
    _image_blocks_for_messages as _image_blocks_for_messages,
    _is_acp_child_env_key as _is_acp_child_env_key,
    _is_inband_digest_error as _is_inband_digest_error,
    _is_known_native_read_tool as _is_known_native_read_tool,
    _is_native_limit_failure as _is_native_limit_failure,
    _is_under_hermes_scratch as _is_under_hermes_scratch,
    _jsonrpc_error as _jsonrpc_error,
    _jsonrpc_result as _jsonrpc_result,
    _latest_user_index as _latest_user_index,
    _learn_native_limit as _learn_native_limit,
    _log_continuation_diagnostics as _log_continuation_diagnostics,
    _log_full_replay_diagnostics as _log_full_replay_diagnostics,
    _log_server_pre_tool_denial as _log_server_pre_tool_denial,
    _materialize_video_data_url as _materialize_video_data_url,
    _message_text_parts as _message_text_parts,
    _model_limit_key as _model_limit_key,
    _native_token_limit as _native_token_limit,
    _native_tool_reasoning_details as _native_tool_reasoning_details,
    _native_tool_safe_input as _native_tool_safe_input,
    _native_video_cache_root as _native_video_cache_root,
    _neutralize_section_tags as _neutralize_section_tags,
    _opaque_permission_id as _opaque_permission_id,
    _path_is_within as _path_is_within,
    _permission_option_kinds as _permission_option_kinds,
    _permission_paths as _permission_paths,
    _permission_tool_call as _permission_tool_call,
    _permission_tool_origin as _permission_tool_origin,
    _prompt_section_diagnostics as _prompt_section_diagnostics,
    _render_prompt_message as _render_prompt_message,
    _resolve_acp_working_directory as _resolve_acp_working_directory,
    _resolve_home_dir as _resolve_home_dir,
    _resume_session_missing as _resume_session_missing,
    _rotation_threshold as _rotation_threshold,
    _safe_path as _safe_path,
    _safe_permission_tool_name as _safe_permission_tool_name,
    _safe_read_permission_option as _safe_read_permission_option,
    _safe_reject_permission_option as _safe_reject_permission_option,
    _vendor_turn_digest as _vendor_turn_digest,
    _windows_hide_flags as _windows_hide_flags,
    _xdg_dir_is_profile_scoped as _xdg_dir_is_profile_scoped,
)
from .replay.model_surface import (
    _REASONING_EFFORT_TO_THINKING_LEVEL as _REASONING_EFFORT_TO_THINKING_LEVEL,
    _THINKING_LEVEL_ENV as _THINKING_LEVEL_ENV,
    _VALID_THINKING_LEVELS as _VALID_THINKING_LEVELS,
    _desired_thinking_level,
    _enabled_id_list as _enabled_id_list,
    _legacy_session_model_ids as _legacy_session_model_ids,
    _model_config_option as _model_config_option,
    _model_config_options as _model_config_options,
    _model_selection_request as _model_selection_request,
    _mux_model_env_value,
    _session_current_model as _session_current_model,
    _session_model_ids,
    _thinking_level_config_option as _thinking_level_config_option,
    _thinking_level_selection as _thinking_level_selection,
)
from .replay.stderr_classifier import (
    _ACP_BARE_AUTH_CODE_RE as _ACP_BARE_AUTH_CODE_RE,
    _ACP_BARE_TOKEN_RE as _ACP_BARE_TOKEN_RE,
    _ACP_DIAGNOSTIC_MAX_CHARS as _ACP_DIAGNOSTIC_MAX_CHARS,
    _ACP_DIAGNOSTIC_URL_RE as _ACP_DIAGNOSTIC_URL_RE,
    _ACP_OAUTH_QUERY_RE as _ACP_OAUTH_QUERY_RE,
    _ACP_OAUTH_URL_RE as _ACP_OAUTH_URL_RE,
    _ACP_SECRET_ASSIGNMENT_RE as _ACP_SECRET_ASSIGNMENT_RE,
    _ACP_SECRET_QUERY_RE as _ACP_SECRET_QUERY_RE,
    _ACP_STDERR_CREDENTIAL_SHAPES as _ACP_STDERR_CREDENTIAL_SHAPES,
    _ACP_STDERR_RETRY_CLASSES as _ACP_STDERR_RETRY_CLASSES,
    _AUTH_RE as _AUTH_RE,
    _AcpEarlyExitError as _AcpEarlyExitError,
    _FAILOVER_RETRY_CLASSES as _FAILOVER_RETRY_CLASSES,
    _GLOG_INFO_RE as _GLOG_INFO_RE,
    _MODEL_UNSUPPORTED_RE as _MODEL_UNSUPPORTED_RE,
    _RATE_LIMIT_RE as _RATE_LIMIT_RE,
    _acp_stderr_diagnostic as _acp_stderr_diagnostic,
    _acp_stderr_retry_class as _acp_stderr_retry_class,
    _is_failover_error as _is_failover_error,
    _is_glog_info_line as _is_glog_info_line,
    _redact_acp_error_detail as _redact_acp_error_detail,
)
from .replay.tool_postprocess import (
    _DUPLICATE_NO_PROGRESS_CORRECTION as _DUPLICATE_NO_PROGRESS_CORRECTION,
    _MALFORMED_TOOL_CALL_CORRECTION as _MALFORMED_TOOL_CALL_CORRECTION,
    _MAX_DUPLICATE_NO_PROGRESS_CORRECTIONS as _MAX_DUPLICATE_NO_PROGRESS_CORRECTIONS,
    _MAX_MALFORMED_TOOL_CALL_CORRECTIONS as _MAX_MALFORMED_TOOL_CALL_CORRECTIONS,
    _MAX_MALFORMED_TOOL_CALL_CORRECTIONS_TOTAL as _MAX_MALFORMED_TOOL_CALL_CORRECTIONS_TOTAL,
    _context_fingerprint,
    _extract_advertised_tool_calls,
    _fingerprint_prompt_message as _fingerprint_prompt_message,
    _fp_render_message_content,
    _fp_render_prompt_message as _fp_render_prompt_message,
    _latest_tool_result_failed,
    _latest_unchanged_tool_signature as _latest_unchanged_tool_signature,
    _message_fingerprint,
    _mint_unique_tool_call_ids,
    _normalized_tool_arguments as _normalized_tool_arguments,
    _redact_inline_image_payloads as _redact_inline_image_payloads,
    _render_message_content,
    _repeats_latest_unchanged_call as _repeats_latest_unchanged_call,
    _response_fingerprint,
    _sha256_text as _sha256_text,
    _tool_bridge_activity,
    _tool_execution_failed,
    _tool_result_reports_unchanged as _tool_result_reports_unchanged,
    _tool_result_status as _tool_result_status,
    _without_openai_tool as _without_openai_tool,
    correct_duplicate_no_progress as _correct_duplicate_no_progress,
    extract_with_malformed_recovery as _extract_with_malformed_recovery_impl,
)
from .replay.warm_pool import (
    _INITIAL_WARM_IDLE_TTL_SECONDS,
    _INITIAL_WARM_POOL_MAX_PER_KEY,
    _INITIAL_WARM_POOL_MAX_TOTAL,
    _WARM_IDLE_TTL_SECONDS,
    _WARM_POOL_MAX_PER_KEY,
    _WARM_POOL_MAX_TOTAL,
    _drain_parked_inbox as _drain_parked_inbox,
    _shutdown_warm_pool as _shutdown_warm_pool,
    _terminate_acp_tree,
    _terminate_parked as _terminate_parked,
    _warm_idle_ttl_seconds as _warm_idle_ttl_seconds,
    _warm_pool as _warm_pool,
    _warm_pool_lock as _warm_pool_lock,
    _warm_pool_max_per_key as _warm_pool_max_per_key,
    _warm_pool_max_total as _warm_pool_max_total,
)
from .request_trace import get_tracer


# Generic optional policy-overlay hook (historical reference rework-r2, rework-r4).
#
# The public client never knows — and never matches — which personal profile
# it serves, never names any overlay module, and never interprets any user
# constitution. A deployment MAY stage optional policy overlay modules
# inside this provider package; each overlay owns its activation and
# identity semantics through its own ``is_active()``. The client only
# forwards to the loaded overlays (when any): their ``SYSTEM_PROMPT`` and
# their execution-claim enforcement.
#
# Fail-closed obligation-evidence precedence (rework-r4): extension modules
# are named by deployment EVIDENCE, never by a hardcoded name here.
#
#   1. This package's ``install-provenance.json`` — the installer-owned
#      record written beside every standalone-installed tree. A well-formed
#      record listing ``.py`` modules under ``managed_files`` that are
#      absent from the tree, or declaring ``required_extensions`` that
#      cannot be imported, aborts the provider import.
#   2. A provenance record that is unreadable, non-dict, or whose
#      ``managed_files`` is missing or non-dict is ambiguous and aborts the
#      import: an unknown record can never rule an obligation out.
#   3. The generic per-home obligation record ``policy-obligation.json``
#      (``{"required_extensions": [...]}``) under the ACTIVE Hermes home —
#      written at deploy time by policy-required deployments and by the
#      private-ops migration tooling — aborts the import when it declares
#      a module that cannot be imported. An unreadable record, or a home
#      that cannot be resolved at all, aborts too (fail closed).
#   4. With neither provenance nor obligation record, the tree is a
#      verified clean public install and loads with no policy — generic,
#      overlay-less installs stay completely unhindered.
#
# Extension modules PRESENT in the package tree are always loaded: an
# installed overlay is never silently ignored. Presence is optional;
# declared obligation is mandatory.
_PROVENANCE_FILE = "install-provenance.json"
_OBLIGATION_RECORD_FILE = "policy-obligation.json"
_REQUIRED_EXTENSIONS_KEY = "required_extensions"
_OWN_PACKAGE_FILES = frozenset({"__init__.py", Path(__file__).name})
_EXTENSION_MODULE_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _refuse_obligation(reason: str) -> NoReturn:
    raise RuntimeError(
        f"Refusing to start this provider tree: {reason}; deployment "
        "obligation evidence that cannot be verified is never treated as absent"
    )


def _extension_names(value: object, source: str) -> list[str]:
    """Validate a ``required_extensions`` value; refuse on anything ambiguous."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(
        isinstance(name, str) and _EXTENSION_MODULE_NAME_RE.fullmatch(name) for name in value
    ):
        _refuse_obligation(f"the {source} carries a malformed {_REQUIRED_EXTENSIONS_KEY} declaration")
    return list(value)


def _read_json_record(path: Path, source: str) -> dict[str, Any] | None:
    """Parse a record; absent is None, unreadable/ambiguous refuses the start."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        _refuse_obligation(f"{source} at {path.name} cannot be read as JSON")
    if not isinstance(payload, dict):
        _refuse_obligation(f"{source} at {path.name} is not a JSON object")
    return payload


def _declared_extension_modules(package_dir: Path) -> list[str]:
    """Module names the deployment evidence requires to be importable."""
    required: list[str] = []
    provenance = _read_json_record(package_dir / _PROVENANCE_FILE, "install provenance record")
    if provenance is not None:
        managed = provenance.get("managed_files")
        if not isinstance(managed, dict):
            _refuse_obligation(
                "the install provenance record has no well-formed managed_files mapping"
            )
        for filename in sorted(managed):
            if (
                isinstance(filename, str)
                and filename.endswith(".py")
                and filename not in _OWN_PACKAGE_FILES
                and not (package_dir / filename).is_file()
            ):
                _refuse_obligation(
                    f"install provenance declares managed extension module {filename} "
                    "which is absent from this tree"
                )
        required.extend(
            _extension_names(provenance.get(_REQUIRED_EXTENSIONS_KEY), "install provenance record")
        )
    try:
        home = get_hermes_home()
    except Exception:
        # The active Hermes home cannot be resolved at all, so the presence
        # of a per-home obligation record cannot be verified: fail closed.
        _refuse_obligation(
            "the active Hermes home cannot be resolved to verify the policy obligation record"
        )
    record = _read_json_record(home / _OBLIGATION_RECORD_FILE, "policy obligation record")
    if record is not None:
        required.extend(
            _extension_names(record.get(_REQUIRED_EXTENSIONS_KEY), "policy obligation record")
        )
    return list(dict.fromkeys(required))


def _load_policy_overlays() -> tuple[Any, ...]:
    """Import declared-required and present extension modules; refuse on broken obligations."""
    package_dir = Path(__file__).resolve().parent
    loaded: dict[str, Any] = {}
    for name in _declared_extension_modules(package_dir):
        qualified = f"{__package__}.{name}"
        try:
            loaded[name] = import_module(qualified)
        except ModuleNotFoundError as exc:
            if exc.name not in {qualified, name}:
                raise
            _refuse_obligation(
                f"extension module {name} is declared as required by the "
                "deployment but cannot be imported"
            )
    for path in sorted(package_dir.glob("*.py")):
        name = path.stem
        if path.name in _OWN_PACKAGE_FILES or name in loaded:
            continue
        # A module file that is present here is part of this tree; a real
        # import error in it must surface, never be swallowed.
        loaded[name] = import_module(f"{__package__}.{name}")
    # Only overlay-shaped modules are ever forwarded to; the package's own
    # sibling modules were already imported through normal imports above.
    return tuple(module for module in loaded.values() if hasattr(module, "is_active"))


policy_overlays = _load_policy_overlays()

logger = logging.getLogger(__name__)

ACP_MARKER_BASE_URL = "acp://antigravity"
_MAX_NATIVE_VIDEO_BYTES = _acp_transport._MAX_NATIVE_VIDEO_BYTES
_ARTIFACT_CLAIM_CORRECTION = (
    "Your previous final answer claimed one or more Hermes scratch artifacts that do not exist on disk. "
    "Do not repeat or invent those paths. If the task still requires those artifacts, emit the exact Hermes tool call "
    "needed to create or inspect them now; otherwise give a corrected final answer that accurately states what exists."
)
_MAX_ARTIFACT_CLAIM_CORRECTIONS = 1
_READ_EVIDENCE_CORRECTION = (
    "The active request explicitly requires auditable inspection of real source, diff, or files, but the previous "
    "answer has no adapter-observed completed read/search evidence. Do not claim that you inspected code yet. "
    "Before giving the review, either use an available Hermes read/search tool by emitting its exact "
    "<tool_call>{...}</tool_call>, or use an ACP-native read/view/search tool. Base file/line claims only on what "
    "you actually read. If inspection is unavailable, say so instead of fabricating source evidence."
)
_MAX_READ_EVIDENCE_CORRECTIONS = 1
_READ_TOOL_NAME_RE = re.compile(
    r"(?:^|[_./-])(?:read|view|search|grep|find)(?:[_./-]|$)|"
    r"(?:client_view_file|client_read_file|search_files|grep_search|find_in_files)",
    re.IGNORECASE,
)
_ABSOLUTE_PATH_RE = re.compile(r"(?<![\w])(/[^\s`'\"<>]+)")
_ARTIFACT_POSITIVE_RE = re.compile(
    r"(?:artifact|evidence|script|file|output|result|created|generated|saved|written|wrote|"
    r"산출물|증거|스크립트|파일|생성|저장|작성)",
    re.IGNORECASE,
)
_ARTIFACT_NEGATIVE_RE = re.compile(
    r"(?:not\s+found|missing|does\s+not\s+exist|nonexistent|없(?:음|다|습니다)?|"
    r"존재하지|미생성|생성하지\s+못)",
    re.IGNORECASE,
)


# --- Monkeypatchable seams kept local to client.py -----------------------

def _read_par_pin() -> str | None:
    """Per-deployment official-PAR pin for canary/pilot isolation.

    A ``par.txt`` sitting next to THIS plugin copy overrides which official
    server the mux spawns for processes started from this home only; other
    homes keep their own default.  Fail-closed: a non-empty pin that points at
    a missing file raises instead of silently running the default server,
    because a silently ignored pin would run 1.2.1 traffic labeled as canary.
    """
    path = Path(__file__).resolve().with_name("par.txt")
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    pin = raw.strip()
    if not pin:
        return None
    if not os.path.isfile(pin):
        raise RuntimeError(
            f"antigravity-acp: par.txt pins missing PAR {pin!r}; refusing to "
            "fall back to the default server silently"
        )
    return pin


ISOLATED_HOME_ENV = _acp_transport.ISOLATED_HOME_ENV
_configured_isolated_home = _acp_transport._configured_isolated_home


def _build_subprocess_env(raw_env: Mapping[str, str] | None = None) -> dict[str, str]:
    return _acp_transport.build_subprocess_env(
        raw_env, build_hermes_env_fn=build_hermes_subprocess_env
    )


def _capture_usage_delta(
    update: Any, activity_stats: dict[str, Any] | None
) -> None:
    _acp_transport.capture_usage_delta(
        update,
        activity_stats,
        get_runtime_session_env_fn=get_runtime_session_env,
    )


def _validated_video_resource_link(path_str: str) -> dict[str, str] | None:
    return _acp_transport.validated_video_resource_link(
        path_str, max_bytes=_MAX_NATIVE_VIDEO_BYTES
    )


def _wire_media_blocks(
    blocks: tuple[dict[str, str], ...] | list[dict[str, str]],
) -> list[dict[str, str]]:
    return _acp_transport._wire_media_blocks(
        blocks, max_bytes=_MAX_NATIVE_VIDEO_BYTES
    )


def _video_blocks_for_messages(
    messages: list[dict[str, Any]], *, temp_files: list[Path] | None = None
) -> list[dict[str, str]]:
    return _acp_transport.video_blocks_for_messages(
        messages, temp_files=temp_files, max_bytes=_MAX_NATIVE_VIDEO_BYTES
    )


def _format_messages_as_prompt(
    messages: list[dict[str, Any]],
    model: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    *,
    unresolved_denied_request: str = "",
) -> str:
    """Build a full ACP bootstrap without making old user turns look active."""
    return _acp_transport.format_messages_as_prompt(
        messages,
        model=model,
        tools=tools,
        tool_choice=tool_choice,
        unresolved_denied_request=unresolved_denied_request,
        overlays=policy_overlays,
    )


# --- Post-response evidence guards & conversation affinity ---------------

def _claims_completed_live_verification(text: str) -> bool:
    return bool(re.search(
        r"(?i)(?:실사한 결과|실사 완료|조사 완료|검증 완료|실측 확인|"
        r"테스트 (?:통과|완료)|(?:tests?|pytest).{0,35}\bpassed\b|"
        r"verified (?:successfully|live)|live (?:check|verification) (?:passed|completed))",
        text,
    ))


def _runtime_conversation_identity() -> str | None:
    """Stable Hermes conversation identity when running inside Hermes.

    Return contract: non-empty string = identity; ``""`` = no Hermes runtime
    identity (standalone fallback path applies); ``None`` = ambiguous delegated
    child (stateless, never resume).
    """
    session_id, session_key = get_runtime_session_env()
    if is_delegated_child_context():
        if not session_id:
            return None
        identity = session_id
    else:
        identity = session_key or session_id
    if not identity:
        return ""
    lane = get_current_write_origin()
    aux_task = get_auxiliary_call_task()
    if aux_task:
        return f"{identity}\0{lane}\0auxiliary:{aux_task}"
    return f"{identity}\0{lane}"


def _conversation_affinity(messages: list[dict[str, Any]], cwd: str) -> str:
    """Stable opaque mux/continuation key for one logical Hermes conversation."""
    runtime_identity = _runtime_conversation_identity()
    if runtime_identity is None:
        return ""
    if runtime_identity:
        material = f"hermes-session\0{runtime_identity}"
        return "sha256:" + hashlib.sha256(
            material.encode("utf-8", errors="surrogatepass")
        ).hexdigest()

    opening: list[str] = []
    saw_user = False
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role in {"assistant", "tool"}:
            break
        if role not in {"system", "context", "user"}:
            continue
        opening.append(f"{role}\0{_fp_render_message_content(message.get('content'))}")
        if role == "user":
            saw_user = True
            break
    if not saw_user:
        return ""
    material = f"{Path(cwd).resolve()}\0" + "\0".join(opening)
    return "sha256:" + hashlib.sha256(
        material.encode("utf-8", errors="surrogatepass")
    ).hexdigest()


def _claimed_scratch_artifact_paths(text: str) -> tuple[Path, ...]:
    """Extract positively claimed Hermes scratch paths from a final answer."""
    if not text:
        return ()
    roots = _hermes_scratch_read_roots()
    found: list[Path] = []
    for match in _ABSOLUTE_PATH_RE.finditer(text):
        raw = match.group(1).rstrip(".,;:!?)]}~$#%&")
        if not raw:
            continue
        start = max(0, match.start() - 140)
        end = min(len(text), match.end() + 140)
        context = text[start:match.start()] + text[match.end():end]
        if _ARTIFACT_NEGATIVE_RE.search(context):
            continue
        if not _ARTIFACT_POSITIVE_RE.search(context):
            continue
        try:
            resolved = Path(raw).resolve()
        except OSError:
            continue
        if any(
            _path_is_within(resolved, root)
            for root in roots
        ) and resolved not in found:
            found.append(resolved)
    return tuple(found)


def _missing_claimed_scratch_artifacts(text: str) -> tuple[Path, ...]:
    return tuple(path for path in _claimed_scratch_artifact_paths(text) if not path.exists())


def _is_read_tool_name(name: Any) -> bool:
    return bool(_READ_TOOL_NAME_RE.search(str(name or "").strip()))


def _native_completed_read_evidence(native_activity: dict[str, Any]) -> list[dict[str, Any]]:
    """Completed ACP-native reads/searches that can ground a source-review claim."""
    evidence: list[dict[str, Any]] = []
    successful = {"completed", "complete", "done", "success", "succeeded", "finished"}
    for item in native_activity.get("native_tool_calls") or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        title = str(item.get("title") or "").strip()
        if kind not in {"read", "search"} and not _is_read_tool_name(title):
            continue
        status = str(item.get("status") or "").strip().lower()
        if status not in successful:
            continue
        raw_input = item.get("input")
        if not isinstance(raw_input, dict) or not any(
            key in raw_input
            for key in (
                "absolute_path", "path", "file_path", "directory_path",
                "query_present", "query", "pattern", "glob",
            )
        ):
            continue
        evidence.append(item)
    return evidence


def _pending_read_tool_call(tool_calls: list[Any]) -> bool:
    for call in tool_calls or []:
        function = getattr(call, "function", None)
        if _is_read_tool_name(getattr(function, "name", "")):
            return True
    return False


def _completed_hermes_read_evidence(messages: list[dict[str, Any]]) -> bool:
    """Whether the active request already has a completed Hermes read/search result."""
    last_user = -1
    for index, message in enumerate(messages):
        if isinstance(message, dict) and str(message.get("role") or "").strip().lower() == "user":
            last_user = index
    call_names: dict[str, str] = {}
    for message in messages[last_user + 1 :]:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                function = call.get("function")
                if not isinstance(function, dict):
                    continue
                call_id = str(call.get("id") or "").strip()
                name = str(function.get("name") or "").strip()
                if call_id and name:
                    call_names[call_id] = name
            continue
        if role != "tool":
            continue
        name = str(message.get("name") or "").strip()
        if not name:
            name = call_names.get(str(message.get("tool_call_id") or "").strip(), "")
        if _is_read_tool_name(name) and not _tool_execution_failed(message.get("content")):
            return True
    return False


def _requires_auditable_read_evidence(messages: list[dict[str, Any]]) -> bool:
    """Conservative gate for review prompts that explicitly demand real source-read proof."""
    active = ""
    for message in reversed(messages):
        if isinstance(message, dict) and str(message.get("role") or "").strip().lower() == "user":
            active = _render_message_content(message.get("content"))
            break
    if not active:
        return False
    lowered = active.lower()
    # Hermes context compaction sends the transcript inside a summarizer
    # prompt; that transcript can carry review vocabulary ("evidence",
    # "독립 검토") and would falsely trip this gate.
    summarizer_preamble = "you are a summarization agent creating a context checkpoint"
    if lowered.lstrip().startswith(summarizer_preamble) or (
        "you are updating a context compaction summary" in lowered[:1500]
    ):
        return False
    explicit = (
        "actual tool-read evidence",
        "tool-read evidence",
        "must inspect actual",
        "inspect actual git diff",
        "exact file/line",
        "actual source/test/doc",
        "도구 열람 기록",
        "도구 읽기 증거",
        "실제 git diff",
        "정확한 파일/줄",
    )
    if any(phrase in lowered for phrase in explicit):
        return True
    inspect_signal = any(
        phrase in lowered
        for phrase in ("must inspect", "independent review", "직접 검증", "실제 소스", "실제 파일", "독립 검토")
    )
    audit_signal = any(
        phrase in lowered
        for phrase in ("evidence", "exact file", "line", "증거", "근거", "줄번호", "열람")
    )
    return inspect_signal and audit_signal


def _native_evidence_summary(details: list[dict[str, Any]]) -> str:
    """Short adapter-authored progress text so Hermes live transcripts retain native read proof."""
    rows: list[str] = []
    for item in details[:4]:
        title = str(item.get("title") or item.get("kind") or "native_tool").strip()
        status = str(item.get("status") or "").strip()
        raw_input = item.get("input") if isinstance(item.get("input"), dict) else {}
        target = next(
            (
                str(raw_input.get(key) or "").strip()
                for key in ("absolute_path", "path", "file_path", "directory_path", "query", "pattern", "glob")
                if str(raw_input.get(key) or "").strip()
            ),
            "",
        )
        line_bits = []
        for key in ("start_line", "end_line"):
            if raw_input.get(key) is not None:
                line_bits.append(str(raw_input[key]))
        line_range = (" lines=" + "-".join(line_bits)) if line_bits else ""
        rows.append(f"{title} {target}{line_range} [{status or 'observed'}]".strip())
    if not rows:
        return ""
    text = "; ".join(rows)
    if len(text) > 700:
        text = text[:697] + "..."
    return "[ACP native evidence | adapter-observed, not model-authored] " + text


def _continuation_delta(
    messages: list[dict[str, Any]],
    state: ACPConversationState,
    context_fingerprint: str,
) -> list[dict[str, Any]] | None:
    if state.context_fingerprint != context_fingerprint:
        return None
    prefix_len = len(state.request_fingerprints)
    if len(messages) <= prefix_len:
        return None
    if tuple(_message_fingerprint(message) for message in messages[:prefix_len]) != state.request_fingerprints:
        return None
    assistant = messages[prefix_len]
    if (
        not isinstance(assistant, dict)
        or str(assistant.get("role") or "").strip().lower() != "assistant"
        or _message_fingerprint(assistant) != state.response_fingerprint
    ):
        return None
    delta = messages[prefix_len + 1 :]
    if not delta:
        return None
    if any(
        str(message.get("role") or "").strip().lower() == "system"
        for message in delta
        if isinstance(message, dict)
    ):
        return None
    return delta


def _active_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            return _render_prompt_message(message, "user")
    return ""


def _denied_request_text(
    messages: list[dict[str, Any]], state: ACPConversationState | None
) -> str:
    """Resolve the last denied request by fingerprint without persisting its text."""
    fingerprint = str(getattr(state, "denied_request_fingerprint", "") or "")
    if not fingerprint:
        return ""
    for message in messages:
        if (
            isinstance(message, dict)
            and str(message.get("role") or "").strip().lower() == "user"
            and _message_fingerprint(message) == fingerprint
        ):
            return _render_prompt_message(message, "user")
    return ""


# --- Completion surface & postprocessing policies -----------------------

class _AsyncCompatibleCompletion:
    """A completion that is awaitable in async code and attribute-compatible in sync code."""

    def __init__(self, call: Callable[[], Any], *, stream: bool) -> None:
        self._call = call
        self._stream = stream
        self._lock = threading.Lock()
        self._resolved = False
        self._result: Any = None
        self._error: BaseException | None = None

    def _resolve(self) -> Any:
        with self._lock:
            if not self._resolved:
                try:
                    self._result = self._call()
                except BaseException as exc:
                    self._error = exc
                self._resolved = True
            if self._error is not None:
                raise self._error
            return self._result

    async def _await_result(self) -> Any:
        result = await asyncio.to_thread(self._resolve)
        if self._stream and isinstance(result, list):
            async def iterate_chunks():
                for chunk in result:
                    yield chunk
            return iterate_chunks()
        return result

    def __await__(self):
        return self._await_result().__await__()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resolve(), name)

    def __iter__(self):
        return iter(self._resolve())

    def __getitem__(self, key):
        return self._resolve()[key]

    def __len__(self) -> int:
        return len(self._resolve())

    def __bool__(self) -> bool:
        return bool(self._resolve())

    def __repr__(self) -> str:
        if self._resolved and self._error is None:
            return repr(self._result)
        return "<Antigravity ACP completion pending>"


class _DualModeCompletionCreate:
    """Keep sync calls immediate off-loop; return an awaitable surface on the Gateway loop."""

    def __init__(self, client: "AntigravityACPClient") -> None:
        self._client = client

    def __call__(self, **kwargs: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._client._create_chat_completion(**kwargs)
        return _AsyncCompatibleCompletion(
            lambda: self._client._create_chat_completion(**kwargs),
            stream=bool(kwargs.get("stream", False)),
        )


POSTPROCESSING_POLICY_AGENT = "agent"
POSTPROCESSING_POLICY_LLM_BACKEND = "llm_backend"
POSTPROCESSING_POLICIES = (POSTPROCESSING_POLICY_AGENT, POSTPROCESSING_POLICY_LLM_BACKEND)


# --- Warm process pool (delegated to .replay.warm_pool, issue #164) ------
def _effective_warm_idle_ttl() -> float:
    if _WARM_IDLE_TTL_SECONDS != _INITIAL_WARM_IDLE_TTL_SECONDS:
        return max(0.0, float(_WARM_IDLE_TTL_SECONDS))
    return _warm_pool_mod._effective_warm_idle_ttl()


def _effective_warm_max_per_key() -> int:
    if _WARM_POOL_MAX_PER_KEY != _INITIAL_WARM_POOL_MAX_PER_KEY:
        return max(0, int(_WARM_POOL_MAX_PER_KEY))
    return _warm_pool_mod._effective_warm_max_per_key()


def _effective_warm_max_total() -> int:
    if _WARM_POOL_MAX_TOTAL != _INITIAL_WARM_POOL_MAX_TOTAL:
        return max(0, int(_WARM_POOL_MAX_TOTAL))
    return _warm_pool_mod._effective_warm_max_total()


def _sweep_warm_pool_locked(
    now: float, victims: list[dict[str, Any]]
) -> None:
    """Evict dead and TTL-expired entries across all pool keys and remove empty buckets."""
    _warm_pool_mod._sweep_warm_pool_locked(
        now, victims, idle_ttl=_effective_warm_idle_ttl()
    )


class AntigravityACPClient:
    """OpenAI-client-compatible facade backed by Google's official ACP process.

    Postprocessing policy: ``postprocessing_policy="agent"`` (default) keeps all
    Hermes-agent safeguards, affinity continuation, and post-response guards.
    ``postprocessing_policy="llm_backend"`` opts one client instance into pure-LLM
    transport with fresh native sessions per request.
    """

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        acp_command: str | None = None,
        acp_args: list[str] | None = None,
        acp_cwd: str | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        rate_limit_retries: int | None = None,
        postprocessing_policy: str = POSTPROCESSING_POLICY_AGENT,
        **_: Any,
    ) -> None:
        self.api_key = api_key or "antigravity-acp"
        self.base_url = base_url or ACP_MARKER_BASE_URL
        self._default_headers = dict(default_headers or {})
        self._acp_command = acp_command or command or "antigravity-acp-official"
        selected_args = acp_args if acp_args is not None else args
        self._acp_args = list(selected_args) if selected_args is not None else []
        self._acp_cwd = _resolve_acp_working_directory(acp_cwd)
        if rate_limit_retries is None:
            resolved_retries = _plugin_config.resolve_int(
                "rate_limit_retries",
                "HERMES_ANTIGRAVITY_ACP_RATE_LIMIT_RETRIES",
                2,
            )
        else:
            resolved_retries = int(rate_limit_retries)
        self._rate_limit_retries = max(0, min(resolved_retries, 8))
        if (
            not isinstance(postprocessing_policy, str)
            or postprocessing_policy not in POSTPROCESSING_POLICIES
        ):
            raise ValueError(
                "postprocessing_policy must be one of "
                f"{list(POSTPROCESSING_POLICIES)!r}; got {postprocessing_policy!r}. "
                "'agent' is the unchanged default; 'llm_backend' is the explicit "
                "opt-in for pure-LLM transport."
            )
        self.postprocessing_policy = postprocessing_policy
        self._llm_backend_postprocessing = (
            postprocessing_policy == POSTPROCESSING_POLICY_LLM_BACKEND
        )
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=_DualModeCompletionCreate(self))
        )
        self.is_closed = False
        self._active_processes: set[subprocess.Popen[str]] = set()
        self._active_process_lock = threading.Lock()
        self._cancel_epoch = 0
        self._trace = get_tracer()
        self._trace_inflight: dict[str, tuple[str, int]] = {}

    def _begin_trace_request(self) -> contextvars.Token[str] | None:
        """Open a per-completion-call trace scope (issue #26 review item 1)."""
        if self._trace is None or _TRACE_REQUEST_KEY.get():
            return None
        return _TRACE_REQUEST_KEY.set(
            _opaque_permission_id(uuid.uuid4().hex, "trace-request") or ""
        )

    @staticmethod
    def _end_trace_request(token: contextvars.Token[str] | None) -> None:
        if token is not None:
            _TRACE_REQUEST_KEY.reset(token)

    def _trace_event(
        self,
        stage: str,
        *,
        req_key: str = "",
        pid: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Emit one stage-trace line (issue #26). No-op unless opted in."""
        tracer = self._trace
        if tracer is None:
            return
        tracer.emit(
            stage=stage,
            req_key=req_key or _TRACE_REQUEST_KEY.get() or "unknown",
            pid=pid,
            detail=detail,
        )

    @staticmethod
    def _terminate_process(
        proc: subprocess.Popen[str], *, graceful_stdin: bool = False
    ) -> None:
        _terminate_acp_tree(proc, graceful_stdin=graceful_stdin)

    def _release_process(self, proc: subprocess.Popen[str]) -> None:
        with self._active_process_lock:
            self._active_processes.discard(proc)
        self._terminate_process(proc, graceful_stdin=True)

    def _warm_acquire(
        self, affinity_key: str, resume_session_id: str, *, model: str = ""
    ) -> dict[str, Any] | None:
        """Pop a live parked process with this launch identity, if any."""
        if resume_session_id:
            return None
        norm_model = _mux_model_env_value(model)
        key = (
            self._acp_command,
            tuple(self._acp_args),
            self._acp_cwd,
            affinity_key,
            norm_model,
        )

        def _claim_active(entry: dict[str, Any]) -> None:
            with self._active_process_lock:
                self._active_processes.add(entry["proc"])
                self.is_closed = False

        return _warm_pool_mod.warm_acquire(
            key,
            read_par_pin=_read_par_pin,
            idle_ttl=_effective_warm_idle_ttl(),
            is_dead=proc_dead_unreaped,
            on_chosen=_claim_active,
        )

    def _warm_park(self, entry: dict[str, Any]) -> None:
        if proc_dead_unreaped(entry["proc"]):
            self._release_process(entry["proc"])
            return

        def _discard_active(proc: subprocess.Popen[str]) -> None:
            with self._active_process_lock:
                self._active_processes.discard(proc)

        _warm_pool_mod.warm_park(
            entry,
            release_process=self._release_process,
            on_before_park=_discard_active,
            idle_ttl=_effective_warm_idle_ttl(),
            max_per_key=_effective_warm_max_per_key(),
            max_total=_effective_warm_max_total(),
        )

    def close(self) -> None:
        with self._active_process_lock:
            procs, self._active_processes = tuple(self._active_processes), set()
        self.is_closed = True
        for proc in procs:
            self._terminate_process(proc, graceful_stdin=True)

    def cancel(self) -> None:
        """Stop this instance's in-flight ACP session(s) (issue #23)."""
        with self._active_process_lock:
            self._cancel_epoch += 1
            procs = tuple(self._active_processes)
            inflight_trace = dict(self._trace_inflight)
        if self._trace is not None:
            for _attempt_key, (_req_key, _pid) in inflight_trace.items():
                self._trace_event(
                    "cancel_requested",
                    req_key=_attempt_key,
                    pid=_pid or None,
                    detail={
                        "source": "hermes_interrupt",
                        "request_key": _req_key or "unknown",
                    },
                )
        if len(procs) > 1:
            logger.warning(
                "Antigravity ACP cancel() found %d concurrent sessions on one client"
                " instance; all in-flight sessions on this instance are cancelled.",
                len(procs),
            )
        for proc in procs:
            self._terminate_process(proc)

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        reasoning_effort: Any = None,
        **_: Any,
    ) -> Any:
        trace_token = self._begin_trace_request()
        try:
            return self._create_chat_completion_traced(
                model=model,
                messages=messages,
                timeout=timeout,
                tools=tools,
                tool_choice=tool_choice,
                stream=stream,
                reasoning_effort=reasoning_effort,
            )
        finally:
            self._end_trace_request(trace_token)

    def _create_chat_completion_traced(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        timeout: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        reasoning_effort: Any = None,
        **_: Any,
    ) -> Any:
        request_messages = messages or []
        requested_thinking_level, requested_thinking_source = _desired_thinking_level(reasoning_effort)
        thinking_source = requested_thinking_source or "request"
        active_tools = tools
        affinity_key = (
            ""
            if self._llm_backend_postprocessing
            else _conversation_affinity(request_messages, self._acp_cwd)
        )
        context_fingerprint = _context_fingerprint(model, tools, tool_choice)
        prior_state = conversation_registry.get(affinity_key) if affinity_key else None
        denied_request = _denied_request_text(request_messages, prior_state)
        full_prompt_text = _format_messages_as_prompt(
            request_messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            unresolved_denied_request=denied_request,
        )

        resume_session_id = ""
        prompt_text = full_prompt_text
        prior_native_tokens = 0
        resume_native_token_hint = 0
        replay_reason = "bootstrap"
        delta_messages: list[dict[str, Any]] | None = None
        if prior_state is not None:
            delta = _continuation_delta(
                request_messages, prior_state, context_fingerprint
            )
            if delta is not None:
                delta_prompt = _format_continuation_delta(
                    delta,
                    active_request=_active_user_text(request_messages),
                    unresolved_denied_request=denied_request,
                )
                delta_tokens = estimate_tokens(delta_prompt)
                projected = (
                    prior_state.native_tokens
                    + delta_tokens
                    + image_estimate_tokens(len(_image_blocks_for_messages(delta)))
                    + estimate_tokens(full_prompt_text)
                    // 20  # slack for response growth
                )
                if projected >= _rotation_threshold(model):
                    replay_reason = "rotation"
                    logger.info(
                        "Antigravity ACP session %s projected at ~%d tokens "
                        "(limit %d); rotating to a fresh session with one full replay.",
                        prior_state.session_id[:12],
                        projected,
                        _native_token_limit(model),
                    )
                else:
                    replay_reason = "continuation_delta"
                    resume_session_id = prior_state.session_id
                    delta_messages = delta
                    resume_native_token_hint = projected
                    prior_native_tokens = prior_state.native_tokens + delta_tokens
                    prompt_text = delta_prompt
            else:
                replay_reason = "frontier_mismatch"
                logger.info(
                    "Antigravity ACP continuation frontier changed; using full replay."
                )

        has_denied_request_context = bool(denied_request)
        intent_owner = (
            "prior_denied_request_followup"
            if has_denied_request_context
            else "latest_user_request"
        )
        tool_outcome = (
            "permission_denied_not_executed"
            if has_denied_request_context
            else "no_prior_denial_observed"
        )
        video_source = (
            delta_messages
            if resume_session_id and delta_messages is not None
            else request_messages
        )
        temp_video_files: list[Path] = []
        try:
            video_blocks = tuple(
                _video_blocks_for_messages(video_source, temp_files=temp_video_files)
            )
            replay_image_blocks = tuple(
                _image_blocks_for_messages(request_messages, active_turn_only=True)
            ) + video_blocks
            image_blocks = (
                tuple(_image_blocks_for_messages(delta_messages)) + video_blocks
                if resume_session_id and delta_messages is not None
                else replay_image_blocks
            )

            if resume_session_id:
                _log_continuation_diagnostics(
                    reason=replay_reason,
                    prompt_text=prompt_text,
                    model=model,
                    affinity_key=affinity_key,
                    intent_owner=intent_owner,
                    tool_outcome=tool_outcome,
                )
            else:
                _log_full_replay_diagnostics(
                    reason=replay_reason,
                    prompt_text=full_prompt_text,
                    model=model,
                    affinity_key=affinity_key,
                    intent_owner=intent_owner,
                    tool_outcome=tool_outcome,
                )
            if self._trace is not None and replay_reason in (
                "frontier_mismatch",
                "rotation",
            ):
                self._trace_event(
                    "retry_attempt",
                    detail={
                        "reason": replay_reason,
                        "prompt_bytes": len(
                            full_prompt_text.encode("utf-8", errors="replace")
                        ),
                    },
                )

            timeout_seconds = _effective_timeout(timeout)
            started = time.monotonic()
            session_result: dict[str, Any] = {}
            sent_anchor: list[str] = []
            response_text, reasoning = self._run_prompt(
                prompt_text,
                timeout_seconds=timeout_seconds,
                model=model,
                affinity_key=affinity_key,
                resume_session_id=resume_session_id,
                full_prompt_text=full_prompt_text,
                session_result=session_result,
                native_token_hint=resume_native_token_hint,
                image_blocks=image_blocks,
                replay_image_blocks=replay_image_blocks,
                thinking_level=requested_thinking_level,
                thinking_level_source=thinking_source,
                sent_anchor=sent_anchor,
            )
            tool_calls: list[Any] = []
            cleaned_text = ""
            malformed_budget = [_MAX_MALFORMED_TOOL_CALL_CORRECTIONS]
            dropped_output_est = [0]
            tool_calls, cleaned_text, session_result, reasoning, malformed_corrections_used = (
                self._extract_with_malformed_recovery(
                    response_text,
                    active_tools,
                    session_result=session_result,
                    budget=malformed_budget,
                    model=model,
                    affinity_key=affinity_key,
                    full_prompt_text=full_prompt_text,
                    replay_image_blocks=replay_image_blocks,
                    thinking_level=requested_thinking_level,
                    thinking_level_source=thinking_source,
                    timeout_seconds=timeout_seconds,
                    started=started,
                    reasoning=reasoning,
                    dropped_output_acc=dropped_output_est,
                    sent_anchor=sent_anchor,
                )
            )
            if malformed_corrections_used and not tool_calls:
                raise RuntimeError(
                    "Antigravity ACP correction did not produce a valid Hermes tool call; "
                    "refusing to present an unverified task completion."
                )
            remaining_malformed_budget = [
                _MAX_MALFORMED_TOOL_CALL_CORRECTIONS_TOTAL - malformed_corrections_used
            ]

            (
                tool_calls,
                cleaned_text,
                active_tools,
                session_result,
                reasoning,
                context_fingerprint,
            ) = _correct_duplicate_no_progress(
                request_messages=request_messages,
                tool_calls=tool_calls,
                cleaned_text=cleaned_text,
                active_tools=active_tools,
                session_result=session_result,
                reasoning=reasoning,
                context_fingerprint=context_fingerprint,
                remaining_malformed_budget=remaining_malformed_budget,
                dropped_output_est=dropped_output_est,
                model=model,
                tool_choice=tool_choice,
                affinity_key=affinity_key,
                replay_image_blocks=replay_image_blocks,
                thinking_level=requested_thinking_level,
                thinking_level_source=thinking_source,
                timeout_seconds=timeout_seconds,
                started=started,
                sent_anchor=sent_anchor,
                llm_backend_postprocessing=self._llm_backend_postprocessing,
                format_messages_fn=_format_messages_as_prompt,
                run_prompt_fn=self._run_prompt,
                extract_with_malformed_recovery_fn=self._extract_with_malformed_recovery,
            )

            if (
                not self._llm_backend_postprocessing
                and _requires_auditable_read_evidence(request_messages)
                and not _completed_hermes_read_evidence(request_messages)
                and not _native_completed_read_evidence(
                    dict(session_result.get("native_activity") or {})
                )
                and not _pending_read_tool_call(tool_calls)
            ):
                for _read_evidence_attempt in range(_MAX_READ_EVIDENCE_CORRECTIONS):
                    remaining = timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        break
                    prior_session_id = str(session_result.get("session_id") or "").strip()
                    correction_full_prompt = (
                        f"{full_prompt_text}\n\nPrevious ungrounded review output (not accepted):\n{cleaned_text}"
                        f"\n\n{_READ_EVIDENCE_CORRECTION}"
                    )
                    dropped_output_est[0] += (
                        estimate_tokens(cleaned_text)
                        + estimate_tokens(reasoning or "")
                        + estimate_tokens(_READ_EVIDENCE_CORRECTION)
                        + sum(
                            estimate_tokens(str(getattr(getattr(c, "function", None), "name", "") or ""))
                            + estimate_tokens(str(getattr(getattr(c, "function", None), "arguments", "") or ""))
                            for c in (tool_calls or [])
                        )
                    )
                    correction_result: dict[str, Any] = {}
                    logger.warning(
                        "Antigravity ACP review response lacked required source-read evidence; "
                        "requesting one grounded inspection turn."
                    )
                    response_text, reasoning = self._run_prompt(
                        _READ_EVIDENCE_CORRECTION,
                        timeout_seconds=remaining,
                        model=model,
                        affinity_key=affinity_key,
                        resume_session_id=prior_session_id,
                        full_prompt_text=correction_full_prompt,
                        session_result=correction_result,
                        image_blocks=(),
                        replay_image_blocks=replay_image_blocks,
                        thinking_level=requested_thinking_level,
                        thinking_level_source=thinking_source,
                        sent_anchor=sent_anchor,
                    )
                    if correction_result.get("session_rebuilt"):
                        dropped_output_est[0] = 0
                    tool_calls, cleaned_text, session_result, reasoning, _used = (
                        self._extract_with_malformed_recovery(
                            response_text,
                            active_tools,
                            session_result=correction_result,
                            budget=remaining_malformed_budget,
                            model=model,
                            affinity_key=affinity_key,
                            full_prompt_text=correction_full_prompt,
                            replay_image_blocks=replay_image_blocks,
                            thinking_level=requested_thinking_level,
                            thinking_level_source=thinking_source,
                            timeout_seconds=timeout_seconds,
                            started=started,
                            reasoning=reasoning,
                            dropped_output_acc=dropped_output_est,
                            sent_anchor=sent_anchor,
                        )
                    )
                    if _pending_read_tool_call(tool_calls) or _native_completed_read_evidence(
                        dict(session_result.get("native_activity") or {})
                    ):
                        break
                if (
                    not _pending_read_tool_call(tool_calls)
                    and not _native_completed_read_evidence(
                        dict(session_result.get("native_activity") or {})
                    )
                ):
                    raise RuntimeError(
                        "Antigravity ACP refused to provide the auditable source-read evidence required by "
                        "the active review request; refusing to surface an ungrounded review as completed."
                    )

            turn_carried_media = bool(replay_image_blocks)
            if (
                not tool_calls
                and not turn_carried_media
                and not self._llm_backend_postprocessing
            ):
                missing_artifacts = _missing_claimed_scratch_artifacts(cleaned_text)
                for _artifact_attempt in range(_MAX_ARTIFACT_CLAIM_CORRECTIONS):
                    if not missing_artifacts:
                        break
                    remaining = timeout_seconds - (time.monotonic() - started)
                    if remaining <= 0:
                        break
                    missing_lines = "\n".join(f"- {path}" for path in missing_artifacts)
                    correction_prompt = (
                        f"{_ARTIFACT_CLAIM_CORRECTION}\n\n"
                        f"Fresh filesystem verification says these claimed paths are missing:\n{missing_lines}"
                    )
                    correction_full_prompt = (
                        f"{full_prompt_text}\n\nPrevious final answer (not accepted):\n{cleaned_text}"
                        f"\n\n{correction_prompt}"
                    )
                    dropped_output_est[0] += (
                        estimate_tokens(cleaned_text)
                        + estimate_tokens(reasoning or "")
                        + estimate_tokens(correction_prompt)
                        + sum(
                            estimate_tokens(str(getattr(getattr(c, "function", None), "name", "") or ""))
                            + estimate_tokens(str(getattr(getattr(c, "function", None), "arguments", "") or ""))
                            for c in (tool_calls or [])
                        )
                    )
                    prior_session_id = str(session_result.get("session_id") or "").strip()
                    correction_result = {}
                    logger.warning(
                        "Antigravity ACP final answer claimed %d missing scratch artifact(s); "
                        "requesting one grounded correction.",
                        len(missing_artifacts),
                    )
                    response_text, reasoning = self._run_prompt(
                        correction_prompt,
                        timeout_seconds=remaining,
                        model=model,
                        affinity_key=affinity_key,
                        resume_session_id=prior_session_id,
                        full_prompt_text=correction_full_prompt,
                        session_result=correction_result,
                        image_blocks=(),
                        replay_image_blocks=replay_image_blocks,
                        thinking_level=requested_thinking_level,
                        thinking_level_source=thinking_source,
                        sent_anchor=sent_anchor,
                    )
                    if correction_result.get("session_rebuilt"):
                        dropped_output_est[0] = 0
                    tool_calls, cleaned_text, session_result, reasoning, _used = (
                        self._extract_with_malformed_recovery(
                            response_text,
                            active_tools,
                            session_result=correction_result,
                            budget=remaining_malformed_budget,
                            model=model,
                            affinity_key=affinity_key,
                            full_prompt_text=correction_full_prompt,
                            replay_image_blocks=replay_image_blocks,
                            thinking_level=requested_thinking_level,
                            thinking_level_source=thinking_source,
                            timeout_seconds=timeout_seconds,
                            started=started,
                            reasoning=reasoning,
                            dropped_output_acc=dropped_output_est,
                            sent_anchor=sent_anchor,
                        )
                    )
                    if tool_calls:
                        missing_artifacts = ()
                        break
                    missing_artifacts = _missing_claimed_scratch_artifacts(cleaned_text)
                if missing_artifacts:
                    missing_text = ", ".join(str(path) for path in missing_artifacts)
                    raise RuntimeError(
                        "Antigravity ACP final answer still claims scratch artifacts that do not exist "
                        f"after grounded correction: {missing_text}"
                    )

            native_activity = dict(session_result.get("native_activity") or {})
            native_failures = any(
                str(item.get("status") or "").strip().lower() in {"failed", "error", "failure"}
                for item in native_activity.get("native_tool_calls") or []
                if isinstance(item, dict)
            )
            if (
                not tool_calls
                and _claims_completed_live_verification(cleaned_text)
                and (_latest_tool_result_failed(request_messages) or native_failures)
            ):
                raise RuntimeError(
                    "Antigravity ACP final answer claimed completed live verification "
                    "despite failed tool execution; refusing an unsupported PASS. "
                    "Retry the failed tool or report verification incomplete."
                )

            _mint_unique_tool_call_ids(tool_calls, request_messages)
            tool_bridge_activity = _tool_bridge_activity(
                active_tools, request_messages, tool_calls
            )
            logger.info(
                "Antigravity ACP Hermes tool bridge telemetry %s",
                json.dumps(tool_bridge_activity, sort_keys=True, separators=(",", ":")),
            )

            for overlay in policy_overlays:
                enforce = getattr(overlay, "enforce_filled_order_claim", None)
                if enforce is not None:
                    enforce(
                        cleaned_text,
                        request_messages,
                        has_tool_calls=bool(tool_calls),
                        render_content=_render_message_content,
                    )

            session_id = str(session_result.get("session_id") or "").strip()
            resumed = bool(session_result.get("resumed"))
            session_continuity = bool(
                affinity_key
                and session_id
                and resumed
                and resume_session_id
                and prior_state is not None
                and session_id == str(prior_state.session_id or "")
            )
            occupancy_est = (
                prior_native_tokens
                if session_continuity
                else estimate_tokens(
                    sent_anchor[0] if sent_anchor else full_prompt_text
                )
            )
            occupancy_est += image_estimate_tokens(
                len(image_blocks)
                if (session_continuity and delta_messages is not None)
                else len(replay_image_blocks)
            )
            usage_reasoning_est = estimate_tokens(reasoning or "")
            usage_output_est = (
                estimate_tokens(cleaned_text)
                + usage_reasoning_est
                + dropped_output_est[0]
                + sum(
                    estimate_tokens(str(getattr(getattr(call, "function", None), "name", "") or ""))
                    + estimate_tokens(str(getattr(getattr(call, "function", None), "arguments", "") or ""))
                    for call in (tool_calls or [])
                )
            )
            native_tokens = min(
                occupancy_est + usage_output_est,
                _native_token_limit(model),
            )
            if affinity_key and session_id:
                denied_request_fingerprint = ""
                if session_result.get("permission_denied"):
                    denied_request_msg = next(
                        (
                            message
                            for message in reversed(request_messages)
                            if isinstance(message, dict)
                            and str(message.get("role") or "").strip().lower() == "user"
                        ),
                        None,
                    )
                    if denied_request_msg is not None:
                        denied_request_fingerprint = _message_fingerprint(denied_request_msg)
                state = ACPConversationState(
                    session_id=session_id,
                    context_fingerprint=context_fingerprint,
                    request_fingerprints=tuple(
                        _message_fingerprint(message)
                        for message in request_messages
                        if isinstance(message, dict)
                    ),
                    response_fingerprint=_response_fingerprint(cleaned_text, tool_calls),
                    updated_at=time.time(),
                    native_tokens=native_tokens,
                    denied_request_fingerprint=denied_request_fingerprint,
                    effective_model=str(session_result.get("effective_model") or ""),
                )
                conversation_registry.put(affinity_key, state)

            native_reasoning_details = _native_tool_reasoning_details(native_activity)
            message = SimpleNamespace(
                content=cleaned_text,
                tool_calls=tool_calls,
                reasoning=reasoning or None,
                reasoning_content=reasoning or None,
                reasoning_details=native_reasoning_details or None,
            )
            usage_prompt_est = occupancy_est
            completion = SimpleNamespace(
                antigravity_native_activity=native_activity,
                antigravity_tool_bridge=tool_bridge_activity,
                antigravity_usage_telemetry=_build_usage_telemetry(
                    model=session_result.get("effective_model") or model,
                    session_id=session_id,
                    turn_id_hash=session_result.get("turn_id_hash"),
                    context_occupancy=session_result.get("context_occupancy"),
                    turn_consumption=session_result.get("turn_consumption"),
                ),
                choices=[
                    SimpleNamespace(
                        message=message,
                        finish_reason="tool_calls" if tool_calls else "stop",
                    )
                ],
                usage=estimated_completion_usage(
                    usage_prompt_est, usage_output_est, usage_reasoning_est
                ),
                model=session_result.get("effective_model") or model or "antigravity-acp",
            )
            result = completion_to_stream_chunks(completion) if stream else completion
            return result
        finally:
            _cleanup_temp_video_files(temp_video_files)

    def _spawn(
        self,
        *,
        affinity_key: str = "",
        pin_affinity: bool = False,
        session_id: str = "",
        model: str | None = None,
    ) -> subprocess.Popen[str]:
        def _mark_open() -> None:
            self.is_closed = False

        return _acp_transport.spawn_acp_process(
            acp_command=self._acp_command,
            acp_args=self._acp_args,
            acp_cwd=self._acp_cwd,
            llm_backend_postprocessing=self._llm_backend_postprocessing,
            trace_enabled=self._trace is not None,
            active_process_lock=self._active_process_lock,
            active_processes=self._active_processes,
            on_started=_mark_open,
            build_subprocess_env_fn=_build_subprocess_env,
            read_par_pin_fn=_read_par_pin,
            windows_hide_flags_fn=_windows_hide_flags,
            affinity_key=affinity_key,
            pin_affinity=pin_affinity,
            session_id=session_id,
            model=model,
        )

    @contextlib.contextmanager
    def _session(
        self,
        timeout_seconds: float,
        *,
        allow_file_requests: bool = True,
        affinity_key: str = "",
        resume_session_id: str = "",
        model: str | None = None,
        activity_stats_out: dict[str, Any] | None = None,
        strict_same_session: bool = False,
    ) -> Iterator[tuple[dict[str, Any], Callable[..., Any], dict[str, Any]]]:
        with _acp_transport.acp_session(
            timeout_seconds,
            acp_command=self._acp_command,
            acp_args=self._acp_args,
            acp_cwd=self._acp_cwd,
            active_process_lock=self._active_process_lock,
            get_cancel_epoch_fn=lambda: self._cancel_epoch,
            trace=self._trace,
            trace_inflight=self._trace_inflight,
            trace_event_fn=self._trace_event,
            warm_acquire_fn=self._warm_acquire,
            warm_park_fn=self._warm_park,
            release_process_fn=self._release_process,
            spawn_fn=self._spawn,
            handle_server_message_fn=self._handle_server_message,
            read_par_pin_fn=_read_par_pin,
            is_dead=proc_dead_unreaped,
            exit_status_fn=proc_exit_status_unreaped,
            allow_file_requests=allow_file_requests,
            affinity_key=affinity_key,
            resume_session_id=resume_session_id,
            model=model,
            activity_stats_out=activity_stats_out,
            strict_same_session=strict_same_session,
        ) as session_bundle:
            yield session_bundle

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        try:
            with self._session(
                timeout_seconds, allow_file_requests=False
            ) as (session, _, _activity_stats):
                return _session_model_ids(session)
        finally:
            self.close()

    def session_model_surface(
        self, *, timeout_seconds: float = 15.0
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """``(config_option_entries, legacy_available_model_entries)`` from one live session."""
        try:
            with self._session(
                timeout_seconds, allow_file_requests=False
            ) as (session, _, _activity_stats):
                config_entries = [
                    entry
                    for option in _model_config_options(session)
                    for entry in (option.get("options") or [])
                    if isinstance(entry, dict)
                ]
                legacy_entries = [
                    entry
                    for entry in ((session.get("models") or {}).get("availableModels") or [])
                    if isinstance(entry, dict)
                ]
                return config_entries, legacy_entries
        finally:
            self.close()

    def _extract_with_malformed_recovery(
        self,
        response_text: str,
        tools: list[dict[str, Any]] | None,
        *,
        session_result: dict[str, Any],
        budget: list[int],
        model: str | None,
        affinity_key: str,
        full_prompt_text: str,
        replay_image_blocks: tuple[dict[str, str], ...],
        thinking_level: str | None,
        timeout_seconds: float,
        thinking_level_source: str = "request",
        started: float,
        reasoning: str = "",
        dropped_output_acc: list[int] | None = None,
        sent_anchor: list[str] | None = None,
    ) -> tuple[list[Any], str, dict[str, Any], str, int]:
        """Extract advertised tool calls, correcting malformed envelopes in-session."""
        return _extract_with_malformed_recovery_impl(
            response_text,
            tools,
            session_result=session_result,
            budget=budget,
            model=model,
            affinity_key=affinity_key,
            full_prompt_text=full_prompt_text,
            replay_image_blocks=replay_image_blocks,
            thinking_level=thinking_level,
            timeout_seconds=timeout_seconds,
            thinking_level_source=thinking_level_source,
            started=started,
            reasoning=reasoning,
            dropped_output_acc=dropped_output_acc,
            sent_anchor=sent_anchor,
            run_prompt_fn=self._run_prompt,
            trace_event_fn=self._trace_event,
            extract_advertised_fn=_extract_advertised_tool_calls,
            log=logger,
        )

    def _run_prompt(
        self,
        prompt_text: str,
        *,
        timeout_seconds: float,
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
        trace_token = self._begin_trace_request()
        try:
            return self._run_prompt_traced(
                prompt_text,
                timeout_seconds=timeout_seconds,
                model=model,
                affinity_key=affinity_key,
                resume_session_id=resume_session_id,
                full_prompt_text=full_prompt_text,
                session_result=session_result,
                native_token_hint=native_token_hint,
                image_blocks=image_blocks,
                replay_image_blocks=replay_image_blocks,
                thinking_level=thinking_level,
                thinking_level_source=thinking_level_source,
                strict_same_session=strict_same_session,
                sent_anchor=sent_anchor,
            )
        finally:
            self._end_trace_request(trace_token)

    def _run_prompt_traced(
        self,
        prompt_text: str,
        *,
        timeout_seconds: float,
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
        return _acp_transport.run_prompt_traced(
            prompt_text,
            timeout_seconds=timeout_seconds,
            rate_limit_retries=self._rate_limit_retries,
            run_prompt_once_fn=self._run_prompt_once,
            trace_event_fn=self._trace_event,
            model=model,
            affinity_key=affinity_key,
            resume_session_id=resume_session_id,
            full_prompt_text=full_prompt_text,
            session_result=session_result,
            native_token_hint=native_token_hint,
            image_blocks=image_blocks,
            replay_image_blocks=replay_image_blocks,
            thinking_level=thinking_level,
            thinking_level_source=thinking_level_source,
            strict_same_session=strict_same_session,
            sent_anchor=sent_anchor,
        )

    def _run_prompt_once(
        self,
        prompt_text: str,
        *,
        timeout_seconds: float,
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
        return _acp_transport.run_prompt_once(
            prompt_text,
            timeout_seconds=timeout_seconds,
            session_ctx_fn=self._session,
            wire_media_blocks_fn=_wire_media_blocks,
            model=model,
            affinity_key=affinity_key,
            resume_session_id=resume_session_id,
            session_result=session_result,
            activity_out=activity_out,
            image_blocks=image_blocks,
            thinking_level=thinking_level,
            thinking_level_source=thinking_level_source,
            strict_same_session=strict_same_session,
        )

    def _handle_server_message(
        self,
        msg: dict[str, Any],
        *,
        process: subprocess.Popen[str],
        cwd: str,
        text_parts: list[str] | None,
        reasoning_parts: list[str] | None,
        allow_file_requests: bool = True,
        activity_stats: dict[str, Any] | None = None,
    ) -> bool:
        return _acp_transport.handle_server_message(
            msg,
            process=process,
            cwd=cwd,
            text_parts=text_parts,
            reasoning_parts=reasoning_parts,
            allow_file_requests=allow_file_requests,
            activity_stats=activity_stats,
            capture_usage_delta_fn=_capture_usage_delta,
        )
