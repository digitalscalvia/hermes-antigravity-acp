"""Single owner of durable per-session ACP usage totals and drop counters.

Both the Parked-MCP engine (this subpackage) and the Replay engine (via
``conversation_state.py``) persist observed ``usage_update.used`` deltas through
this module into ``$HERMES_HOME/cache/antigravity-acp-sessions.json`` (or
``HERMES_ANTIGRAVITY_ACP_STATE_FILE``).

Location note: this lives in ``parked/`` because the ``design_c`` test lane
bootstraps this subpackage standalone (as ``antigravity_acp_mcp``) and must not
import from the parent package; ``conversation_state.py`` imports from
``.parked.usage_store``.  It is shared persistence, not parked-private policy.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from . import plugin_config as _plugin_config
from ._upstream import get_hermes_home
from .usage_contract import nonnegative_usage_number, usage_update_valid

logger = logging.getLogger(__name__)

STATE_VERSION = 1
PARKED_STATE_VERSION = 1
PARKED_STATE_FILE_ENV = "HERMES_ANTIGRAVITY_ACP_PARKED_STATE_FILE"
PARKED_DISK_RESUME_ENV = "HERMES_ANTIGRAVITY_ACP_PARKED_DISK_RESUME"
PARKED_RESUME_TTL_ENV = "HERMES_ANTIGRAVITY_ACP_PARKED_RESUME_TTL_SECONDS"
DEFAULT_PARKED_RESUME_TTL_SECONDS = 7 * 24 * 60 * 60
_DEFAULT_PARKED_MAX_ENTRIES = 512
_MAX_SEEN_SYS_DIGESTS = 256
_DISABLED_FLAG_TOKENS = frozenset({"0", "false", "off", "no", "disabled"})
USAGE_TOTALS_SCHEMA = "antigravity-acp-usage-totals-v1"
# Accumulation-semantics marker stamped on totals entries.  Issue #102 retired
# the behavioral verdict system; sums are honestly labeled as unverified server
# semantics everywhere (readers must treat them as observed processing, never
# billing or occupancy).  A legacy entry that later receives a delta keeps the
# key ABSENT when its stored sum mixes pre-marker history.
USAGE_TOTALS_SEMANTICS = "unverified_server_semantics"
USAGE_TOTALS_PROVENANCE = (
    "acp.usage_update.delta_sum(main-agent-only, may under-report, semantics unverified)"
)
UNATTRIBUTED_MODEL = "__unattributed__"
USAGE_FRAME_COUNTER_KEYS = (
    "frames_seen",
    "dropped_invalid",
    "dropped_no_session_identity",
    "dropped_no_native_session",
    "dropped_outside_prompt_turn",
    "dropped_zero",
)

# Shared process-wide lock across both engines and ConversationStateRegistry so
# concurrent state saves and usage-total updates never race (including on
# platforms without fcntl.flock).
store_lock = threading.RLock()


def state_path() -> Path:
    if override := os.environ.get("HERMES_ANTIGRAVITY_ACP_STATE_FILE", "").strip():
        return Path(override).expanduser()
    return get_hermes_home() / "cache" / "antigravity-acp-sessions.json"


@contextlib.contextmanager
def cross_process_lock(path: Path) -> Iterator[None]:
    """Best-effort process lock; thread locking still applies on every platform."""
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        with contextlib.suppress(OSError):
            os.chmod(lock_path, 0o600)
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows fallback
            fcntl = None
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def read_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        # The checkpoint is optional telemetry: an unreadable file is treated
        # as empty and the next atomic write replaces it.  A corrupt store
        # must never abort a completion.  ValueError covers every data-shaped
        # parse failure: JSONDecodeError, UnicodeDecodeError, and CPython's
        # >4300-digit int literal limit (a plain ValueError, not a
        # JSONDecodeError).
        return {"version": STATE_VERSION, "states": {}}
    if not isinstance(payload, dict) or payload.get("version") != STATE_VERSION:
        return {"version": STATE_VERSION, "states": {}}
    raw_states = payload.get("states")
    if not isinstance(raw_states, dict):
        return {"version": STATE_VERSION, "states": {}}
    decoded: dict[str, Any] = {
        "version": STATE_VERSION,
        # Keep the original states payload intact when changing usage totals.
        "states": raw_states,
    }
    raw_totals = payload.get("usage_totals")
    if isinstance(raw_totals, dict):
        decoded["usage_totals"] = {
            key: value
            for key, value in raw_totals.items()
            if isinstance(key, str) and isinstance(value, dict)
        }
    raw_counters = payload.get("usage_drop_counters")
    if isinstance(raw_counters, dict):
        decoded["usage_drop_counters"] = {
            key: value
            for key, value in raw_counters.items()
            if isinstance(key, str)
            and isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
        }
    return decoded


def write_payload(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            # ensure_ascii=True keeps the file pure ASCII: a lone surrogate
            # loaded from hostile/corrupt data round-trips as a \uXXXX escape
            # instead of raising UnicodeEncodeError at dump time.
            json.dump(payload, fh, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
        # Persist the rename itself where the filesystem supports directory fsync.
        with contextlib.suppress(OSError):
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp_path.unlink()


def opaque_native_session_id(value: Any) -> str | None:
    normalized = str(value or "").strip()
    if not normalized:
        return None
    material = f"antigravity-acp-permission\0native-session\0{normalized}"
    return "sha256:" + hashlib.sha256(
        material.encode("utf-8", errors="surrogatepass")
    ).hexdigest()


def add_usage_delta(
    hermes_session_id: str,
    *,
    model: str,
    used: int | float,
    native_session_id_hash: str,
) -> None:
    """Atomically add one observed ACP usage delta for an explicit Hermes session."""
    session_id = str(hermes_session_id or "").strip()
    model_name = str(model or "").strip()
    native_hash = str(native_session_id_hash or "").strip()
    if (
        not session_id
        or not model_name
        or not native_hash.startswith("sha256:")
        or not nonnegative_usage_number(used)
    ):
        return

    path = state_path()
    with store_lock:
        try:
            with cross_process_lock(path):
                payload = read_payload(path)
                raw_totals = payload.get("usage_totals")
                totals = raw_totals if isinstance(raw_totals, dict) else {}
                previous = totals.get(session_id)
                now = time.time()
                if (
                    isinstance(previous, dict)
                    and previous.get("schema") == USAGE_TOTALS_SCHEMA
                    and previous.get("hermes_session_id") == session_id
                    and nonnegative_usage_number(previous.get("summed_tokens"))
                    and isinstance(previous.get("frames_observed"), int)
                    and not isinstance(previous.get("frames_observed"), bool)
                    and previous["frames_observed"] >= 0
                    and nonnegative_usage_number(previous.get("first_seen"))
                ):
                    previous_sum = previous["summed_tokens"]
                    summed_tokens = previous_sum + used
                    frames_observed = previous["frames_observed"] + 1
                    first_seen = previous["first_seen"]
                    accumulated = True

                    raw_by_model = previous.get("by_model")
                    if isinstance(raw_by_model, dict) and all(
                        isinstance(name, str)
                        and name
                        and nonnegative_usage_number(tokens)
                        for name, tokens in raw_by_model.items()
                    ):
                        by_model = dict(raw_by_model)
                        attributed_tokens = sum(by_model.values())
                        if attributed_tokens <= previous_sum:
                            unattributed_tokens = previous_sum - attributed_tokens
                            if unattributed_tokens:
                                by_model[UNATTRIBUTED_MODEL] = (
                                    by_model.get(UNATTRIBUTED_MODEL, 0)
                                    + unattributed_tokens
                                )
                        else:
                            by_model = {UNATTRIBUTED_MODEL: previous_sum}
                    elif (
                        previous["frames_observed"] == 1
                        and isinstance(previous.get("model"), str)
                        and previous["model"].strip()
                    ):
                        # A legacy one-frame total is safely attributable;
                        # older multi-frame scalar totals may already mix models.
                        by_model = {previous["model"].strip(): previous_sum}
                    elif previous_sum:
                        by_model = {UNATTRIBUTED_MODEL: previous_sum}
                    else:
                        by_model = {}
                else:
                    summed_tokens = used
                    frames_observed = 1
                    first_seen = now
                    by_model = {}
                    accumulated = False

                if not nonnegative_usage_number(summed_tokens):
                    return
                by_model[model_name] = by_model.get(model_name, 0) + used
                aggregate_model = (
                    model_name if set(by_model) == {model_name} else None
                )
                totals[session_id] = {
                    "schema": USAGE_TOTALS_SCHEMA,
                    "hermes_session_id": session_id,
                    "model": aggregate_model,
                    "summed_tokens": summed_tokens,
                    "by_model": by_model,
                    "frames_observed": frames_observed,
                    "first_seen": first_seen,
                    "last_seen": now,
                    "native_session_id_hash": native_hash,
                    "provenance": USAGE_TOTALS_PROVENANCE,
                }
                # Issue #33 R2: stamp the semantics marker only when the whole
                # accumulated total is produced under this contract (fresh entry,
                # or an entry already carrying it).
                if not accumulated or "semantics" in (previous or {}):
                    totals[session_id]["semantics"] = USAGE_TOTALS_SEMANTICS
                payload["usage_totals"] = totals
                write_payload(path, payload)
        except (OSError, ValueError, OverflowError) as exc:
            # Data-dependent serialization/arithmetic failure (e.g. a stored
            # >4300-digit counter or a 10**400 total meeting a float delta) is
            # a telemetry loss, never a completion failure.
            logger.warning(
                "Antigravity ACP usage totals checkpoint write failed; "
                "response continues without the latest usage total: %s",
                exc,
            )


def note_usage_frame(key: str) -> None:
    """Persist one usage_update frame decision for diagnostics.

    Counters live additively beside ``usage_totals`` in the same store; a
    counter write failure never breaks the response path.
    """
    if key not in USAGE_FRAME_COUNTER_KEYS:
        return
    path = state_path()
    with store_lock:
        try:
            with cross_process_lock(path):
                payload = read_payload(path)
                counters = payload.get("usage_drop_counters")
                counters = dict(counters) if isinstance(counters, dict) else {}
                current = counters.get(key)
                counted = (
                    current
                    if isinstance(current, int) and not isinstance(current, bool) and current >= 0
                    else 0
                )
                counters[key] = counted + 1
                payload["usage_drop_counters"] = counters
                write_payload(path, payload)
        except (OSError, ValueError, OverflowError) as exc:
            logger.warning(
                "Antigravity ACP usage frame counters checkpoint write failed; "
                "response continues without the diagnostic counter: %s",
                exc,
            )


def record_in_turn_usage_delta(
    update: Any,
    *,
    hermes_session_id: str,
    model: str,
    native_session_id: str,
) -> None:
    """Validate and persist one in-turn ``usage_update`` frame carrying ``used``."""
    if (
        not isinstance(update, dict)
        or str(update.get("sessionUpdate") or "").strip() != "usage_update"
        or "used" not in update
    ):
        return
    note_usage_frame("frames_seen")
    if not usage_update_valid(update):
        note_usage_frame("dropped_invalid")
        return
    if update["used"] == 0:
        note_usage_frame("dropped_zero")
        return
    session_id = str(hermes_session_id or "").strip()
    if not session_id:
        note_usage_frame("dropped_no_session_identity")
        return
    native_hash = opaque_native_session_id(native_session_id)
    if not native_hash:
        note_usage_frame("dropped_no_native_session")
        return
    add_usage_delta(
        session_id,
        model=str(model or "").strip() or "antigravity-acp",
        used=update["used"],
        native_session_id_hash=native_hash,
    )


# ---- Parked-MCP disk-resume checkpoints (metadata & SHA-256 fingerprints only) ------------------------------


def parked_state_path(
    *,
    owner_home: str = "",
    source_env: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve the profile-scoped Parked-MCP resume checkpoint path, or None when unanchored."""
    env_view = source_env if source_env is not None else os.environ
    override = str(env_view.get(PARKED_STATE_FILE_ENV, "") or os.environ.get(PARKED_STATE_FILE_ENV, "") or "").strip()
    if override:
        return Path(override).expanduser()
    resolved_home = str(owner_home or "").strip()
    if not resolved_home:
        return None
    return Path(resolved_home).expanduser() / "cache" / "antigravity-acp-parked-sessions.json"


def parked_resume_enabled(source_env: Mapping[str, str] | None = None) -> bool:
    """Default ON; disabled by ``0``/``false``/``off``/``no``/``disabled`` or ``parked_disk_resume: false``."""
    env_view = source_env if source_env is not None else os.environ
    raw = str(env_view.get(PARKED_DISK_RESUME_ENV, "") or "").strip().lower()
    if raw:
        return raw not in _DISABLED_FLAG_TOKENS
    cfg = _plugin_config.get_setting("parked_disk_resume")
    if isinstance(cfg, bool):
        return cfg
    return True


def parked_resume_ttl_seconds(source_env: Mapping[str, str] | None = None) -> float:
    """Disk checkpoint TTL in seconds (default 7 days; ``0`` disables resume)."""
    return _plugin_config.resolve_float(
        "parked_resume_ttl_seconds",
        PARKED_RESUME_TTL_ENV,
        float(DEFAULT_PARKED_RESUME_TTL_SECONDS),
        minimum=0.0,
        source_env=source_env,
    )


def _parked_key_hash(conversation_key: str) -> str:
    return hashlib.sha256(conversation_key.encode("utf-8", errors="surrogatepass")).hexdigest()


def _read_parked_payload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        return {"version": PARKED_STATE_VERSION, "entries": {}}
    if not isinstance(payload, dict) or payload.get("version") != PARKED_STATE_VERSION:
        return {"version": PARKED_STATE_VERSION, "entries": {}}
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, dict):
        return {"version": PARKED_STATE_VERSION, "entries": {}}
    return {"version": PARKED_STATE_VERSION, "entries": dict(raw_entries)}


def _validate_parked_entry(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    session_id = str(raw.get("session_id") or "").strip()
    scope = str(raw.get("scope") or "").strip()
    prefix_fp = str(raw.get("prefix_fp") or "").strip()
    tools_fp = str(raw.get("tools_fp") or "").strip()
    fence = str(raw.get("fence") or "").strip()
    consumed = raw.get("consumed")
    updated_at = raw.get("updated_at")
    if (
        not session_id
        or not prefix_fp
        or not tools_fp
        or not fence
        or not isinstance(consumed, int)
        or isinstance(consumed, bool)
        or consumed <= 0
        or not nonnegative_usage_number(updated_at)
        or updated_at <= 0
    ):
        return None
    sent_est = raw.get("sent_est", 0)
    gen_output_est = raw.get("gen_output_est", 0)
    image_count = raw.get("image_count", 0)
    if (
        not isinstance(sent_est, int) or isinstance(sent_est, bool) or sent_est < 0
        or not isinstance(gen_output_est, int) or isinstance(gen_output_est, bool) or gen_output_est < 0
        or not isinstance(image_count, int) or isinstance(image_count, bool) or image_count < 0
    ):
        return None
    raw_seen = raw.get("seen_sys_msgs")
    seen_sys_msgs: list[str] = []
    if isinstance(raw_seen, list):
        for item in raw_seen[:_MAX_SEEN_SYS_DIGESTS]:
            if isinstance(item, str) and len(item) == 64:
                seen_sys_msgs.append(item)
    return {
        "session_id": session_id,
        "scope": scope,
        "consumed": consumed,
        "prefix_fp": prefix_fp,
        "tools_fp": tools_fp,
        "model": str(raw.get("model") or ""),
        "effective_model": str(raw.get("effective_model") or "").strip(),
        "fence": fence,
        "sent_est": sent_est,
        "gen_output_est": gen_output_est,
        "image_count": image_count,
        "seen_sys_msgs": seen_sys_msgs,
        "updated_at": float(updated_at),
    }


def _purge_parked_entries(
    entries: dict[str, Any],
    *,
    now: float,
    ttl_seconds: float,
    max_entries: int,
) -> dict[str, dict[str, Any]]:
    cutoff = now - max(0.0, float(ttl_seconds))
    valid: dict[str, dict[str, Any]] = {}
    for k, raw in entries.items():
        if not isinstance(k, str):
            continue
        decoded = _validate_parked_entry(raw)
        if decoded is None or decoded["updated_at"] < cutoff:
            continue
        valid[k] = decoded
    if len(valid) > max_entries:
        oldest = sorted(valid.items(), key=lambda item: item[1]["updated_at"])
        for k, _ in oldest[: len(valid) - max_entries]:
            valid.pop(k, None)
    return valid


def load_parked_checkpoint(
    path: Path | None,
    conversation_key: str,
    *,
    expected_scope: str,
    ttl_seconds: float,
) -> dict[str, Any] | None:
    """Load one validated Parked-MCP resume checkpoint from disk, or None."""
    if path is None or not conversation_key or ttl_seconds <= 0:
        return None
    key_hash = _parked_key_hash(conversation_key)
    with store_lock:
        payload = _read_parked_payload(path)
    decoded = _validate_parked_entry(payload["entries"].get(key_hash))
    if decoded is None:
        return None
    if decoded["scope"] != str(expected_scope or "").strip():
        return None
    if time.time() - decoded["updated_at"] > ttl_seconds:
        return None
    return decoded


def save_parked_checkpoint(
    path: Path | None,
    conversation_key: str,
    entry: Mapping[str, Any],
    *,
    ttl_seconds: float,
    max_entries: int = _DEFAULT_PARKED_MAX_ENTRIES,
) -> None:
    """Atomically persist one Parked-MCP idle checkpoint (metadata/hashes only)."""
    if path is None or not conversation_key or ttl_seconds <= 0:
        return
    decoded = _validate_parked_entry(dict(entry))
    if decoded is None:
        return
    key_hash = _parked_key_hash(conversation_key)
    with store_lock:
        try:
            with cross_process_lock(path):
                payload = _read_parked_payload(path)
                entries = _purge_parked_entries(
                    payload["entries"],
                    now=time.time(),
                    ttl_seconds=ttl_seconds,
                    max_entries=max(1, int(max_entries)),
                )
                existing = entries.get(key_hash)
                if existing is None or decoded["updated_at"] >= existing["updated_at"]:
                    entries[key_hash] = decoded
                entries = _purge_parked_entries(
                    entries,
                    now=time.time(),
                    ttl_seconds=ttl_seconds,
                    max_entries=max(1, int(max_entries)),
                )
                write_payload(path, {"version": PARKED_STATE_VERSION, "entries": entries})
        except (OSError, ValueError, OverflowError) as exc:
            logger.warning("acp-mcp: parked resume checkpoint write failed: %s", exc)


def delete_parked_checkpoint(path: Path | None, conversation_key: str) -> None:
    """Remove one Parked-MCP checkpoint from disk (fail-open on I/O errors)."""
    if path is None or not conversation_key or not path.exists():
        return
    key_hash = _parked_key_hash(conversation_key)
    with store_lock:
        try:
            with cross_process_lock(path):
                payload = _read_parked_payload(path)
                if key_hash not in payload["entries"]:
                    return
                payload["entries"].pop(key_hash, None)
                write_payload(path, {"version": PARKED_STATE_VERSION, "entries": payload["entries"]})
        except (OSError, ValueError, OverflowError) as exc:
            logger.debug("acp-mcp: parked resume checkpoint delete failed: %s", exc)
