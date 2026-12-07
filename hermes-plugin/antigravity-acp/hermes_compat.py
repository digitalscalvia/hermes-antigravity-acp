"""Narrow adapter for Hermes host integrations used by the ACP provider.

The provider's public boundary is ``ProviderProfile.create_client`` plus ACP
JSON-RPC. Hermes-only conveniences and policy hooks stay here so upstream
module moves have one compatibility surface. Security policy is never
reimplemented here: missing file-safety APIs are surfaced to the client, which
fails closed. The subprocess fallback remains an explicit environment allowlist
in ``client.py``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, MutableMapping


def hermes_runtime_present() -> bool:
    """Whether this process has loaded Hermes' public provider or a runtime package."""
    providers = sys.modules.get("providers")
    if providers is not None and getattr(providers, "__file__", None):
        return True
    return any(
        sys.modules.get(name) is not None
        for name in ("agent", "gateway", "tools", "hermes_constants")
    )


def _active_hermes_session() -> bool:
    """Fail closed when an active Hermes task scope cannot obtain its scoped cwd.

    Uses upstream's own signals only, and imports nothing: only a
    ``gateway.session_context`` module already loaded into this process can
    have bound a task scope, because only that module's ``set_session_vars``
    arms the session key/id and the process-wide ``session_context_engaged``
    latch. A module that was never loaded therefore proves no task scope was
    ever bound here, and the launch-directory fallback stays intact — an
    import would cross-load the very package whose absence is being asked
    about, and inherited ``HERMES_SESSION_ID``/``HERMES_SESSION_KEY`` process
    environment values are child-process residue that must not hijack an
    unbound process. Cron's ``_CronRunScope`` binds a per-job cwd with empty
    session key/id but engages the latch, so the ids alone cannot prove
    "no active workspace".
    """
    session_context = sys.modules.get("gateway.session_context")
    if session_context is None:
        return False
    try:
        get_session_env = session_context.get_session_env
        if get_session_env("HERMES_SESSION_KEY", "") or get_session_env("HERMES_SESSION_ID", ""):
            return True
        engaged = getattr(session_context, "session_context_engaged", None)
        if callable(engaged):
            return bool(engaged())
        # Older upstream without the latch: cron marks its run scope explicitly.
        return bool(get_session_env("HERMES_CRON_SESSION", ""))
    except Exception:
        return True


def get_hermes_home() -> Path:
    """Resolve the active Hermes home, with the provider's standalone fallback."""
    try:
        from hermes_constants import get_hermes_home as resolve_home
    except (ImportError, AttributeError):
        configured = os.environ.get("HERMES_HOME", "").strip()
        if configured:
            return Path(os.path.expandvars(os.path.expanduser(configured)))
        if hermes_runtime_present():
            raise RuntimeError(
                "Hermes active home cannot be resolved; refusing to use the default profile."
            )
        return Path.home() / ".hermes"
    return Path(resolve_home())


def get_hermes_home_for_video() -> Path | None:
    """Resolve a video-cache root only when the home is established safely."""
    try:
        from hermes_constants import get_hermes_home as resolve_home
    except (ImportError, AttributeError):
        configured = os.environ.get("HERMES_HOME", "").strip()
        if configured:
            return Path(os.path.expandvars(os.path.expanduser(configured)))
        base_home = os.environ.get("HOME", "").strip()
        if not base_home:
            return None
        return Path(base_home) / ".hermes"
    return Path(resolve_home())


def build_hermes_subprocess_env() -> dict[str, str] | None:
    """Ask Hermes' credential-aware environment policy; None selects the safe local allowlist.

    Prefers ``served_profile_child_env(inherit_credentials=True)`` on the loaded
    ``tools.environments.local`` module when available (Hermes >= v0.23.6) so
    multiplexed ``serve`` / ``gateway`` sessions overlay the active routed
    profile's ``.env`` and strip launch-profile residues rather than inheriting
    the launch profile's process-global ``os.environ``. Falls back to
    ``hermes_subprocess_env(inherit_credentials=True)`` on older cores.
    The caller narrows any result through the ACP child minimum-environment
    contract before spawning.
    """
    try:
        from tools.environments.local import hermes_subprocess_env
    except ImportError:
        return None
    local_mod = sys.modules.get("tools.environments.local")
    served_fn = getattr(local_mod, "served_profile_child_env", None) if local_mod is not None else None
    fn = served_fn if callable(served_fn) else hermes_subprocess_env
    try:
        return fn(inherit_credentials=True)
    except Exception as exc:
        if hermes_runtime_present():
            raise RuntimeError(
                "Hermes subprocess environment policy failed; refusing to start the ACP child."
            ) from exc
        return None


def apply_subprocess_home_env(env: MutableMapping[str, str]) -> bool:
    """Apply Hermes HOME/scratch policy; fail closed in an active Hermes runtime."""
    try:
        from hermes_constants import apply_subprocess_home_env as apply_home_policy
    except Exception as exc:
        if hermes_runtime_present():
            raise RuntimeError(
                "Hermes subprocess HOME/scratch policy is unavailable; refusing to start the ACP child."
            ) from exc
        return False
    try:
        apply_home_policy(env)
    except Exception as exc:
        if hermes_runtime_present():
            raise RuntimeError(
                "Hermes subprocess HOME/scratch policy failed; refusing to start the ACP child."
            ) from exc
        return False
    return True


def windows_hide_flags() -> int:
    """Use Python's platform flag directly; window suppression is optional UX."""
    import subprocess

    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def get_runtime_session_env() -> tuple[str, str]:
    """Return gateway session identifiers, falling back to explicit process env.

    The os.environ fallback is process-global and may carry a parent's or
    another profile's ids. That is acceptable for foreground/standalone
    surfaces where the ContextVar path is genuinely unavailable. It is NOT
    acceptable for a delegated child (issue #2): a child whose Core lookup
    fails must fail closed rather than silently key its affinity with an
    inherited environment id.
    """
    try:
        from gateway.session_context import get_session_env

        session_id = str(get_session_env("HERMES_SESSION_ID", "") or "").strip()
        session_key = str(get_session_env("HERMES_SESSION_KEY", "") or "").strip()
    except Exception:
        if is_delegated_child_context():
            raise RuntimeError(
                "Hermes session lookup failed during delegated child execution; "
                "refusing to key this child from process-global environment ids."
            )
        session_id = str(os.environ.get("HERMES_SESSION_ID", "") or "").strip()
        session_key = str(os.environ.get("HERMES_SESSION_KEY", "") or "").strip()
    return session_id, session_key


# Hermes' in-process delegate_task marker is published plugin API since
# upstream f261cd2d as ``hermes_cli.plugin_session.in_delegated_child``,
# released in ``v0.23.5`` (the current mandatory stable baseline); the
# private ``agent.delegation_context`` predicate stays as the guarded
# fallback for cores below ``v0.23.5`` (the declared ``>=0.21.6`` floor
# predates the accessor).
# The core's env marker (HERMES_DELEGATED_CHILD_CONTEXT) marks DESCENDANT
# processes of a child lineage; it does not imply ownership of the same ACP
# conversation, so this gate deliberately never reads it — the public route
# pins ``include_subprocesses=False``.
def is_delegated_child_context() -> bool:
    """True only while executing for an in-process delegate_task child.

    This mirrors core's contextvar predicate ``is_delegated_child_context()``
    and NOT core's ``is_delegated_child_process_context()`` (contextvar OR
    descendant env marker). A delegated child intentionally inherits the
    parent's ``HERMES_SESSION_KEY`` contextvar because that key is the
    async-completion routing address, not a conversation identity; callers that
    derive conversation identity must ask this gate so a child never keys
    itself with the parent's routing key.

    The catalog-listed public accessor is preferred when present; it delegates
    to the same contextvar predicate, so the private-module fallback is
    semantically identical, never weaker. A Hermes runtime without either route
    (standalone plugin use, or a core older than the shipped ``>=0.21.6``
    floor, which carries the private module) reports no child context:
    standalone has no delegate runtime at all, and pre-module cores keep their
    pre-issue-#2 keying — documented, not silent. A route that is present but
    fails to import or evaluate fails closed rather than guessing, and a
    raising public call is never swallowed into the fallback.
    """
    try:
        from hermes_cli.plugin_session import in_delegated_child
    except ImportError:
        return _is_delegated_child_context_private()
    try:
        return bool(in_delegated_child(include_subprocesses=False))
    except Exception as exc:
        raise RuntimeError(
            "Hermes delegation-context lookup failed; refusing to guess whether "
            "this turn may inherit another conversation's session identity."
        ) from exc


def _is_delegated_child_context_private() -> bool:
    """Floor fallback: the private predicate on cores below upstream f261cd2d."""
    try:
        from agent.delegation_context import is_delegated_child_context as resolve_child
    except ImportError as exc:
        try:
            import importlib.util

            spec = importlib.util.find_spec("agent.delegation_context")
        except Exception:
            spec = None
        if spec is None:
            return False
        raise RuntimeError(
            "Hermes delegation context is present but unimportable; refusing to "
            "guess whether this turn may inherit another conversation's session identity."
        ) from exc
    try:
        return bool(resolve_child())
    except Exception as exc:
        raise RuntimeError(
            "Hermes delegation-context lookup failed; refusing to guess whether "
            "this turn may inherit another conversation's session identity."
        ) from exc


def get_current_write_origin() -> str:
    """Return the Hermes lane; unknown origin is unsafe when a session identity exists.

    The published ``hermes_cli.plugin_session.fork_origin()`` (upstream
    ``f261cd2d``) was evaluated as a replacement and rejected: it answers
    "which detached fork am I" and normalizes every non-fork origin — both
    ``foreground`` and the in-turn ``assistant_tool`` lane — to ``""``. This
    gate needs the raw lane string so any unknown or future non-fork origin
    keys its own conversation affinity instead of silently sharing the
    foreground ACP continuation. Rationale:
    ``docs/hermes-compatibility.md``, register row
    ``tools.skill_provenance.get_current_write_origin``.
    """
    try:
        from tools.skill_provenance import get_current_write_origin as resolve_origin
    except ImportError as exc:
        if "tools" not in sys.modules:
            return "foreground"
        raise RuntimeError(
            "Hermes write-origin context is unavailable; refusing to reuse an ACP session across lanes."
        ) from exc
    try:
        origin = str(resolve_origin() or "foreground").strip()
    except Exception as exc:
        raise RuntimeError(
            "Hermes write-origin lookup failed; refusing to reuse an ACP session across lanes."
        ) from exc
    return origin or "foreground"


def get_auxiliary_call_task() -> str:
    """Return the active Hermes auxiliary call task, or ``""`` outside auxiliary calls.

    Reads ``agent.auxiliary_client._RELAY_AUX_CALL_CONTEXT`` from ``sys.modules``
    only — never importing ``agent.auxiliary_client`` — because only an already
    loaded auxiliary client can have bound a relay call scope in this process.
    Returning ``""`` outside auxiliary calls keeps main conversation identities
    unchanged; an active auxiliary mapping returns its stable task name
    (defaulting to ``"unknown"`` if omitted or blank) so auxiliary calls never
    share or reset the main session's native ACP conversation.
    """
    aux_module = sys.modules.get("agent.auxiliary_client")
    if aux_module is None:
        return ""
    ctx_var = getattr(aux_module, "_RELAY_AUX_CALL_CONTEXT", None)
    getter = getattr(ctx_var, "get", None)
    if not callable(getter):
        return ""
    try:
        ctx = getter(None)
    except TypeError:
        try:
            ctx = getter()
        except Exception:
            return ""
    except Exception:
        return ""
    if not isinstance(ctx, Mapping):
        return ""
    try:
        raw_task = ctx.get("task")
    except Exception:
        return "unknown"
    task = str(raw_task or "").strip()
    return task or "unknown"


def resolve_agent_cwd() -> Path | None:
    """Resolve Hermes' request-scoped cwd when that optional context API exists."""
    try:
        from agent.runtime_cwd import resolve_agent_cwd as resolve_cwd
    except ImportError as exc:
        if _active_hermes_session():
            raise RuntimeError(
                "Hermes session-scoped workspace is unavailable; refusing to use process cwd."
            ) from exc
        return None
    try:
        return Path(resolve_cwd())
    except Exception as exc:
        raise RuntimeError(
            "Hermes session-scoped workspace lookup failed; refusing to guess the workspace."
        ) from exc


def get_nt_namespace_error(path: str, *, verb: str) -> str | None:
    """Delegate NT/UNC namespace policy; absence is intentionally an error."""
    from agent.file_safety import get_nt_namespace_error as check_namespace

    return check_namespace(path, verb=verb)


def get_file_read_safety() -> tuple[Any, Any]:
    """Return Hermes read-block and redaction policy, without a local substitute."""
    from agent.file_safety import get_read_block_error
    from agent.redact import redact_sensitive_text

    return get_read_block_error, redact_sensitive_text
