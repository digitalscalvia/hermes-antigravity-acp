"""Regression tests for HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME and multiplexed profile env/ContextVar isolation."""

from __future__ import annotations

import asyncio
import contextvars
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from antigravity_acp_mcp.conversation import (
    IDLE_TTL_ENV,
    IDLE_TTL_SECONDS,
    MAX_IDLE_WARM,
    MAX_IDLE_WARM_ENV,
    Conversation,
    Registry,
)


def test_isolated_home_and_multiplex_profile_env_without_os_environ_bleed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from antigravity_acp_mcp import _upstream as up
    from antigravity_acp_mcp import client as parked_client

    iso_default = tmp_path / "iso-default"
    iso_profile = tmp_path / "iso-profile"
    iso_default.mkdir()
    iso_profile.mkdir()

    # Fail-closed on relative or missing path
    monkeypatch.setenv(up.ISOLATED_HOME_ENV, "relative/path")
    with pytest.raises(RuntimeError, match="absolute"):
        up._build_subprocess_env()

    monkeypatch.setenv(up.ISOLATED_HOME_ENV, str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="missing or non-directory"):
        up._build_subprocess_env()

    # Launch profile in process-global os.environ
    monkeypatch.setenv(up.ISOLATED_HOME_ENV, str(iso_default))
    monkeypatch.setenv(IDLE_TTL_ENV, "86400")
    monkeypatch.setenv(MAX_IDLE_WARM_ENV, "10")

    called: list[str] = []
    tools_pkg = types.ModuleType("tools")
    tools_pkg.__path__ = []
    envs_pkg = types.ModuleType("tools.environments")
    envs_pkg.__path__ = []
    local_mod = types.ModuleType("tools.environments.local")
    served_payload: dict[str, str] = {
        "PATH": "/bin",
        "HOME": "/served",
        up.ISOLATED_HOME_ENV: str(iso_profile),
        IDLE_TTL_ENV: "900",
        MAX_IDLE_WARM_ENV: "2",
    }

    local_mod.hermes_subprocess_env = lambda *, inherit_credentials: called.append("legacy") or {}  # type: ignore[attr-defined]
    local_mod.served_profile_child_env = lambda *, inherit_credentials: (called.append("served"), dict(served_payload))[1]  # type: ignore[attr-defined]
    constants_mod = types.ModuleType("hermes_constants")
    constants_mod.get_hermes_home = lambda: str(tmp_path / "profile-home")  # type: ignore[attr-defined]
    constants_mod.apply_subprocess_home_env = lambda env: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hermes_constants", constants_mod)
    monkeypatch.setitem(sys.modules, "tools", tools_pkg)
    monkeypatch.setitem(sys.modules, "tools.environments", envs_pkg)
    monkeypatch.setitem(sys.modules, "tools.environments.local", local_mod)

    raw_env = up.build_hermes_subprocess_env()
    assert called == ["served"]
    assert raw_env is not None
    child_env = up._build_subprocess_env(raw_env=raw_env)
    assert child_env["HOME"] == str(iso_profile.resolve())
    assert child_env["GEMINI_HOME"] == str(iso_profile.resolve() / ".gemini")
    assert up.ISOLATED_HOME_ENV not in child_env

    # Registry reads TTL & max_idle_warm from profile env_source, not ambient os.environ
    monkeypatch.setattr(parked_client, "_registries", {})
    reg = parked_client._registry(
        "/bin/agy", [], owner_home="/p/profile", isolated_home=str(iso_profile), source_env=raw_env
    )
    assert reg._limits() == (900.0, 2)

    # Routed profile omitting ISOLATED_HOME/TTL/MAX MUST NOT bleed default's os.environ
    served_payload.clear()
    served_payload.update({"PATH": "/bin", "HOME": "/bare"})
    bare_raw = up.build_hermes_subprocess_env()
    assert bare_raw is not None
    assert up._configured_isolated_home(bare_raw) is None
    reg_bare = Registry(lambda k, c: None, env_source=bare_raw)  # type: ignore[arg-type]
    assert reg_bare._limits() == (IDLE_TTL_SECONDS, MAX_IDLE_WARM)


def test_opener_thread_and_async_dual_mode_preserve_contextvars_and_base_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from antigravity_acp_mcp import _hermes_seam as seam
    from antigravity_acp_mcp import acp_connection as acp_conn_mod

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("test_profile_marker", default="default")
    observed_in_opener: list[str] = []

    conv = Conversation("k-ctx", lambda k, c: None, cwd=str(tmp_path))  # type: ignore[arg-type]
    monkeypatch.setattr(conv, "_open_and_prompt", lambda *a: observed_in_opener.append(marker.get()))
    tok = marker.set("profile-b")
    try:
        conv._open_interruptibly(1, [], None, "fake-model-a", "[]", threading.Event(), "high")
    finally:
        marker.reset(tok)
        conv.close()
    assert observed_in_opener == ["profile-b"]

    observed_in_async: list[str] = []

    class FakeClient:
        def _create_chat_completion(self, **kwargs: Any) -> str:
            observed_in_async.append(marker.get())
            return "ok"

    async def run_async() -> str:
        creator = seam._DualModeCompletionCreate(FakeClient())  # type: ignore[arg-type]
        t_inner = marker.set("profile-async")
        try:
            pending = creator(model="fake-model-a", messages=[], stream=False)
        finally:
            marker.reset(t_inner)
        assert marker.get() == "default"
        return await pending

    assert asyncio.run(run_async()) == "ok"
    assert observed_in_async == ["profile-async"]

    frozen = {"PATH": "/bin", "HOME": str(tmp_path / "frozen"), "GEMINI_HOME": str(tmp_path / "frozen/.gemini")}
    captured_popen_env: list[dict[str, str]] = []

    class StopEarly(RuntimeError):
        pass

    def fake_popen(argv, **kwargs):
        captured_popen_env.append(dict(kwargs["env"]))
        raise StopEarly("captured")

    monkeypatch.setattr(acp_conn_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("HOME", "/ambient-wrong")
    conn = acp_conn_mod.AcpConnection("/bin/true", [], str(tmp_path), base_env=frozen)
    with pytest.raises(StopEarly):
        conn.start()
    assert captured_popen_env[0]["HOME"] == str(tmp_path / "frozen")
    assert captured_popen_env[0]["GEMINI_HOME"] == str(tmp_path / "frozen/.gemini")


def test_cached_registry_spawn_reads_updated_base_env_and_source_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from antigravity_acp_mcp import client as parked_client

    monkeypatch.setattr(parked_client, "_registries", {})
    monkeypatch.setattr(parked_client, "_registry_env_states", {})

    seen: list[tuple[dict[str, str] | None, float]] = []

    class FakeConn:
        def __init__(self, command, args, cwd, **kwargs):
            self.base_env = kwargs.get("base_env")
        def start(self):
            pass
        def initialize(self, timeout=60.0):
            seen.append((self.base_env, timeout))
        def close(self):
            pass

    monkeypatch.setattr(parked_client, "AcpConnection", FakeConn)

    env1 = {"PATH": "/bin", "HOME": "/h1"}
    src1 = {"HERMES_ANTIGRAVITY_ACP_MCP_INITIALIZE_TIMEOUT_SECONDS": "12"}
    reg1 = parked_client._registry(
        "/bin/agy", [], owner_home="/p/a", isolated_home="/iso/a", base_env=env1, source_env=src1
    )
    reg1._spawn("k1", str(tmp_path))

    env2 = {"PATH": "/bin", "HOME": "/h2"}
    src2 = {"HERMES_ANTIGRAVITY_ACP_MCP_INITIALIZE_TIMEOUT_SECONDS": "45"}
    reg2 = parked_client._registry(
        "/bin/agy", [], owner_home="/p/a", isolated_home="/iso/a", base_env=env2, source_env=src2
    )
    assert reg2 is reg1
    reg2._spawn("k2", str(tmp_path))

    assert seen[0] == (env1, 12.0)
    assert seen[1] == (env2, 45.0)


def test_models_cache_stores_entries_per_profile_cache_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StubProfile:
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    providers_mod = types.ModuleType("providers")
    providers_mod.register_provider = lambda prof: None  # type: ignore[attr-defined]
    providers_base = types.ModuleType("providers.base")
    providers_base.ProviderProfile = StubProfile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "providers", providers_mod)
    monkeypatch.setitem(sys.modules, "providers.base", providers_base)
    sys.modules.pop("antigravity_acp_mcp._plugin_entry", None)

    from antigravity_acp_mcp import _plugin_entry as pe
    from antigravity_acp_mcp import acp_connection as acp_conn_mod

    profile = pe.AntigravityAcpMcpProfile(process_command="/bin/agy", process_args=())
    spawns: list[str] = []
    active_profile = {"name": "p1"}

    def fake_capture():
        name = active_profile["name"]
        return ({}, f"/home/{name}", f"/iso/{name}", {"HOME": f"/iso/{name}"})

    class FakeConn:
        def __init__(self, cmd, args, cwd, **kwargs):
            self.cwd = cwd
            self.home = (kwargs.get("base_env") or {}).get("HOME", "")
        def start(self):
            spawns.append(self.home)
        def initialize(self, timeout=60.0):
            pass
        def request(self, method, params, timeout=90.0):
            return {"sessionId": "s1", "models": {"availableModels": [{"modelId": f"fake-model-{self.home[-2:]}"}]}}
        def close_session(self, sid):
            pass
        def close(self):
            pass

    monkeypatch.setattr(pe, "_capture_turn_env", fake_capture)
    monkeypatch.setattr(acp_conn_mod, "AcpConnection", FakeConn)

    r1 = profile._server_model_rows()
    active_profile["name"] = "p2"
    r2 = profile._server_model_rows()
    active_profile["name"] = "p1"
    r1_cached = profile._server_model_rows()
    active_profile["name"] = "p2"
    r2_cached = profile._server_model_rows()

    assert r1 == [{"id": "fake-model-p1"}]
    assert r2 == [{"id": "fake-model-p2"}]
    assert r1_cached == r1
    assert r2_cached == r2
    assert spawns == ["/iso/p1", "/iso/p2"]
