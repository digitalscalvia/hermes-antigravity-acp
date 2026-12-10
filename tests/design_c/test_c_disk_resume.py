"""Unit and regression tests for Parked-MCP disk-backed session/resume across restarts."""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path
from typing import Any

from antigravity_acp_mcp.acp_connection import AcpConnection
from antigravity_acp_mcp.conversation import Conversation, Registry
from antigravity_acp_mcp.usage_store import (
    PARKED_DISK_RESUME_ENV,
    PARKED_RESUME_TTL_ENV,
    load_parked_checkpoint,
)

from ._support import FAKE_AGY, SYS, TOOLS, asst, events, tool_rows

_GROUP = ["fake-model-a-low", "fake-model-a-medium", "fake-model-a-high", "fake-model-a-xhigh"]
_PNG_A = base64.b64encode(b"\x89PNG\r\n\x1a\nAAAA").decode()
_PNG_B = base64.b64encode(b"\x89PNG\r\n\x1a\nBBBB").decode()


def _make_spawn(log: Path, script: list[Any], extra: dict[str, Any] | None = None):
    behaviour: dict[str, Any] = {"script": script, "log": str(log), "session_resume": True}
    if extra:
        behaviour.update(extra)
    behaviour_json = json.dumps(behaviour)

    def spawn(key: str, cwd: str) -> AcpConnection:
        conn = AcpConnection(sys.executable, [FAKE_AGY, behaviour_json], cwd)
        conn.start()
        conn.initialize()
        return conn

    return spawn


def _img(b64: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def test_disk_resume_across_registry_restart_sends_delta_and_runs_new_mcp_tool(tmp_path: Path) -> None:
    store = tmp_path / "parked-sessions.json"
    log = tmp_path / "agy.log"
    script = [
        [{"text": "first reply"}],
        [{"call": {"name": "fetch", "arguments": {"k": "after-restart"}}}, {"text": "resumed reply"}],
    ]

    reg1 = Registry(_make_spawn(log, script), resume_store_path=store, resume_scope="scope-1")
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "turn 1"}]
    try:
        r1 = reg1.get("conv-key-1").run(msgs, TOOLS, "fake-model-a-high", thinking="high")
        assert r1["text"] == "first reply"
        raw_disk = store.read_text(encoding="utf-8")
        assert "turn 1" not in raw_disk and "first reply" not in raw_disk and "SYS-MARK" not in raw_disk
        ckpt = load_parked_checkpoint(store, "conv-key-1", expected_scope="scope-1", ttl_seconds=3600)
        assert ckpt is not None and ckpt["session_id"] == "s1" and ckpt["consumed"] == 3
    finally:
        reg1.close_all()

    # Clean shutdown preserves idle checkpoints
    assert load_parked_checkpoint(store, "conv-key-1", expected_scope="scope-1", ttl_seconds=3600) is not None

    reg2 = Registry(_make_spawn(log, script), resume_store_path=store, resume_scope="scope-1")
    msgs += [{"role": "assistant", "content": "first reply (stored)"}, {"role": "user", "content": "turn 2"}]
    try:
        conv2 = reg2.get("conv-key-1")
        r2 = conv2.run(msgs, TOOLS, "fake-model-a-high", thinking="high")
        assert [c.arguments for c in r2["tool_calls"]] == [{"k": "after-restart"}]
        # Checkpoint must be cleared while turn 2 is in flight (mid-turn crash safety)
        assert load_parked_checkpoint(store, "conv-key-1", expected_scope="scope-1", ttl_seconds=3600) is None

        msgs += [asst(r2["tool_calls"]), *tool_rows(r2["tool_calls"], ["RESUMED-TOOL-VAL"])]
        r3 = conv2.run(msgs, TOOLS, "fake-model-a-high", thinking="high")
        assert r3["tool_calls"] == [] and r3["text"] == "resumed reply"

        ckpt2 = load_parked_checkpoint(store, "conv-key-1", expected_scope="scope-1", ttl_seconds=3600)
        assert ckpt2 is not None and ckpt2["session_id"] == "s1" and ckpt2["consumed"] == len(msgs) + 1
    finally:
        reg2.close_all()

    ev = events(log)
    assert [e["ev"] for e in ev if e["ev"] in ("new", "resume")] == ["new", "resume"]
    prompts = [e for e in ev if e["ev"] == "prompt"]
    assert len(prompts) == 2 and prompts[1]["sid"] == "s1"
    assert prompts[1]["text"] == "turn 2"
    assert "<HISTORICAL_CONTEXT>" not in prompts[1]["text"]
    assert [e["text"] for e in ev if e["ev"] == "answer"] == ["RESUMED-TOOL-VAL"]


def test_disk_resume_fallback_on_rpc_error_and_mismatched_sid(tmp_path: Path) -> None:
    store = tmp_path / "parked-sessions.json"
    log = tmp_path / "agy.log"
    msgs: list[dict[str, Any]] = [SYS, {"role": "user", "content": "hello"}]

    reg1 = Registry(_make_spawn(log, [[{"text": "hi"}]]), resume_store_path=store, resume_scope="sc")
    try:
        assert reg1.get("k-err").run(msgs, TOOLS, "fake-model-a-low")["text"] == "hi"
    finally:
        reg1.close_all()

    log2 = tmp_path / "agy2.log"
    extra_err = {"resume_error": {"code": -32000, "message": "session not found"}}
    reg2 = Registry(_make_spawn(log2, [[{"text": "replayed ok"}]], extra=extra_err),
                    resume_store_path=store, resume_scope="sc")
    msgs2 = [*msgs, {"role": "assistant", "content": "hi"}, {"role": "user", "content": "next"}]
    try:
        assert reg2.get("k-err").run(msgs2, TOOLS, "fake-model-a-low")["text"] == "replayed ok"
    finally:
        reg2.close_all()

    ev2 = events(log2)
    assert [e["ev"] for e in ev2 if e["ev"] in ("resume", "new")] == ["resume", "new"]
    assert "<HISTORICAL_CONTEXT>" in next(e for e in ev2 if e["ev"] == "prompt")["text"]

    log3 = tmp_path / "agy3.log"
    extra_mismatch = {"resume_mismatch_sid": "wrong-sid-999"}
    reg3 = Registry(_make_spawn(log3, [[{"text": "replayed mismatch"}]], extra=extra_mismatch),
                    resume_store_path=store, resume_scope="sc")
    msgs3 = [*msgs2, {"role": "assistant", "content": "replayed ok"}, {"role": "user", "content": "third"}]
    try:
        assert reg3.get("k-err").run(msgs3, TOOLS, "fake-model-a-low")["text"] == "replayed mismatch"
    finally:
        reg3.close_all()
    ev3 = events(log3)
    assert [e["ev"] for e in ev3 if e["ev"] in ("resume", "new")] == ["resume", "new"]


def test_disk_resume_rejects_tool_change_prefix_change_scope_change_and_aux(tmp_path: Path) -> None:
    store = tmp_path / "parked-sessions.json"
    log = tmp_path / "agy.log"
    msgs = [SYS, {"role": "user", "content": "u1"}]

    reg1 = Registry(_make_spawn(log, [[{"text": "a1"}]]), resume_store_path=store, resume_scope="scope-A")
    try:
        reg1.get("k-main").run(msgs, TOOLS, "fake-model-a-low")
        reg1.get("k-main\0foreground\0auxiliary:compression").run(msgs, TOOLS, "fake-model-a-low")
        assert load_parked_checkpoint(store, "k-main\0foreground\0auxiliary:compression",
                                      expected_scope="scope-A", ttl_seconds=3600) is None
    finally:
        reg1.close_all()

    log_s = tmp_path / "scope.log"
    reg_s = Registry(_make_spawn(log_s, [[{"text": "ok"}]]), resume_store_path=store, resume_scope="scope-B")
    msgs_next = [*msgs, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"}]
    try:
        reg_s.get("k-main").run(msgs_next, TOOLS, "fake-model-a-low")
    finally:
        reg_s.close_all()
    assert [e["ev"] for e in events(log_s) if e["ev"] in ("resume", "new")] == ["new"]

    reg_re = Registry(_make_spawn(tmp_path / "re.log", [[{"text": "a1"}]]),
                      resume_store_path=store, resume_scope="scope-A")
    try:
        reg_re.get("k-tool").run(msgs, TOOLS, "fake-model-a-low")
    finally:
        reg_re.close_all()

    other_tools = [*TOOLS, {"type": "function", "function": {"name": "extra", "description": "x", "parameters": {}}}]
    log_t = tmp_path / "tool.log"
    reg_t = Registry(_make_spawn(log_t, [[{"text": "ok"}]]), resume_store_path=store, resume_scope="scope-A")
    try:
        reg_t.get("k-tool").run(msgs_next, other_tools, "fake-model-a-low")
    finally:
        reg_t.close_all()
    assert [e["ev"] for e in events(log_t) if e["ev"] in ("resume", "new")] == ["new"]

    reg_p1 = Registry(_make_spawn(tmp_path / "p1.log", [[{"text": "a1"}]]),
                      resume_store_path=store, resume_scope="scope-A")
    try:
        reg_p1.get("k-pref").run(msgs, TOOLS, "fake-model-a-low")
    finally:
        reg_p1.close_all()
    log_p2 = tmp_path / "p2.log"
    reg_p2 = Registry(_make_spawn(log_p2, [[{"text": "ok"}]]), resume_store_path=store, resume_scope="scope-A")
    mutated = [SYS, {"role": "user", "content": "compressed u1"}, {"role": "assistant", "content": "a1"},
               {"role": "user", "content": "u2"}]
    try:
        reg_p2.get("k-pref").run(mutated, TOOLS, "fake-model-a-low")
    finally:
        reg_p2.close_all()
    assert [e["ev"] for e in events(log_p2) if e["ev"] in ("resume", "new")] == ["new"]


def test_disk_resume_respects_opt_out_ttl_cancel_and_model_switch(tmp_path: Path) -> None:
    store = tmp_path / "parked-sessions.json"
    extra_models = {
        "available_models": [{"modelId": m} for m in _GROUP],
        "current_model": "fake-model-a-low",
    }
    reg1 = Registry(_make_spawn(tmp_path / "m1.log", [[{"text": "r1"}]], extra=extra_models),
                    resume_store_path=store, resume_scope="sc")
    msgs = [SYS, {"role": "user", "content": "u1"}]
    try:
        reg1.get("k-mod").run(msgs, TOOLS, "fake-model-a-low", thinking="low")
    finally:
        reg1.close_all()

    log2 = tmp_path / "m2.log"
    reg2 = Registry(_make_spawn(log2, [[{"text": "r2"}]], extra=extra_models),
                    resume_store_path=store, resume_scope="sc")
    msgs2 = [*msgs, {"role": "assistant", "content": "r1"}, {"role": "user", "content": "u2"}]
    try:
        assert reg2.get("k-mod").run(msgs2, TOOLS, "fake-model-a-high", thinking="high")["text"] == "r2"
    finally:
        reg2.close_all()
    ev2 = events(log2)
    assert [e["ev"] for e in ev2 if e["ev"] in ("resume", "new", "set_model")] == ["resume", "set_model"]
    assert next(e for e in ev2 if e["ev"] == "set_model")["modelId"] == "fake-model-a-high"

    log3 = tmp_path / "optout.log"
    conv3 = Conversation("k-mod", _make_spawn(log3, [[{"text": "r3"}]]),
                         env_source={PARKED_DISK_RESUME_ENV: "0"},
                         resume_store_path=store, resume_scope="sc")
    msgs3 = [*msgs2, {"role": "assistant", "content": "r2"}, {"role": "user", "content": "u3"}]
    try:
        conv3.run(msgs3, TOOLS, "fake-model-a-high", thinking="high")
    finally:
        conv3.close()
    assert [e["ev"] for e in events(log3) if e["ev"] in ("resume", "new")] == ["new"]

    conv4 = Conversation("k-cancel", _make_spawn(tmp_path / "cancel.log", [[{"text": "ok"}]]),
                         resume_store_path=store, resume_scope="sc")
    conv4.run(msgs, TOOLS, "fake-model-a-low")
    assert load_parked_checkpoint(store, "k-cancel", expected_scope="sc", ttl_seconds=3600) is not None
    conv4.cancel()
    assert load_parked_checkpoint(store, "k-cancel", expected_scope="sc", ttl_seconds=3600) is None

    log5 = tmp_path / "ttl.log"
    conv5 = Conversation("k-ttl", _make_spawn(log5, [[{"text": "ok"}]]),
                         resume_store_path=store, resume_scope="sc")
    conv5.run(msgs, TOOLS, "fake-model-a-low")
    conv5.close()
    raw = json.loads(store.read_text(encoding="utf-8"))
    for ent in raw["entries"].values():
        ent["updated_at"] = time.time() - 10_000
    store.write_text(json.dumps(raw), encoding="utf-8")
    conv5b = Conversation("k-ttl", _make_spawn(log5, [[{"text": "fresh"}]]),
                          env_source={PARKED_RESUME_TTL_ENV: "60"},
                          resume_store_path=store, resume_scope="sc")
    try:
        conv5b.run(msgs2, TOOLS, "fake-model-a-low")
    finally:
        conv5b.close()
    assert [e["ev"] for e in events(log5) if e["ev"] in ("resume", "new")] == ["new", "new"]


def test_disk_resume_preserves_monotonic_image_numbering(tmp_path: Path) -> None:
    store = tmp_path / "parked-sessions.json"
    log = tmp_path / "img.log"
    script = [[{"text": "saw img 1"}], [{"text": "saw img 2"}]]

    reg1 = Registry(_make_spawn(log, script), resume_store_path=store, resume_scope="sc")
    msgs = [SYS, {"role": "user", "content": [{"type": "text", "text": "look"}, _img(_PNG_A)]}]
    try:
        reg1.get("k-img").run(msgs, TOOLS, "fake-model-a-low")
    finally:
        reg1.close_all()

    reg2 = Registry(_make_spawn(log, script), resume_store_path=store, resume_scope="sc")
    msgs2 = [
        *msgs,
        {"role": "assistant", "content": "saw img 1"},
        {"role": "user", "content": [{"type": "text", "text": "now look at this"}, _img(_PNG_B)]},
    ]
    try:
        reg2.get("k-img").run(msgs2, TOOLS, "fake-model-a-low")
    finally:
        reg2.close_all()

    prompts = [e for e in events(log) if e["ev"] == "prompt"]
    assert "[image #1]" in prompts[0]["text"]
    assert "[image #2]" in prompts[1]["text"]
    assert prompts[1]["images"] == ["image/png"]


def test_disk_resume_excludes_background_review_and_delegated_child_contextvars(tmp_path: Path, monkeypatch) -> None:
    import antigravity_acp_mcp.conversation as conv_mod

    store = tmp_path / "parked-sessions.json"
    log = tmp_path / "ctx.log"
    msgs = [SYS, {"role": "user", "content": "u1"}]
    hashed_key = "sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"

    monkeypatch.setattr(conv_mod, "get_current_write_origin", lambda: "background_review")
    conv_bg = Conversation(hashed_key, _make_spawn(log, [[{"text": "bg"}]]),
                           resume_store_path=store, resume_scope="sc")
    try:
        conv_bg.run(msgs, TOOLS, "fake-model-a-low")
        assert load_parked_checkpoint(store, hashed_key, expected_scope="sc", ttl_seconds=3600) is None
    finally:
        conv_bg.close()

    monkeypatch.setattr(conv_mod, "get_current_write_origin", lambda: "assistant_tool")
    monkeypatch.setattr(conv_mod, "is_delegated_child_context", lambda: True)
    conv_child = Conversation(hashed_key, _make_spawn(log, [[{"text": "child"}]]),
                              resume_store_path=store, resume_scope="sc")
    try:
        conv_child.run(msgs, TOOLS, "fake-model-a-low")
        assert load_parked_checkpoint(store, hashed_key, expected_scope="sc", ttl_seconds=3600) is None
    finally:
        conv_child.close()

    monkeypatch.setattr(conv_mod, "is_delegated_child_context", lambda: False)
    conv_ok = Conversation(hashed_key, _make_spawn(log, [[{"text": "main"}]]),
                           resume_store_path=store, resume_scope="sc")
    try:
        conv_ok.run(msgs, TOOLS, "fake-model-a-low")
        assert load_parked_checkpoint(store, hashed_key, expected_scope="sc", ttl_seconds=3600) is not None
    finally:
        conv_ok.close()


def test_disk_resume_closes_and_detaches_resumed_session_when_select_model_fails(tmp_path: Path) -> None:
    store = tmp_path / "parked-sessions.json"
    extra_models = {
        "available_models": [{"modelId": m} for m in _GROUP],
        "current_model": "fake-model-a-low",
        "session_close": True,
    }
    reg1 = Registry(_make_spawn(tmp_path / "sm1.log", [[{"text": "r1"}]], extra=extra_models),
                    resume_store_path=store, resume_scope="sc")
    msgs = [SYS, {"role": "user", "content": "u1"}]
    try:
        reg1.get("k-sm").run(msgs, TOOLS, "fake-model-a-low", thinking="low")
    finally:
        reg1.close_all()

    # On restart, request a model change whose set_model RPC fails on the resumed session ->
    # resume_session() must close & detach the resumed session (s1) before Conversation falls back
    # to cold-start replay (new session) on the SAME warm connection.
    log2 = tmp_path / "sm2.log"
    extra_fail = {**extra_models, "reject_set_model_on_resume": True}
    reg2 = Registry(_make_spawn(log2, [[{"text": "fallback ok"}]], extra=extra_fail),
                    resume_store_path=store, resume_scope="sc")
    msgs2 = [*msgs, {"role": "assistant", "content": "r1"}, {"role": "user", "content": "u2"}]
    try:
        conv2 = reg2.get("k-sm")
        r2 = conv2.run(msgs2, TOOLS, "fake-model-a-high", thinking="high")
        assert r2["text"] == "fallback ok"
        assert conv2.conn is not None and conv2.session is not None
        # Fallback opened a fresh session on the same warm conn; resumed s1 was closed & detached.
        ev2 = events(log2)
        assert [e["ev"] for e in ev2 if e["ev"] in ("resume", "close_session", "new")] == [
            "resume",
            "close_session",
            "new",
        ]
        assert next(e for e in ev2 if e["ev"] == "close_session")["sid"] == "s1"
        assert len(conv2.conn._sessions) == 1
        assert conv2.session.session_id in conv2.conn._sessions
    finally:
        reg2.close_all()

