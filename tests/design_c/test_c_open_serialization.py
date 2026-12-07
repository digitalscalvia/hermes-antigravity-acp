"""Regression tests for process-wide + flock serialization of ACP spawn + session/new."""

from __future__ import annotations

import threading
import time

import pytest
from antigravity_acp_mcp.conversation import (
    OPEN_LOCK_FILE_ENV,
    ProviderError,
    _acp_open_guard,
)

from ._support import SYS, TOOLS, make_conv


def test_concurrent_conversations_serialize_spawn_and_session_new(tmp_path, monkeypatch):
    """Two conversations opening simultaneously must never overlap during spawn + new_session."""
    active_opens = 0
    max_concurrent_opens = 0
    state_lock = threading.Lock()
    lock_file = tmp_path / "open.lock"
    monkeypatch.setenv(OPEN_LOCK_FILE_ENV, str(lock_file))

    d1 = tmp_path / "c1"
    d2 = tmp_path / "c2"
    d1.mkdir()
    d2.mkdir()
    conv1, _ = make_conv(d1, [[{"text": "from-1"}]])
    conv2, _ = make_conv(d2, [[{"text": "from-2"}]])

    orig_spawn1 = conv1._spawn
    orig_spawn2 = conv2._spawn

    def wrap_spawn(orig):
        def _wrapped(key, cwd, **kwargs):
            nonlocal active_opens, max_concurrent_opens
            with state_lock:
                active_opens += 1
                max_concurrent_opens = max(max_concurrent_opens, active_opens)
            try:
                time.sleep(0.12)
                return orig(key, cwd, **kwargs)
            finally:
                with state_lock:
                    active_opens -= 1
        return _wrapped

    conv1._spawn = wrap_spawn(orig_spawn1)
    conv2._spawn = wrap_spawn(orig_spawn2)

    results: dict[str, str] = {}
    errors: list[BaseException] = []

    def worker(label: str, conv):
        try:
            res = conv.run([SYS, {"role": "user", "content": label}], TOOLS, "m")
            results[label] = res["text"]
        except BaseException as exc:  # noqa: BLE001  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("one", conv1))
    t2 = threading.Thread(target=worker, args=("two", conv2))
    try:
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert not errors, f"unexpected errors: {errors}"
        assert results == {"one": "from-1", "two": "from-2"}
        assert max_concurrent_opens == 1, f"concurrent opens overlapped: {max_concurrent_opens}"
        assert lock_file.is_file()
    finally:
        conv1.close()
        conv2.close()


def test_superseded_opener_bails_out_before_spawn(tmp_path, monkeypatch):
    """An opener whose generation was superseded while waiting must not spawn or hold the lock."""
    monkeypatch.setenv(OPEN_LOCK_FILE_ENV, "off")
    conv, _ = make_conv(tmp_path, [[{"text": "never"}]])
    spawn_called = False

    def fail_spawn(*_a, **_kw):
        nonlocal spawn_called
        spawn_called = True
        raise AssertionError("spawn must not run for superseded generation")

    conv._spawn = fail_spawn
    try:
        conv.gen = 2
        with pytest.raises(ProviderError, match="superseded"):
            conv._open_and_prompt(1, [SYS, {"role": "user", "content": "stale"}], TOOLS, "m", "[]", threading.Event())
        assert not spawn_called
    finally:
        conv.close()


def test_open_guard_disables_lock_file_when_explicitly_off(monkeypatch):
    monkeypatch.setenv(OPEN_LOCK_FILE_ENV, "off")
    with _acp_open_guard():
        pass
