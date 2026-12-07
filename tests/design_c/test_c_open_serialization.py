"""Regression tests for process-wide + flock serialization of ACP spawn + session/new."""

from __future__ import annotations

import threading
import time

from antigravity_acp_mcp.conversation import OPEN_LOCK_FILE_ENV, _acp_open_guard

from ._support import SYS, TOOLS, make_conv


def test_concurrent_conversations_serialize_spawn_and_session_new(tmp_path, monkeypatch):
    """Two conversations opening simultaneously must never overlap during spawn + new_session."""
    active_opens = 0
    max_concurrent_opens = 0
    state_lock = threading.Lock()
    lock_file = tmp_path / "open.lock"

    d1 = tmp_path / "c1"
    d2 = tmp_path / "c2"
    d1.mkdir()
    d2.mkdir()
    conv1, _ = make_conv(d1, [[{"text": "from-1"}]])
    conv2, _ = make_conv(d2, [[{"text": "from-2"}]])
    monkeypatch.setenv(OPEN_LOCK_FILE_ENV, str(lock_file))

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
        except BaseException as exc:  # pragma: no cover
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


def test_open_guard_disables_lock_file_when_explicitly_off(tmp_path):
    with _acp_open_guard({OPEN_LOCK_FILE_ENV: "off"}):
        pass
