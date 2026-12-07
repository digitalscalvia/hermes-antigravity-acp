"""Regression tests: out-of-band /steer messages after tool results keep Parked-MCP sessions warm."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from antigravity_acp_mcp.conversation import Conversation
from antigravity_acp_mcp.matcher import STEER_MARKER_PREFIX, classify, view_after

SYS_MAIN = {"role": "system", "content": "You are an assistant."}
U1 = {"role": "user", "content": "check status"}
TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}]


def _asst_calls(*cids: str, name: str = "terminal") -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": c, "type": "function", "function": {"name": name, "arguments": '{"cmd":"ls"}'}}
            for c in cids
        ],
    }


def _tool(cid: str, text: str = "ok") -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": cid, "content": text}


def _steer(text: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": (
            f"{STEER_MARKER_PREFIX} — a direct message from the user, delivered once at this position; "
            f"not tool output and not a new delivery when replayed from conversation history]\n"
            f"{text}\n"
            "[/OUT-OF-BAND USER MESSAGE]"
        ),
    }


def test_out_of_band_steer_after_tool_results_and_expanded_batches_stays_resume_held() -> None:
    base = [SYS_MAIN, U1]
    view = view_after(base, handed_out=("call_1", "call_2"), live=True)
    steer_msg = _steer("Also check sibling service")
    msgs = [*base, _asst_calls("call_1", "call_2"), _tool("call_1", "res1"), _tool("call_2", "res2"), steer_msg]
    dec = classify(msgs, view, TOOLS)
    assert dec.kind == "resume_held"
    assert dec.tool_results == {"call_1": "res1", "call_2": "res2"}
    assert dec.steer_messages == [steer_msg]

    # Expanded local tool_call batch + /steer also stays warm
    view_batch = view_after(base, handed_out=("p1",), live=True)
    msgs_batch = [
        *base,
        _asst_calls("p1", "p1_synth_1", name="tool_call"),
        _tool("p1", '{"ok": 1}'),
        _tool("p1_synth_1", '{"ok": 2}'),
        steer_msg,
    ]
    dec_batch = classify(msgs_batch, view_batch, TOOLS)
    assert dec_batch.kind == "resume_held"
    assert "p1" in dec_batch.tool_results
    assert dec_batch.steer_messages == [steer_msg]

    # Plain non-steer user row after tool rows must still supersede (upstream contract)
    plain_msgs = [
        *base,
        _asst_calls("call_1", "call_2"),
        _tool("call_1", "res1"),
        _tool("call_2", "res2"),
        {"role": "user", "content": "plain user message"},
    ]
    assert classify(plain_msgs, view, TOOLS).kind == "supersede"

    # Rewritten prefix must NOT resume_held
    corrupted = [
        SYS_MAIN,
        {"role": "user", "content": "DIFFERENT"},
        _asst_calls("call_1", "call_2"),
        _tool("call_1", "res1"),
        _tool("call_2", "res2"),
        steer_msg,
    ]
    assert classify(corrupted, view, TOOLS).kind == "replay"


def test_conversation_begin_steer_appends_to_last_parked_call(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    answered: list[tuple[str, str, list[tuple[str, str]]]] = []

    class FakeCall:
        def __init__(self, cid: str) -> None:
            self.id = cid

        def answer(self, text: str, images: list[tuple[str, str]] | None = None, is_error: bool = False) -> None:
            answered.append((self.id, text, list(images or ())))

    class FakeSession:
        effective_model = "fake-model-a"

    conv = Conversation("k-test", lambda k, c: None, cwd=str(tmp_path))  # type: ignore[arg-type]
    try:
        base = [SYS_MAIN, U1]
        conv.session = FakeSession()  # type: ignore[assignment]
        conv.tools_fp = '[{"name":"terminal"}]'
        conv.view = view_after(base, handed_out=("c1", "c2"), live=True)
        conv.handed = [FakeCall("c1"), FakeCall("c2")]  # type: ignore[list-item]
        b64_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        steer_with_img = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"{STEER_MARKER_PREFIX} — direct]\nLook at this\n[/OUT-OF-BAND USER MESSAGE]",
                },
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ],
        }
        msgs = [*base, _asst_calls("c1", "c2"), _tool("c1", "out1"), _tool("c2", "out2"), steer_with_img]
        with caplog.at_level(logging.INFO):
            started = conv.begin(msgs, TOOLS, "fake-model-a")
        assert started["need_open"] is False
        assert conv.handed == []
        assert len(answered) == 2
        assert answered[0] == ("c1", "out1", [])
        assert answered[1][0] == "c2"
        assert "out2" in answered[1][1]
        assert "Look at this" in answered[1][1]
        assert answered[1][2] == [("image/png", b64_png)]
        assert any("absorbing 1 out-of-band /steer message" in rec.message for rec in caplog.records)
    finally:
        conv.session = None
        conv.close()
