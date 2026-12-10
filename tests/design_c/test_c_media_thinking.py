"""Images (ACP image blocks, MCP image content) and thinking level (reasoning_effort -> agy) end to end."""

import json
import os
import sys

import pytest

from antigravity_acp_mcp.acp_connection import AcpConnection
from antigravity_acp_mcp.client import thinking_level
from antigravity_acp_mcp.conversation import MAX_PROMPT_IMAGES, degenerate, render_delta, render_replay
from antigravity_acp_mcp.matcher import classify, explain_mismatch, view_after
from antigravity_acp_mcp.permission import PermissionGate
from antigravity_acp_mcp.session import new_session, switch_model

from ._support import FAKE_AGY as FAKE, SYS, TOOLS, asst, dump, events, make_conv

PNG_A, PNG_B = "QUFBQQ==", "QkJCQg=="
SERVER = {"type": "http", "name": "hermes-deadbeef", "url": "http://127.0.0.1:1/mcp/p", "headers": []}


def img(data, mime="image/png"):
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def user_with(*parts):
    return {"role": "user", "content": [{"type": "text", "text": "look"}, *parts]}


def image_blocks(blocks):
    return [(b["mimeType"], b["data"]) for b in blocks if b["type"] == "image"]


def test_replay_attaches_inline_images_numbered_and_deduped():
    msgs = [SYS, user_with(img(PNG_A)), {"role": "assistant", "content": "seen"},
            user_with(img(PNG_B, "image/jpeg"), img(PNG_A), {"type": "image_url", "image_url": {"url": "https://x/y.png"}})]
    blocks = render_replay(msgs)
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert "User: look\n[image #1]" in text  # history row
    assert "[image #2]\n[image #1]\n[image at https://x/y.png (not attached; use a vision tool" in text  # active row, same bytes = same number
    assert image_blocks(blocks) == [("image/png", PNG_A), ("image/jpeg", PNG_B)]
    # each image sits right after its first marker; the closing instruction stays the last block
    assert [b["type"] for b in blocks] == ["text", "image", "text", "image", "text"]
    assert blocks[0]["text"].endswith("[image #1]") and blocks[2]["text"].endswith("[image #2]")
    assert blocks[-1]["text"].rstrip().endswith("respond to ACTIVE_REQUEST.")


def test_replay_caps_attached_images_to_the_newest():
    datas = [f"SU1H{i:04d}" for i in range(MAX_PROMPT_IMAGES + 2)]
    blocks = render_replay([SYS, user_with(*[img(d) for d in datas])])
    assert [d for _, d in image_blocks(blocks)] == datas[2:]
    assert blocks[0]["text"].startswith("(image #1-#2 not attached: only the newest 8 are)")
    assert blocks[-1]["text"].rstrip().endswith("respond to ACTIVE_REQUEST.")


def test_delta_carries_its_images_and_text_only_stays_one_block():
    assert image_blocks(render_delta([user_with(img(PNG_A))])) == [("image/png", PNG_A)]
    assert render_delta([{"role": "user", "content": "hi"}]) == [{"type": "text", "text": "hi"}]


def test_image_change_is_a_prefix_mismatch_reported_without_content():
    base = [SYS, user_with(img(PNG_A))]
    view = view_after(base)
    swapped = [SYS, user_with(img(PNG_B)), {"role": "assistant", "content": "x"}, {"role": "user", "content": "n"}]
    assert classify(swapped, view).kind == "replay"
    why = explain_mismatch(swapped, list(view.seen))
    assert why == "index 1: user images differ (1 -> 1)" and PNG_B not in why


def test_images_reach_agy_in_the_prompt_and_in_tool_results(tmp_path):
    conv, log = make_conv(tmp_path, [[{"call": {"name": "fetch", "arguments": {"k": "shot"}}}, {"text": "done"}]])
    try:
        msgs = [SYS, user_with(img(PNG_A))]
        r1 = conv.run(msgs, TOOLS, "m")
        msgs += [asst(r1["tool_calls"]),
                 {"role": "tool", "tool_call_id": r1["tool_calls"][0].id,
                  "content": [{"type": "text", "text": "screenshot"}, img(PNG_B, "image/webp")]}]
        assert conv.run(msgs, TOOLS, "m")["text"] == "done"
        ev = events(log)
        assert [e["images"] for e in ev if e["ev"] == "prompt"] == [["image/png"]]
        (answer,) = [e for e in ev if e["ev"] == "answer"]
        assert answer["text"] == "screenshot\n[image]" and answer["images"] == ["image/webp"]
    finally:
        conv.close()


@pytest.mark.parametrize(("effort", "level"), [
    ("none", "low"), ("minimal", "low"), ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"),
    ("max", "xhigh"), ("ultra", "xhigh"), ("", None), (None, None), ("weird", None),
])
def test_effort_maps_to_thinking_level(monkeypatch, effort, level):
    monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_MCP_THINKING_LEVEL", raising=False)
    assert thinking_level(effort) == level


def test_env_overrides_effort(monkeypatch):
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_MCP_THINKING_LEVEL", "low")
    assert thinking_level("high") == "low"


LEGACY = ["fake-model-a-low", "fake-model-a-medium", "fake-model-a-high", "fake-model-a-xhigh",
          "fake-model-b-high"]
THOUGHT = [{"id": "thinking_level", "category": "thought_level",
            "options": [{"value": "low"}, {"value": "medium"}, {"value": "high"}]}]


def calls(conn):
    return [(m["method"], m["params"]) for m in dump(conn)["log"]
            if m.get("method") in ("session/set_model", "session/set_config_option")]


@pytest.mark.parametrize(("model", "thinking", "expected"), [
    # an offered effort-qualified id is an explicit choice: Hermes' global effort never swaps its suffix
    # (live: agent.reasoning_effort=medium served gemini-4-neon-medium for -xhigh requests)
    ("fake-model-a-xhigh", "medium", [("session/set_model", "fake-model-a-xhigh")]),
    ("fake-model-a-medium", "xhigh", [("session/set_model", "fake-model-a-medium")]),
    ("fake-model-a-medium", "medium", [("session/set_model", "fake-model-a-medium")]),
    ("fake-model-b-high", "xhigh", [("session/set_model", "fake-model-b-high")]),
    ("fake-model-b-high", "low", [("session/set_model", "fake-model-b-high")]),
    # composite-looking id the server does not offer: nearest offered sibling by effort
    ("fake-model-b-low", "medium", [("session/set_model", "fake-model-b-high"),
                                    ("session/set_config_option", "medium")]),
    ("fake-model-b-low", "high", [("session/set_model", "fake-model-b-high")]),
    ("fake-model-a-max", "xhigh", [("session/set_model", "fake-model-a-max"),
                                   ("session/set_config_option", "high")]),
    ("fake-model-c-low", "high", [("session/set_model", "fake-model-c-low"),
                                  ("session/set_config_option", "high")]),
    # not a composite id: the model as requested, then the option
    ("m", "medium", [("session/set_model", "m"), ("session/set_config_option", "medium")]),
    # no effort: the model id alone decides
    ("fake-model-a-high", None, [("session/set_model", "fake-model-a-high")]),
])
def test_thinking_selection(connect, model, thinking, expected, caplog):
    with caplog.at_level("INFO", logger="antigravity_acp_mcp.session"):
        conn = connect({"legacy_models": LEGACY, "config_options": THOUGHT})
        session = new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()),
                              model=model, thinking=thinking)
    got = [(m, p.get("modelId") or p.get("value")) for m, p in calls(conn)]
    assert got == expected
    expected_effective = next((v for m, v in expected if m == "session/set_model"), "")
    assert session.effective_model == expected_effective
    assert (
        f"acp-mcp model selection: requested_model={model or '-'} "
        f"thinking={thinking or '-'} effective_model={expected_effective or '-'}"
    ) in caplog.text


def test_picked_family_caps_a_stale_thought_surface(connect, monkeypatch):
    # Issue #191 (live: the carbon family offered low/medium/high but never xhigh, while the
    # session-new thought_level surface still listed xhigh for the default model): when the
    # picked sibling cannot offer the requested level, the clamp must use the levels the
    # picked model really offers -- force-sending the stale surface's value is refused.
    monkeypatch.delenv(COLLAPSE_ENV, raising=False)
    family = ["fake-model-d-low", "fake-model-d-medium", "fake-model-d-high"]
    stale = [{"id": "thinking_level", "category": "thought_level",
              "options": [{"value": v} for v in ("low", "medium", "high", "xhigh")]}]
    conn = connect({"legacy_models": family, "config_options": stale})
    session = new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()),
                          model="fake-model-d", thinking="xhigh")
    got = [(m, p.get("modelId") or p.get("value")) for m, p in calls(conn)]
    assert got == [("session/set_model", "fake-model-d-high"),
                   ("session/set_config_option", "high")]
    assert session.effective_model == "fake-model-d-high"


def test_narrow_stale_surface_never_downgrades_the_picked_family(connect, monkeypatch):
    # Issue #191 review: the stale surface can be NARROWER than the picked family (a default
    # model offering only low/medium while the family offers up to high). Clamping against the
    # intersection would silently degrade the request from high to medium; the family levels
    # the picker already resolved against are the authority.
    monkeypatch.delenv(COLLAPSE_ENV, raising=False)
    family = ["fake-model-d-low", "fake-model-d-medium", "fake-model-d-high"]
    narrow = [{"id": "thinking_level", "category": "thought_level",
               "options": [{"value": "low"}, {"value": "medium"}]}]
    conn = connect({"legacy_models": family, "config_options": narrow})
    session = new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()),
                          model="fake-model-d", thinking="xhigh")
    got = [(m, p.get("modelId") or p.get("value")) for m, p in calls(conn)]
    assert got == [("session/set_model", "fake-model-d-high"),
                   ("session/set_config_option", "high")]  # never the narrow surface's "medium"
    assert session.effective_model == "fake-model-d-high"


def test_switch_model_clamps_to_the_family_not_the_stale_surface(connect, monkeypatch):
    # Issue #191 mid-session (issue #180 path): switch_model resolves against the cached
    # session-new surface through the same select_model, so a narrow stale surface must not
    # drag the picked family down there either.
    monkeypatch.delenv(COLLAPSE_ENV, raising=False)
    family = ["fake-model-d-low", "fake-model-d-medium", "fake-model-d-high"]
    narrow = [{"id": "thinking_level", "category": "thought_level",
               "options": [{"value": "low"}, {"value": "medium"}]}]
    conn = connect({"legacy_models": family, "config_options": narrow})
    session = new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()))
    picked = switch_model(conn, session, "fake-model-d", "xhigh")
    assert picked == "fake-model-d-high"
    got = [(m, p.get("modelId") or p.get("value")) for m, p in calls(conn)]
    assert got == [("session/set_model", "fake-model-d-high"),
                   ("session/set_config_option", "high")]


COLLAPSE_ENV = "HERMES_ANTIGRAVITY_ACP_MCP_COLLAPSE_EFFORT_MODELS"
GROUPED = ["fake-model-a-low", "fake-model-a-high", "fake-model-a-xhigh", "fake-model-b-high"]


@pytest.mark.parametrize(("opt_out", "model", "thinking", "current", "picked"), [
    # explicit opt-out (env): a base id is passed through untouched
    (True, "fake-model-a", "high", "", "fake-model-a"),
    (True, "fake-model-a", None, "fake-model-a-high", "fake-model-a"),
    # default on (issue #185): nearest offered sibling, ties to the lower level; effort beats currentModelId
    (False, "fake-model-a", "high", "fake-model-a-low", "fake-model-a-high"),
    (False, "fake-model-a", "medium", "", "fake-model-a-low"),
    # on, no effort: currentModelId if it is in the group, else the first offered sibling
    (False, "fake-model-a", None, "fake-model-a-high", "fake-model-a-high"),
    (False, "fake-model-a", None, "fake-model-b-high", "fake-model-a-low"),
    # on: a singleton is not a group
    (False, "fake-model-b", None, "", "fake-model-b"),
    # on: an offered composite id still wins over effort (#158)
    (False, "fake-model-a-high", "low", "", "fake-model-a-high"),
])
def test_collapsed_base_id_selection(connect, monkeypatch, opt_out, model, thinking, current, picked):
    if opt_out:
        monkeypatch.setenv(COLLAPSE_ENV, "0")
    else:
        monkeypatch.delenv(COLLAPSE_ENV, raising=False)  # collapsing is the default since issue #185
    conn = connect({"legacy_models": GROUPED, "current_model": current})
    session = new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()),
                          model=model, thinking=thinking)
    assert [p["modelId"] for m, p in calls(conn) if m == "session/set_model"] == [picked]
    assert session.effective_model == picked


def test_collapsed_base_id_effort_change_switches_in_place_by_default(tmp_path, monkeypatch):
    # Issue #185 default-on meets the issue #180 in-place switch: the picker keeps the
    # collapsed base id across effort changes, and the mid-session switch resolves the
    # nearest sibling on the SAME live session — no fresh session/new, no history replay.
    monkeypatch.delenv(COLLAPSE_ENV, raising=False)
    conv, log = make_conv(tmp_path, [[{"text": "one"}], [{"text": "two"}], [{"text": "three"}]],
                          behaviour_extra={"available_models": [{"modelId": m} for m in GROUPED]})
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        conv.run(msgs, TOOLS, "fake-model-a", thinking="low")
        msgs += [{"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}]
        conv.run(msgs, TOOLS, "fake-model-a", thinking="high")
        ev = events(log)
        sids = [e["sid"] for e in ev if e["ev"] == "prompt"]
        assert sids[0] == sids[1]
        assert len([e for e in ev if e["ev"] == "new"]) == 1
        assert [e.get("modelId") for e in ev if e["ev"] == "set_model"] == \
            ["fake-model-a-low", "fake-model-a-high"]  # creation + exactly one in-place switch
        assert conv.session.effective_model == "fake-model-a-high"
    finally:
        conv.close()


def test_thinking_change_mid_conversation_switches_in_place(tmp_path):
    # Issue #180: the official server records mid-session selections and rebuilds its agent
    # at the next turn with the persisted trajectory (live-verified on agy_acp_server 1.5.2),
    # so a thinking change continues on the SAME session — no fresh session/new, no replay.
    conv, log = make_conv(tmp_path, [[{"text": "one"}], [{"text": "two"}], [{"text": "three"}]],
                          behaviour_extra={"available_models": [{"modelId": m} for m in LEGACY],
                                           "config_options": THOUGHT})
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        conv.run(msgs, TOOLS, "m", thinking="medium")
        msgs += [{"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}]
        conv.run(msgs, TOOLS, "m", thinking="medium")  # same level: continue on the same session
        msgs += [{"role": "assistant", "content": "two"}, {"role": "user", "content": "more"}]
        conv.run(msgs, TOOLS, "m", thinking="high")
        ev = events(log)
        sids = [e["sid"] for e in ev if e["ev"] == "prompt"]
        assert sids[0] == sids[1] == sids[2]
        assert len([e for e in ev if e["ev"] == "new"]) == 1
        assert any(e["ev"] == "set_config_option" and e.get("value") == "high" for e in ev)
    finally:
        conv.close()


def test_model_change_mid_conversation_switches_in_place_with_158_precedence(tmp_path):
    # An offered effort-qualified composite id keeps its own suffix over the global thinking
    # level mid-session too (#158 precedence), and once the conversation settled on the new
    # id the next turn continues without another switch RPC.
    conv, log = make_conv(tmp_path, [[{"text": "one"}], [{"text": "two"}], [{"text": "three"}]],
                          behaviour_extra={"available_models": [{"modelId": m} for m in LEGACY],
                                           "config_options": THOUGHT})
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        conv.run(msgs, TOOLS, "fake-model-a-medium", thinking="medium")
        msgs += [{"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}]
        conv.run(msgs, TOOLS, "fake-model-a-xhigh", thinking="medium")
        msgs += [{"role": "assistant", "content": "two"}, {"role": "user", "content": "again"}]
        conv.run(msgs, TOOLS, "fake-model-a-xhigh", thinking="medium")
        ev = events(log)
        assert len({e["sid"] for e in ev if e["ev"] == "prompt"}) == 1
        assert [e.get("modelId") for e in ev if e["ev"] == "set_model"] == \
            ["fake-model-a-medium", "fake-model-a-xhigh"]  # creation + exactly one in-place switch
        assert not [e for e in ev if e["ev"] == "set_config_option"]  # the composite carries its level
        assert conv.session.effective_model == "fake-model-a-xhigh"
        assert conv.model == "fake-model-a-xhigh|medium"
    finally:
        conv.close()


def test_mid_session_switch_rpc_error_falls_back_to_replay(tmp_path):
    # A server refusing mid-session switches (but accepting creation-time selection) degrades
    # the in-place attempt to the fail-closed replay path: fresh session, full history replay.
    conv, log = make_conv(tmp_path, [[{"text": "one"}], [{"text": "two"}]],
                          behaviour_extra={"available_models": [{"modelId": m} for m in LEGACY],
                                           "config_options": THOUGHT,
                                           "reject_mid_session_switch": True})
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        r1 = conv.run(msgs, TOOLS, "fake-model-a-medium", thinking="medium")
        msgs += [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "next"}]
        r2 = conv.run(msgs, TOOLS, "fake-model-a-high", thinking="medium")
        ev = events(log)
        sids = [e["sid"] for e in ev if e["ev"] == "prompt"]
        assert len(sids) == 2 and sids[0] != sids[1]
        assert len([e for e in ev if e["ev"] == "new"]) == 2
        texts = [e["text"] for e in ev if e["ev"] == "prompt"]
        assert "q" in texts[1] and "one" in texts[1]  # the whole history was replayed
        assert r2["text"] == "two"
    finally:
        conv.close()


def test_tool_list_change_still_forces_replay_when_model_is_stable(tmp_path):
    # Issue #180 keeps tools_fp immutable: a tool list change replays even though the
    # model|thinking pair is unchanged and could otherwise continue in place.
    conv, log = make_conv(tmp_path, [[{"text": "one"}], [{"text": "two"}]])
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        conv.run(msgs, TOOLS, "m")
        msgs += [{"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}]
        other_tools = [{**TOOLS[0], "function": {**TOOLS[0]["function"], "name": "fetch2"}}]
        conv.run(msgs, other_tools, "m")
        ev = events(log)
        sids = [e["sid"] for e in ev if e["ev"] == "prompt"]
        assert len(sids) == 2 and sids[0] != sids[1]
        texts = [e["text"] for e in ev if e["ev"] == "prompt"]
        assert "q" in texts[1]  # history replayed into the fresh session
        # each session made its own creation-time selection; no mid-session switch RPC on s1
        assert [e["sid"] for e in ev if e["ev"] == "set_model"] == ["s1", "s2"]
    finally:
        conv.close()


def test_prompt_drops_images_when_the_agent_lacks_the_capability(connect):
    conn = connect({})
    session = new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()))
    session.prompt(render_delta([user_with(img(PNG_A))]), timeout=10)
    (params,) = [m["params"] for m in dump(conn)["log"] if m.get("method") == "session/prompt"]
    assert all(b["type"] == "text" for b in params["prompt"])


def test_prompt_keeps_images_when_the_agent_declares_them(connect):
    conn = connect({"prompt_images": True})
    session = new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()))
    session.prompt(render_delta([user_with(img(PNG_A))]), timeout=10)
    (params,) = [m["params"] for m in dump(conn)["log"] if m.get("method") == "session/prompt"]
    assert [b["type"] for b in params["prompt"]] == ["text", "image"]


def test_nearest_level_both_directions(connect):
    only_high = [{"id": "thinking_level", "category": "thought_level", "options": [{"value": "medium"}, {"value": "high"}]}]
    conn = connect({"config_options": only_high})
    new_session(conn, mcp_server=SERVER, gate=PermissionGate("hermes-deadbeef", set()), model="m", thinking="low")
    assert calls(conn)[-1] == ("session/set_config_option",
                               {"sessionId": "sess-1", "configId": "thinking_level", "value": "medium"})


def test_numbering_continues_across_prompts_on_one_session(tmp_path):
    conv, log = make_conv(tmp_path, [[{"text": "one"}], [{"text": "two"}]])
    try:
        msgs = [SYS, user_with(img(PNG_A))]
        conv.run(msgs, TOOLS, "m")
        msgs += [{"role": "assistant", "content": "one"}, user_with(img(PNG_B), img(PNG_A))]
        conv.run(msgs, TOOLS, "m")
        prompts = [e for e in events(log) if e["ev"] == "prompt"]
        assert prompts[1]["sid"] == prompts[0]["sid"]
        assert prompts[1]["text"] == "look\n[image #2]\n[image #1]"  # A keeps #1 and is not attached again
        assert prompts[1]["images"] == ["image/png"]
    finally:
        conv.close()


def test_data_url_with_parameters_is_inline():
    part = {"type": "image_url", "image_url": {"url": f"data:image/png;name=x.png;base64,{PNG_A}"}}
    assert image_blocks(render_delta([user_with(part)])) == [("image/png", PNG_A)]


def test_one_skipped_image_note_names_a_single_number():
    datas = [f"SU1H{i:04d}" for i in range(MAX_PROMPT_IMAGES + 1)]
    assert "(image #1 not attached: only the newest 8 are)" in render_replay([SYS, user_with(*[img(d) for d in datas])])[0]["text"]


@pytest.mark.parametrize(("text", "bad"), [("}", True), (" ]} ", True), ("...", True), ("", False), ("OK", False),
                                           ("\U0001F44D", False), ("好", False), ("}" * 9, False)])
def test_degenerate_reply_detection(text, bad):
    assert degenerate(text) is bad


def test_degenerate_final_reply_is_re_asked_once_on_the_same_session(tmp_path):
    conv, log = make_conv(tmp_path, [[{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"text": "}"}],
                                     [{"text": "the full answer"}]])
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        r1 = conv.run(msgs, TOOLS, "m")
        msgs += [asst(r1["tool_calls"]), {"role": "tool", "tool_call_id": r1["tool_calls"][0].id, "content": "A"}]
        r2 = conv.run(msgs, TOOLS, "m")
        assert r2["text"] == "the full answer" and r2["finish_reason"] == "stop"
        prompts = [e for e in events(log) if e["ev"] == "prompt"]
        assert len(prompts) == 2 and prompts[1]["sid"] == prompts[0]["sid"] and "'}'" in prompts[1]["text"]
    finally:
        conv.close()


def test_second_degenerate_reply_is_returned_as_is(tmp_path):
    conv, log = make_conv(tmp_path, [[{"text": "}"}], [{"text": "}"}]])
    try:
        assert conv.run([SYS, {"role": "user", "content": "q"}], TOOLS, "m")["text"] == "}"
        assert len([e for e in events(log) if e["ev"] == "prompt"]) == 2
    finally:
        conv.close()


def test_replays_of_one_conversation_share_a_byte_identical_prefix(tmp_path):
    # User stop is terminal for the ACP child; the registry hands the next turn a
    # fresh conversation carrying the same fence, so the rendered replay prefix
    # survives the cancel byte-identical.
    from antigravity_acp_mcp.conversation import Registry
    log = tmp_path / "agy.log"
    behaviour = json.dumps({"script": [[{"call": {"name": "fetch", "arguments": {"k": "a"}}}]],
                            "log": str(log), "new_delay": 0})

    def spawn(key: str, cwd: str) -> AcpConnection:
        conn = AcpConnection(sys.executable, [FAKE, behaviour], cwd)
        conn.start()
        conn.initialize()
        return conn

    reg = Registry(spawn)
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        conv = reg.get("k1")
        fence = conv.fence
        r1 = conv.run(msgs, TOOLS, "m")
        msgs += [asst(r1["tool_calls"]), {"role": "tool", "tool_call_id": r1["tool_calls"][0].id, "content": "A"}]
        conv.cancel()  # terminal: child reaped; the registry replaces it on the next get
        conv = reg.get("k1")
        assert conv.fence == fence  # render state survives the terminal cancel
        conv.run(msgs, TOOLS, "m")
        conv.cancel()
        conv = reg.get("k1")
        conv.run(msgs, TOOLS, "m")
        prompts = [e["text"] for e in events(log) if e["ev"] == "prompt"]
        assert len(prompts) == 3 and prompts[1].count(fence) == 2
        # identical through the end of the fenced tool output, not just the system band
        end = prompts[1].rindex(fence) + len(fence)
        assert prompts[2][:end] == prompts[1][:end]
    finally:
        reg.close_all()


@pytest.mark.parametrize("literal_row", [
    {"role": "user", "content": "what is [image #1]?"},
    {"role": "assistant", "content": "In [image #1] I see a cat"},
])
def test_typed_marker_text_never_decides_where_an_image_lands(literal_row):
    msgs = [SYS, literal_row, {"role": "user", "content": "ok"}, user_with(img(PNG_A))]
    blocks = render_replay(msgs)
    idx = next(i for i, b in enumerate(blocks) if b["type"] == "image")
    before = blocks[idx - 1]["text"]
    assert "<ACTIVE_REQUEST>" in before and before.endswith("[image #1]")  # placed in the active request
    assert "\x1e" not in "".join(b.get("text", "") for b in blocks)  # no sentinel leaks into the prompt


def test_marker_text_in_tool_output_does_not_move_the_image():
    msgs = [SYS, user_with(img(PNG_A)), {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "fetch", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "page says [image #1]"}]
    blocks = render_replay(msgs)
    idx = next(i for i, b in enumerate(blocks) if b["type"] == "image")
    assert "<ACTIVE_REQUEST>" in blocks[idx - 1]["text"] and "page says" not in blocks[idx - 1]["text"]



def test_replay_keeps_the_active_copy_of_a_repeated_system_message_full():
    big = "<system-message>\n" + "rule " * 60 + "\n</system-message>"
    msgs = [SYS, {"role": "user", "content": "first\n" + big}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second\n" + big}]
    text = "".join(b["text"] for b in render_replay(msgs, seen_sys=set()) if b["type"] == "text")
    active = text.split("<ACTIVE_REQUEST>")[1].split("</ACTIVE_REQUEST>")[0]
    history = text.split("<HISTORICAL_CONTEXT>")[1].split("</HISTORICAL_CONTEXT>")[0]
    assert "rule rule" in active and "rule rule" not in history
    assert "repeated in full later in this prompt" in history


def test_usage_update_frames_are_never_billing_usage(tmp_path):
    """Semantics split (issue #6 class): frames feed ONE unverified observation channel, never ``completion.usage``."""
    from antigravity_acp_mcp.client import _completion
    from antigravity_acp_mcp.usage_contract import estimate_tokens
    conv, _ = make_conv(tmp_path, [[{"usage": {"used": 1200, "size": 1000000, "inputTokens": 900,
                                               "outputTokens": 40}}, {"text": "hi"}]])
    try:
        r = conv.run([SYS, {"role": "user", "content": "q"}], TOOLS, "m")
        c = _completion(r, "m")
        # Frames never enter usage: the channel carries only the adapter's own
        # estimate, and no frame reading (1200/900/1000000/40) appears in it.
        assert c.usage is not None
        assert c.usage.completion_tokens == estimate_tokens("hi")
        assert c.usage.total_tokens < 10_000
        assert {c.usage.prompt_tokens, c.usage.completion_tokens}.isdisjoint(
            {1200, 900, 1000000, 40})
        obs = c.antigravity_usage_observations
        assert obs["used"] == 1200 and obs["size"] == 1000000
        assert obs["is_billing_usage"] is False
        assert obs["source"] == "acp.session/update:usage_update"
        assert obs["scope"] == "unverified_server_semantics"
        assert "not billing usage" in obs["semantics"]  # never a verified-occupancy claim
        assert obs["frame_tokens"] == {"input_tokens": 900, "output_tokens": 40}
    finally:
        conv.close()


def test_caller_cwd_is_never_deleted(tmp_path):
    keep = tmp_path / "workspace"
    keep.mkdir()
    conv, _ = make_conv(tmp_path, [[{"text": "x"}]], cwd=str(keep))
    conv.run([SYS, {"role": "user", "content": "q"}], TOOLS, "m")
    conv.close()
    assert keep.is_dir()
    handed = tmp_path / "pool-temp"
    handed.mkdir()
    conv, _ = make_conv(tmp_path, [[{"text": "x"}]], cwd=str(handed), owns_cwd=True)
    conv.close()
    assert not handed.exists()  # ownership handed over explicitly
    own, _ = make_conv(tmp_path, [[{"text": "x"}]])
    own_dir = own.cwd
    own.close()
    assert not os.path.exists(own_dir)


def test_duplicate_tool_result_request_is_refused_and_the_running_step_survives(tmp_path):
    import threading
    import time

    from antigravity_acp_mcp.conversation import ProviderError
    conv, _ = make_conv(tmp_path, [[{"call": {"name": "fetch", "arguments": {"k": "a"}}}, {"silent": 1.0},
                                    {"text": "done"}]])
    try:
        msgs = [SYS, {"role": "user", "content": "q"}]
        r1 = conv.run(msgs, TOOLS, "m")
        msgs += [asst(r1["tool_calls"]), {"role": "tool", "tool_call_id": r1["tool_calls"][0].id, "content": "A"}]
        out = []
        t = threading.Thread(target=lambda: out.append(conv.run(msgs, TOOLS, "m")))
        t.start()
        time.sleep(0.3)
        with pytest.raises(ProviderError, match="duplicate"):
            conv.run(msgs, TOOLS, "m")
        t.join(20)
        assert out and out[0]["text"] == "done"
    finally:
        conv.close()


def test_replay_budget_preserves_active_request_and_drops_old_history_and_images():
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES
    sys_msg = {"role": "system", "content": "sys " * 2000}
    msgs = [sys_msg, user_with(img(PNG_A)), {"role": "assistant", "content": "old screenshot reply"}]
    for i in range(65):
        msgs.append({"role": "user", "content": f"old turn {i} " + ("漢" * 1000)})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "fetch", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"tool-{i}-" + ("X" * 10000)})
        msgs.append({"role": "assistant", "content": f"done {i}"})
    msgs.append(user_with(img(PNG_B)))
    msgs.append({"role": "assistant", "content": "recent turn reply"})
    msgs.append({"role": "user", "content": "最新的實際問題：每日提醒每次都是真的對話嗎？"})
    blocks = render_replay(msgs)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert len(full_text.encode("utf-8")) <= MAX_REPLAY_BYTES
    assert "<ACTIVE_REQUEST>\n最新的實際問題：每日提醒每次都是真的對話嗎？\n</ACTIVE_REQUEST>" in full_text
    assert full_text.endswith("Use the provided tools when you need them; respond to ACTIVE_REQUEST.")
    assert "recent turn reply" in full_text
    assert "earlier historical messages omitted" in full_text
    # Dropped old screenshot PNG_A must NOT be attached; surviving recent PNG_B MUST be attached as #1.
    assert image_blocks(blocks) == [("image/png", PNG_B)]
    assert "[image #1]" in full_text and "[image #2]" not in full_text


def test_replay_budget_shrinks_historical_tool_outputs_before_dropping_turns():
    msgs = [
        SYS,
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "fetch", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "HEAD-" + ("Z" * 20_000) + "-TAIL"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ]
    blocks = render_replay(msgs, max_bytes=12_000)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert len(full_text.encode("utf-8")) <= 12_000
    assert "first question" in full_text and "first answer" in full_text
    assert "HEAD-" in full_text and "-TAIL" in full_text
    assert "truncated" in full_text and "earlier historical messages omitted" not in full_text
    assert "<ACTIVE_REQUEST>\nsecond question\n</ACTIVE_REQUEST>" in full_text


def test_replay_budget_handles_oversized_system_and_cjk_safely():
    msgs = [
        {"role": "system", "content": "系統規則：" + ("繁體中文測試" * 1000)},
        {"role": "user", "content": "歷史訊息" * 500},
        {"role": "assistant", "content": "歷史回覆" * 500},
        {"role": "user", "content": "最後一個真正的問題"},
    ]
    blocks = render_replay(msgs, max_bytes=4_000)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert len(full_text.encode("utf-8")) <= 4_000
    assert "<ACTIVE_REQUEST>\n最後一個真正的問題\n</ACTIVE_REQUEST>" in full_text


@pytest.mark.parametrize("limit", [200, 1_024, 4_000, 180_000])
def test_replay_budget_enforces_limit_on_oversized_progress_and_assistant_calls(limit):
    msgs_tool = [
        {"role": "system", "content": "sys " * 500},
        {"role": "user", "content": "active question 🚀 " + ("漢" * 1000)},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "write_file",
                                                          "arguments": '{"body":"' + ("W" * 200_000) + '"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "T" * 200_000},
    ]
    msgs_asst = [
        {"role": "system", "content": "sys " * 500},
        {"role": "user", "content": "active question 🎉 " + ("字" * 1000)},
        {"role": "assistant", "content": "A" * 200_000},
    ]
    msgs_no_user = [{"role": "assistant", "content": "N" * 200_000}]
    for msgs in (msgs_tool, msgs_asst, msgs_no_user):
        blocks = render_replay(msgs, max_bytes=limit)
        full_text = "".join(b["text"] for b in blocks if b["type"] == "text")
        assert len(full_text.encode("utf-8")) <= limit


def test_replay_budget_oversized_active_with_image_has_no_orphan_registration():
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES, _Images
    msgs = [
        SYS,
        {"role": "user", "content": [
            {"type": "text", "text": "LONG-" + ("漢" * 70_000) + "-END"},
            img(PNG_B),
        ]},
    ]
    sink = _Images()
    blocks = render_replay(msgs, imgs=sink, max_bytes=MAX_REPLAY_BYTES)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert len(full_text.encode("utf-8")) <= MAX_REPLAY_BYTES
    assert image_blocks(blocks) == [("image/png", PNG_B)]
    assert len(sink.items) == 1 and "[image #1]" in full_text

    tiny_sink = _Images()
    tiny_blocks = render_replay(msgs, imgs=tiny_sink, max_bytes=200)
    tiny_text = "".join(b["text"] for b in tiny_blocks if b["type"] == "text")
    assert len(tiny_text.encode("utf-8")) <= 200
    assert len(image_blocks(tiny_blocks)) == len(tiny_sink.items)
    if tiny_sink.items:
        assert "[image #1]" in tiny_text

    clamp_sink = _Images()
    clamp_blocks = render_replay(msgs, imgs=clamp_sink, max_bytes=80)
    clamp_text = "".join(b["text"] for b in clamp_blocks if b["type"] == "text")
    assert len(clamp_text.encode("utf-8")) <= 80
    assert image_blocks(clamp_blocks) == [] and len(clamp_sink.items) == 0


def test_replay_budget_compacts_earlier_progress_ledger_before_dropping(caplog):
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES, _Images

    # 120-round single-turn replay (~720 KB raw): step 1 is a skill_view, followed by 119 large tool rounds,
    # with an image in an early tool output (compacted -> must not leave orphan image) and one in the last tool.
    msgs = [
        SYS,
        {"role": "user", "content": "Run the daily audit without repeating skill_view."},
        {"role": "assistant", "content": "Loading skill first.", "tool_calls": [
            {"id": "c0", "type": "function", "function": {"name": "skill_view",
                                                          "arguments": '{"name":"daily-audit"}'}}]},
        {"role": "tool", "tool_call_id": "c0", "content": [
            {"type": "text", "text": "SKILL-LOADED-OK " + ("S" * 6_000)},
            img(PNG_A),
        ]},
    ]
    for i in range(1, 120):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {
                "name": "read_file", "arguments": json.dumps({"path": f"/work/file_{i}.py"})
            }}]})
        if i == 119:
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": [
                {"type": "text", "text": f"LATEST-DETAIL-{i}-" + ("R" * 1_500)},
                img(PNG_B),
            ]})
        else:
            msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"OUT-{i}-" + ("D" * 6_000)})

    sink = _Images()
    with caplog.at_level("WARNING", logger="antigravity_acp_mcp.conversation"):
        blocks = render_replay(msgs, imgs=sink, max_bytes=MAX_REPLAY_BYTES)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert len(full_text.encode("utf-8")) <= MAX_REPLAY_BYTES
    # Step 1 survived in the compact progress ledger (model sees it already ran skill_view).
    assert 'skill_view({"name":"daily-audit"})' in full_text
    assert "SKILL-LOADED-OK" in full_text
    assert "earlier progress messages omitted" not in full_text
    # Latest step stayed detailed and kept its image without orphan registrations from compacted early steps.
    assert "LATEST-DETAIL-119-" in full_text
    assert image_blocks(blocks) == [("image/png", PNG_B)]
    assert len(sink.items) == 1 and "[image #1]" in full_text
    assert "progress 240/240 (" in caplog.text and "compacted)" in caplog.text

    # When even the compact ledger exceeds a tight budget, oldest entries drop with an explicit omission marker.
    tight_sink = _Images()
    tight_blocks = render_replay(msgs, imgs=tight_sink, max_bytes=4_000)
    tight_text = "".join(b["text"] for b in tight_blocks if b["type"] == "text")
    assert len(tight_text.encode("utf-8")) <= 4_000
    assert "earlier progress messages omitted" in tight_text
    assert "file_119.py" in tight_text
    assert len(image_blocks(tight_blocks)) == len(tight_sink.items)


@pytest.mark.parametrize("sys_bytes,active_bytes", [(40_000, 215_000), (200_000, 2_000)])
def test_replay_budget_keeps_progress_ledger_when_system_and_active_fill_the_budget(sys_bytes, active_bytes):
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES, _Images

    # Oversized fixed sections (system + active request) must not evict the entire progress ledger on replay.
    system = {"role": "system", "content": "SYS-HEAD " + ("s" * sys_bytes) + " SYS-TAIL"}
    msgs = [system, {"role": "user", "content": "TASK-HEAD feeder pass. " + ("p" * active_bytes) + " TASK-TAIL"}]
    for i in range(46):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"t{i}", "type": "function", "function": {
                "name": "terminal", "arguments": json.dumps({"command": f"python3 step_{i}.py"})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": f"STEP-{i}-DONE " + ("o" * 3_000)})

    sink = _Images()
    blocks = render_replay(msgs, imgs=sink, max_bytes=MAX_REPLAY_BYTES)
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    assert len(text.encode("utf-8")) <= MAX_REPLAY_BYTES
    assert "<ACTIVE_REQUEST_PROGRESS>" in text
    # The first and the latest completed steps are both visible, so the model continues instead of restarting.
    assert "step_0.py" in text and "STEP-0-DONE" in text
    assert "step_45.py" in text and "STEP-45-DONE" in text
    assert "earlier progress messages omitted" not in text
    # The oversized fixed sections are middle-trimmed, never amputated at either end.
    assert "TASK-HEAD" in text and "TASK-TAIL" in text
    assert "SYS-HEAD" in text and "SYS-TAIL" in text


def test_replay_budget_compacts_old_historical_tool_rounds_before_dropping_user_turns(caplog):
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES, _Images

    # 12 user/assistant turns with 10 heavy tool rounds each (~750 KB raw): compacting old tool calls/results
    # keeps every single user and assistant prose turn inside MAX_REPLAY_BYTES with zero omitted messages.
    msgs = [SYS]
    for u in range(12):
        msgs.append({"role": "user", "content": f"USER-TURN-{u:02d}: requirement #{u}"})
        for t in range(10):
            cid = f"c_{u}_{t}"
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {
                    "name": "terminal", "arguments": json.dumps({"command": "echo " + ("A" * 1_500)})
                }}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": f"TOOL-OUT-{u}-{t} " + ("B" * 4_500)})
        msgs.append({"role": "assistant", "content": f"ASST-REPLY-{u:02d}: completed #{u}"})
    msgs.append({"role": "user", "content": "continue"})

    sink = _Images()
    with caplog.at_level("WARNING", logger="antigravity_acp_mcp.conversation"):
        blocks = render_replay(msgs, imgs=sink, max_bytes=MAX_REPLAY_BYTES)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")

    assert len(full_text.encode("utf-8")) <= MAX_REPLAY_BYTES
    assert "earlier historical messages omitted" not in full_text
    assert "tool msgs compacted" in caplog.text
    for u in range(12):
        assert f"USER-TURN-{u:02d}: requirement #{u}" in full_text
        assert f"ASST-REPLY-{u:02d}: completed #{u}" in full_text
    assert "<ACTIVE_REQUEST>\ncontinue\n</ACTIVE_REQUEST>" in full_text


def test_replay_budget_preserves_long_prose_when_tool_trim_fits():
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES, _Images

    # Raw replay (~200 KB) exceeds MAX_REPLAY_BYTES because of historical tool outputs,
    # while trimming tool outputs alone drops it well under budget (~70 KB): historical
    # user/assistant prose messages above 4 KB must stay completely intact.
    msgs = [
        SYS,
        {"role": "user", "content": "USER-HEAD " + ("u" * 2_400) + " USER-MID-SENTINEL " + ("u" * 2_400) + " USER-TAIL"},
    ]
    for i in range(12):
        cid = f"t{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"idx": i})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": f"TOOL-{i}-HEAD " + ("x" * 16_000) + f" TOOL-{i}-TAIL"})
    msgs.append({
        "role": "assistant",
        "content": "ASST-HEAD " + ("a" * 2_800) + " ASST-MID-SENTINEL " + ("a" * 2_800) + " ASST-TAIL",
    })
    msgs.append({"role": "user", "content": "ok option 1"})

    blocks = render_replay(msgs, imgs=_Images(), max_bytes=MAX_REPLAY_BYTES)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")

    assert len(full_text.encode("utf-8")) <= MAX_REPLAY_BYTES
    assert "in tool output ...]" in full_text
    assert "USER-MID-SENTINEL" in full_text
    assert "ASST-MID-SENTINEL" in full_text
    assert "in user message ...]" not in full_text
    assert "in assistant message ...]" not in full_text
    assert "earlier historical messages omitted" not in full_text


def test_replay_budget_preserves_long_prose_when_tool_compaction_fits(caplog):
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES, _Images

    # Many tool rounds force Tier 1b tool compaction, leaving plenty of room for 5.5 KB
    # assistant prose replies: those replies must remain untrimmed.
    msgs = [SYS]
    for u in range(10):
        msgs.append({"role": "user", "content": f"TURN-{u:02d}"})
        for t in range(8):
            cid = f"tc_{u}_{t}"
            msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {
                    "name": "terminal", "arguments": json.dumps({"cmd": f"step_{u}_{t}"})}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": f"OUT-{u}-{t} " + ("z" * 6_000)})
        msgs.append({
            "role": "assistant",
            "content": f"REPLY-{u:02d}-HEAD " + ("r" * 2_600) + f" REPLY-{u:02d}-MID " + ("r" * 2_600) + f" REPLY-{u:02d}-TAIL",
        })
    msgs.append({"role": "user", "content": "proceed"})

    with caplog.at_level("WARNING", logger="antigravity_acp_mcp.conversation"):
        blocks = render_replay(msgs, imgs=_Images(), max_bytes=MAX_REPLAY_BYTES)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")

    assert len(full_text.encode("utf-8")) <= MAX_REPLAY_BYTES
    assert "tool msgs compacted" in caplog.text
    assert "earlier historical messages omitted" not in full_text
    assert "in assistant message ...]" not in full_text
    for u in range(10):
        assert f"REPLY-{u:02d}-MID" in full_text


def test_replay_budget_caps_long_prose_only_when_still_over_budget():
    from antigravity_acp_mcp.conversation import MAX_REPLAY_BYTES, _Images

    # Pure prose history (~250 KB) exceeds MAX_REPLAY_BYTES with no tool outputs to trim:
    # Tier 1c kicks in to shrink individual prose lines before dropping any turns.
    msgs = [SYS]
    for u in range(10):
        msgs.append({"role": "user", "content": f"Q-{u:02d}"})
        msgs.append({
            "role": "assistant",
            "content": f"LONG-{u:02d}-HEAD " + ("p" * 25_000) + f" LONG-{u:02d}-TAIL",
        })
    msgs.append({"role": "user", "content": "final question"})

    blocks = render_replay(msgs, imgs=_Images(), max_bytes=MAX_REPLAY_BYTES)
    full_text = "".join(b["text"] for b in blocks if b["type"] == "text")

    assert len(full_text.encode("utf-8")) <= MAX_REPLAY_BYTES
    assert "in assistant message ...]" in full_text
    assert "earlier historical messages omitted" not in full_text
    for u in range(10):
        assert f"LONG-{u:02d}-HEAD" in full_text
        assert f"LONG-{u:02d}-TAIL" in full_text
