"""Turn matcher for the suspended-prompt design (PlanC component 5) and the replay-guard seed (component 6).

Pure functions over Hermes's OpenAI-shaped message lists; no I/O. The facade owns state and acts on the
decision. Decisions:

- ``resume_held``: the tail is exactly the tool rows for the call ids already handed to Hermes (H) → answer the
  parked MCP calls with these contents and keep reading the same ACP prompt.
- ``continue``: the session is idle and not retired, the projected prefix matches what it has seen, and the delta
  starts a new user turn → send only the delta as a new ``session/prompt``.
- ``supersede``: a new user turn while a prompt is live (in flight or parked) → cancel it, then ``replay``.
- ``guest``: a positively recognised side request (``/btw`` fork) while a prompt is live → own stateless session.
- ``replay``: everything else (first request, retry of the same create, dropped call, steer after a tool row,
  compression rewrite, detached tool result after a cancel) → fresh session, full text replay. Always safe.

The prefix is compared on a projection that ignores assistant text (Hermes may transform the reply it stores) but
keeps assistant tool-call ids, user/system text and tool rows.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

BTW_FORK_MARKER = "The user asked a quick SIDE question with /btw"
STEER_MARKER_PREFIX = "[OUT-OF-BAND USER MESSAGE"


@dataclass(frozen=True)
class TurnView:
    """What the conversation's ACP session has already consumed."""

    consumed: int = 0  # number of Hermes messages represented in the session, incl. the pending assistant slot
    prefix_fp: str = ""  # fingerprint of project(messages[:consumed])
    seen: tuple = ()  # project(messages[:consumed]) for diagnostics only (explain_mismatch); never logged raw
    handed_out: tuple[str, ...] = ()  # H: call ids returned to Hermes as tool_calls, not yet answered
    live: bool = False  # a prompt is in flight or parked
    retired: bool = False  # the session was cancelled and must never be prompted again


@dataclass
class Decision:
    kind: str
    delta: list[dict[str, Any]] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)  # call id -> raw tool content (resume_held)
    steer_messages: list[dict[str, Any]] = field(default_factory=list)  # out-of-band /steer user rows after tool rows


IMAGE_PART_TYPES = ("image", "image_url", "input_image")
_DATA_URL = re.compile(r"^data:([\w.+-]+/[\w.+-]+)(?:;[^,;]+)*;base64,(.*)$", re.DOTALL)


def _image(part: dict[str, Any]) -> tuple[str, str] | None:
    """(mimeType, base64 data) of an inline image part; None for remote URLs and non-images."""
    if part.get("type") == "image" and part.get("data"):
        return str(part.get("mimeType") or part.get("mime_type") or "image/png"), str(part["data"])
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    m = _DATA_URL.match(str(url or ""))
    return (m.group(1), m.group(2)) if m else None


def images(content: Any) -> list[tuple[str, str]]:
    """Inline images of a message's content, in order."""
    if not isinstance(content, list):
        return []
    return [img for p in content if isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES
            and (img := _image(p))]


def _text(content: Any) -> str:
    """Text of a message's content; each image part becomes an ``[image]`` placeholder at its position."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append("[image]" if part.get("type") in IMAGE_PART_TYPES
                             else str(part.get("text") or part.get("type") or ""))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    return str(content)


def _image_ids(content: Any) -> tuple[str, ...]:
    return tuple(hashlib.sha256(data.encode()).hexdigest()[:16] for _, data in images(content))


def _tool_call_ids(message: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        str(tc.get("id") or "") for tc in (message.get("tool_calls") or []) if isinstance(tc, dict)
    )


def project(message: dict[str, Any]) -> tuple:
    role = str(message.get("role") or "")
    if role == "assistant":
        return ("assistant", tuple(sorted(_tool_call_ids(message))))
    content = message.get("content")
    if role == "tool":
        return ("tool", str(message.get("tool_call_id") or ""), _image_ids(content), _text(content))
    return (role, _image_ids(content), _text(content))


def fingerprint(messages: list[dict[str, Any]]) -> str:
    blob = json.dumps([project(m) for m in messages if isinstance(m, dict)], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def view_after(messages: list[dict[str, Any]], *, handed_out: tuple[str, ...] = (), live: bool = False) -> TurnView:
    """The view once a prompt step ends: Hermes will append one assistant message (text, or tool_calls = H)."""
    pending = {"role": "assistant", "tool_calls": [{"id": i} for i in handed_out]}
    seen = [*[m for m in messages if isinstance(m, dict)], pending]
    return TurnView(consumed=len(seen), prefix_fp=fingerprint(seen), handed_out=handed_out, live=live,
                    seen=tuple(project(m) for m in seen))


def is_guest_shape(messages: list[dict[str, Any]], tools: list[Any] | None) -> bool:
    """Positive match only: the ``/btw`` fork (tools denied, last user row starts with the fork prompt)."""
    if tools:
        return False
    users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    return bool(users) and _text(users[-1].get("content")).lstrip().startswith(BTW_FORK_MARKER)


_EXPANDABLE_BATCH_TOOL = "tool_call"


def _call_name(tc: dict[str, Any]) -> str:
    fn = tc.get("function")
    return str(fn.get("name") or "") if isinstance(fn, dict) else ""


def _group_expanded_tool_calls(tool_calls: list[dict[str, Any]], held: set[str]) -> dict[str, list[str]] | None:
    """Group Hermes-expanded ``tool_call`` siblings under their immediately preceding held ``tool_call`` parent.

    Hermes's ``expand_local_tool_batches()`` splits a multi-entry ``tool_call(calls=[e0, e1, ...])`` into
    ``[parent_id (calls=[e0]), synth_1 (calls=[e1]), ...]`` before persisting/executing, so the assistant message
    carries extra synthetic ``tool_call`` ids right after the parent id. Returns ``None`` for any other shape so
    unrelated edits still fall back to ``replay``.
    """
    groups: dict[str, list[str]] = {}
    active_batch_parent: str | None = None
    for tc in tool_calls:
        cid = str(tc.get("id") or "")
        if not cid:
            return None
        name = _call_name(tc)
        if cid in held:
            groups[cid] = [cid]
            active_batch_parent = cid if name == _EXPANDABLE_BATCH_TOOL else None
        elif name == _EXPANDABLE_BATCH_TOOL and active_batch_parent is not None:
            groups[active_batch_parent].append(cid)
        else:
            return None
    return groups if set(groups) == held else None


def _combine_expanded_tool_results(contents: list[Any]) -> Any:
    """Re-combine ordered tool outputs from a Hermes-expanded ``tool_call`` batch into one parked MCP answer."""
    if len(contents) == 1:
        return contents[0]
    if any(images(c) for c in contents):
        parts: list[dict[str, Any]] = []
        for idx, c in enumerate(contents, start=1):
            parts.append({"type": "text", "text": f"[call {idx} result]\n"})
            if isinstance(c, list):
                for part in c:
                    parts.append(part if isinstance(part, dict) else {"type": "text", "text": str(part)})
            else:
                parts.append({"type": "text", "text": _text(c)})
        return parts
    parsed: list[Any] = []
    for c in contents:
        txt = _text(c)
        try:
            parsed.append(json.loads(txt) if txt.strip() else txt)
        except ValueError:
            parsed.append(txt)
    return json.dumps({"results": parsed}, ensure_ascii=False)


def _is_steer_user_message(message: dict[str, Any]) -> bool:
    """True for Hermes out-of-band /steer user messages injected right after tool results."""
    return (
        message.get("role") == "user"
        and _text(message.get("content")).lstrip().startswith(STEER_MARKER_PREFIX)
    )


def classify(messages: list[dict[str, Any]], view: TurnView | None, tools: list[Any] | None = None) -> Decision:
    msgs = [m for m in messages if isinstance(m, dict)]
    if view is None or view.consumed == 0:
        return Decision("replay")
    if view.live and is_guest_shape(msgs, tools):
        return Decision("guest")
    if view.handed_out:
        held = set(view.handed_out)
        last_call = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant" and m.get("tool_calls")),
                        default=-1)
        if last_call >= 0:
            tool_calls = [tc for tc in (msgs[last_call].get("tool_calls") or []) if isinstance(tc, dict)]
            call_ids = [str(tc.get("id") or "") for tc in tool_calls]
            tail = msgs[last_call + 1:]
            tool_tail = [m for m in tail if m.get("role") == "tool"]
            non_tool_tail = [m for m in tail if m.get("role") != "tool"]
            all_tool_prefix = tail[:len(tool_tail)] == tool_tail
            tail_ids = [str(m.get("tool_call_id") or "") for m in tool_tail]
            matched_results: dict[str, Any] | None = None
            is_expanded = False
            if (set(call_ids) == held and tool_tail and all_tool_prefix
                    and len(tail_ids) == len(set(tail_ids)) and set(tail_ids) == held):
                matched_results = {str(m["tool_call_id"]): m.get("content") for m in tool_tail}
            elif (len(call_ids) > len(held) and len(call_ids) == len(set(call_ids))
                    and held.issubset(set(call_ids))
                    and tool_tail and all_tool_prefix
                    and len(tail_ids) == len(set(tail_ids)) and set(tail_ids) == set(call_ids)):
                groups = _group_expanded_tool_calls(tool_calls, held)
                if groups is not None:
                    by_id = {str(m["tool_call_id"]): m.get("content") for m in tool_tail}
                    matched_results = {
                        parent_id: _combine_expanded_tool_results([by_id[cid] for cid in cids])
                        for parent_id, cids in groups.items()
                    }
                    is_expanded = True
            if matched_results is not None:
                if not non_tool_tail:
                    return Decision("resume_held", tool_results=matched_results)
                prefix_ok = (
                    (last_call == view.consumed - 1
                     and len(view.seen) >= view.consumed
                     and [project(m) for m in msgs[:last_call]] == list(view.seen[:last_call]))
                    if is_expanded
                    else (len(msgs) > view.consumed and fingerprint(msgs[:view.consumed]) == view.prefix_fp)
                )
                if all(_is_steer_user_message(m) for m in non_tool_tail) and prefix_ok:
                    return Decision("resume_held", tool_results=matched_results, steer_messages=non_tool_tail)
    if len(msgs) <= view.consumed or fingerprint(msgs[:view.consumed]) != view.prefix_fp:
        return Decision("replay")
    delta = msgs[view.consumed:]
    if not any(m.get("role") == "user" for m in delta):
        return Decision("replay", delta=delta)  # e.g. detached tool rows after a cancel, or a dropped call
    if view.live:
        return Decision("supersede", delta=delta)
    if view.retired or view.handed_out:
        return Decision("replay", delta=delta)
    return Decision("continue", delta=delta)


def explain_mismatch(messages: list[dict[str, Any]], seen: list[tuple]) -> str:
    """Why the prefix no longer matches: position, role and which part differs. Never returns content."""
    msgs = [m for m in messages if isinstance(m, dict)]
    for i, old in enumerate(seen):
        if i >= len(msgs):
            return f"history shorter than seen ({len(msgs)} < {len(seen)})"
        new = project(msgs[i])
        if new != old:
            if new[0] != old[0]:
                return f"index {i}: role {old[0]} -> {new[0]}"
            if new[0] == "assistant":
                return f"index {i}: assistant tool-call ids differ ({len(old[1])} -> {len(new[1])} calls)"
            if new[0] == "tool" and new[1] != old[1]:
                return f"index {i}: tool_call_id differs"
            if new[-2] != old[-2]:
                return f"index {i}: {new[0]} images differ ({len(old[-2])} -> {len(new[-2])})"
            old_t, new_t = old[-1], new[-1]
            common = next((k for k in range(min(len(old_t), len(new_t))) if old_t[k] != new_t[k]),
                          min(len(old_t), len(new_t)))
            return (f"index {i}: {new[0]} text differs (len {len(old_t)} -> {len(new_t)}, "
                    f"first difference at char {common})")
    return "prefix matches"


def canonical_args(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            return arguments.strip()
    return json.dumps(arguments if arguments is not None else {}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def trailing_tool_round(messages: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Replay-guard seed: (name, canonical args) of the last assistant tool round that has tool rows after it."""
    msgs = [m for m in messages if isinstance(m, dict)]
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            answered = {str(t.get("tool_call_id") or "") for t in msgs[i + 1:] if t.get("role") == "tool"}
            seed = set()
            for tc in m["tool_calls"]:
                if isinstance(tc, dict) and str(tc.get("id") or "") in answered:
                    fn = tc.get("function") or {}
                    seed.add((str(fn.get("name") or ""), canonical_args(fn.get("arguments"))))
            return seed
        if m.get("role") == "user":
            return set()
    return set()
