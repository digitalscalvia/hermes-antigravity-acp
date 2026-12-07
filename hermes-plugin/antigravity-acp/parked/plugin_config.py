"""Read-only resolver for plugin UI settings in ``${HERMES_HOME}/config.yaml``.

Settings configured through Hermes Desktop (Settings > Plugins) or
``hermes plugins config`` are persisted under::

    plugins:
      entries:
        <plugin-id>:
          settings:
            <key>: <value>

Every user-tunable operational setting follows strict precedence::

    explicit function/constructor argument
      > HERMES_ANTIGRAVITY_ACP_* environment variable
      > plugins.entries.<plugin-id>.settings.<key> in ${HERMES_HOME}/config.yaml
      > code default

This module lives inside ``parked/`` (alongside ``usage_contract.py`` and
``usage_store.py``) so both Parked-MCP modules (when mounted standalone as
``antigravity_acp_mcp`` in tests) and top-level Replay modules share one
single-owner implementation with zero additional Hermes Core imports.
"""

from __future__ import annotations

import math
import os
import stat
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

try:
    import yaml  # PyYAML is present in the Hermes runtime; stdlib fallback covers minimal CI.
except ImportError:  # pragma: no cover - exercised explicitly in minimal CI venv
    yaml = None  # type: ignore[assignment]

CANONICAL_PLUGIN_IDS: tuple[str, ...] = (
    "antigravity-acp-provider",
    "model-providers/antigravity-acp",
    "antigravity-acp",
)

try:
    _PLUGIN_ROOT: Path | None = Path(__file__).resolve().parents[1]
except OSError:  # pragma: no cover - defensive
    _PLUGIN_ROOT = None

_MAX_CACHED_CONFIGS = 16
_cache_lock = threading.Lock()
_config_cache: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}


def reset_cache() -> None:
    """Clear the parsed ``config.yaml`` stat cache (primarily for tests)."""
    with _cache_lock:
        _config_cache.clear()


def _resolve_hermes_home() -> Path | None:
    """Resolve active Hermes home without introducing new Core imports.

    Returns ``None`` instead of raising when ``hermes_compat.get_hermes_home``
    cannot resolve safely (for example, synthetic unit tests with mocked
    ``providers`` and no ``HERMES_HOME``), because UI config is optional.
    """
    pkg = __package__ or ""
    if "." in pkg:
        try:
            from ..hermes_compat import get_hermes_home

            return Path(get_hermes_home())
        except (ImportError, RuntimeError, OSError, ValueError):
            return None
    try:
        from ._upstream import get_hermes_home

        return Path(get_hermes_home())
    except (ImportError, RuntimeError, OSError, ValueError):
        configured = os.environ.get("HERMES_HOME", "").strip()
        if configured:
            return Path(os.path.expandvars(os.path.expanduser(configured)))
        return None


def _candidate_plugin_ids(hermes_home: Path) -> tuple[str, ...]:
    """Ordered ``plugins.entries`` keys where this plugin's settings may live."""
    ids: list[str] = []
    if _PLUGIN_ROOT is not None:
        try:
            plugins_dir = (hermes_home / "plugins").resolve()
            if _PLUGIN_ROOT.is_relative_to(plugins_dir):
                rel = _PLUGIN_ROOT.relative_to(plugins_dir).as_posix()
                if rel and rel != ".":
                    ids.append(rel)
        except OSError:
            pass
    for candidate in CANONICAL_PLUGIN_IDS:
        if candidate not in ids:
            ids.append(candidate)
    return tuple(ids)


# ---- Stdlib YAML mapping subset fallback (for Core-less minimal test envs) ---


def _strip_yaml_comment(line: str) -> str:
    """Remove trailing ``# comment`` outside token-opening single or double quotes."""
    in_single = False
    in_double = False
    escaped = False
    flow_depth = 0
    seen_kv_colon = False
    can_open_quote = True
    idx = 0
    length = len(line)
    while idx < length:
        ch = line[idx]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if idx + 1 < length and line[idx + 1] == "'":
                    idx += 2
                    continue
                in_single = False
        else:
            if ch == "#" and (idx == 0 or line[idx - 1].isspace()):
                return line[:idx]
            if can_open_quote and ch == '"':
                in_double = True
                can_open_quote = False
            elif can_open_quote and ch == "'":
                in_single = True
                can_open_quote = False
            elif ch.isspace():
                pass
            elif idx == 0 and ch == "-" and (length == 1 or line[1].isspace()):
                can_open_quote = True
            elif ch in ("[", "{"):
                flow_depth += 1
                can_open_quote = True
            elif ch in ("]", "}"):
                flow_depth = max(0, flow_depth - 1)
                can_open_quote = False
            elif ch == "," and flow_depth > 0:
                can_open_quote = True
            elif ch == ":" and (idx + 1 == length or line[idx + 1].isspace()):
                if flow_depth > 0:
                    can_open_quote = True
                elif not seen_kv_colon:
                    seen_kv_colon = True
                    can_open_quote = True
                else:
                    can_open_quote = False
            else:
                can_open_quote = False
        idx += 1
    if in_single or in_double:
        raise ValueError("unclosed quoted string in YAML")
    return line


def _unquote_yaml_string(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return raw[1:-1].replace("''", "'")
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        inner = raw[1:-1]
        out: list[str] = []
        idx = 0
        while idx < len(inner):
            ch = inner[idx]
            if ch == "\\" and idx + 1 < len(inner):
                nxt = inner[idx + 1]
                escapes = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "/": "/"}
                out.append(escapes.get(nxt, nxt))
                idx += 2
            else:
                out.append(ch)
                idx += 1
        return "".join(out)
    return raw


def _split_yaml_kv(content: str) -> tuple[str, str]:
    """Split ``key: value`` honoring single/double quotes in the key."""
    in_single = False
    in_double = False
    escaped = False
    idx = 0
    length = len(content)
    while idx < length:
        ch = content[idx]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if idx + 1 < length and content[idx + 1] == "'":
                    idx += 2
                    continue
                in_single = False
        else:
            if idx == 0 and ch == '"':
                in_double = True
            elif idx == 0 and ch == "'":
                in_single = True
            elif ch == ":" and (idx + 1 == length or content[idx + 1].isspace()):
                raw_key = content[:idx].strip()
                if not raw_key:
                    raise ValueError("empty mapping key")
                if raw_key[0] in ("'", '"') and raw_key[-1] == raw_key[0]:
                    key = _unquote_yaml_string(raw_key)
                elif any(c in raw_key for c in "{}[]"):
                    raise ValueError("unsupported mapping key syntax")
                else:
                    key = raw_key
                return key, content[idx + 1 :].strip()
        idx += 1
    raise ValueError("expected key: value mapping entry")


def _parse_yaml_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text or text in ("null", "Null", "NULL", "~"):
        return None
    if (text.startswith('"') and text.endswith('"')) or (
        text.startswith("'") and text.endswith("'")
    ):
        return _unquote_yaml_string(text)
    if text == "{}":
        return {}
    if text == "[]":
        return []
    if text.startswith("{"):
        if not text.endswith("}"):
            raise ValueError("unclosed inline mapping")
        inner = text[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_flow_items(inner):
            k, v = _split_yaml_kv(item)
            out[k] = _parse_yaml_scalar(v)
        return out
    if text.startswith("["):
        if not text.endswith("]"):
            raise ValueError("unclosed inline list")
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in _split_flow_items(inner)]
    lower = text.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in (".nan", "+.nan", "-.nan"):
        return float("nan")
    if lower in (".inf", "+.inf"):
        return float("inf")
    if lower == "-.inf":
        return float("-inf")
    if _looks_like_int(text):
        return int(text, 10)
    if _looks_like_float(text):
        return float(text)
    return text


def _split_flow_items(text: str) -> list[str]:
    items: list[str] = []
    start = 0
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    can_open_quote = True
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if in_double:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if idx + 1 < length and text[idx + 1] == "'":
                    idx += 2
                    continue
                in_single = False
        else:
            if can_open_quote and ch == '"':
                in_double = True
                can_open_quote = False
            elif can_open_quote and ch == "'":
                in_single = True
                can_open_quote = False
            elif ch.isspace():
                pass
            elif ch in "{[":
                depth += 1
                can_open_quote = True
            elif ch in "}]":
                depth -= 1
                if depth < 0:
                    raise ValueError("unbalanced brackets in flow collection")
                can_open_quote = False
            elif ch == "," and depth == 0:
                items.append(text[start:idx].strip())
                start = idx + 1
                can_open_quote = True
            elif ch == "," and depth > 0:
                can_open_quote = True
            elif ch == ":" and (idx + 1 == length or text[idx + 1].isspace()):
                can_open_quote = True
            else:
                can_open_quote = False
        idx += 1
    if depth != 0:
        raise ValueError("unbalanced brackets in flow collection")
    tail = text[start:].strip()
    if tail:
        items.append(tail)
    return items


def _looks_like_int(text: str) -> bool:
    s = text[1:] if text[0] in ("+", "-") and len(text) > 1 else text
    return s.isdigit() and s.isascii()


def _looks_like_float(text: str) -> bool:
    if text[0] in ("+", "-"):
        text = text[1:]
    if not text or not any(c.isdigit() for c in text):
        return False
    if "." not in text and "e" not in text.lower():
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True


def _parse_yaml_mapping_stdlib(raw_text: str) -> dict[str, Any]:
    """Parse indented YAML mappings/scalars into a root dict; invalid YAML -> ``{}``."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    root: dict[str, Any] = {}
    # Frame: ("dict", indent, dict_obj, last_key) | ("skip", min_indent, None, None)
    stack: list[list[Any]] = [["dict", -1, root, None]]
    block_scalar_parent_indent: int | None = None

    for raw_line in text.split("\n"):
        if not raw_line.strip():
            continue
        stripped_leading = raw_line.lstrip(" ")
        indent = len(raw_line) - len(stripped_leading)
        if block_scalar_parent_indent is not None:
            if indent > block_scalar_parent_indent:
                continue
            block_scalar_parent_indent = None
        if stripped_leading.startswith("\t"):
            return {}
        if stripped_leading.startswith("#"):
            continue
        if indent == 0 and stripped_leading.strip() in ("---", "..."):
            if stripped_leading.strip() == "...":
                break
            continue

        is_seq_line = stripped_leading.rstrip() == "-" or stripped_leading.startswith("- ")
        while len(stack) > 1:
            top_frame = stack[-1]
            if top_frame[0] == "skip":
                owner_indent = top_frame[1]
                if indent < owner_indent or (indent == owner_indent and not is_seq_line):
                    stack.pop()
                    continue
                break
            if is_seq_line and indent == top_frame[1] and not top_frame[2] and top_frame[3] is None:
                break
            if indent <= top_frame[1]:
                stack.pop()
                continue
            break

        top = stack[-1]
        if top[0] == "skip":
            continue

        clean = _strip_yaml_comment(stripped_leading).rstrip()
        if not clean:
            continue

        is_seq_item = clean == "-" or clean.startswith("- ")

        # Sequence entry: e.g. lists inside unrelated config.yaml sections.
        if is_seq_item:
            if len(stack) >= 2 and not top[2] and top[3] is None:
                parent_frame = stack[-2]
                parent_dict = parent_frame[2]
                last_key = parent_frame[3]
                key_indent = top[1]
                if last_key is not None and indent >= key_indent:
                    parent_dict[last_key] = []
                    stack.pop()
                    stack.append(["skip", key_indent, None, None])
                    continue
            return {}

        # Non-mapping line under a dict parent -> malformed or non-dict root.
        key, value_part = _split_yaml_kv(clean)
        target: dict[str, Any] = top[2]
        if value_part == "" or value_part is None:
            child: dict[str, Any] = {}
            target[key] = child
            top[3] = key
            stack.append(["dict", indent, child, None])
        elif value_part[0] in ("|", ">"):
            target[key] = ""
            top[3] = key
            block_scalar_parent_indent = indent
        else:
            target[key] = _parse_yaml_scalar(value_part)
            top[3] = key

    return root


def _parse_yaml_mapping(raw_text: str) -> dict[str, Any]:
    if yaml is not None:
        try:
            loaded = yaml.safe_load(raw_text)
        except yaml.YAMLError:
            return {}
        return dict(loaded) if isinstance(loaded, dict) else {}
    try:
        return _parse_yaml_mapping_stdlib(raw_text)
    except ValueError:
        return {}


def _load_config_mapping() -> tuple[dict[str, Any], Path | None]:
    hermes_home = _resolve_hermes_home()
    if hermes_home is None:
        return {}, None
    config_path = hermes_home / "config.yaml"
    try:
        st = config_path.stat()
    except OSError:
        return {}, hermes_home
    if not stat.S_ISREG(st.st_mode):
        return {}, hermes_home
    cache_key = str(config_path)
    stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
    with _cache_lock:
        cached = _config_cache.get(cache_key)
        if cached is not None and cached[0] == stamp:
            return cached[1], hermes_home
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}, hermes_home
    parsed = _parse_yaml_mapping(raw_text)
    with _cache_lock:
        if len(_config_cache) >= _MAX_CACHED_CONFIGS:
            _config_cache.clear()
        _config_cache[cache_key] = (stamp, parsed)
    return parsed, hermes_home


def _extract_plugin_settings(raw_config: Mapping[str, Any], candidate_ids: tuple[str, ...]) -> dict[str, Any]:
    plugins = raw_config.get("plugins")
    if not isinstance(plugins, Mapping):
        return {}
    entries = plugins.get("entries")
    if not isinstance(entries, Mapping):
        return {}
    merged: dict[str, Any] = {}
    for plugin_id in candidate_ids:
        entry = entries.get(plugin_id)
        if not isinstance(entry, Mapping):
            continue
        settings = entry.get("settings")
        if not isinstance(settings, Mapping):
            continue
        for key, value in settings.items():
            if value is not None and str(key) not in merged:
                merged[str(key)] = value
    return merged


def get_setting(key: str) -> Any:
    """Return the configured plugin UI value for ``key``, or ``None`` if unset."""
    raw_config, hermes_home = _load_config_mapping()
    if hermes_home is None or not raw_config:
        return None
    settings = _extract_plugin_settings(raw_config, _candidate_plugin_ids(hermes_home))
    return settings.get(key)


def resolve_int(
    key: str,
    env_var: str,
    default: int,
    *,
    minimum: int | None = None,
    source_env: Mapping[str, str] | None = None,
) -> int:
    """Resolve integer setting via ``env_var > config.yaml > default``."""
    env_view = source_env if source_env is not None else os.environ
    raw_env = str(env_view.get(env_var, "") or "").strip()
    if raw_env:
        try:
            value = int(raw_env)
        except (TypeError, ValueError):
            return default
        if minimum is not None and value < minimum:
            return default
        return value

    cfg = get_setting(key)
    if cfg is None or isinstance(cfg, bool):
        return default
    if isinstance(cfg, int):
        value = cfg
    elif isinstance(cfg, float) and math.isfinite(cfg) and cfg.is_integer():
        value = int(cfg)
    else:
        return default
    if minimum is not None and value < minimum:
        return default
    return value


def resolve_float(
    key: str,
    env_var: str,
    default: float,
    *,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
    maximum_clamp: float | None = None,
    source_env: Mapping[str, str] | None = None,
) -> float:
    """Resolve finite float setting via ``env_var > config.yaml > default``."""
    env_view = source_env if source_env is not None else os.environ
    raw_env = str(env_view.get(env_var, "") or "").strip()
    if raw_env:
        try:
            value = float(raw_env)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(value):
            return default
        if minimum is not None and value < minimum:
            return default
        if exclusive_minimum is not None and value <= exclusive_minimum:
            return default
        return min(value, maximum_clamp) if maximum_clamp is not None else value

    cfg = get_setting(key)
    if cfg is None or isinstance(cfg, bool) or not isinstance(cfg, (int, float)):
        return default
    value = float(cfg)
    if not math.isfinite(value):
        return default
    if minimum is not None and value < minimum:
        return default
    if exclusive_minimum is not None and value <= exclusive_minimum:
        return default
    return min(value, maximum_clamp) if maximum_clamp is not None else value


def resolve_bool_flag(
    key: str,
    env_var: str,
    default: bool = False,
    *,
    source_env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve boolean setting via ``env_var ("1") > config.yaml > default``."""
    env_view = source_env if source_env is not None else os.environ
    raw_env = str(env_view.get(env_var, "") or "").strip()
    if raw_env:
        return raw_env == "1"
    cfg = get_setting(key)
    if isinstance(cfg, bool):
        return cfg
    return default


def collapse_effort_models() -> bool:
    """Opt-in (default off): present ``<base>-<level>`` sibling model ids as one ``<base>`` row."""
    return resolve_bool_flag("collapse_effort_models", "HERMES_ANTIGRAVITY_ACP_MCP_COLLAPSE_EFFORT_MODELS")
