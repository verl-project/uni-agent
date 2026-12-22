"""Opt-in recognition of a sampled tool call echoed with explicit boolean defaults."""

from __future__ import annotations

import json
import re
from typing import Any

ToolEchoDefaults = dict[str, dict[str, bool]]


def copy_defaults(defaults: ToolEchoDefaults | None) -> ToolEchoDefaults:
    """Snapshot the trusted policy. Only named boolean defaults are supported."""
    if defaults is None:
        return {}
    if not isinstance(defaults, dict):
        raise ValueError("tool_echo_defaults must be a mapping")
    for tool, fields in defaults.items():
        if not isinstance(tool, str) or not tool or not isinstance(fields, dict) or not fields:
            raise ValueError("tool_echo_defaults requires named tools with nonempty defaults")
        if not all(isinstance(k, str) and k and type(v) is bool for k, v in fields.items()):
            raise ValueError("tool_echo_defaults requires named boolean arguments")
    return {tool: dict(fields) for tool, fields in defaults.items()}


def matches_tool_echo(stored: dict[str, Any], incoming: list[dict[str, Any]], defaults: ToolEchoDefaults) -> bool:
    """Allow only added defaults on a single call with its own immediately following result."""
    if not defaults or len(incoming) < 2 or stored.get("role") != "assistant":
        return False
    echoed, result = incoming[:2]
    calls = stored.get("tool_calls")
    copies = echoed.get("tool_calls")
    if not isinstance(calls, list) or not isinstance(copies, list) or len(calls) != 1 or len(copies) != 1:
        return False
    original, copy = calls[0], copies[0]
    if not isinstance(original, dict) or not isinstance(copy, dict):
        return False
    call_id = original.get("id")
    if not isinstance(call_id, str) or not re.fullmatch(r"call_[0-9a-f]{8}", call_id):
        return False
    if result.get("role") != "tool" or result.get("tool_call_id") != call_id:
        return False
    if len(incoming) > 2 and incoming[2].get("role") == "tool":
        return False
    fn, updated = original.get("function"), copy.get("function")
    if not isinstance(fn, dict) or not isinstance(updated, dict) or not isinstance(fn.get("name"), str):
        return False
    allowed = defaults.get(fn["name"])
    old, new = fn.get("arguments"), updated.get("arguments")
    if not allowed or not isinstance(old, dict) or not isinstance(new, dict):
        return False
    additions = new.keys() - old.keys()
    if not additions or not additions <= allowed.keys() or not all(new[k] is allowed[k] for k in additions):
        return False
    # Comparing the entire message keeps text, call ID, name and other arguments
    # exact. JSON comparison distinguishes false from 0, including nested values.
    expected_fn = {**fn, "arguments": {**old, **{k: allowed[k] for k in additions}}}
    expected = {**stored, "tool_calls": [{**original, "function": expected_fn}]}
    return json.dumps(expected, sort_keys=True) == json.dumps(echoed, sort_keys=True)
