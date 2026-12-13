"""Translate Google Antigravity hook input into SidePulse session events."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .providers import ANTIGRAVITY_EVENTS


def _last_assistant_message_from_transcript(transcript_path: str) -> str | None:
    if not transcript_path:
        return None
    path = Path(transcript_path).expanduser()
    if not path.is_file():
        return None
    from .collector import read_recent_lines

    try:
        lines = read_recent_lines(path, 20)
    except OSError:
        return None
    for raw_line in reversed(lines):
        try:
            row = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        row_type = str(row.get("type") or "").upper()
        if row_type == "USER_INPUT":
            break
        if row_type != "PLANNER_RESPONSE" or row.get("tool_calls"):
            continue
        for key in ("response", "content", "text"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def normalize_payload(event: str | None, raw: dict[str, Any]) -> dict[str, Any] | None:
    session = raw.get("conversationId")
    if event not in ANTIGRAVITY_EVENTS or not isinstance(session, str) or not session.strip():
        return None

    transcript = str(raw.get("transcriptPath", "")).replace("\\", "/")
    data_dir = transcript.rpartition("/brain/")[0].rsplit("/", 1)[-1]
    origin = {
        "antigravity": "Antigravity App",
        "antigravity-cli": "Antigravity CLI",
        "antigravity-ide": "Antigravity IDE",
    }.get(data_dir, "Antigravity")
    payload = {"hook_event_name": event, "session_id": session, "agent_origin": origin}
    roots = raw.get("workspacePaths")
    if isinstance(roots, list) and roots and isinstance(roots[0], str):
        payload["cwd"] = roots[0]

    if event == "PreInvocation":
        payload["prompt"] = raw.get("lastUserInput")
    elif event in {"PreToolUse", "PostToolUse"}:
        tool = raw.get("toolCall")
        if isinstance(tool, dict):
            payload["tool_name"] = tool.get("name")
            if isinstance(tool.get("id"), str) and tool["id"]:
                payload["tool_use_id"] = tool["id"]
            if tool.get("name") == "ask_question":
                payload["tool_input"] = tool.get("args")
            elif tool.get("name") == "run_command":
                args = tool.get("args")
                if isinstance(args, dict) and args.get("BypassSandbox") is True:
                    payload["tool_input"] = {"BypassSandbox": True}
        if event == "PostToolUse" and raw.get("error"):
            payload.update(hook_event_name="PostToolUseFailure", error_details=raw["error"])
    elif event == "Stop":
        reason = raw.get("terminationReason")
        reason_lower = str(reason or "").strip().lower()
        if raw.get("error") or reason_lower in {"error", "max_steps_exceeded"}:
            payload.update(hook_event_name="StopFailure", error_details=raw.get("error") or reason)
        elif raw.get("fullyIdle") is False:
            payload["sidepulse_status"] = "working"
        else:
            message = raw.get("last_assistant_message") or raw.get("lastAssistantMessage")
            if not (isinstance(message, str) and message.strip()):
                message = _last_assistant_message_from_transcript(str(raw.get("transcriptPath", "")))
            if isinstance(message, str) and message.strip():
                payload["last_assistant_message"] = message
    return payload
