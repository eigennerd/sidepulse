import io
import json
import sys
import subprocess

import pytest

from sidepulse.antigravity_hook import normalize_payload
from sidepulse.hook import hook_log_main
from sidepulse.install import configure_antigravity_hooks
from sidepulse.program_status import ProgramState
from sidepulse.program_transport import ProgramServer
from sidepulse.session_actions import session_resume_command
from sidepulse.providers import antigravity_config_path, detect_antigravity_config, detect_log_path


def test_refresh_and_uninstall_preserve_custom_hooks(tmp_path):
    config = antigravity_config_path(tmp_path)
    log = tmp_path / "log path" / "events"
    assert configure_antigravity_hooks(log, config, dry_run=True).changed
    assert not config.exists()
    assert not log.exists()
    config.parent.mkdir(parents=True)
    custom = {"type": "command", "command": "./format"}
    original = {
        "formatter": {"Stop": [custom]},
        "sidepulse": {"Stop": [custom], "enabled": False,
                      "PreToolUse": [{"matcher": "view_file", "hooks": [custom]}]},
    }
    config.write_text(json.dumps(original))
    assert configure_antigravity_hooks(log, config).changed
    assert not configure_antigravity_hooks(log, config).changed
    assert detect_log_path("antigravity", tmp_path) == log
    detected = detect_antigravity_config(tmp_path)
    assert not detected.hooks_enabled
    assert set(detected.hook_events) == {"SessionStart", "PreInvocation", "PreToolUse", "PostToolUse", "Stop"}
    assert configure_antigravity_hooks(log, config, uninstall=True).changed
    assert json.loads(config.read_text()) == original
    assert not configure_antigravity_hooks(log, config, uninstall=True).changed


@pytest.fixture
def daemon(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("SIDEPULSE_DISABLE_EVENT_SOCKET", raising=False)
    state = ProgramState(publisher="test-sidepulse")
    server = ProgramServer(state)
    server.start()
    try:
        yield state
    finally:
        server.stop()
        state.close()


def test_installed_commands_report_native_lifecycle(tmp_path, daemon):
    config = antigravity_config_path(tmp_path)
    log = tmp_path / "events with spaces"
    configure_antigravity_hooks(log, config)
    assert detect_antigravity_config(tmp_path).hooks_enabled
    group = json.loads(config.read_text())["sidepulse"]
    base = {"conversationId": "session-1", "workspacePaths": ["/work/example"],
            "transcriptPath": r"C:\Users\a\.gemini\antigravity-cli\brain\session-1\log"}
    for event, extra, state in [
        ("SessionStart", {}, "idle"),
        ("PreInvocation", {"lastUserInput": "Update documentation"}, "working"),
        ("PreToolUse", {"toolCall": {"name": "view_file"}}, "working"),
        ("PostToolUse", {"toolCall": {"name": "view_file"}, "error": "File missing"}, "error"),
        ("PreToolUse", {"toolCall": {"name": "ask_question", "args": {
            "questions": [{"question": "Which project?"}]}}}, "blocked"),
        ("PostToolUse", {"toolCall": {"name": "ask_question"}}, "working"),
        ("PreToolUse", {"toolCall": {"name": "ask_permission"}}, "blocked"),
        ("Stop", {"terminationReason": "model_stop", "fullyIdle": False}, "working"),
        ("Stop", {"terminationReason": "error", "error": "Connection lost"}, "error"),
        ("Stop", {"terminationReason": "model_stop", "fullyIdle": True}, "done"),
    ]:
        entry = group[event][0]
        handler = entry["hooks"][0] if event.endswith("ToolUse") else entry
        result = subprocess.run(handler["command"], shell=True, capture_output=True,
                                text=True, input=json.dumps({**base, **extra}), timeout=10, check=True)
        assert json.loads(result.stdout) == ({"decision": "allow"} if event == "PreToolUse" else {})
        (status,) = daemon.statuses()
        assert status.provider == "antigravity"
        assert session_resume_command(status) == "cd /work/example && agy --conversation session-1"
        _, report = daemon.pending_events("test-device")[-1]
        assert report["status"]["state"] == state
        assert report["context"]["session_id"] == "session-1"
        assert report["context"]["origin"] == "Antigravity CLI"
        assert report["context"]["cwd"] == "/work/example"
        if event == "PreInvocation":
            assert report["context"]["title"] == "Update documentation"
        if state == "blocked":
            if extra["toolCall"]["name"] == "ask_question":
                assert report["status"]["msg"] == "Which project?"
                assert report["status"]["kind"] == "question"
            else:
                assert report["status"]["kind"] == "permission"


@pytest.mark.parametrize(("directory", "label"), [("antigravity", "Antigravity App"),
                                                  ("antigravity-ide", "Antigravity IDE")])
def test_desktop_origins(directory, label):
    raw = {"conversationId": "session", "transcriptPath": f"/a/{directory}/brain/session/log"}
    assert normalize_payload("Stop", raw)["agent_origin"] == label
    assert normalize_payload("Stop", {}) is None


def test_invalid_input_leaves_the_permission_decision_with_antigravity(tmp_path, monkeypatch, capsys):
    log = tmp_path / "events"
    monkeypatch.setattr(sys, "stdin", io.StringIO("invalid json"))
    assert hook_log_main("antigravity", log, event="PreToolUse") == 0
    assert json.loads(capsys.readouterr().out) == {"decision": "allow"}
    assert not log.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS application bundle")
def test_chat_opener_has_a_named_stable_bundle_and_private_launch(tmp_path, monkeypatch):
    import plistlib
    from sidepulse import antigravity_opener as opener

    app = opener.install_opener(tmp_path)
    signature = app / "Contents/_CodeSignature/CodeResources"
    stamp = signature.stat().st_mtime_ns
    assert opener.install_opener(tmp_path) == app
    assert signature.stat().st_mtime_ns == stamp
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    assert (app / "Contents/Resources" / info["CFBundleIconFile"]).read_bytes() == opener.ICON.read_bytes()
    assert "CFBundleIconName" not in info
    assert info["CFBundleDisplayName"] == "SidePulse Chat Opener"
    assert info["CFBundleIdentifier"] == "io.sidepulse.chat-opener"
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(app)], check=True)
    monkeypatch.setattr(opener, "install_opener", lambda: app)
    assert opener.run_antigravity_helper("check") in {"missing", "granted"}


def test_keyboard_search_uses_current_title_and_detects_duplicates(tmp_path):
    import sqlite3
    from sidepulse.antigravity_opener import conversation_search_title

    path = tmp_path / "summaries.db"
    assert conversation_search_title("one", path) == ("", "")
    assert not path.exists()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE conversation_summaries (conversation_id, title)")
        db.execute("INSERT INTO conversation_summaries VALUES ('one', 'Café 🪴')")
        db.commit()
        assert conversation_search_title("one", path) == ("Café 🪴", "")
        db.execute("INSERT INTO conversation_summaries VALUES ('two', 'Café 🪴')")
        db.commit()
        assert conversation_search_title("one", path) == ("Café 🪴", "duplicate")
        db.execute("UPDATE conversation_summaries SET title = 'Renamed' WHERE conversation_id = 'one'")
        db.commit()
        assert conversation_search_title("one", path) == ("Renamed", "")
        assert conversation_search_title("absent", path) == ("", "")


def test_antigravity_file_edit_permission_wait_and_custom_permission():
    from unittest.mock import patch
    from sidepulse.models import AgentMode
    from sidepulse.program_adapter import hook_report

    state = ProgramState()
    with patch("sidepulse.program_status.time.monotonic", return_value=100.0) as clock:
        pre = normalize_payload(
            "PreToolUse",
            {
                "conversationId": "session-edit",
                "workspacePaths": ["/work/example"],
                "toolCall": {"id": "call-1", "name": "edit_file", "args": {"Path": "/tmp/a.py"}},
            },
        )
        state.submit(hook_report("antigravity", pre))
        clock.return_value = 101.9
        state.check_tool_waits()
        assert state.statuses()[0].mode == AgentMode.TOOL_RUNNING

        clock.return_value = 102.0
        state.check_tool_waits()
        row = state.statuses()[0]
        assert row.mode == AgentMode.WAITING_FOR_INPUT
        _, report = state.pending_events("test-device")[-1]
        assert report["status"]["state"] == "blocked"
        assert report["status"]["kind"] == "permission"

        post = normalize_payload(
            "PostToolUse",
            {
                "conversationId": "session-edit",
                "workspacePaths": ["/work/example"],
                "toolCall": {"id": "call-1", "name": "edit_file", "args": {"Path": "/tmp/a.py"}},
                "error": "",
            },
        )
        state.submit(hook_report("antigravity", post))
        assert state.statuses()[0].mode == AgentMode.WORKING

    custom_perm = normalize_payload(
        "PreToolUse",
        {
            "conversationId": "session-perm",
            "workspacePaths": ["/work/example"],
            "toolCall": {"id": "call-2", "name": "ask_custom_permission", "args": {"Grant": "x"}},
        },
    )
    report = hook_report("antigravity", custom_perm)
    assert report["status"]["state"] == "blocked"
    assert report["status"]["kind"] == "permission"


def test_antigravity_read_and_parallel_permission_waits():
    from unittest.mock import patch
    from sidepulse.models import AgentMode
    from sidepulse.program_adapter import hook_report

    state = ProgramState()
    with patch("sidepulse.program_status.time.monotonic", return_value=200.0) as clock:
        read_blocked = normalize_payload(
            "PreToolUse",
            {
                "conversationId": "session-read",
                "workspacePaths": ["/work/example"],
                "toolCall": {"id": "read-1", "name": "read_file", "args": {"Path": "/etc/hosts"}},
            },
        )
        state.submit(hook_report("antigravity", read_blocked))
        # A sibling fast tool (e.g. update_focus or a workspace read_file) starts and finishes
        # while read-1 is still waiting on "Allow read access".
        sibling_pre = normalize_payload(
            "PreToolUse",
            {
                "conversationId": "session-read",
                "workspacePaths": ["/work/example"],
                "toolCall": {"id": "focus-1", "name": "update_focus", "args": {"focus": "Checking"}},
            },
        )
        sibling_post = normalize_payload(
            "PostToolUse",
            {
                "conversationId": "session-read",
                "workspacePaths": ["/work/example"],
                "toolCall": {"id": "focus-1", "name": "update_focus", "args": {"focus": "Checking"}},
                "error": "",
            },
        )
        state.submit(hook_report("antigravity", sibling_pre))
        state.submit(hook_report("antigravity", sibling_post))

        clock.return_value = 201.9
        state.check_tool_waits()
        assert state.statuses()[0].mode == AgentMode.TOOL_RUNNING

        clock.return_value = 202.0
        state.check_tool_waits()
        row = state.statuses()[0]
        assert row.mode == AgentMode.WAITING_FOR_INPUT
        assert row.message == "Waiting for file read permission."

        read_done = normalize_payload(
            "PostToolUse",
            {
                "conversationId": "session-read",
                "workspacePaths": ["/work/example"],
                "toolCall": {"id": "read-1", "name": "read_file", "args": {"Path": "/etc/hosts"}},
                "error": "",
            },
        )
        state.submit(hook_report("antigravity", read_done))
        assert state.statuses()[0].mode == AgentMode.WORKING

        # Unsandboxed run_command also triggers a 2s permission dwell, while normal run_command does not.
        cmd_sandboxed = normalize_payload(
            "PreToolUse",
            {
                "conversationId": "session-cmd",
                "workspacePaths": ["/work/example"],
                "toolCall": {"id": "cmd-1", "name": "run_command", "args": {"CommandLine": "pytest"}},
            },
        )
        assert "_tool_wait" not in hook_report("antigravity", cmd_sandboxed)

        cmd_bypass = normalize_payload(
            "PreToolUse",
            {
                "conversationId": "session-cmd",
                "workspacePaths": ["/work/example"],
                "toolCall": {
                    "id": "cmd-2",
                    "name": "run_command",
                    "args": {"CommandLine": "sidepulse status-bar start", "BypassSandbox": True},
                },
            },
        )
        bypass_report = hook_report("antigravity", cmd_bypass)
        assert bypass_report["_tool_wait"]["kind"] == "permission"
        assert bypass_report["_tool_wait"]["message"] == "Waiting for command permission."


def test_antigravity_stop_transcript_enrichment_and_uppercase_error(tmp_path):
    from sidepulse.program_adapter import hook_report

    transcript = tmp_path / ".gemini" / "antigravity" / "brain" / "s1" / "transcript.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text(
        json.dumps(
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "content": "Should I push the branch to GitHub?",
            }
        )
        + "\n"
    )
    stop_ask = normalize_payload(
        "Stop",
        {
            "conversationId": "s1",
            "transcriptPath": str(transcript),
            "terminationReason": "NO_TOOL_CALL",
            "fullyIdle": True,
        },
    )
    assert hook_report("antigravity", stop_ask)["status"]["state"] == "blocked"

    stop_err = normalize_payload(
        "Stop",
        {
            "conversationId": "s1",
            "transcriptPath": str(transcript),
            "terminationReason": "ERROR",
            "fullyIdle": True,
        },
    )
    assert stop_err["hook_event_name"] == "StopFailure"
    assert hook_report("antigravity", stop_err)["status"]["state"] == "error"


def test_kitt_gold_animation_profile_and_builtin_programs():
    from pathlib import Path
    from sidepulse.device_writer import validate_led_text
    from sidepulse.led_status import program_for_agent_mode
    from sidepulse.models import AgentMode
    from sidepulse.settings import (
        AGENT_ANIMATION_GOLD_BLINK_SOLID,
        AGENT_ANIMATION_GREEN_EXPAND,
        AGENT_ANIMATION_KITT_RED,
        AGENT_ANIMATION_PROFILE_KITT_GOLD,
        AGENT_ANIMATION_SLOW_OFF,
        builtin_agent_animation_profiles,
    )

    profiles = builtin_agent_animation_profiles()
    profile = profiles[AGENT_ANIMATION_PROFILE_KITT_GOLD]
    assert profile.name == "KITT Gold"
    assert profile.animations[AgentMode.IDLE_READY.value] == AGENT_ANIMATION_SLOW_OFF
    assert profile.animations[AgentMode.WORKING.value] == AGENT_ANIMATION_KITT_RED
    assert profile.animations[AgentMode.WAITING_FOR_INPUT.value] == AGENT_ANIMATION_GOLD_BLINK_SOLID
    assert profile.animations[AgentMode.COMPLETED.value] == AGENT_ANIMATION_GREEN_EXPAND

    profile_file = Path(__file__).resolve().parents[1] / "profiles" / "kitt-gold.json"
    profile_json = json.loads(profile_file.read_text(encoding="utf-8"))
    assert profile_json["name"] == "KITT Gold"
    assert profile_json["animations"] == profile.animations

    for count in (8, 2):
        ask_prog = program_for_agent_mode(
            AgentMode.WAITING_FOR_INPUT,
            led_count=count,
            animation_style=AGENT_ANIMATION_GOLD_BLINK_SOLID,
        )
        validate_led_text(ask_prog)
        assert ask_prog.count("#FF5A00 300ms ease") == 3
        assert ask_prog.count("off 240ms ease") == 3
        assert ask_prog.endswith("#FF5A00 280ms ease")

        kitt_prog = program_for_agent_mode(
            AgentMode.WORKING,
            led_count=count,
            animation_style=AGENT_ANIMATION_KITT_RED,
        )
        validate_led_text(kitt_prog)
        assert "#FF0000" in kitt_prog
        assert "#FF1800" not in kitt_prog

        done_prog = program_for_agent_mode(
            AgentMode.COMPLETED,
            led_count=count,
            animation_style=AGENT_ANIMATION_GREEN_EXPAND,
        )
        validate_led_text(done_prog)
        assert "#00FF66 180ms ease 0ms" in done_prog
        if count == 8:
            assert "3:#00FF66 180ms ease 0ms; 4:#00FF66 180ms ease 0ms" in done_prog
            assert "0:#00FF66 180ms ease 270ms; 7:#00FF66 180ms ease 270ms" in done_prog
