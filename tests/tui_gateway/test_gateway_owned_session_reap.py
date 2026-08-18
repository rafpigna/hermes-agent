"""Tests for #60609: the TUI backend must not end gateway-owned sessions.

``_finalize_session`` (and thus the ws-orphan reaper / session.close paths
that funnel into it) marks the session ended in state.db.  For sessions the
messaging gateway owns (telegram, discord, ...), that write creates the
Groundhog Day routing loop described in #60609 — the gateway self-heal
drops the ended-but-routed entry, recovers hours-old parent context, and
loops.  The TUI is only a viewer of those sessions.
"""

from unittest.mock import MagicMock, patch

from tui_gateway.server import _finalize_session, _is_gateway_owned_source


class TestIsGatewayOwnedSource:
    def test_builtin_gateway_platforms_are_owned(self):
        for src in ("telegram", "discord", "whatsapp", "slack", "signal",
                    "matrix", "mattermost", "bluebubbles", "sms", "email"):
            assert _is_gateway_owned_source(src) is True, src

    def test_case_and_whitespace_normalized(self):
        assert _is_gateway_owned_source(" Telegram ") is True

    def test_tui_owned_sources_are_not(self):
        for src in ("tui", "cli", "webui", "desktop", "cron", "subagent",
                    "test", "acp", ""):
            assert _is_gateway_owned_source(src) is False, src

    def test_local_and_server_endpoints_are_not(self):
        # Platform enum members, but their sessions aren't owned by a remote
        # chat surface — reaping them keeps /resume clean.
        for src in ("local", "webhook", "api_server", "msgraph_webhook"):
            assert _is_gateway_owned_source(src) is False, src

    def test_arbitrary_strings_are_not(self):
        assert _is_gateway_owned_source("hermesbench-task-xyz") is False
        assert _is_gateway_owned_source(None) is False


def _make_session(session_id="sess_1"):
    agent = MagicMock()
    agent.session_id = session_id
    return {
        "agent": agent,
        "history": [{"role": "user", "content": "x"}],
        "history_lock": None,
        "session_key": session_id,
    }


def _make_session_with_memory_manager(session_id="sess_1"):
    """Session whose agent carries a memory manager (like a real AIAgent).

    The memory manager is what Hindsight's flush-on-switch runs through:
    on_session_switch() is the ONLY hook that flushes buffered turns when
    retain_every_n_turns > 1. The gateway's close/rebuild paths must call it,
    mirroring cli.py's /new path (#6672).
    """
    import threading

    mm = MagicMock()
    agent = MagicMock()
    agent.session_id = session_id
    agent._memory_manager = mm
    return {
        "agent": agent,
        "history": [{"role": "user", "content": "x"}],
        "history_lock": threading.Lock(),
        "session_key": session_id,
        "mm": mm,
    }


class TestFinalizeSkipsGatewaySessions:
    @patch("tui_gateway.server._get_db")
    def test_gateway_session_not_ended(self, mock_get_db):
        db = MagicMock()
        db.get_session.return_value = {"id": "sess_1", "source": "telegram"}
        mock_get_db.return_value = db

        _finalize_session(_make_session(), end_reason="ws_orphan_reap")

        db.end_session.assert_not_called()


    @patch("tui_gateway.server._get_db")
    def test_missing_row_still_ended(self, mock_get_db):
        """A session with no state.db row can't be gateway-owned — keep the
        pre-existing reap behavior."""
        db = MagicMock()
        db.get_session.return_value = None
        mock_get_db.return_value = db

        _finalize_session(_make_session(), end_reason="tui_close")

        db.end_session.assert_called_once_with("sess_1", "tui_close")


class TestFinalizeFlushesMemoryOnClose:
    """#6672 flush contract: closing a TUI-owned session must notify the
    memory manager so Hindsight (and other providers) flush buffered turns.

    The CLI's /new path calls ``on_session_switch`` directly (cli.py); the
    gateway's session-close chokepoint must do the same, otherwise turns
    buffered with ``retain_every_n_turns > 1`` are silently lost when the
    desktop app closes the session (the "flush does not fire" bug).
    """

    @patch("tui_gateway.server._get_db")
    def test_tui_close_flushes_memory_manager(self, mock_get_db):
        db = MagicMock()
        db.get_session.return_value = {"id": "sess_1", "source": "desktop"}
        mock_get_db.return_value = db

        session = _make_session_with_memory_manager()
        _finalize_session(session, end_reason="tui_close")

        session["mm"].on_session_switch.assert_called_once()

    @patch("tui_gateway.server._get_db")
    def test_gateway_owned_session_not_flushed(self, mock_get_db):
        """TUI is only a viewer of gateway-owned sessions (telegram etc.) —
        closing the viewer tab must NOT flush memory the gateway still owns."""
        db = MagicMock()
        db.get_session.return_value = {"id": "sess_1", "source": "telegram"}
        mock_get_db.return_value = db

        session = _make_session_with_memory_manager()
        _finalize_session(session, end_reason="tui_close")

        session["mm"].on_session_switch.assert_not_called()


class TestResetSessionAgentFlushesMemory:
    """``_reset_session_agent`` (the gateway's /new rebuild path) must flush
    the OLD agent's memory manager before swapping in the fresh agent —
    mirroring cli.py's /new hook (#6672). Otherwise buffered turns die with
    the discarded agent object."""

    def _call_reset(self, session):
        import tui_gateway.server as server

        with (
            patch.object(server, "_set_session_context", lambda _k: []),
            patch.object(server, "_clear_session_context", lambda _t: None),
            patch.object(server, "_make_agent", return_value=MagicMock()),
            patch.object(server, "_config_model_target", return_value="test-model"),
            patch.object(server, "_load_show_reasoning", return_value=False),
            patch.object(server, "_load_tool_progress_mode", return_value=False),
            patch.object(server, "_session_source", return_value="tui"),
            patch.object(server, "_session_info", return_value={"model": "test"}),
            patch.object(server, "_emit"),
            patch.object(server, "_restart_slash_worker"),
        ):
            return server._reset_session_agent("sid_1", session)

    def test_reset_swaps_agent_and_flushes_old_memory_manager(self):
        session = _make_session_with_memory_manager()
        old_mm = session["mm"]
        old_agent = session["agent"]

        self._call_reset(session)

        assert session["agent"] is not old_agent  # fresh agent installed
        old_mm.on_session_switch.assert_called_once()
