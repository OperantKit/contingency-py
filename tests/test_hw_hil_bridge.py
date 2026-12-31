"""Tests for :class:`HilBridgeApparatus`.

The tests stand up a minimal loopback TCP server on an ephemeral port
and drive the client against it. No external endpoint or contingency-rs
build is required.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from collections.abc import Generator

import pytest

from contingency import Reinforcer
from contingency.errors import HardwareError, NotConnectedError
from contingency.hw import HilBridgeApparatus

# ---------------------------------------------------------------------------
# loopback TCP fixture
# ---------------------------------------------------------------------------


READY = b'{"type":"ready","time":0.0}\n'


class _LoopbackServer:
    """The apparatus side for one client: answers ``start``, records what it gets.

    Listens on an ephemeral port. ``answer`` is what it sends when the first
    line arrives; ``hang_up`` closes the connection right after that.
    """

    def __init__(self, answer: bytes = READY, *, hang_up: bool = False) -> None:
        self._answer = answer
        self._hang_up = hang_up
        self._server = socket.create_server(("127.0.0.1", 0))
        self._server.settimeout(2.0)
        self.host, self.port = self._server.getsockname()
        self.client_sock: socket.socket | None = None
        self.messages: list[dict[str, object]] = []
        self.error: OSError | None = None
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        try:
            sock, _ = self._server.accept()
            with sock, sock.makefile("rb") as lines:
                self.client_sock = sock
                for line in lines:
                    self.messages.append(json.loads(line))
                    if len(self.messages) == 1:
                        sock.sendall(self._answer)
                        if self._hang_up:
                            return
        except OSError as exc:
            self.error = exc

    def send(self, data: bytes) -> None:
        assert self.client_sock is not None
        self.client_sock.sendall(data)

    def drain(self) -> list[dict[str, object]]:
        """Return every message, once the client has closed the connection."""
        self._thread.join(2.0)
        assert not self._thread.is_alive()
        return self.messages

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._server.close()


@pytest.fixture
def server() -> Generator[_LoopbackServer, None, None]:
    srv = _LoopbackServer()
    try:
        yield srv
    finally:
        srv.close()


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def test_info_backend_tag() -> None:
    app = HilBridgeApparatus()
    assert app.info.backend == "hil_bridge"
    assert app.info.operanda == ("left", "right")


def test_empty_operanda_rejected() -> None:
    with pytest.raises(HardwareError, match="operandum"):
        HilBridgeApparatus(operanda=())


def test_empty_reinforcers_rejected() -> None:
    with pytest.raises(HardwareError, match="reinforcer"):
        HilBridgeApparatus(reinforcers=())


# ---------------------------------------------------------------------------
# lifecycle / NotConnectedError
# ---------------------------------------------------------------------------


def test_poll_before_connect_raises() -> None:
    app = HilBridgeApparatus()
    with pytest.raises(NotConnectedError):
        app.poll_responses(now=0.0)


def test_connect_refused_raises() -> None:
    # Bind an ephemeral port, close immediately so connect is refused.
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    host, port = s.getsockname()
    s.close()
    app = HilBridgeApparatus(host=host, port=port, connect_timeout=0.5)
    with pytest.raises(HardwareError, match="failed to connect"):
        app.connect()
    assert app.status.connected is False
    assert app.status.last_error is not None


def test_connect_success(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    assert app.status.connected is True
    assert app.status.last_error is None
    app.disconnect()


def test_connect_idempotent(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    app.connect()
    assert app.status.connected is True
    app.disconnect()


def test_disconnect_without_connect_safe() -> None:
    app = HilBridgeApparatus()
    app.disconnect()
    assert app.status.connected is False


def test_connect_sends_start_and_disconnect_sends_stop(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port, session_id="s1")
    app.connect()
    app.disconnect()
    assert server.drain() == [{"type": "start", "session_id": "s1"}, {"type": "stop"}]


def test_session_id_is_left_out_by_default(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    app.disconnect()
    assert server.drain()[0] == {"type": "start"}


def test_connect_without_ready_raises() -> None:
    server = _LoopbackServer(answer=b'{"type":"error","message":"no box"}\n')
    app = HilBridgeApparatus(host=server.host, port=server.port, ready_timeout=0.1)
    with pytest.raises(HardwareError, match="no `ready`"):
        app.connect()
    assert app.status.connected is False
    assert app.status.last_error is not None
    with pytest.raises(NotConnectedError):
        app.poll_responses(now=0.0)
    server.close()


def test_connection_closed_before_ready_raises() -> None:
    server = _LoopbackServer(answer=b"", hang_up=True)
    app = HilBridgeApparatus(host=server.host, port=server.port)
    with pytest.raises(HardwareError, match="before `ready`"):
        app.connect()
    assert app.status.connected is False
    server.close()


def test_response_right_behind_ready_is_kept() -> None:
    server = _LoopbackServer(answer=READY + b'{"type":"response","time":0.1,"operandum":"left"}\n')
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    assert [e.time for e in _drain_until(app, expected=1)] == [0.1]
    app.disconnect()
    server.close()


def test_connection_closed_during_the_session_raises() -> None:
    answer = READY + b'{"type":"response","time":0.1,"operandum":"left"}\n'
    server = _LoopbackServer(answer=answer, hang_up=True)
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    assert len(_drain_until(app, expected=1)) == 1  # what arrived before comes first
    with pytest.raises(HardwareError, match="closed the connection"):
        for _ in range(100):
            app.poll_responses(now=0.0)
    assert app.status.last_error == "the apparatus closed the connection"
    app.disconnect()
    assert app.status.connected is False
    server.close()


def test_interrupted_connect_leaves_nothing_open(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(self: HilBridgeApparatus) -> None:
        raise KeyboardInterrupt

    server = _LoopbackServer()
    app = HilBridgeApparatus(host=server.host, port=server.port)
    with monkeypatch.context() as patch:
        patch.setattr(HilBridgeApparatus, "_start", interrupt)
        with pytest.raises(KeyboardInterrupt):
            app.connect()
    assert app.status.connected is False
    with pytest.raises(NotConnectedError):
        app.poll_responses(now=0.0)
    server.close()


def test_response_that_has_arrived_is_returned_without_waiting() -> None:
    server = _LoopbackServer(answer=READY + b'{"type":"response","time":0.1,"operandum":"left"}\n')
    app = HilBridgeApparatus(host=server.host, port=server.port, read_timeout=1.5)
    app.connect()
    time.sleep(0.05)
    begin = time.monotonic()
    assert len(app.poll_responses(now=0.0)) == 1
    assert time.monotonic() - begin < 1.0
    app.disconnect()
    server.close()


def test_one_poll_returns_everything_that_has_arrived(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    server.send(b'{"type":"response","time":0.1,"operandum":"left"}\n' * 500)
    time.sleep(0.1)
    assert len(app.poll_responses(now=0.0)) == 500
    app.disconnect()


def test_connect_again_after_the_apparatus_has_closed() -> None:
    first = _LoopbackServer(hang_up=True)
    app = HilBridgeApparatus(host=first.host, port=first.port)
    app.connect()
    with pytest.raises(HardwareError, match="closed the connection"):
        for _ in range(100):
            app.poll_responses(now=0.0)
    with pytest.raises(HardwareError, match="closed the connection"):
        app.deliver_reinforcer(now=0.0, reinforcer=Reinforcer(time=0.0))
    first.close()
    with pytest.raises(HardwareError, match="failed to connect"):
        app.connect()  # a new connection, not the old one
    assert app.status.connected is False


def test_disconnect_with_unread_lines_does_not_reset_the_connection(
    server: _LoopbackServer,
) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    server.send(b'{"type":"response","time":0.1,"operandum":"left"}\n')
    time.sleep(0.05)
    app.disconnect()
    assert server.drain()[-1] == {"type": "stop"}
    assert server.error is None


def test_operations_after_disconnect_raise(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    app.disconnect()
    with pytest.raises(NotConnectedError):
        app.poll_responses(now=0.0)


# ---------------------------------------------------------------------------
# poll_responses parsing
# ---------------------------------------------------------------------------


def test_parse_response_message(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    server.send(b'{"type": "response", "time": 0.75, "operandum": "left"}\n')
    # poll a few times to let the kernel deliver the bytes
    events = _drain_until(app, expected=1)
    assert len(events) == 1
    assert events[0].operandum == "left"
    assert events[0].time == 0.75
    app.disconnect()


def test_parse_multiple_response_messages(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    server.send(
        b'{"type": "response", "time": 0.1, "operandum": "left"}\n'
        b'{"type": "response", "time": 0.2, "operandum": "right"}\n'
    )
    events = _drain_until(app, expected=2)
    assert [e.operandum for e in events] == ["left", "right"]
    app.disconnect()


def test_malformed_lines_ignored(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    server.send(
        b"not json\n"
        b'{"type": "unknown"}\n'
        b'{"type": "response"}\n'                                    # missing operandum
        b'{"type": "response", "operandum": 42}\n'                   # wrong type
        b'{"type": "response", "operandum": "unknown"}\n'            # unknown name
        b'{"type": "response", "operandum": "left", "time": "nope"}\n'  # non-numeric time
        b"\n"
        + b"[" * 100_000 + b"\n"                                      # nested too deeply
        + b'{"type": "response", "operandum": "left", "time": 1' + b"0" * 400 + b"}\n"
        + b'{"type": "response", "operandum": "left", "time": NaN}\n'
        + b'{"type": "response", "operandum": "left", "time": 1.0}\n'
    )
    events = _drain_until(app, expected=4)
    # the bad-time messages (which fall back to `now`) and the ok message
    # produce valid events
    assert [e.time for e in events] == [0.0, 0.0, 0.0, 1.0]
    assert all(e.operandum == "left" for e in events)
    app.disconnect()


def test_error_message_is_logged(
    server: _LoopbackServer, caplog: pytest.LogCaptureFixture
) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    server.send(
        b'{"type": "error", "message": "feeder is empty"}\n'
        b'{"type": "response", "time": 0.1, "operandum": "left"}\n'
    )
    assert len(_drain_until(app, expected=1)) == 1  # the session goes on
    assert "feeder is empty" in caplog.text
    app.disconnect()


def test_partial_line_buffered(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    server.send(b'{"type": "response", "time": 1.0, "ope')
    assert app.poll_responses(now=0.0) == []
    server.send(b'randum": "left"}\n')
    events = _drain_until(app, expected=1)
    assert events[0].operandum == "left"
    app.disconnect()


def test_poll_with_no_data_returns_empty_list(server: _LoopbackServer) -> None:
    # With a quiet peer, the socket's read timeout fires and poll
    # must return an empty list rather than raising.
    app = HilBridgeApparatus(
        host=server.host,
        port=server.port,
        read_timeout=0.02,
    )
    app.connect()
    assert app.poll_responses(now=0.0) == []
    app.disconnect()


# ---------------------------------------------------------------------------
# deliver_reinforcer / set_stimulus
# ---------------------------------------------------------------------------


def test_deliver_reinforcer_sends_json(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    app.deliver_reinforcer(
        now=1.5,
        reinforcer=Reinforcer(time=1.5, magnitude=2.0, label="SR+"),
    )
    app.disconnect()
    msgs = server.drain()
    reinforcer_msgs = [m for m in msgs if m["type"] == "reinforcer"]
    assert reinforcer_msgs == [
        {
            "type": "reinforcer",
            "time": 1.5,
            "channel": "food",
            "magnitude": 2.0,
            "label": "SR+",
        }
    ]


def test_deliver_unknown_channel_rejected(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port)
    app.connect()
    with pytest.raises(HardwareError, match="reinforcer channel"):
        app.deliver_reinforcer(
            now=0.0,
            reinforcer=Reinforcer(time=0.0),
            channel="water",
        )
    app.disconnect()


def test_set_stimulus_sends_json(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(
        host=server.host,
        port=server.port,
        stimuli=("house_light",),
    )
    app.connect()
    app.set_stimulus(now=0.25, stimulus="house_light", on=True)
    app.set_stimulus(now=0.30, stimulus="house_light", on=False)
    app.disconnect()
    msgs = server.drain()
    stim = [m for m in msgs if m["type"] == "stimulus"]
    assert stim == [
        {"type": "stimulus", "time": 0.25, "stimulus": "house_light", "on": True},
        {"type": "stimulus", "time": 0.30, "stimulus": "house_light", "on": False},
    ]


def test_set_stimulus_unknown_rejected(server: _LoopbackServer) -> None:
    app = HilBridgeApparatus(host=server.host, port=server.port, stimuli=("house_light",))
    app.connect()
    with pytest.raises(HardwareError, match="stimulus"):
        app.set_stimulus(now=0.0, stimulus="sd_red", on=True)
    app.disconnect()


def test_deliver_before_connect_raises() -> None:
    app = HilBridgeApparatus()
    with pytest.raises(NotConnectedError):
        app.deliver_reinforcer(now=0.0, reinforcer=Reinforcer(time=0.0))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _drain_until(
    app: HilBridgeApparatus,
    *,
    expected: int,
    timeout: float = 2.0,
) -> list:
    """Poll repeatedly until ``expected`` events have arrived or timeout."""
    events: list = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and len(events) < expected:
        events.extend(app.poll_responses(now=0.0))
        if len(events) < expected:
            time.sleep(0.01)
    return events
