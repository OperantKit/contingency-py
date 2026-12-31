"""TCP :class:`Apparatus` backend for an apparatus in another program.

This is the host side of the apparatus wire format, one JSON object per
line, told apart by ``type``. The format is specified in contingency-rs:
https://github.com/OperantKit/contingency-rs/blob/main/docs/en/apparatus-wire.md
The host runs the schedule. The apparatus reports responses and presents
reinforcers; ``contingency-hil`` of contingency-rs, started with ``--port``,
is one without hardware.

The backend sends ``start`` when it connects and waits for ``ready``, because
an apparatus reports nothing before ``start``. It sends ``reinforcer`` and
``stimulus`` during the session and ``stop`` when it disconnects.

Time
----

The apparatus stamps a response with its own clock, whose zero is not that
of the host. :attr:`ResponseEvent.time <contingency.entities.ResponseEvent>`
keeps that time as a record. A schedule takes the time at which the host read
the response::

    for response in apparatus.poll_responses(now):
        schedule.step(now, ResponseEvent(now, response.operandum))

What the backend cannot read
----------------------------

A line that is not a JSON object, a ``type`` that the backend does not know,
and a response on an operandum that was not declared are skipped. An
``error`` message of the apparatus is logged; the session goes on.

Only the Python standard library is needed.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import socket
import time
from typing import Any

from contingency.entities import Reinforcer, ResponseEvent
from contingency.errors import HardwareError, NotConnectedError
from contingency.hw.protocols import ApparatusInfo, ApparatusStatus

__all__ = ["HilBridgeApparatus"]

logger = logging.getLogger(__name__)

_CHUNK = 4096
_CLOSE_TIMEOUT_S = 1.0
"""How long :meth:`HilBridgeApparatus.disconnect` waits for the apparatus to close."""


class HilBridgeApparatus:
    """The host side of an apparatus that listens on a TCP port.

    Parameters
    ----------
    host:
        TCP host to connect to. Defaults to ``"127.0.0.1"``.
    port:
        TCP port. Defaults to ``7788``.
    operanda, reinforcers, stimuli:
        Allowed names. Unknown inbound operanda are dropped; unknown
        outbound channels raise :class:`~contingency.errors.HardwareError`.
    name:
        Human-readable identifier reflected in :attr:`info.name`.
    connect_timeout:
        Timeout (in seconds) for :func:`socket.create_connection`.
    read_timeout:
        How long (in seconds) a poll waits when nothing has arrived.
    ready_timeout:
        How long (in seconds) :meth:`connect` waits for ``ready`` after it
        has sent ``start``.
    session_id:
        Sent with ``start``; left out when ``None``.
    """

    __slots__ = (
        "_info",
        "_status",
        "_host",
        "_port",
        "_connect_timeout",
        "_read_timeout",
        "_ready_timeout",
        "_session_id",
        "_sock",
        "_read_buffer",
        "_lost",
    )

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7788,
        operanda: tuple[str, ...] = ("left", "right"),
        reinforcers: tuple[str, ...] = ("food",),
        stimuli: tuple[str, ...] = (),
        name: str = "hil_bridge",
        connect_timeout: float = 1.0,
        read_timeout: float = 0.01,
        ready_timeout: float = 10.0,
        session_id: str | None = None,
    ) -> None:
        if not operanda:
            raise HardwareError("at least one operandum must be declared")
        if not reinforcers:
            raise HardwareError("at least one reinforcer channel must be declared")
        self._info = ApparatusInfo(
            name=name,
            backend="hil_bridge",
            operanda=tuple(operanda),
            reinforcers=tuple(reinforcers),
            stimuli=tuple(stimuli),
        )
        self._status = ApparatusStatus(connected=False)
        self._host = host
        self._port = port
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._ready_timeout = ready_timeout
        self._session_id = session_id
        self._sock: socket.socket | None = None
        self._read_buffer = b""
        self._lost: str | None = None  # why nothing more can arrive

    # ------------------------------------------------------------------
    # Apparatus protocol
    # ------------------------------------------------------------------

    @property
    def info(self) -> ApparatusInfo:
        return self._info

    @property
    def status(self) -> ApparatusStatus:
        return self._status

    def connect(self) -> None:
        """Connect, send ``start`` and wait until the apparatus is ready.

        Start the clock of the session after this returns. Raises
        :class:`~contingency.errors.HardwareError` when there is no
        connection, or no ``ready`` within ``ready_timeout`` seconds. Does
        nothing when connected; connects again when the apparatus has closed
        the connection.
        """
        if self._sock is not None:
            if self._lost is None:
                return
            self._close()
        try:
            sock = socket.create_connection(
                (self._host, self._port),
                timeout=self._connect_timeout,
            )
        except OSError as exc:
            self._status = ApparatusStatus(connected=False, last_error=str(exc))
            raise HardwareError(
                f"failed to connect to HIL bridge {self._host}:{self._port}: {exc}"
            ) from exc
        self._sock = sock
        self._read_buffer = b""
        self._lost = None
        self._status = ApparatusStatus(connected=False, last_error=None)
        try:
            self._start()
        except BaseException:  # an interrupt during the wait, too
            self._close()
            raise
        sock.settimeout(self._read_timeout)
        self._status = ApparatusStatus(connected=True, last_error=None)

    def disconnect(self) -> None:
        """Send ``stop``, wait briefly for the apparatus to close, and close.

        Responses that have not been polled by then are lost.
        """
        if self._sock is None:
            return
        # Best effort: the apparatus may be gone. Closing a socket that holds
        # unread lines resets the connection, so read to the end first.
        with contextlib.suppress(OSError):
            self._sock.sendall(b'{"type":"stop"}\n')
            self._sock.shutdown(socket.SHUT_WR)
            deadline = time.monotonic() + _CLOSE_TIMEOUT_S
            while (left := deadline - time.monotonic()) > 0:
                self._sock.settimeout(left)
                if not self._sock.recv(_CHUNK):
                    break
        self._close()

    def poll_responses(self, now: float) -> list[ResponseEvent]:
        """Return the responses that have arrived.

        When the apparatus has closed the connection, what arrived before is
        returned first and the next call raises
        :class:`~contingency.errors.HardwareError`.
        """
        self._require_connected()
        assert self._sock is not None  # for type-checkers
        # A whole line is here already: do not wait for more.
        self._receive(0.0 if b"\n" in self._read_buffer else self._read_timeout)
        self._sock.settimeout(self._read_timeout)
        events: list[ResponseEvent] = []
        while (message := self._next_message()) is not None:
            event = self._parse_response(message, now)
            if event is not None:
                events.append(event)
        if self._lost is not None and not events:
            raise self._failure(self._lost)
        return events

    def deliver_reinforcer(
        self,
        now: float,
        reinforcer: Reinforcer,
        channel: str = "food",
    ) -> None:
        self._require_connected()
        if channel not in self._info.reinforcers:
            raise HardwareError(
                f"unknown reinforcer channel: {channel!r}; "
                f"available: {self._info.reinforcers}"
            )
        message: dict[str, Any] = {
            "type": "reinforcer",
            "time": now,
            "channel": channel,
            "magnitude": reinforcer.magnitude,
            "label": reinforcer.label,
        }
        self._send(message)

    def set_stimulus(self, now: float, stimulus: str, on: bool) -> None:
        self._require_connected()
        if stimulus not in self._info.stimuli:
            raise HardwareError(
                f"unknown stimulus: {stimulus!r}; available: {self._info.stimuli}"
            )
        message: dict[str, Any] = {
            "type": "stimulus",
            "time": now,
            "stimulus": stimulus,
            "on": bool(on),
        }
        self._send(message)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _start(self) -> None:
        """Send ``start`` and read up to ``ready``."""
        assert self._sock is not None  # for type-checkers
        message: dict[str, Any] = {"type": "start"}
        if self._session_id is not None:
            message["session_id"] = self._session_id
        self._send(message)
        deadline = time.monotonic() + self._ready_timeout
        while True:
            while (received := self._next_message()) is not None:
                if received.get("type") == "ready":
                    return
            if self._lost is not None:
                raise self._failure(f"{self._lost} before `ready`")
            left = deadline - time.monotonic()
            if left <= 0:
                raise self._failure(
                    f"no `ready` from the apparatus within {self._ready_timeout:g} s of `start`"
                )
            self._receive(left)

    def _receive(self, timeout: float | None) -> None:
        """Read all that has arrived; wait up to ``timeout`` seconds for the first of it."""
        assert self._sock is not None  # for type-checkers
        self._sock.settimeout(timeout)
        while self._lost is None:
            try:
                chunk = self._sock.recv(_CHUNK)
            except (TimeoutError, BlockingIOError):
                return
            except OSError as exc:
                self._lost = f"HIL bridge recv failed: {exc}"
                return
            if not chunk:
                self._lost = "the apparatus closed the connection"
            self._read_buffer += chunk
            if len(chunk) < _CHUNK:
                return
            self._sock.settimeout(0.0)

    def _next_message(self) -> dict[str, Any] | None:
        """Take the next readable message out of the buffer; ``None`` if there is none."""
        while b"\n" in self._read_buffer:
            line, self._read_buffer = self._read_buffer.split(b"\n", 1)
            try:
                message = json.loads(line.decode("utf-8"))
            except (ValueError, RecursionError):  # not UTF-8, not JSON, nested too deeply
                continue
            if not isinstance(message, dict):
                continue
            if message.get("type") == "error":
                logger.error("the apparatus reports: %s", message.get("message"))
            return message
        return None

    def _parse_response(self, obj: dict[str, Any], now: float) -> ResponseEvent | None:
        if obj.get("type") != "response":
            return None
        operandum = obj.get("operandum")
        if not isinstance(operandum, str):
            return None
        if operandum not in self._info.operanda:
            return None
        raw_time = obj.get("time", now)
        try:
            event_time = float(raw_time)
        except (TypeError, ValueError, OverflowError):
            event_time = now
        if not math.isfinite(event_time):
            event_time = now
        return ResponseEvent(time=event_time, operandum=operandum)

    def _send(self, message: dict[str, Any]) -> None:
        assert self._sock is not None  # for type-checkers
        if self._lost is not None:
            raise self._failure(self._lost)
        payload = (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self._sock.sendall(payload)
        except OSError as exc:  # pragma: no cover - depends on peer state
            raise self._failure(f"HIL bridge send failed: {exc}") from exc

    def _failure(self, message: str) -> HardwareError:
        """Record ``message`` in the status and return the error to raise."""
        self._status = ApparatusStatus(connected=self._status.connected, last_error=message)
        return HardwareError(message)

    def _close(self) -> None:
        assert self._sock is not None  # for type-checkers
        last_error = self._status.last_error
        try:
            self._sock.close()
        except OSError as exc:  # pragma: no cover - depends on kernel state
            last_error = str(exc)
        self._status = ApparatusStatus(connected=False, last_error=last_error)
        self._sock = None
        self._read_buffer = b""

    def _require_connected(self) -> None:
        if self._sock is None or not self._status.connected:
            raise NotConnectedError("HilBridgeApparatus is not connected")
