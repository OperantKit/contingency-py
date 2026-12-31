"""A whole session over the apparatus wire format: responses in, reinforcers out.

The host runs FR 3 and the apparatus, on the other end of a TCP connection,
sends the responses of a script. The numbers of responses and reinforcers
have to be those of the same session in one process.

The apparatus is a small one in this file and, when it is installed, the
``contingency-hil`` program of contingency-rs (on ``PATH``, or named by the
environment variable ``OPERANTKIT_HIL_BINARY``).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from contingency import ResponseEvent
from contingency.hw import Apparatus, HilBridgeApparatus, VirtualApparatus
from contingency.schedules import FR

HIL_BINARY = os.environ.get("OPERANTKIT_HIL_BINARY") or shutil.which("contingency-hil")

# Exactly the responses that two reinforcers on FR 3 take.
SCRIPT = tuple(round(0.03 * i, 2) for i in range(1, 7))


def run_session(
    apparatus: Apparatus, clock: Callable[[], float], *, reinforcers: int
) -> tuple[int, int]:
    """Run FR 3 until ``reinforcers`` are delivered; count responses and reinforcers."""
    schedule = FR(3)
    responses = delivered = 0
    while delivered < reinforcers and (now := clock()) < 5.0:
        for response in apparatus.poll_responses(now):
            responses += 1
            # The schedule runs on the clock of the host, not of the apparatus.
            outcome = schedule.step(now, ResponseEvent(now, response.operandum))
            if outcome.reinforced:
                assert outcome.reinforcer is not None
                apparatus.deliver_reinforcer(now, outcome.reinforcer)
                delivered += 1
    return responses, delivered


def in_one_process() -> tuple[int, int]:
    """The session of :data:`SCRIPT` without a connection."""
    apparatus = VirtualApparatus(operanda=("left",))
    apparatus.connect()
    for at in SCRIPT:
        apparatus.press("left", at=at)
    return run_session(apparatus, iter(SCRIPT).__next__, reinforcers=2)


class ScriptedApparatus:
    """The apparatus side: silent until ``start``, then one response per time of a script."""

    def __init__(self, script: tuple[float, ...]) -> None:
        self._script = script
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self.received: list[dict[str, object]] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        with self._server, contextlib.suppress(OSError):
            sock, _ = self._server.accept()
            with sock, sock.makefile("rb") as lines:
                for line in lines:
                    message = json.loads(line)
                    self.received.append(message)
                    if message["type"] == "start":
                        sock.sendall(b'{"type":"ready","time":0.0}\n')
                        threading.Thread(target=self._respond, args=(sock,), daemon=True).start()
                    elif message["type"] == "stop":
                        return

    def _respond(self, sock: socket.socket) -> None:
        begin = time.monotonic()
        for at in self._script:
            time.sleep(max(0.0, begin + at - time.monotonic()))
            line = json.dumps({"type": "response", "time": at, "operandum": "left"}) + "\n"
            with contextlib.suppress(OSError):
                sock.sendall(line.encode())

    def join(self) -> None:
        self._thread.join(5.0)
        assert not self._thread.is_alive()


def host_clock() -> Callable[[], float]:
    begin = time.monotonic()
    return lambda: time.monotonic() - begin


def test_session_equals_the_one_in_one_process() -> None:
    rig = ScriptedApparatus(SCRIPT)
    apparatus = HilBridgeApparatus(port=rig.port, operanda=("left",))
    apparatus.connect()
    counts = run_session(apparatus, host_clock(), reinforcers=2)
    apparatus.disconnect()
    rig.join()

    assert counts == in_one_process() == (6, 2)
    kinds = [m["type"] for m in rig.received]
    assert kinds == ["start", "reinforcer", "reinforcer", "stop"]


@pytest.fixture
def contingency_hil(tmp_path: Path) -> Iterator[tuple[subprocess.Popen[str], int]]:
    if HIL_BINARY is None:
        pytest.skip("contingency-hil is not installed")
    script = tmp_path / "script.jsonl"
    script.write_text(
        "".join(
            json.dumps({"type": "response", "time": at, "operandum": "left"}) + "\n"
            for at in SCRIPT
        )
    )
    command = [HIL_BINARY, "--port", "0", "--operandum", "left", "--responses", str(script)]
    with subprocess.Popen(command, stderr=subprocess.PIPE, text=True) as process:
        assert process.stderr is not None
        yield process, int(process.stderr.readline().rsplit(":", 1)[1])
        process.kill()


@pytest.mark.hw_hil
def test_session_with_contingency_hil(
    contingency_hil: tuple[subprocess.Popen[str], int],
) -> None:
    process, port = contingency_hil
    apparatus = HilBridgeApparatus(port=port, operanda=("left",))
    apparatus.connect()
    counts = run_session(apparatus, host_clock(), reinforcers=2)
    apparatus.disconnect()

    assert counts == in_one_process() == (6, 2)
    assert process.wait(5.0) == 0
    assert process.stderr is not None
    # What the apparatus itself counted.
    assert "6 responses, 2 reinforcers" in process.stderr.read()
