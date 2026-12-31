"""Small Unix-datagram transport for same-PC BallState sharing."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path

from .types import BallState


class JsonDatagramPublisher:
    def __init__(self, socket_path: str) -> None:
        self.socket_path = socket_path
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._closed = False

    def publish(self, data: dict) -> bool:
        if self._closed:
            return False
        payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
        try:
            self._socket.sendto(payload, self.socket_path)
            return True
        except OSError:
            return False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._socket.close()

    def __enter__(self) -> "JsonDatagramPublisher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class BallStatePublisher(JsonDatagramPublisher):
    def publish(self, state: BallState) -> bool:
        return super().publish(state.to_dict())


class BallStateReader:
    """Background reader keeping only the newest complete BallState message."""

    def __init__(self, socket_path: str) -> None:
        self.socket_path = socket_path
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._state: BallState | None = None
        self._received_at = 0.0
        self._closed = False

    def start(self) -> None:
        if self._thread is not None:
            return
        Path(self.socket_path).unlink(missing_ok=True)
        self._socket.bind(self.socket_path)
        self._thread = threading.Thread(target=self._run, name="ball-state-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._closed:
            try:
                payload, _ = self._socket.recvfrom(65536)
                state = BallState.from_dict(json.loads(payload.decode("utf-8")))
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
            with self._lock:
                self._state = state
                self._received_at = time.monotonic()

    def latest(self) -> BallState | None:
        with self._lock:
            return self._state

    def age(self) -> float:
        with self._lock:
            if self._state is None:
                return float("inf")
            return max(0.0, time.monotonic() - self._received_at)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._socket.close()
        Path(self.socket_path).unlink(missing_ok=True)

    def __enter__(self) -> "BallStateReader":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def socket_path_from_env(default: str = "/tmp/g1_ball_state.sock") -> str:
    return os.environ.get("G1_BALL_STATE_SOCKET", default)
