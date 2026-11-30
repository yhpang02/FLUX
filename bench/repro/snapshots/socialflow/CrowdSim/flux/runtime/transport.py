"""Reconnectable latest-value transport for local FLUX processes."""

from __future__ import annotations

import threading
from multiprocessing.connection import Client, Listener
from typing import Any


LOCAL_AUTHKEY = b"crowdsim-flux-local-v1"


class LatestMessageChannel:
    """Duplex localhost IPC where newer state supersedes stale state."""

    def __init__(self, address: tuple[str, int], *, server: bool) -> None:
        if address[0] not in {"127.0.0.1", "localhost"}:
            raise ValueError("FLUX pickle IPC is restricted to localhost")
        self.address = address
        self.server = bool(server)
        self._connection = None
        self._connection_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._outgoing: dict[str, Any] | None = None
        self._outgoing_lock = threading.Lock()
        self._outgoing_event = threading.Event()
        self._latest: dict[str, Any] | None = None
        self._latest_lock = threading.Lock()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._connect_loop, daemon=True)
        self._thread.start()
        self._sender_thread = threading.Thread(target=self._send_loop, daemon=True)
        self._sender_thread.start()

    @property
    def connected(self) -> bool:
        with self._connection_lock:
            return self._connection is not None

    def pop_latest(self) -> dict[str, Any] | None:
        with self._latest_lock:
            value = self._latest
            self._latest = None
        return value

    def send(self, message: dict[str, Any]) -> bool:
        with self._outgoing_lock:
            self._outgoing = message
        self._outgoing_event.set()
        with self._connection_lock:
            return self._connection is not None

    def close(self) -> None:
        self._closed.set()
        self._outgoing_event.set()
        with self._connection_lock:
            connection = self._connection
            self._connection = None
        if connection is not None:
            self._close_connection(connection)

    def _close_connection(self, connection) -> None:
        try:
            with self._send_lock:
                connection.close()
        except (OSError, TypeError, ValueError):
            pass

    def _drop(self, connection) -> None:
        with self._connection_lock:
            was_current = self._connection is connection
            if was_current:
                self._connection = None
        self._close_connection(connection)
        if was_current and not self._closed.is_set():
            if self.server:
                print(
                    "[FLUX IPC] Navigation disconnected; holding last action"
                )
            else:
                print("[FLUX IPC] Environment connection lost; reconnecting")

    def _receive_loop(self, connection) -> None:
        try:
            while not self._closed.is_set():
                message = connection.recv()
                with self._latest_lock:
                    self._latest = message
        except (EOFError, OSError, ConnectionResetError, TypeError, ValueError):
            pass
        finally:
            self._drop(connection)

    def _send_loop(self) -> None:
        while not self._closed.is_set():
            self._outgoing_event.wait(0.1)
            self._outgoing_event.clear()
            with self._connection_lock:
                connection = self._connection
            if connection is None:
                continue
            with self._outgoing_lock:
                message = self._outgoing
                self._outgoing = None
            if message is None:
                continue
            try:
                with self._send_lock:
                    connection.send(message)
            except (BrokenPipeError, EOFError, OSError, TypeError, ValueError):
                with self._outgoing_lock:
                    if self._outgoing is None:
                        self._outgoing = message
                self._drop(connection)

    def _connect_loop(self) -> None:
        if self.server:
            self._serve()
        else:
            self._connect()

    def _serve(self) -> None:
        listener = Listener(self.address, family="AF_INET", authkey=LOCAL_AUTHKEY)
        print(
            f"[FLUX IPC] Environment listening on "
            f"{self.address[0]}:{self.address[1]}"
        )
        try:
            while not self._closed.is_set():
                connection = listener.accept()
                with self._connection_lock:
                    previous = self._connection
                    self._connection = connection
                # A newly connected client must not receive a terminal event
                # left over from the previous batch.
                with self._outgoing_lock:
                    self._outgoing = None
                self._outgoing_event.set()
                if previous is not None:
                    self._close_connection(previous)
                print("[FLUX IPC] Navigation connected")
                threading.Thread(
                    target=self._receive_loop,
                    args=(connection,),
                    daemon=True,
                ).start()
        finally:
            listener.close()

    def _connect(self) -> None:
        announced = False
        while not self._closed.is_set():
            try:
                connection = Client(
                    self.address, family="AF_INET", authkey=LOCAL_AUTHKEY
                )
            except (ConnectionRefusedError, OSError):
                if not announced:
                    print(
                        f"[FLUX IPC] Waiting for environment at "
                        f"{self.address[0]}:{self.address[1]}"
                    )
                    announced = True
                self._closed.wait(0.5)
                continue
            announced = False
            with self._connection_lock:
                self._connection = connection
            self._outgoing_event.set()
            print("[FLUX IPC] Connected to environment")
            self._receive_loop(connection)


__all__ = ["LOCAL_AUTHKEY", "LatestMessageChannel"]
