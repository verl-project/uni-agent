"""Sandbox-local HTTP relay; its loopback client connection survives a VM restore.

Only upstream transport failures are retried. Every retry carries the same ID
and body, and the gateway retains the original generation and serialized result.
This file is copied into the guest and uses only the Python standard library.
"""

import argparse
import http.client
import json
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import urlsplit


def serve(upstream, directory, *, transport_timeout=60, retry_budget=7200):
    address = urlsplit(upstream)
    if address.scheme != "http":
        raise ValueError("The private callback relay requires an HTTP gateway")
    root = Path(directory)
    lock = threading.Lock()
    connections = set()
    stopped = threading.Event()

    def trace(event, **fields):
        print(json.dumps({"time": time.time(), "event": event, **fields}), flush=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path != "/__uniagent_ready":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            request_id = uuid.uuid4().hex
            trace("request", request_id=request_id, bytes=length)
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in {"host", "connection", "transfer-encoding", "x-uniagent-request-id"}
            }
            headers["X-Uniagent-Request-Id"] = request_id
            headers["Connection"] = "close"
            path = address.path.rstrip("/") + self.path
            response = None
            deadline = time.monotonic() + retry_budget
            attempt = 0
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.send_error(502, "Callback transport did not recover")
                    return
                connection = http.client.HTTPConnection(
                    address.hostname, address.port or 80, timeout=min(transport_timeout, remaining)
                )
                with lock:
                    connections.add(connection)
                try:
                    trace("upstream_attempt", request_id=request_id, attempt=attempt)
                    connection.connect()
                    connection.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    for name, value in [("TCP_KEEPIDLE", 30), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)]:
                        if hasattr(socket, name):
                            connection.sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), value)
                    connection.request("POST", path, body=body, headers=headers)
                    response = connection.getresponse()
                    trace(
                        "upstream_headers",
                        request_id=request_id,
                        status=response.status,
                        length=response.length,
                        chunked=response.chunked,
                        will_close=response.will_close,
                    )
                    payload = response.read()
                    trace("upstream_complete", request_id=request_id, bytes=len(payload))
                    break
                except (OSError, http.client.HTTPException) as exc:
                    trace("upstream_retry", request_id=request_id, error=repr(exc))
                    time.sleep(min(0.2, max(0, deadline - time.monotonic())))
                    attempt += 1
                finally:
                    with lock:
                        connections.discard(connection)
                    connection.close()
            self.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() not in {"content-length", "transfer-encoding", "connection", "server", "date"}:
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
            trace("client_complete", request_id=request_id, bytes=len(payload))

    # Some benchmark templates retain Python 3.6.
    class Server(ThreadingMixIn, HTTPServer):
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)

    def watch_restore():
        previous = None
        while not stopped.wait(0.1):
            try:
                current = (root / "resume").read_text()
            except FileNotFoundError:
                continue
            if current == previous:
                continue
            previous = current
            with lock:
                active = list(connections)
            trace("restore", sequence=current, connections=len(active))
            for connection in active:
                # The old external socket has the pre-restore guest address.
                # Closing it wakes its owner; the loopback Claude socket stays.
                try:
                    if connection.sock is not None:
                        connection.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                connection.close()

    threading.Thread(target=watch_restore, daemon=True).start()
    (root / "ready.json").write_text(json.dumps({"port": server.server_port}))
    try:
        server.serve_forever()
    finally:
        stopped.set()
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream")
    parser.add_argument("directory")
    args = parser.parse_args()
    serve(args.upstream, args.directory)
