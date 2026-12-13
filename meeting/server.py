"""Loopback HTTP control plane and a server-to-browser WebSocket event stream."""

import base64
import hashlib
import hmac
import json
import secrets
import select
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .health import speed_limit


def frame(payload, opcode=1):
    n = len(payload)
    size = (
        bytes([n])
        if n < 126
        else (struct.pack("!BH", 126, n) if n < 65536 else struct.pack("!BQ", 127, n))
    )
    return bytes([128 | opcode]) + size + payload


class Server(ThreadingHTTPServer):
    def __init__(self, session, port=0, host="127.0.0.1"):
        if host != "127.0.0.1":
            raise ValueError("仅允许 127.0.0.1")
        self.session = session
        self.token = secrets.token_hex(32)
        self.closing = threading.Event()
        super().__init__((host, port), Handler)
        self.authority = f"{host}:{self.server_port}"
        self.origin = "http://" + self.authority

    def handle_error(self, request, client_address):
        # Do not log a request, a credential or a transcript on socket failure.
        pass

    def service_actions(self):
        if time.monotonic() >= getattr(self, "next_sweep", 0):
            self.session.maintenance()
            self.next_sweep = time.monotonic() + 1
        if self.session.running and time.monotonic() >= getattr(self, "next_probe", 0):
            self.session.speed_limit = speed_limit()
            self.next_probe = time.monotonic() + 30

    def server_close(self):
        self.closing.set()
        self.session.stop.set()
        if self.session.worker:
            self.session.worker.join()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Server
    timeout = 5
    rbufsize = 0

    def log_message(self, *args):
        pass

    def send_body(self, data=b"", mime="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            f"connect-src 'self' ws://{self.server.authority}; "
            "media-src blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def trusted(self, token):
        return (
            self.headers.get_all("Host") == [self.server.authority]
            and self.headers.get_all("Origin") == [self.server.origin]
            and token.isascii()
            and hmac.compare_digest(token, self.server.token)
        )

    def do_POST(self):
        auth = self.headers.get_all("Authorization", [])
        if (
            len(auth) != 1
            or not auth[0].startswith("Bearer ")
            or not self.trusted(auth[0][7:])
            or not self.path.startswith("/api/")
        ):
            return self.send_body(code=403)
        action = self.path[5:]
        try:
            size = int(self.headers["Content-Length"] or 0)
            if not 0 < size <= 65536 or "Transfer-Encoding" in self.headers:
                return self.send_body(code=413)
            request = json.loads(self.read_exact(size))
            if not isinstance(request, dict):
                raise ValueError()
            response = self.server.session.api(action, request)
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            msg = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else ""
            if not msg or msg[0].isascii():
                msg = "请求失败，请检查参数、设备或本地模型"
            return self.send_body(json.dumps({"error": msg}).encode(), code=400)
        if isinstance(response, bytes):
            mime = {
                "audio": "audio/wav",
                "markdown": "text/markdown; charset=utf-8",
                "review": "application/json",
            }[action]
            return self.send_body(response, mime)
        self.send_body(json.dumps(response).encode())

    def do_GET(self):
        assets = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css"),
        }
        if self.headers.get_all("Host") != [self.server.authority]:
            return self.send_body(code=403)
        if self.path in assets:
            name, mime = assets[self.path]
            return self.send_body(Path(__file__).with_name(name).read_bytes(), mime)

        url = urlsplit(self.path)
        proto = [
            p.strip() for p in self.headers.get("Sec-WebSocket-Protocol", "").split(",")
        ]
        if (
            url.path != "/events"
            or len(proto) != 2
            or proto[0] != "meeting"
            or not self.trusted(proto[1])
        ):
            return self.send_body(code=403)
        try:
            key = self.headers.get("Sec-WebSocket-Key", "")
            if (
                self.headers.get("Upgrade", "").lower() != "websocket"
                or "upgrade" not in self.headers.get("Connection", "").lower()
                or self.headers.get("Sec-WebSocket-Version") != "13"
                or len(base64.b64decode(key, validate=True)) != 16
            ):
                raise ValueError()
            params = parse_qs(url.query)
            sid = params.get("sid", [""])[0]
            last = int(params.get("last_seq_id", ["0"])[0])
            self.server.session.snapshot(sid, last)
        except ValueError:
            return self.send_body(code=400)
        accept = hashlib.sha1(
            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
        ).digest()
        self.send_response(101)
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Protocol", "meeting")
        self.send_header("Sec-WebSocket-Accept", base64.b64encode(accept).decode())
        self.end_headers()
        self.close_connection = True
        self.events(sid, last)

    def read_exact(self, n):
        data = bytearray()
        while len(data) < n:
            chunk = self.rfile.read(n - len(data))
            if not chunk:
                raise ConnectionError()
            data.extend(chunk)
        return bytes(data)

    def events(self, sid, last):
        previous = None
        while not self.server.closing.is_set():
            update = self.server.session.snapshot(sid, last)
            if update["sid"] != sid:
                sid, last = update["sid"], 0
            payload = json.dumps(
                update, separators=(",", ":"), ensure_ascii=False
            ).encode()
            if payload != previous:
                if any(w["seq_id"] <= last for w in update["locked"]):
                    raise AssertionError("禁止下发已锁定内容变更")
                self.connection.sendall(frame(payload))
                last += len(update["locked"])
                previous = payload
            if select.select([self.connection], [], [], 0.05)[0]:
                # Only masked, final control frames are valid from the browser.
                op, size = self.read_exact(2)
                if op not in (136, 137, 138) or not 128 <= size <= 253:
                    break
                mask = self.read_exact(4)
                body = bytes(
                    x ^ mask[i % 4] for i, x in enumerate(self.read_exact(size - 128))
                )
                if op == 136:
                    self.connection.sendall(frame(b"", 8))
                    break
                if op == 137:
                    self.connection.sendall(frame(body, 10))
