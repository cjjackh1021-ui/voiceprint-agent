import base64
import http.client
import json
from pathlib import Path
import secrets
import socket
import tempfile
import threading
import unittest

from cryptography.exceptions import InvalidTag
import numpy as np

from meeting.audio import RATE, Ring
from meeting.server import Server
from meeting.session import Session
from meeting.storage import Archive, TTL, Vault
from meeting.timeline import Segment
from tests.test_meeting_engine import Model


class PrivateFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = 1000
        self.vault = Vault(self.root, bytes(32), lambda: self.now)
        self.archive = Archive(self.vault)
        self.sid = self.archive.sid

    def test_ttl_authentication_and_restart(self):
        self.archive.save({"text": "敏感字段"})
        path = self.vault.path(self.sid, "draft")
        blob = path.read_bytes()
        self.assertNotIn("敏感字段".encode(), blob)
        path.write_bytes((self.archive.expiry + 1).to_bytes(8, "big") + blob[8:])
        with self.assertRaises(InvalidTag):
            self.archive.restore()
        path.write_bytes(blob)
        other = Archive(self.vault)
        self.vault.path(other.sid, "draft").write_bytes(blob)
        with self.assertRaises(InvalidTag):
            other.restore()
        self.now += 300
        self.archive.save({"text": "原稿"}, final=True)
        self.assertEqual(self.archive.expiry, self.now + TTL)
        self.now += TTL - 1
        self.archive.save({"text": "原稿"})  # Review must never extend retention.
        self.assertEqual(self.archive.restore()["text"], "原稿")
        self.now += 1
        Vault(self.root, bytes(32), lambda: self.now)
        self.assertFalse(list(self.root.iterdir()))

    def test_overlapping_audio_independent_deletion(self):
        ring = Ring()
        ring.write(np.arange(RATE * 10, dtype=np.int16))
        a, b = Segment(5100, 6000, "3", seq_id=1), Segment(8100, 9000, "4", seq_id=2)
        self.archive.mark(a, ring)
        self.archive.mark(b, ring)
        ring.write(np.ones(RATE * 4, dtype=np.int16))
        self.archive.capture(ring)
        self.assertEqual(self.archive.audio("1")[44:], ring.read(100, 11000).tobytes())
        original = self.archive.audio("2")
        self.assertTrue(any(count == 2 for count in self.archive.counts().values()))
        self.archive.confirm("1")
        self.assertFalse(self.vault.path(self.sid, "100-1000").exists())
        self.assertEqual(original, self.archive.audio("2"))
        self.archive.confirm("2")
        self.assertFalse(list(self.root.iterdir()))

    def test_periodic_expiry(self):
        s = Session(self.vault, Model())
        s.start("demo", {}, True)
        s.stop.set()
        s.worker.join()
        self.now += TTL
        s.maintenance()
        self.assertIsNone(self.vault.latest())
        self.assertFalse(s.timeline.locked_segments)

    def test_export_and_metadata(self):
        s = Session(self.vault, Model())
        s.timeline.update(
            Segment(0, 100, "预算3万元 /Users/me/private.wav", "A", ("数字存疑",))
        )
        s.timeline.update(Segment(100, 300, "语音 data:audio/wav;base64,abc", "B"))
        s.timeline.advance(3300)
        locked = s.timeline.locked_segments
        sid = s.archive.sid
        s.api("confirm", dict(sid=sid, seq_id=1, note="核对 C:\\Users\\me\\audio.wav"))
        s.api("merge", {"sid": sid, "from": "B", "to": "A"})
        self.assertEqual(s.timeline.locked_segments, locked)
        text = s.markdown().decode()
        for word in ("[数字存疑]", "预算", "核对", "B → A", "00:00.100"):
            self.assertIn(word, text)
        for word in ("Users", "wav", "base64", "data:audio"):
            self.assertNotIn(word, text)
        restored = Session(self.vault, Model())
        self.assertEqual(restored.markdown(), s.markdown())
        self.assertEqual(restored.timeline.locked_segments[-1].speaker, "B")


class LocalServer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session = Session(Vault(tmp.name, bytes(32)), Model(), speed=20)
        self.server = Server(self.session)
        self.addCleanup(self.server.server_close)
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}
        )
        self.thread.start()
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)

    def post(self, path, body, token=None, origin=None):
        c = http.client.HTTPConnection(self.server.authority, timeout=5)
        try:
            headers = {
                "Authorization": "Bearer " + (token or self.server.token),
                "Origin": origin or self.server.origin,
            }
            c.request("POST", "/api/" + path, json.dumps(body), headers)
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def connect(self, sid="", last=0, origin=None, token=None):
        sock = socket.create_connection(self.server.server_address, timeout=5)
        self.addCleanup(sock.close)
        f = sock.makefile("rb")
        self.addCleanup(f.close)
        key = base64.b64encode(secrets.token_bytes(16)).decode()
        lines = [
            f"GET /events?sid={sid}&last_seq_id={last} HTTP/1.1",
            f"Host: {self.server.authority}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Origin: {origin or self.server.origin}",
            "Sec-WebSocket-Version: 13",
            f"Sec-WebSocket-Key: {key}",
            f"Sec-WebSocket-Protocol: meeting, {token or self.server.token}",
            "",
            "",
        ]
        sock.sendall("\r\n".join(lines).encode())
        status = int(f.readline().split()[1])
        while f.readline() not in (b"\r\n", b""):
            pass
        return status, sock, f

    def event(self, f):
        op, n = f.read(2)
        self.assertEqual(op, 129)
        if n in (126, 127):
            n = int.from_bytes(f.read(2 if n == 126 else 8), "big")
        return json.loads(f.read(n))

    def test_reject_cross_origin_missing_credentials_and_nonlocal(self):
        self.assertEqual(len(bytes.fromhex(self.server.token)), 32)
        for params in [
            dict(origin="https://example.org"),
            dict(origin="null"),
            dict(token="bad"),
        ]:
            self.assertEqual(self.post("devices", {}, **params)[0], 403)
            self.assertEqual(self.connect(**params)[0], 403)
        with self.assertRaises(ValueError):
            Server(self.session, host="0.0.0.0")
        self.assertEqual(self.post("start", dict(device="demo", consent=False))[0], 400)

    def test_disconnect_incremental_resume_and_review(self):
        self.assertEqual(self.post("start", dict(device="demo", consent=True))[0], 200)
        code, sock, f = self.connect()
        self.assertEqual(code, 101)
        update = self.event(f)
        while not update["locked"]:
            update = self.event(f)
        last = update["locked"][-1]["seq_id"]
        sid = update["sid"]
        f.close()
        sock.close()
        self.session.worker.join(6)
        self.assertFalse(self.session.running)
        self.assertFalse(self.session.error)
        code, _, stream = self.connect(sid, last)
        self.assertEqual(code, 101)
        final = self.event(stream)
        self.assertEqual(
            [w["seq_id"] for w in final["locked"]], list(range(last + 1, 12))
        )
        self.assertEqual(final["clips"], ["3", "10", "11"])
        body = dict(sid=sid, seq_id=3)
        self.assertTrue(self.post("audio", body)[1].startswith(b"RIFF"))
        self.assertEqual(self.post("confirm", dict(body, note="核实"))[0], 200)
        self.assertEqual(self.post("audio", body)[0], 400)
        self.assertEqual(self.post("audio", dict(body, seq_id=10))[0], 200)
        rows = json.loads(self.post("review", body)[1])["rows"]
        self.assertEqual(rows[2]["note"], "核实")
        self.assertEqual(rows[2]["text"], "预算150000")
        self.assertEqual(rows[3]["speaker"], "未知")
        self.assertIn("核实", self.post("markdown", body)[1].decode())
