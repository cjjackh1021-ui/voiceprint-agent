"""Private, expiring authenticated files. No plaintext temporary files."""

import io
import json
import os
import re
import secrets
import subprocess
import time
import wave
from collections import Counter
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

TTL = 86400
SERVICE = "local.voiceprint.meeting.v1"
FILE = re.compile(r"([a-f0-9]{32})\.(draft|\d+-\d+)\.gcm")


def keychain_key():
    args = [
        "/usr/bin/security",
        "find-generic-password",
        "-s",
        SERVICE,
        "-a",
        "meeting",
        "-w",
    ]
    result = subprocess.run(args, capture_output=True, check=False)
    if result.returncode == 44:  # errSecItemNotFound. Never replace inaccessible keys.
        command = (
            f"add-generic-password -s {SERVICE} -a meeting -w {secrets.token_hex(32)}\n"
        )
        subprocess.run(
            ["/usr/bin/security", "-i"],
            input=command.encode(),
            capture_output=True,
            check=True,
        )
        result = subprocess.run(args, capture_output=True, check=True)
    result.check_returncode()
    key = bytes.fromhex(result.stdout.decode().strip())
    if len(key) != 32:
        raise ValueError("钥匙串密钥无效")
    return key


class Vault:
    def __init__(self, root, key=None, clock=time.time):
        self.root = Path(root)
        self.clock = clock
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ValueError("无效私有目录")
        self.root.chmod(0o700)
        self.sweep(startup=True)
        key = key if key is not None else keychain_key()
        if len(key) != 32:
            raise ValueError("需要 AES-256 密钥")
        self.cipher = AESGCM(key)

    def sweep(self, startup=False):
        now = self.clock()
        for path in self.root.iterdir():
            if startup and path.suffix == ".tmp" and FILE.fullmatch(path.stem):
                path.unlink(missing_ok=True)
            if not FILE.fullmatch(path.name):
                continue
            if path.is_symlink():
                path.unlink()
                continue
            with path.open("rb") as f:
                expiry = int.from_bytes(f.read(8), "big")
            if expiry <= now:
                path.unlink(missing_ok=True)

    def path(self, sid, name):
        filename = f"{sid}.{name}.gcm"
        if not FILE.fullmatch(filename):
            raise ValueError("无效文件名")
        return self.root / filename

    def write(self, sid, name, expiry, data):
        if expiry <= self.clock():
            raise ValueError("会议已过期")
        path = self.path(sid, name)
        header = expiry.to_bytes(8, "big")
        nonce = secrets.token_bytes(12)
        body = self.cipher.encrypt(nonce, data, path.name.encode() + header)
        tmp = path.with_suffix(".gcm.tmp")
        with tmp.open("xb") as f:
            try:
                f.write(header + nonce + body)
                f.flush()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)

    def read(self, sid, name):
        path = self.path(sid, name)
        blob = path.read_bytes()
        expiry = int.from_bytes(blob[:8], "big")
        if expiry <= self.clock():
            path.unlink(missing_ok=True)
            raise ValueError("会议已过期")
        return self.cipher.decrypt(
            blob[8:20], blob[20:], path.name.encode() + blob[:8]
        ), expiry

    def latest(self):
        drafts = sorted(self.root.glob("*.draft.gcm"), key=lambda p: p.stat().st_mtime)
        if drafts:
            return drafts[-1].name.split(".")[0]
        return None


class Archive:
    """Split at exact clip boundaries and whole seconds. Refcounts derive from owners."""

    def __init__(self, vault, sid=None):
        self.vault = vault
        self.sid = sid or secrets.token_hex(16)
        self.expiry = int(vault.clock()) + TTL
        self.refs: dict[str, list[str]] = {}
        self.pending: dict[str, tuple[int, int]] = {}

    def mark(self, segment, ring):
        key = str(segment.seq_id)
        start = max(0, segment.start_ms - 5000)
        if start * 16 < ring.sample_idx - len(ring.data):
            raise ValueError("原声已移出缓冲区")
        self.refs.setdefault(key, [])
        self.pending[key] = start, segment.end_ms + 5000
        self.capture(ring)

    def capture(self, ring, final=False):
        for key, (a, end) in list(self.pending.items()):
            while a < min(ring.now, end):
                b = min(end, (a // 1000 + 1) * 1000)
                if b > ring.now:
                    if not final:
                        break
                    b = ring.now
                name = f"{a}-{b}"
                if not self.vault.path(self.sid, name).exists():
                    self.vault.write(
                        self.sid, name, self.expiry, ring.read(a, b).tobytes()
                    )
                self.refs[key].append(name)
                a = b
            if a >= end or final:
                del self.pending[key]
            else:
                self.pending[key] = a, end

    def counts(self):
        return Counter(name for names in self.refs.values() for name in names)

    def confirm(self, key):
        self.pending.pop(key, None)
        released = self.refs.pop(key, [])
        remaining = self.counts()
        for name in released:
            if not remaining[name]:
                self.vault.path(self.sid, name).unlink(missing_ok=True)

    def audio(self, key):
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            for name in self.refs[key]:
                wav.writeframes(self.vault.read(self.sid, name)[0])
        return out.getvalue()

    def save(self, state, final=False, *, active=False):
        now = int(self.vault.clock())
        if final or (active and now + TTL - self.expiry >= 3600):
            self.expiry = now + TTL
            for name in self.counts():
                data, _ = self.vault.read(self.sid, name)
                self.vault.write(self.sid, name, self.expiry, data)
        data = json.dumps(dict(state, refs=self.refs), ensure_ascii=False).encode()
        self.vault.write(self.sid, "draft", self.expiry, data)

    def restore(self):
        data, self.expiry = self.vault.read(self.sid, "draft")
        state = json.loads(data)
        self.refs = {
            k: [n for n in names if self.vault.path(self.sid, n).exists()]
            for k, names in state.pop("refs").items()
        }
        self.refs = {k: v for k, v in self.refs.items() if v}
        return state
