"""Single capture owner, independent of the lifetime of any browser tab."""

import html
from contextlib import closing
import json
import re
import threading
import time
from dataclasses import asdict

from .asr import INSTALL, recognizers
from .audio import BLOCK, RATE, Gap, demo_blocks, devices, microphone, wav_blocks
from .engine import Engine
from .speakers import UNKNOWN
from .storage import Archive
from .timeline import Segment, Timeline, wall_ms


def stamp(ms):
    return f"{ms // 60000:02}:{ms // 1000 % 60:02}.{ms % 1000:03}"


def clean(value):
    # Transcripts and imported terms are untrusted, even in a Markdown viewer.
    value = re.sub(
        r"(?i)(?:data:audio|file:|[a-z]:[\\/]|~?/|\\\\)[^\s，。]*", "[已隐藏]", value
    )
    return html.escape(value.replace("\n", " ").replace("\r", " ")).translate(
        str.maketrans({"[": "&#91;", "]": "&#93;", "`": "&#96;", "|": "&#124;"})
    )


class Session:
    def __init__(self, vault, model, *, wav=None, vosk=None, mlx=None, speed=1.0):
        self.vault, self.model = vault, model
        self.wav, self.vosk, self.mlx, self.speed = wav, vosk, mlx, speed
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.worker = None
        self.engine = None
        self.running = False
        self.speed_limit = None
        self.error = ""
        self.reset(vault.latest())

    def reset(self, sid=None):
        self.archive = Archive(self.vault, sid)
        self.timeline = Timeline()
        self.notes: dict[str, str] = {}
        self.aliases: dict[str, str] = {}
        self.merges: list = []
        self.started = 0
        self.device = ""
        self.mode = ""
        self.saved_at = 0
        self.error = ""
        if sid:
            state = self.archive.restore()
            self.notes, self.aliases, self.merges = (
                state["notes"],
                state["aliases"],
                state["merges"],
            )
            self.started, self.device, self.mode = (
                state["started"],
                state["device"],
                state["mode"],
            )
            self.timeline = Timeline(
                Segment(**dict(w, flags=tuple(w["flags"]))) for w in state["locked"]
            )
            self.timeline.receipts = {int(k): v for k, v in state["receipts"].items()}
            self.timeline.now = state["now"]
            for item in state.get("tail", []):
                self.timeline.update(Segment(**dict(item, flags=tuple(item["flags"]))))
            if self.timeline.provisional_tail:
                self.timeline.advance(self.timeline.now, final=True)
                self.error = "已恢复中断前的草稿，末尾暂定内容请人工核对。"

    def maintenance(self):
        with self.lock:
            self.vault.sweep()
            if self.archive.expiry <= self.vault.clock():
                self.stop.set()
                if not self.running:
                    self.reset()

    def save(self, final=False):
        t = self.timeline
        self.archive.save(
            dict(
                locked=[asdict(w) for w in t.locked_segments],
                tail=[asdict(w) for w in t.provisional_tail.values()],
                now=t.now,
                receipts=t.receipts,
                notes=self.notes,
                aliases=self.aliases,
                merges=self.merges,
                started=self.started,
                device=self.device,
                mode=self.mode,
            ),
            final,
            active=self.running,
        )
        self.saved_at = t.now

    def start(self, device, terms, consent):
        if self.running or consent is not True:
            raise ValueError("请先确认参会者同意")
        if (
            not isinstance(terms, dict)
            or len(terms) > 256
            or not all(
                isinstance(s, str) and 0 < len(s) <= 80
                for p in terms.items()
                for s in p
            )
        ):
            raise ValueError("术语表格式错误")
        if device == "demo":
            source = demo_blocks()
        elif device == "wav" and self.wav:
            source = wav_blocks(self.wav)
        elif device in devices():
            source = microphone(device, self.stop)
        else:
            raise ValueError(INSTALL)
        stream, refiner = recognizers(device == "demo", self.vosk, self.mlx)
        self.reset()
        self.engine = Engine(self.model, stream, refiner, terms, paced=self.speed == 1)
        self.timeline = self.engine.timeline
        self.mode = "合成测试" if device == "demo" else "Vosk + MLX Whisper"
        self.device = device
        self.stop.clear()
        self.running = True
        self.worker = threading.Thread(target=self._run, args=(source,), daemon=True)
        self.worker.start()

    def _step(self, block=None):
        e = self.engine
        assert e is not None
        added = e.finish() if block is None else e.feed(block)
        for w in added:
            if "数字存疑" in w.flags:
                self.archive.mark(w, e.ring)
        self.archive.capture(e.ring, final=block is None)
        if (
            block is None
            or self.timeline.now - self.saved_at >= 1000
            or any(w.flags for w in added)
        ):
            self.save(final=block is None)

    def _run(self, source):
        assert self.engine is not None
        try:
            with closing(source):
                origin = time.monotonic()
                self.started = wall_ms()
                for block in source:
                    if self.device in ("demo", "wav"):
                        deadline = (
                            origin
                            + (self.engine.ring.sample_idx + len(block))
                            / RATE
                            / self.speed
                        )
                        self.stop.wait(max(0.0, deadline - time.monotonic()))
                    if self.stop.is_set():
                        break
                    with self.lock:
                        self._step(block)
        except Exception:
            with self.lock:
                self.error = "采集或推理中断，请检查本地设备、模型与存储。"
                try:
                    self._step(Gap(BLOCK))
                except Exception:
                    self.error = "引擎中断，草稿可能不完整。"
        finally:
            with self.lock:
                try:
                    self._step()
                except Exception:
                    self.error = "无法完成锁定或保存，请立即导出当前稿。"
                finally:
                    self.engine.close()
                    self.engine.ring.clear()
                    self.engine = None
                    self.running = False

    def snapshot(self, sid, last):
        with self.lock:
            if self.archive.expiry <= self.vault.clock():
                self.maintenance()
            if sid != self.archive.sid:
                last = 0
            return dict(
                self.timeline.delta(last),
                sid=self.archive.sid,
                running=self.running,
                now=self.timeline.now,
                started=self.started,
                device=self.device,
                mode=self.mode,
                error=self.error,
                notes=self.notes.copy(),
                aliases=self.aliases.copy(),
                clips=list(self.archive.refs),
                pending=list(self.archive.pending),
                expires=self.archive.expiry,
                level=self.engine.level if self.engine else 0,
                latency=self.engine.latency if self.engine else 0,
                cpu_limit=self.speed_limit,
            )

    def review(self):
        return dict(
            started=self.started,
            speed=self.speed,
            merges=self.merges,
            rows=[
                dict(
                    asdict(w),
                    note=self.notes.get(str(w.seq_id)),
                    alias=self.aliases.get(w.speaker),
                    first_render_wall_ms=self.timeline.receipts.get(w.start_ms),
                )
                for w in self.timeline.locked_segments
            ],
        )

    def markdown(self):
        lines = [
            "# 会议逐字稿",
            "",
            "| 时间 | 说话人 | 锁定原文 | 标记 | 人工注释 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for w in self.timeline.locked_segments:
            speaker = w.speaker
            if speaker in self.aliases:
                speaker += " → " + self.aliases[speaker]
            note = clean(self.notes.get(str(w.seq_id), ""))
            flags = "".join(f"[{x}]" for x in w.flags)
            lines.append(
                f"| {stamp(w.start_ms)}–{stamp(w.end_ms)} | {speaker} | "
                f"{clean(w.text)} | {flags} | {note} |"
            )
        return ("\n".join(lines) + "\n").encode()

    def api(self, action, body):
        with self.lock:
            if self.archive.expiry <= self.vault.clock():
                self.maintenance()
                raise ValueError("会议已过期")
            if action == "devices":
                return dict(
                    devices=devices(),
                    wav=bool(self.wav),
                    hint=INSTALL,
                    drafts=sorted(
                        p.name.split(".")[0]
                        for p in self.vault.root.glob("*.draft.gcm")
                    ),
                )
            if action == "start":
                self.start(body["device"], body.get("terms", {}), body["consent"])
                return {}
            if action == "restore" and not self.running:
                self.vault.read(body["sid"], "draft")
                self.reset(body["sid"])
                return {}
            if body.get("sid") != self.archive.sid:
                raise ValueError("会议已切换")
            t = self.timeline
            if action == "stop":
                self.stop.set()
            elif action == "render":
                valid = set(t.provisional_tail) | {
                    w.start_ms for w in t.locked_segments
                }
                for key, ms in body["times"]:
                    if key in valid and self.started <= ms <= wall_ms() + 1000:
                        t.receipts.setdefault(key, ms)
                if not self.running:
                    self.save()
            elif action == "merge":
                src, dst = body["from"], body["to"]
                labels = (
                    {w.speaker for w in t.locked_segments}
                    - {UNKNOWN}
                    - self.aliases.keys()
                )
                if src == dst or src not in labels or dst not in labels:
                    raise ValueError("请选择两个不同的有效标签")
                self.aliases[src] = dst
                for k, v in self.aliases.items():
                    if v == src:
                        self.aliases[k] = dst
                self.merges.append(dict(source=src, target=dst, at=wall_ms()))
                self.save()
            elif action in ("mark", "confirm", "audio"):
                seq = int(body["seq_id"])
                if not 1 <= seq <= len(t.locked_segments):
                    raise ValueError("无效序号")
                key = str(seq)
                if action == "audio":
                    return self.archive.audio(key)
                if action == "mark":
                    if (
                        not self.running
                        or self.engine is None
                        or key in self.notes
                        or key in self.archive.refs
                    ):
                        raise ValueError("仅可在会中标记未确认的片段")
                    self.archive.mark(t.locked_segments[seq - 1], self.engine.ring)
                else:
                    note = body.get("note", "")
                    if not isinstance(note, str) or len(note) > 2000:
                        raise ValueError("注释过长")
                    self.notes[key] = note or "已确认"
                    self.archive.confirm(key)
                self.save()
            elif action == "markdown":
                return self.markdown()
            elif action == "review":
                return json.dumps(self.review(), ensure_ascii=False).encode()
            else:
                raise ValueError("无效操作")
            return {}
