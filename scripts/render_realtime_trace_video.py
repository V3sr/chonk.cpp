#!/usr/bin/env python3
"""Render the 12.4s 4:5 (1080x1350 60fps MP4 + 720x900 15fps GIF) terminal trace replay.

Replays docs/traces/demo_capture_trace.json at 1.0x recorded speed
(768 tokens over 7.61052 s = 100.78 tok/s llama.cpp eval):
  - Opening frame: 95B on one 24 GB GPU, data-scaled 3-bar memory map, selected launch flags
  - Fixed-width running average (n-1)/t counter landing on 100.78 tok/s (10 Hz quantized)
  - Output burst tape: 300 recorded bursts (208x3, 52x2, 40x1 = 768 tokens, 2.56 tok/burst)
  - Terminal view with Python syntax highlighting and 80ms scroll easing
  - Synchronized nvidia-smi telemetry strip (GPU %, W, temp C, VRAM)
  - Closing summary with llama-server timing excerpt and repository URL
"""
from __future__ import annotations

import argparse
import bisect
import json
import keyword
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import generate_v2_cards as gvc     # noqa: E402

# Verified GGUF tensor byte breakdown (NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf)
TARGET_GIB = 53_382_838_528 / (1024 ** 3)            # 49.71664 GiB
EXPERTS_GIB = 47_915_728_896 / (1024 ** 3)           # 44.62500 GiB exact
TRUNK_GIB = 5_447_838_268 / (1024 ** 3)              # 5.07369 GiB
CACHE_GIB = 12_447 / 1024.0                          # 12.15527 GiB (--moe-cache-mib 12447)
VRAM_USED_GIB = 22_463 / 1024.0                      # 21.93652 GiB (peak across 30 decode samples: 22,436-22,463 MiB)
VRAM_TOTAL_GIB = 24.0
RUNTIME_GIB = VRAM_USED_GIB - TRUNK_GIB - CACHE_GIB  # 4.70756 GiB (draft + KV + workspace)

PY_KEYWORDS = set(keyword.kwlist) | {"self", "None", "True", "False", "int", "float", "str", "list", "dict", "bool", "tuple", "set"}
TOKEN_RX = re.compile(r'(#.*$|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b|[^\sA-Za-z0-9_#\'"]+)')

# Palette tokens (strictly matching docs/visuals_v2/cards)
BG = "#081014"
SURFACE = "#0D191F"
OUTLINE = "#1E343C"
RULE = "#1C3037"
AXIS = "#2A434C"
INK = "#F4FAF7"
MUTED = "#94ADB6"
MINT = "#3FE89A"
MINT_FLASH = "#86F7C2"
PILL_BG = "#102E23"
SLATE_LT = "#8A9DA8"
SLATE_DIM = "#3E5460"

HOOK_END = 1.20
SETTLE_DUR = 0.39
END_DUR = 3.20
# Total = 1.20 + 7.61052 + 0.39 + 3.20 = 12.40052 s (clears X's 10s Video Quality View gate)


@dataclass
class Burst:
    t: float
    count: int


@dataclass
class TraceData:
    chunks: list[tuple[float, str]]
    chunk_times: list[float]
    bursts: list[Burst]
    gpu_times: list[float]
    gpu_samples: list[dict[str, Any]]
    stream_dur: float
    eval_tps: float
    eval_ms: float
    prompt_tokens: int
    prompt_eval_ms: float
    draft_accepted: int
    draft_generated: int
    draft_rate: float
    draft_mean_len: float
    eval_line_short: str
    draft_line_short: str
    driver_version: str


def load_and_verify_trace(trace_path: Path) -> TraceData:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    raw_chunks = data["chunks"]
    assert len(raw_chunks) == 768, f"Expected 768 chunks, got {len(raw_chunks)}"
    chunks: list[tuple[float, str]] = []
    prev_t = -1.0
    parts: list[str] = []
    for ch in raw_chunks:
        t = float(ch["t_sec"])
        txt = str(ch["text"])
        assert txt != "", "Empty chunk in trace"
        assert t >= prev_t, f"Non-monotonic chunk time {t} < {prev_t}"
        prev_t = t
        chunks.append((t, txt))
        parts.append(txt)
    assert "".join(parts) == data["full_text"], "Chunk concatenation does not match full_text"

    # Verify MTP-2 burst grouping is identical at 1ms, 2ms, and 5ms thresholds
    burst_sets = []
    for thresh in (0.001, 0.002, 0.005):
        bs: list[Burst] = []
        for t, _ in chunks:
            if not bs or (t - bs[-1].t) > thresh:
                bs.append(Burst(t=t, count=1))
            else:
                bs[-1].count += 1
        burst_sets.append(bs)
    assert [(b.count) for b in burst_sets[0]] == [(b.count) for b in burst_sets[1]] == [(b.count) for b in burst_sets[2]], (
        "Burst counts not invariant across 1ms/2ms/5ms thresholds"
    )
    bursts = burst_sets[1]
    assert sum(b.count for b in bursts) == 768
    assert max(b.count for b in bursts) <= 3

    timing = data["llama_server_timing"]
    eval_tps = float(timing["eval_tps"])
    stream_dur = chunks[-1][0]
    running_final = (len(chunks) - 1) / stream_dur
    assert abs(running_final - eval_tps) <= 0.05, f"Running final {running_final:.3f} != eval_tps {eval_tps:.3f}"
    mean_burst = len(chunks) / len(bursts)
    assert abs(mean_burst - float(timing["draft_mean_len"])) <= 0.02

    gpu_samples = sorted(data["nvidia_smi_samples"], key=lambda s: float(s["stream_t_sec"]))
    gpu_times = [float(s["stream_t_sec"]) for s in gpu_samples]

    def after_pipe(line: str) -> str:
        raw = line.split("|")[-1].strip() if "|" in line else line.strip()
        return re.sub(r"\s+", " ", raw)

    return TraceData(
        chunks=chunks,
        chunk_times=[t for t, _ in chunks],
        bursts=bursts,
        gpu_times=gpu_times,
        gpu_samples=gpu_samples,
        stream_dur=stream_dur,
        eval_tps=eval_tps,
        eval_ms=float(timing["eval_ms"]),
        prompt_tokens=int(timing["prompt_tokens"]),
        prompt_eval_ms=float(timing["prompt_eval_ms"]),
        draft_accepted=int(timing["draft_accepted"]),
        draft_generated=int(timing["draft_generated"]),
        draft_rate=float(timing["draft_acceptance_rate"]),
        draft_mean_len=float(timing["draft_mean_len"]),
        eval_line_short=after_pipe(str(timing["eval_line"])),
        draft_line_short=after_pipe(str(timing["draft_acceptance_line"])),
        driver_version=str(gpu_samples[0].get("driver_version", "610.88")),
    )


class VideoRenderer:
    def __init__(self, trace: TraceData, width: int, height: int):
        self.tr = trace
        self.w = width
        self.h = height
        self.k = width / 1080.0  # native scale factor (1.0 for 1080x1350, 0.6667 for 720x900)
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.total_dur = HOOK_END + trace.stream_dur + SETTLE_DUR + END_DUR

        # Pre-check digit advances for non-wobbling hero counter
        f_num = self.font("display", 156)
        adv = [self._text_w(d, f_num) for d in "0123456789"]
        self.digit_cell_w = max(adv) + self.s(2)
        self.dot_cell_w = self._text_w(".", f_num) + self.s(2)

        # Precompute line-scroll transition timestamps so scrolling eases smoothly over 80ms
        self.line_add_times: list[float] = [0.0]
        cur_lines = 1
        buf = ""
        for t, txt in trace.chunks:
            buf += txt
            n_lines = buf.count("\n") + 1
            while cur_lines < n_lines:
                cur_lines += 1
                self.line_add_times.append(t)

        # Pre-render static hook, static stream shell, and static end card
        self.hook_base = self._build_hook_frame()
        self.stream_base = self._build_stream_base()
        self.end_frame = self._build_end_card()

    def s(self, v: float) -> int:
        return int(round(v * self.k))

    def font(self, style: str, size: int) -> ImageFont.FreeTypeFont:
        px = max(10, int(round(size * self.k)))
        key = (style, px)
        if key not in self._font_cache:
            # Load at 1x native resolution (since video renders natively at output res)
            for fname in gvc.FONT_FILES[style]:
                for root in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")):
                    if (root / fname).is_file():
                        self._font_cache[key] = ImageFont.truetype(str(root / fname), px)
                        break
                if key in self._font_cache:
                    break
        return self._font_cache[key]

    def _text_w(self, txt: str, fnt: ImageFont.FreeTypeFont) -> int:
        l, t, r, b = fnt.getbbox(txt)
        return r - l

    def draw_text(
        self, draw: ImageDraw.ImageDraw, txt: str, x: float, cy: float,
        style: str, size: int, color: str, align: str = "left",
    ) -> float:
        fnt = self.font(style, size)
        l, t, r, b = draw.textbbox((0, 0), txt, font=fnt)
        tw, th = r - l, b - t
        sx = self.s(x)
        if align == "right":
            sx -= tw
        elif align == "center":
            sx -= tw // 2
        sy = self.s(cy) - th // 2
        draw.text((sx - l, sy - t), txt, fill=color, font=fnt)
        return (sx + tw) / self.k

    def draw_logo(self, draw: ImageDraw.ImageDraw, x: float, y: float, sc: float = 1.0) -> None:
        h = 12 * sc
        gap = 5 * sc
        rad = max(2, int(round(3 * sc)))
        for idx, (wb, col) in enumerate(((56, MINT), (44, SLATE_LT), (32, SLATE_DIM))):
            y0 = y + idx * (h + gap)
            draw.rounded_rectangle(
                (self.s(x), self.s(y0), self.s(x + wb * sc), self.s(y0 + h)),
                radius=self.s(rad), fill=col,
            )

    def draw_pill(self, draw: ImageDraw.ImageDraw, txt: str, right_x: float, cy: float, size: int = 24, color: str = MINT) -> None:
        fnt = self.font("mono", size)
        l, t, r, b = draw.textbbox((0, 0), txt, font=fnt)
        tw, th = r - l, b - t
        px, py = self.s(16), self.s(9)
        x1 = self.s(right_x)
        x0 = x1 - tw - 2 * px
        y0 = self.s(cy) - th // 2 - py
        y1 = y0 + th + 2 * py
        draw.rounded_rectangle((x0, y0, x1, y1), radius=(y1 - y0) // 2, fill=PILL_BG, outline=color, width=max(1, self.s(2)))
        draw.text((x0 + px - l, y0 + py - t), txt, fill=color, font=fnt)

    def draw_mini_memory_map(self, img: Image.Image, draw: ImageDraw.ImageDraw, left: float, top: float, max_w: float, bar_h: float = 52.0, gap: float = 18.0) -> float:
        scale = max_w / TARGET_GIB
        rad = max(5, int(round(bar_h * 0.22)))
        # Row 1: 49.72 GiB
        y1 = top
        draw.rounded_rectangle((self.s(left), self.s(y1), self.s(left + max_w), self.s(y1 + bar_h)), radius=self.s(rad), fill=MINT)
        self.draw_text(draw, f"NemoChonk-95B  ·  {TARGET_GIB:.2f} GiB  (Q8_0-MXFP4)", left + 18, y1 + bar_h / 2, "bold", 26, BG)

        # Row 2: 44.62 GiB RAM experts
        y2 = y1 + bar_h + gap
        w2 = EXPERTS_GIB * scale
        draw.rounded_rectangle((self.s(left), self.s(y2), self.s(left + w2), self.s(y2 + bar_h)), radius=self.s(rad), fill=SLATE_LT)
        self.draw_text(draw, f"HOST RAM  ·  {EXPERTS_GIB:.2f} GiB cold experts", left + 18, y2 + bar_h / 2, "bold", 25, BG)

        # Row 3: 24.0 GiB RTX 3090 with exact inner segments
        y3 = y2 + bar_h + gap
        w3 = VRAM_TOTAL_GIB * scale
        bw_v = max(1, self.s(w3))
        bh_v = max(1, self.s(bar_h))
        vram_layer = Image.new("RGB", (bw_v, bh_v), SURFACE)
        vd = ImageDraw.Draw(vram_layer)
        t_end = self.s(TRUNK_GIB * scale)
        c_end = t_end + self.s(CACHE_GIB * scale)
        r_end = c_end + self.s(RUNTIME_GIB * scale)
        vd.rectangle((0, 0, t_end, bh_v), fill=MINT)
        cp = Image.new("RGB", (max(1, c_end - t_end - self.s(2)), bh_v), "#103929")
        cd = ImageDraw.Draw(cp)
        for off in range(-bh_v, cp.width, max(4, self.s(12))):
            cd.line((off, bh_v, off + bh_v, 0), fill=MINT, width=max(1, self.s(3)))
        vram_layer.paste(cp, (t_end + self.s(2), 0))
        vd.rectangle((c_end + self.s(2), 0, r_end, bh_v), fill=SLATE_DIM)
        mask = Image.new("L", (bw_v, bh_v), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw_v - 1, bh_v - 1), radius=self.s(rad), fill=255)
        img.paste(vram_layer, (self.s(left), self.s(y3)), mask)
        draw.rounded_rectangle((self.s(left), self.s(y3), self.s(left + w3), self.s(y3 + bar_h)), radius=self.s(rad), outline=MINT, width=max(1, self.s(3)))
        self.draw_text(draw, "RTX 3090 · 24 GB", left + w3 + 20, y3 + bar_h * 0.24, "bold", 26, INK)
        self.draw_text(draw, "12.2 GiB dynamic expert cache", left + w3 + 20, y3 + bar_h * 0.78, "body", 20, MUTED)
        return y3 + bar_h

    def _build_hook_frame(self) -> Image.Image:
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)
        m = 60.0
        r = 1080.0 - m

        # Header
        self.draw_logo(d, m, 56, sc=1.0)
        self.draw_text(d, "chonk.cpp", m + 72, 79, "mono", 40, INK)
        self.draw_pill(d, "1.0x REAL-TIME", r, 79, size=24)
        d.line([(self.s(m), self.s(118)), (self.s(r), self.s(118))], fill=RULE, width=max(1, self.s(2)))

        # Huge autoplay thumbnail hook
        self.draw_text(d, "95B", m, 248, "display", 196, MINT)
        self.draw_text(d, "on one 24 GB GPU", m, 384, "display", 78, INK)
        self.draw_text(d, "Drop-in sparse MoE engine for llama.cpp", m, 456, "body", 32, MUTED)

        # Data-scaled 3-bar memory map
        after_map = self.draw_mini_memory_map(img, d, m, 514, r - m, bar_h=56.0, gap=20.0)

        # Verbatim drop-in llama-server launch chrome
        cmd_y = after_map + 46
        d.rounded_rectangle((self.s(m), self.s(cmd_y), self.s(r), self.s(cmd_y + 132)), radius=self.s(14), fill=SURFACE, outline=OUTLINE, width=max(1, self.s(2)))
        self.draw_text(d, "SELECTED LAUNCH FLAGS  (DROP-IN LLAMA.CPP)", m + 22, cmd_y + 28, "mono", 20, MUTED)
        self.draw_text(d, "$ llama-server -m NemoChonk-95B-Q8_0-MXFP4.gguf -cmoe", m + 22, cmd_y + 68, "mono", 23, MINT)
        self.draw_text(d, "  --moe-cache-mib 12447 --spec-type draft-mtp --spec-draft-n-max 2 ...", m + 22, cmd_y + 102, "mono", 21, INK)

        # Honesty pill
        pill_y = cmd_y + 178
        self.draw_pill(d, f"1.0x REAL-TIME TRACE · PREFILL NOT SHOWN ({self.tr.prompt_eval_ms/1000:.2f}s / {self.tr.prompt_tokens:,} tok)", r, pill_y, size=20, color=SLATE_LT)

        # Footer
        d.line([(self.s(m), self.s(1262)), (self.s(r), self.s(1262))], fill=RULE, width=max(1, self.s(2)))
        self.draw_text(d, "Historical v1 RTX 3090 capture · 768 tokens", m, 1296, "body", 24, MUTED)
        self.draw_text(d, "github.com/V3sr/chonk.cpp", r, 1296, "mono", 24, MINT, align="right")
        return img

    def _build_stream_base(self) -> Image.Image:
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)
        m = 60.0
        r = 1080.0 - m

        # Header
        self.draw_logo(d, m, 46, sc=0.92)
        self.draw_text(d, "chonk.cpp", m + 66, 67, "mono", 38, INK)
        self.draw_pill(d, "1.0x REAL-TIME", r, 67, size=24)
        d.line([(self.s(m), self.s(104)), (self.s(r), self.s(104))], fill=RULE, width=max(1, self.s(2)))

        # Decode-step tape frame (y: 386..522)
        tape_l, tape_r = m, r
        tape_top, tape_bot = 392.0, 488.0
        d.rounded_rectangle((self.s(tape_l), self.s(tape_top), self.s(tape_r), self.s(tape_bot)), radius=self.s(12), fill=SURFACE, outline=OUTLINE, width=max(1, self.s(2)))
        # Axis ticks at 0, 2, 4, 6, 7.6s
        for sec in (0, 2, 4, 6):
            tx = tape_l + 14 + (tape_r - tape_l - 28) * (sec / self.tr.stream_dur)
            d.line([(self.s(tx), self.s(tape_bot)), (self.s(tx), self.s(tape_bot + 7))], fill=AXIS, width=max(1, self.s(2)))
            self.draw_text(d, f"{sec}s", tx, tape_bot + 20, "mono", 19, SLATE_DIM, align="center")
        self.draw_text(d, "each column = 1 recorded output burst · height = tokens (MTP-2, up to 3)", tape_l, 534, "mono", 20, MUTED)

        # Terminal window chrome (y: 558..1056)
        term_t, term_b = 558.0, 1056.0
        d.rounded_rectangle((self.s(m), self.s(term_t), self.s(r), self.s(term_b)), radius=self.s(18), fill=SURFACE, outline=OUTLINE, width=max(1, self.s(2)))
        d.line([(self.s(m), self.s(term_t + 50)), (self.s(r), self.s(term_t + 50))], fill=OUTLINE, width=max(1, self.s(2)))
        # Three tier-colored window dots (mint, light slate, dim slate)
        for idx, col in enumerate((MINT, SLATE_LT, SLATE_DIM)):
            cx = m + 26 + idx * 24
            cy = term_t + 25
            d.ellipse((self.s(cx - 6), self.s(cy - 6), self.s(cx + 6), self.s(cy + 6)), fill=col)
        self.draw_text(d, "client  ·  SSE stream from llama-server :8089", m + 106, term_t + 25, "mono", 22, MUTED)

        # Telemetry container (y: 1080..1244)
        tel_t, tel_b = 1080.0, 1244.0
        d.rounded_rectangle((self.s(m), self.s(tel_t), self.s(r), self.s(tel_b)), radius=self.s(14), fill=SURFACE, outline=OUTLINE, width=max(1, self.s(2)))

        # Static right PCIe + Host RAM chip inside telemetry panel
        chip_l, chip_r = 766.0, r - 20.0
        d.line([(self.s(chip_l - 42), self.s(tel_t + 106)), (self.s(chip_l), self.s(tel_t + 106))], fill=SLATE_LT, width=max(1, self.s(2)))
        self.draw_text(d, "PCIe", chip_l - 21, tel_t + 88, "mono", 17, MUTED, align="center")
        d.rounded_rectangle((self.s(chip_l), self.s(tel_t + 72), self.s(chip_r), self.s(tel_t + 140)), radius=self.s(10), fill="#0B161B", outline=SLATE_DIM, width=max(1, self.s(2)))
        self.draw_text(d, "HOST RAM", (chip_l + chip_r) / 2, tel_t + 94, "mono", 19, SLATE_LT, align="center")
        self.draw_text(d, "44.6 GiB experts", (chip_l + chip_r) / 2, tel_t + 122, "body", 19, MUTED, align="center")

        # Footer
        d.line([(self.s(m), self.s(1268)), (self.s(r), self.s(1268))], fill=RULE, width=max(1, self.s(2)))
        self.draw_text(d, f"RTX 3090 24 GB · Win11 · driver {self.tr.driver_version} · historical v1", m, 1298, "mono", 20, MUTED)
        self.draw_text(d, "github.com/V3sr/chonk.cpp", r, 1298, "mono", 22, MINT, align="right")
        return img

    def _build_end_card(self) -> Image.Image:
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)
        m = 60.0
        r = 1080.0 - m

        # Header
        self.draw_logo(d, m, 56, sc=1.0)
        self.draw_text(d, "chonk.cpp", m + 72, 79, "mono", 40, INK)
        self.draw_pill(d, "1.0x REAL-TIME · VERIFIED", r, 79, size=22)
        d.line([(self.s(m), self.s(118)), (self.s(r), self.s(118))], fill=RULE, width=max(1, self.s(2)))

        # Hero result (100.78 tok/s; NEVER mixing 108.2 into the v1 video!)
        x_after = self.draw_text(d, f"{self.tr.eval_tps:.2f}", m, 244, "display", 172, MINT)
        self.draw_text(d, "tok/s", x_after + 18, 282, "bold", 56, MINT)
        self.draw_text(d, f"llama.cpp eval  ·  {len(self.tr.chunks)} tokens in {self.tr.eval_ms / 1000:.2f} s  ·  0 graph reallocs", m, 366, "body", 30, INK)

        # MTP-2 acceptance summary
        self.draw_text(
            d,
            f"MTP-2 accepted {self.tr.draft_rate * 100:.1f}% ({self.tr.draft_accepted}/{self.tr.draft_generated})",
            m, 434, "bold", 34, MINT,
        )
        self.draw_text(
            d,
            f"{len(self.tr.chunks)/len(self.tr.bursts):.2f} tok/step across {len(self.tr.bursts)} bursts  ·  {self.tr.draft_mean_len:.2f} llama.cpp mean len",
            m, 476, "mono", 22, MUTED,
        )

        # Completed decode-step fingerprint tape!
        tape_t, tape_b = 516.0, 608.0
        d.rounded_rectangle((self.s(m), self.s(tape_t), self.s(r), self.s(tape_b)), radius=self.s(12), fill=SURFACE, outline=OUTLINE, width=max(1, self.s(2)))
        self._draw_burst_tape(d, self.tr.stream_dur + 1.0, m, r, tape_t, tape_b)

        # Verbatim stderr log lines box
        log_t, log_b = 636.0, 772.0
        d.rounded_rectangle((self.s(m), self.s(log_t), self.s(r), self.s(log_b)), radius=self.s(14), fill=SURFACE, outline=OUTLINE, width=max(1, self.s(2)))
        self.draw_text(d, "LLAMA-SERVER TIMING EXCERPT", m + 22, log_t + 28, "mono", 19, MUTED)
        self.draw_text(d, self.tr.eval_line_short, m + 22, log_t + 68, "mono", 18, INK)
        self.draw_text(d, self.tr.draft_line_short, m + 22, log_t + 104, "mono", 18, MINT)

        # Memory map compact echo + Rebrand CTA
        self.draw_mini_memory_map(img, d, m, 804, r - m, bar_h=44.0, gap=14.0)

        d.line([(self.s(m), self.s(1024)), (self.s(r), self.s(1024))], fill=RULE, width=max(1, self.s(2)))
        self.draw_logo(d, m, 1064, sc=1.15)
        self.draw_text(d, "chonk.cpp", m + 82, 1090, "mono", 52, INK)
        self.draw_text(d, "The drop-in sparse MoE engine for llama.cpp", m, 1158, "body", 32, MUTED)
        self.draw_text(d, "github.com/V3sr/chonk.cpp", m, 1236, "mono", 44, MINT)
        self.draw_text(d, "Historical v1 RTX 3090 live trace (prefill 10.21s / 4,123 tok cut)", m, 1298, "mono", 20, MUTED)
        return img

    def _draw_fixed_speed(self, draw: ImageDraw.ImageDraw, text_val: str, x: float, cy: float) -> float:
        fnt = self.font("display", 156)
        cur_x = self.s(x)
        # Measure consistent vertical center using "0"
        _, t0, _, b0 = draw.textbbox((0, 0), "0", font=fnt)
        th0 = b0 - t0
        sy = self.s(cy) - th0 // 2
        for ch in text_val:
            cell = self.dot_cell_w if ch == "." else self.digit_cell_w
            l, t, r, b = draw.textbbox((0, 0), ch, font=fnt)
            cw = r - l
            ox = cur_x + (cell - cw) // 2 - l
            draw.text((ox, sy - t0), ch, fill=MINT, font=fnt)
            cur_x += cell
        return cur_x / self.k

    def _draw_burst_tape(self, draw: ImageDraw.ImageDraw, trace_t: float, tape_l: float, tape_r: float, tape_top: float, tape_bot: float) -> None:
        inner_l = tape_l + 14.0
        inner_w = (tape_r - tape_l) - 28.0
        blk_h = 18.0
        blk_gap = 5.0
        blk_w = 3.0
        base_y = tape_bot - 14.0
        for b in self.tr.bursts:
            if b.t > trace_t:
                break
            bx = inner_l + inner_w * (b.t / self.tr.stream_dur)
            col = MINT_FLASH if (trace_t - b.t) < 0.10 else MINT
            for k in range(b.count):
                by1 = base_y - k * (blk_h + blk_gap)
                by0 = by1 - blk_h
                draw.rounded_rectangle(
                    (self.s(bx), self.s(by0), self.s(bx + blk_w), self.s(by1)),
                    radius=max(1, self.s(1.5)), fill=col,
                )

    def _draw_syntax_line(self, draw: ImageDraw.ImageDraw, line: str, x0: float, y: float, max_x: float) -> float:
        fnt = self.font("mono", 25)
        cur_x = self.s(x0)
        limit_x = self.s(max_x)
        pos = 0
        for m in TOKEN_RX.finditer(line):
            if m.start() > pos:
                gap_txt = line[pos:m.start()]
                cur_x += self._text_w(gap_txt, fnt)
            tok = m.group(0)
            if tok.startswith("#"):
                col = SLATE_LT
            elif tok[0] in ("'", '"'):
                col = MINT_FLASH
            elif tok[0].isdigit():
                col = MUTED
            elif tok in PY_KEYWORDS:
                col = MINT
            elif not tok[0].isalnum() and tok[0] != "_":
                col = SLATE_LT
            else:
                col = INK
            if cur_x < limit_x:
                draw.text((cur_x, self.s(y)), tok, fill=col, font=fnt)
            cur_x += self._text_w(tok, fnt)
            pos = m.end()
        if pos < len(line):
            cur_x += self._text_w(line[pos:], fnt)
        return min(cur_x, limit_x) / self.k

    def _render_stream_frame(self, trace_t: float, show_blink_cursor: bool = False) -> Image.Image:
        img = self.stream_base.copy()
        d = ImageDraw.Draw(img)
        m = 60.0
        r = 1080.0 - m

        # Count emitted chunks at trace_t
        idx = bisect.bisect_right(self.tr.chunk_times, trace_t)
        emitted_n = idx
        t_quant = math.floor(min(trace_t, self.tr.stream_dur) * 10.0) / 10.0

        # 1. Fixed-width hero running average (n-1)/t (matches llama.cpp eval_tps = 100.78!)
        if trace_t >= self.tr.stream_dur:
            speed_str = f"{self.tr.eval_tps:.2f}"
        elif trace_t < 0.50 or emitted_n < 2:
            speed_str = "--.-"
        else:
            t_last = self.tr.chunk_times[emitted_n - 1]
            spd = (emitted_n - 1) / max(0.05, t_last)
            speed_str = f"{spd:5.1f}".strip()

        x_end = self._draw_fixed_speed(d, speed_str, m, 224)
        self.draw_text(d, "tok/s", x_end + 18, 258, "bold", 54, MINT)
        self.draw_text(
            d,
            f"{emitted_n:3d} / {len(self.tr.chunks)} tokens   ·   {min(trace_t, self.tr.stream_dur):4.2f} s",
            m, 336, "mono", 29, INK,
        )

        # 2. Live MTP-2 Decode-Step Tape
        self._draw_burst_tape(d, trace_t, m, r, 392.0, 488.0)

        # 3. Live Syntax-Highlighted Terminal Window (smooth 80ms line scroll!)
        text_so_far = "".join(txt for _, txt in self.tr.chunks[:emitted_n])
        lines = text_so_far.split("\n") if text_so_far else [""]
        visible_rows = 11
        line_h = 37.0
        total_lines = len(lines)
        target_scroll = max(0, total_lines - visible_rows)
        # Smooth 80ms scroll ease from previous line count
        smooth_scroll = float(target_scroll)
        if target_scroll > 0 and total_lines - 1 < len(self.line_add_times):
            dt_line = trace_t - self.line_add_times[total_lines - 1]
            if 0.0 <= dt_line < 0.08:
                u = dt_line / 0.08
                ease = 1.0 - (1.0 - u) ** 3
                smooth_scroll = (target_scroll - 1) + ease

        first_vis = max(0, int(math.floor(smooth_scroll)))
        frac_off = (smooth_scroll - first_vis) * line_h

        # Render terminal code into clipped inner region so scrolling never bleeds outside chrome
        term_inner_t = 618.0
        term_inner_b = 1042.0
        code_img = Image.new("RGB", (self.s(r - m - 24), self.s(term_inner_b - term_inner_t)), SURFACE)
        cd = ImageDraw.Draw(code_img)
        gutter_w = 54.0
        max_code_x = (r - m - 24) - 18.0
        cursor_xy = (gutter_w + 10.0, 4.0)
        for row_i in range(visible_rows + 2):
            li = first_vis + row_i
            if li >= total_lines:
                break
            ry = 4.0 + row_i * line_h - frac_off
            if ry < -line_h or ry > (term_inner_b - term_inner_t):
                continue
            self.draw_text(cd, f"{li + 1:2d}", gutter_w - 8, ry + 13, "mono", 20, SLATE_DIM, align="right")
            end_x = self._draw_syntax_line(cd, lines[li][:64], gutter_w + 10, ry, max_code_x)
            if li == total_lines - 1:
                cursor_xy = (min(end_x + 2, max_code_x - 14), ry + 2)
        if not show_blink_cursor or int(trace_t * 2) % 2 == 0:
            cx, cy = cursor_xy
            cd.rectangle((self.s(cx), self.s(cy), self.s(cx + 13), self.s(cy + 26)), fill=MINT)
        img.paste(code_img, (self.s(m + 12), self.s(term_inner_t)))

        # 4. Synchronized held nvidia-smi telemetry strip (NEVER interpolated!)
        g_idx = max(0, bisect.bisect_right(self.tr.gpu_times, min(trace_t, self.tr.stream_dur)) - 1)
        gs = self.tr.gpu_samples[g_idx]
        util = int(round(float(gs["util_gpu_pct"])))
        watts = int(round(float(gs["power_draw_w"])))
        temp = int(round(float(gs["temp_c"])))
        vram_mib = float(gs["memory_used_mib"])
        vram_gib = vram_mib / 1024.0

        tel_t = 1080.0
        self.draw_text(d, f"GPU {util}%", m + 24, tel_t + 36, "bold", 34, MINT)
        self.draw_text(d, f"{watts} W", m + 224, tel_t + 36, "bold", 32, INK)
        self.draw_text(d, f"{temp}°C", m + 362, tel_t + 36, "bold", 32, INK)
        self.draw_text(d, f"VRAM {vram_gib:.1f} / 24.0 GiB", r - 22, tel_t + 36, "mono", 25, INK, align="right")

        # Flat VRAM bar (shows actual measured used = 22.4 GiB flat for all 768 tokens)
        vb_l, vb_r = m + 24.0, 720.0
        vb_t, vb_b = tel_t + 78.0, tel_t + 114.0
        vb_w = vb_r - vb_l
        sc_v = vb_w / 24.0
        d.rounded_rectangle((self.s(vb_l), self.s(vb_t), self.s(vb_r), self.s(vb_b)), radius=self.s(8), fill="#0B161B", outline=AXIS, width=max(1, self.s(2)))
        t_w = TRUNK_GIB * sc_v
        c_w = CACHE_GIB * sc_v
        u_w = max(0.0, vram_gib - TRUNK_GIB - CACHE_GIB) * sc_v
        d.rectangle((self.s(vb_l + 2), self.s(vb_t + 2), self.s(vb_l + t_w), self.s(vb_b - 2)), fill=MINT)
        d.rectangle((self.s(vb_l + t_w + 2), self.s(vb_t + 2), self.s(vb_l + t_w + c_w), self.s(vb_b - 2)), fill="#1A6E4E")
        d.rectangle((self.s(vb_l + t_w + c_w + 2), self.s(vb_t + 2), self.s(vb_l + t_w + c_w + u_w), self.s(vb_b - 2)), fill=SLATE_DIM)
        self.draw_text(d, "12.2 GiB hot expert cache · VRAM held near 21.9 GiB during decode", vb_l, tel_t + 138, "body", 20, MUTED)
        return img

    def render_at(self, wall_t: float, *, hard_cut: bool = False) -> Image.Image:
        stream_end = HOOK_END + self.tr.stream_dur
        settle_end = stream_end + SETTLE_DUR
        if wall_t < HOOK_END - 0.18:
            return self.hook_base
        if wall_t < HOOK_END:
            if hard_cut:
                return self.hook_base
            alpha = (wall_t - (HOOK_END - 0.18)) / 0.18
            return Image.blend(self.hook_base, self._render_stream_frame(0.0), alpha)
        if wall_t < stream_end:
            return self._render_stream_frame(wall_t - HOOK_END)
        if wall_t < settle_end - 0.20:
            return self._render_stream_frame(self.tr.stream_dur, show_blink_cursor=True)
        if wall_t < settle_end:
            if hard_cut:
                return self.end_frame
            alpha = (wall_t - (settle_end - 0.20)) / 0.20
            return Image.blend(self._render_stream_frame(self.tr.stream_dur, show_blink_cursor=True), self.end_frame, alpha)
        return self.end_frame


def encode_mp4(renderer: VideoRenderer, out_mp4: Path, fps: int = 60) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(renderer.total_dur * fps))
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{renderer.w}x{renderer.h}",
        "-r", str(fps), "-i", "-",
        "-an",
        "-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-tune", "animation",
        "-crf", "17", "-g", "120", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fi in range(n_frames):
            frame = renderer.render_at(fi / fps, hard_cut=False)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg MP4 encode failed ({rc}): {stderr[-600:]}")
    finally:
        if proc.poll() is None:
            proc.kill()


def encode_gif(renderer: VideoRenderer, out_gif: Path, fps: int = 15) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH")
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(renderer.total_dur * fps))
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{renderer.w}x{renderer.h}",
        "-r", str(fps), "-i", "-",
        "-vf", "split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=full[p];[s1][p]paletteuse=dither=none:diff_mode=rectangle",
        str(out_gif),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fi in range(n_frames):
            frame = renderer.render_at(fi / fps, hard_cut=True)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg GIF encode failed ({rc}): {stderr[-600:]}")
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=repo / "docs" / "traces" / "demo_capture_trace.json")
    parser.add_argument("--out-dir", type=Path, default=repo / "docs" / "visuals_v2")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional dir to save Frame 0, mid-stream, and end-card PNGs for visual inspection.")
    args = parser.parse_args()

    tr = load_and_verify_trace(args.trace)
    print(f"TRACE_VERIFIED: {len(tr.chunks)} chunks, {len(tr.bursts)} bursts (mean {len(tr.chunks)/len(tr.bursts):.2f}), eval={tr.eval_tps:.2f} tok/s")

    mp4_renderer = VideoRenderer(tr, 1080, 1350)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        mp4_renderer.render_at(0.0).save(args.preview_dir / "preview_00_hook.png")
        mp4_renderer.render_at(5.5).save(args.preview_dir / "preview_01_stream.png")
        mp4_renderer.render_at(11.0).save(args.preview_dir / "preview_02_endcard.png")
        print(f"PREVIEWS_WRITTEN: {args.preview_dir}")

    out_mp4 = args.out_dir / "chonk_3090_realtime_trace.mp4"
    encode_mp4(mp4_renderer, out_mp4, fps=60)
    print(f"MP4_WRITTEN: {out_mp4} ({out_mp4.stat().st_size / 1024**2:.2f} MB, {mp4_renderer.total_dur:.2f}s @ 60fps)")

    gif_renderer = VideoRenderer(tr, 720, 900)
    out_gif = args.out_dir / "chonk_3090_realtime_trace.gif"
    encode_gif(gif_renderer, out_gif, fps=15)
    print(f"GIF_WRITTEN: {out_gif} ({out_gif.stat().st_size / 1024**2:.2f} MB, {gif_renderer.total_dur:.2f}s @ 15fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
