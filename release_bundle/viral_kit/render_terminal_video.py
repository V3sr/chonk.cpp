"""Render the captured decode on CPU. No model, server or GPU tools required."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 60
LEFT, RIGHT, SPLIT = 72, 1848, 733
# Same surface, ink, type and logo geometry as generate_viral_cards.py.
BG, RULE, WHITE = "#0a0e15", "#303d4f", "#f6f9fd"
BODY, MUTED, GREEN = "#c3cedf", "#8598b2", "#3ddc97"
FACES = {"black": "seguibl", "bold": "segoeuib", "body": "seguisb",
         "mono": "consolab", "code": "consola"}
ROOT = Path(__file__).resolve().parent
STEM = "nemochonk_3090_108tps_demo"


@lru_cache(None)
def font(face, size):
    return ImageFont.truetype(f"C:/Windows/Fonts/{FACES[face]}.ttf", size)


class Canvas:
    """Check actual ink bounds, including the longest changing readouts."""

    def __init__(self, image):
        self.image = image
        self.draw = ImageDraw.Draw(image)
        self.boxes = []

    def label(self, x, y, value, size, face="bold", color=WHITE, *, right=False):
        if not value.isascii():
            raise ValueError(f"Non-ASCII label: {value!r}")
        f = font(face, size)
        l, t, r, b = f.getbbox(value)
        x0 = x - (r-l) if right else x
        y0 = y - (b-t)//2
        x1, y1 = x0 + r-l, y0 + b-t
        if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
            raise ValueError(f"Clipped label: {value}")
        for a, b, c, d, other in self.boxes:
            if a < x1 and c > x0 and b < y1 and d > y0:
                raise ValueError(f"Overlap: {value!r} and {other!r}")
        self.boxes.append((x0, y0, x1, y1, value))
        self.draw.text((x0-l, y0-t), value, font=f, fill=color)
        return x1

    def rule(self, y):
        self.draw.line((LEFT, y, RIGHT, y), RULE, 2)


def backdrop(gpu):
    img = Image.new("RGB", (W, H), BG)
    halo = Image.radial_gradient("L").point(lambda v: int(28*(1-v/255)**2))
    img.paste(GREEN, (-729, -453, 1547, 1032), halo.resize((2276, 1485)))
    mark = Image.new("L", (472, 224))
    pen = ImageDraw.Draw(mark)
    for x in (0, 36, 72):
        pen.polygon([(4*(x+dx), 4*y) for dx, y in
                     [(0, 56), (21, 0), (46, 0), (25, 56)]], 255)
    img.paste(GREEN, (LEFT, 42, LEFT+80, 80), mark.resize((80, 38), Image.Resampling.LANCZOS))
    p = Canvas(img)
    p.label(168, 61, "chonk.cpp", 52, "mono")
    name = gpu["name"].removeprefix("NVIDIA GeForce ")
    capacity = gpu["memory_total_mib"]/1024
    p.label(458, 61, f"NemoChonk Nano 95B  /  One {name} ({capacity:g} GB)", 37, "body", BODY)
    p.draw.rounded_rectangle((1310, 31, RIGHT, 91), 12, "#0e211e", "#215343", 2)
    p.label(1325, 61, "1.0x REAL-TIME  |  LIVE TRACE REPLAY", 25, "mono", GREEN)
    p.rule(120)
    p.rule(SPLIT)
    return img


def intro(p, timing, prompt, gpu):
    name = gpu["name"].removeprefix("NVIDIA GeForce ")
    end = p.label(62, 278, "95B", 202, "black", GREEN)
    p.label(end+36, 292, f"on one {name}", 153, "black")
    p.label(LEFT, 459, f"{timing['prompt_tokens']:,} input tokens   /   "
            f"{timing['eval_tokens']} output tokens   /   Host RAM offload", 60, "body", BODY)
    p.rule(543)
    p.label(LEFT, 600, "PYTHON  /  PROMPT", 31, "mono", GREEN)
    task = prompt.split("] ", 1)[1]
    p.label(LEFT, 664, task, 28, "mono", WHITE)


def result(p, timing, depth, peak, shift):
    p.label(LEFT, 191+shift, "Average decode", 52, "bold", BODY)
    end = p.label(60, 350+shift, f"{timing['eval_tps']:.2f}", 219, "black", GREEN)
    p.label(end+22, 397+shift, "tok/s", 88, "bold", GREEN)
    p.label(LEFT, 511+shift, f"{timing['eval_tokens']} tokens in {timing['eval_ms']/1000:.2f}s", 67)
    p.label(RIGHT, 213+shift, f"{peak:.2f} tok/s", 90, "bold", right=True)
    p.label(RIGHT, 304+shift, "Peak 3s (llama.cpp)", 49, "body", BODY, right=True)
    p.label(RIGHT, 424+shift, f"MTP-{depth} accept {timing['draft_acceptance_rate']:.1%}",
            68, "bold", right=True)
    p.label(RIGHT, 511+shift, f"Mean length {timing['draft_mean_len']:.2f}", 49, "body", BODY, right=True)
    p.rule(580+shift)
    p.label(LEFT, 655+shift, "llama.cpp", 36, "mono", GREEN)
    for i, key in enumerate(("eval_line", "draft_acceptance_line")):
        # Preserve internal alignment and precision from llama.cpp stderr.
        p.label(282, 632+46*i+shift, timing[key].split("|")[-1].strip(), 31, "mono", BODY)


def telemetry(p, live, poll):
    """Live callouts follow every recorded sample. The command row polls at 1 Hz."""
    p.label(LEFT, 801, live["name"], 65)
    used, total = live["memory_used_mib"], live["memory_total_mib"]
    p.label(RIGHT, 801, f"VRAM   {used:,.0f} / {total:,.0f} MiB", 55, "bold", WHITE, right=True)
    bar_start = 1117
    p.draw.rectangle((bar_start, 848, RIGHT, 857), RULE)
    p.draw.rectangle((bar_start, 848, bar_start-1+round((RIGHT-bar_start+1)*used/total), 857), GREEN)
    p.label(LEFT, 924, f"GPU {live['util_gpu_pct']:.0f}%", 73, "bold", GREEN)
    p.label(535, 924, f"{live['power_draw_w']:.0f}W / {live['power_limit_w']:.0f}W", 66)
    p.label(1173, 924, f"{live['temp_c']:.0f}C", 66)
    p.label(RIGHT, 924, f"{live['clocks_sm_mhz']:.0f} MHz", 66, right=True)
    p.rule(984)
    p.label(LEFT, 1028, "$ nvidia-smi -l 1", 34, "mono", GREEN)
    p.label(RIGHT, 1028, f"Driver {poll['driver_version']}   /   {poll['pstate']}   /   "
            f"Fan {poll['fan_speed_pct']:.0f}%   /   Sample t={poll['t_sec']:.4f}s", 32, "mono", BODY, right=True)


# Pre-colour the recorded source once. Reveal only the received prefix of each line.
SYNTAX = re.compile(r'("[^"]*"|@[a-z]+|\b(?:class|def|return|if|else|while|for|in|not|'
                    r'raise|from|import|or|is|lambda)\b|\b(?:int|str|float|list|dict|tuple|'
                    r'bool|None|True|False|self|\d+)\b)')
CODE_SIZE, LEADING, ROWS = 36, 44, 10


def code_line(line):
    f = font("code", CODE_SIZE)
    cell = f.getlength("M")
    width = round(len(line)*cell)
    if width+160+24 > RIGHT:
        raise ValueError(f"Code line too wide: {line}")
    strip = Image.new("L", (width+2, LEADING))
    ink = Image.new("RGB", strip.size, WHITE)
    mask = ImageDraw.Draw(strip)
    colors = ImageDraw.Draw(ink)
    mask.text((0, 33), line, font=f, fill=255, anchor="ls")
    for match in SYNTAX.finditer(line):
        word = match[0]
        if word.startswith('"'):
            color = "#f1d29d"
        elif word in ("self", "str", "float", "int", "tuple", "list", "dict", "None", "True", "False") or word.isdigit():
            color = "#a7cafa"
        else:
            color = GREEN
        colors.rectangle((round(match.start()*cell), 0, round(match.end()*cell)-1, LEADING), color)
    return ink, strip


def stream(p, lines, prefix, n, elapsed, rate):
    p.label(LEFT, 191, "Python", 52)
    p.label(716, 191, "1 token" if n == 1 else f"{n} tokens", 51, "mono", WHITE, right=True)
    p.label(1060, 191, f"{elapsed:.2f} s", 51, "mono", WHITE, right=True)
    window = "Rolling 3s" if elapsed >= 3 else "Warmup"
    p.label(1150, 191, f"{window} SSE", 37, "body", BODY)
    p.label(RIGHT, 191, f"{rate} tok/s", 60, "mono", GREEN, right=True)
    p.rule(252)
    last = prefix.count("\n")
    start = max(0, last-ROWS+1)
    for i in range(start, last+1):
        y = 273+(i-start)*LEADING
        p.label(123, y+21, str(i+1), 27, "mono", MUTED, right=True)
        ink, mask = lines[i]
        if i == last:
            col = len(prefix.rsplit("\n", 1)[-1])
            width = round(col*font("code", CODE_SIZE).getlength("M"))
            if width:
                box = (0, 0, width, LEADING)
                p.image.paste(ink.crop(box), (160, y), mask.crop(box))
            p.draw.rectangle((163+width, y+5, 177+width, y+36), GREEN)
        else:
            p.image.paste(ink, (160, y), mask)


class Replay:
    def __init__(self, trace, intro_sec):
        self.intro = intro_sec
        self.duration = trace["stream_duration_sec"]
        self.timing = t = trace["llama_server_timing"]
        self.samples = trace["nvidia_smi_samples"]
        self.times = [s["stream_t_sec"] for s in self.samples]
        self.chunks = [c["t_sec"] for c in trace["chunks"]]
        self.text = trace["full_text"]
        args = trace["server_args"]
        self.depth = args[args.index("--spec-draft-n-max")+1]
        self.prompt = trace["prompt_display"]
        self.peak = max(float(v) for v in re.findall(r"tg_3s =\s*([\d.]+)", "\n".join(t["raw_lines"])))
        if not (trace["authentic_realtime_1x"] is True and self.chunks == sorted(self.chunks)
                and self.chunks[0] == 0 and self.chunks[-1] <= self.duration
                and self.times == sorted(self.times) and self.times[0] <= -intro_sec
                and len(self.chunks) == trace["n_chunks"] == t["eval_tokens"] == trace["sse_timings"]["predicted_n"]
                and self.text == "".join(c["text"] for c in trace["chunks"])
                and self.text.isascii() and "NemoChonk-Nano-95B-" in trace["model"]
                and "-cmoe" in args and args[args.index("--spec-type")+1] == "draft-mtp"
                and t["eval_line"] in t["raw_lines"] and t["draft_acceptance_line"] in t["raw_lines"]):
            raise ValueError("Inconsistent capture or unsupported scenario")
        self.ends = [0]
        for c in trace["chunks"]:
            self.ends.append(self.ends[-1]+len(c["text"]))
        self.lines = [code_line(line) for line in self.text.split("\n")]
        self.base = backdrop(self.samples[0])

    def state(self, seconds):
        # Round only binary subtraction noise, well below capture precision.
        ts = round(seconds-self.intro, 10)
        n = bisect_right(self.chunks, ts)
        elapsed = min(self.duration, max(0, ts))
        live = bisect_right(self.times, ts)-1
        poll = bisect_right(self.times, math.floor(seconds)-self.intro)-1
        if ts < 0:
            return "intro", live, poll, ()
        # Keep the last chunk (received just before stream end) visible before the summary.
        after = ts-self.duration
        if after >= 0.18:
            shift = round(18*max(0, 1-(after-0.18)/0.20)**3)
            return "result", live, poll, (shift,)
        # Sample the trailing 3s rate at 5 Hz. Use the available interval during warmup.
        edge = math.floor(elapsed*5)/5
        before = bisect_right(self.chunks, edge-3) if edge >= 3 else 0
        count = bisect_right(self.chunks, edge)-before
        rate = f"{count/min(edge, 3):.1f}" if edge >= 0.6 else "--"
        return "stream", live, poll, (n, elapsed, rate)

    def frame(self, state):
        scene, live, poll, params = state
        p = Canvas(self.base.copy())
        if scene == "intro":
            intro(p, self.timing, self.prompt, self.samples[live])
        elif scene == "stream":
            n, elapsed, rate = params
            stream(p, self.lines, self.text[:self.ends[n]], n, elapsed, rate)
        else:
            result(p, self.timing, self.depth, self.peak, *params)
        telemetry(p, self.samples[live], self.samples[poll])
        return p.image


def encode(replay, frames, output, *, gif_source=False, keyframes_dir=None):
    # The GIF clock is in centiseconds. Render directly at its actual presentation
    # times instead of rounding an MP4 frame into an earlier GIF time slot.
    rate = 15 if gif_source else FPS
    options = (["-vf", "scale=960:540:flags=lanczos", "-c:v", "ffv1", "-pix_fmt", "bgr0"]
               if gif_source else
               ["-c:v", "libx264", "-threads", "8", "-preset", "slow", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{W}x{H}", "-framerate", str(rate), "-i", "pipe:0", *options, str(output)]
    shots = {30: "start", 330: "mid", 750: "end"}
    previous = None
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(frames):
            ts = round(i/rate, 2) if gif_source else i/rate
            state = replay.state(ts)
            if state != previous:
                image = replay.frame(state)
                pixels = image.tobytes()
                previous = state
            if keyframes_dir and i in shots:
                keyframes_dir.mkdir(parents=True, exist_ok=True)
                image.save(keyframes_dir / f"frame_{shots[i]}.png")
            proc.stdin.write(pixels)
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, command)


def render_video(trace_path, mp4_path, gif_path, intro_sec=1.2, hold_sec=4.78, keyframes_dir=None):
    replay = Replay(json.loads(trace_path.read_text(encoding="utf-8")), intro_sec)
    if intro_sec < 0 or hold_sec < 0.4:
        raise ValueError("Invalid intro or hold")
    # End on a common frame boundary. Only the static hold is padded.
    gif_frames = math.ceil((intro_sec+replay.duration+hold_sec)*15)
    frames = 4*gif_frames
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        video, source, palette, gif = [work/name for name in
                                       ("demo.mp4", "source.mkv", "palette.png", "demo.gif")]
        encode(replay, frames, video, keyframes_dir=keyframes_dir)
        encode(replay, gif_frames, source, gif_source=True)
        cmd = ["ffmpeg", "-v", "error", "-y", "-hwaccel", "none", "-i", str(source)]
        subprocess.run([*cmd, "-vf", "palettegen=max_colors=192:stats_mode=full",
                        "-frames:v", "1", "-update", "1", str(palette)], check=True)
        delay = round(gif_frames*100/15)-round((gif_frames-1)*100/15)
        subprocess.run([*cmd, "-i", str(palette), "-lavfi",
                        "paletteuse=dither=none:diff_mode=rectangle", "-loop", "0",
                        "-final_delay", str(delay), str(gif)], check=True)
        mp4_size, gif_size = video.stat().st_size, gif.stat().st_size
        if mp4_size > 5_000_000 or gif_size >= 6_000_000:
            raise ValueError(f"Over budget: MP4 {mp4_size} bytes, GIF {gif_size} bytes")
        for file, target in ((video, mp4_path), (gif, gif_path)):
            target.write_bytes(file.read_bytes())
    return dict(total_duration_sec=frames/FPS, total_frames=frames, gif_frames=gif_frames,
                mp4_bytes=mp4_size, gif_bytes=gif_size, eval_tps=replay.timing["eval_tps"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=ROOT/"demo_capture_trace.json")
    parser.add_argument("--mp4", type=Path, default=ROOT/(STEM+".mp4"))
    parser.add_argument("--gif", type=Path, default=ROOT/(STEM+".gif"))
    parser.add_argument("--intro-sec", type=float, default=1.2)
    parser.add_argument("--hold-sec", type=float, default=4.78)
    parser.add_argument("--keyframes-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(render_video(args.trace, args.mp4, args.gif, args.intro_sec,
                                  args.hold_sec, args.keyframes_dir), indent=2))

