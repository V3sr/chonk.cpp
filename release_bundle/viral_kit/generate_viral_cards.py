"""Generate two mobile-first 2160x1215 (2x retina 16:9) dark-mode viral launch cards
for Mistral 5 Nano (95B) on a single RTX 3090, strictly from signed live receipts.

Outputs:
  - card1_hero_speed.png   (Tweet #2, Reddit gallery #2, GitHub README hero)
  - card2_kld_and_arch.png (Tweet #3, architecture pipeline + WikiText-2 KLD proof)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PureWindowsPath
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# 2x internal supersampling (4320x2430 -> 2160x1215 LANCZOS) for razor-sharp vectors and text.
OUT_W = 2160
OUT_H = 1215
SS = 2
W = OUT_W * SS
H = OUT_H * SS

BG = (10, 14, 21)
RULE = (48, 61, 79)
TEXT_PRIMARY = (246, 249, 253)
TEXT_BODY = (195, 206, 223)
BAR_MUTED = (133, 152, 178)
ACCENT = (61, 220, 151)  # #3DDC97

FONT_CANDIDATES = {
    "black": [
        r"C:\Windows\Fonts\seguibl.ttf",
        r"C:\Windows\Fonts\ariblk.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
    ],
    "bold": [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ],
    "semibold": [
        r"C:\Windows\Fonts\seguisb.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ],
    "mono_bold": [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
    ],
}


def compute_signature(receipt: dict[str, Any]) -> str:
    body = {k: v for k, v in receipt.items() if k != "signature_sha256"}
    data = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def load_verified_receipt(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing receipt: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("mode") != "live":
        raise ValueError(f"Receipt is not live mode: {path} (mode={data.get('mode')!r})")
    expected_sig = compute_signature(data)
    actual_sig = data.get("signature_sha256")
    if actual_sig != expected_sig:
        raise ValueError(
            f"Signature mismatch for {path}: expected {expected_sig}, got {actual_sig}"
        )
    return data


def load_font(style: str, px_at_1x: int) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES[style]:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=int(round(px_at_1x * SS)))
    raise FileNotFoundError(f"No usable font found for style={style!r}")


def s(v: float) -> int:
    return int(round(v * SS))


def extract_metrics(abc_d: dict[str, Any], fin_d: dict[str, Any], kld_d: dict[str, Any]) -> dict[str, Any]:
    """Read only quantities attached to the measurement being shown."""
    a, c = (abc_d["arms"][arm] for arm in ("arm_a", "arm_c"))
    win = fin_d["winner_summary"]
    reps = fin_d["winner_cold_replicates"]
    models = kld_d["models"]
    if (abc_d["model_sha256"] != models["q8_trunk_mxfp4_sha256"]
            or fin_d["model"] != models["q8_trunk_mxfp4"]):
        raise ValueError("Speed and quality receipts must use the same target")
    hosts = [d["host_telemetry"]["pre"] for d in (abc_d, fin_d, kld_d)]
    if len({(h["gpu_name"], h["vram_total_mib"]) for h in hosts}) != 1:
        raise ValueError("Inconsistent GPU across receipts")
    if not reps or any(row["status"] != "ok" for row in [a, c, *reps]):
        raise ValueError("Incomplete speed measurement")
    limits = {int(r["command"][r["command"].index("-n") + 1]) for r in [a, c, *reps]}
    if len(limits) != 1:
        raise ValueError("Cannot compare different generation limits")
    model = re.fullmatch(r"(NemoChonk-Nano)-(\d+B)-A\d+B-Preview-(Q\d+_\d+)-(MXFP\d+)", PureWindowsPath(fin_d["model"]).stem)
    bf = re.search(r"-(BF\d+-MXFP\d+)-", models["bf16_mxfp4"])
    workload, = [match for k in win if (match := re.fullmatch(r"pp(\d+)_tg(\d+)_tps_median", k))]
    if not model or not bf:
        raise ValueError("Unexpected model filenames")
    args = win["cache_args"]
    dataset = kld_d["dataset"]
    kernel = kld_d["passes"]["kernel_fidelity_arme_vs_stock_q8"]["metrics"]
    quant = kld_d["passes"]["quant_and_kernel_arme_q8_vs_stock_bf16"]["metrics"]
    speeds = (a["decode_tps"], c["decode_tps"], win["cold_decode_tps_median"])
    if not all(math.isfinite(v) and v > 0 for v in speeds) or speeds[-1] != max(speeds):
        raise ValueError("Cold decode chart requires a measured chonk.cpp lead")
    return {
        "model": f"{model[1].replace('-', ' ')} {model[2]}",
        "gpu": hosts[0]["gpu_name"].removeprefix("NVIDIA GeForce "),
        "vram": win["vram_used_mib_max"] / 1024,
        "capacity": hosts[0]["vram_total_mib"] / 1024,
        "decode": win[workload[0]], "prompt": int(workload[1]), "output": int(workload[2]),
        "limit": limits.pop(), "speeds": speeds, "depth": win["depth"],
        "cache": int(args[args.index("--moe-cache-mib") + 1]) / 1024,
        "hits": win["hit_rate_pct_median"],
        "experts": model[4], "q": model[3], "bf": bf[1],
        "dataset": dataset["name"].split("/")[0].removesuffix("-raw").replace("wikitext", "WikiText"),
        "chunks": dataset["chunks"], "context": dataset["ctx"],
        "kld": kernel["mean_kld"], "agreement": kernel["same_top1_pct"],
        "ppl": quant["ppl_q"], "base": quant["ppl_base"],
        "change": (quant["ppl_q"] / quant["ppl_base"] - 1) * 100,
    }


class Card:
    """Lay out at output scale, checking the rendered bounds before export."""

    def __init__(self, m: dict[str, Any]):
        self.img = Image.new("RGB", (W, H), BG)
        # Low-contrast light behind the headline, clear of the chart.
        halo = Image.radial_gradient("L").point(lambda v: int(28 * (1 - v / 255)**2))
        self.img.paste(ACCENT, (-s(820), -s(510), s(1740), s(1160)),
                       halo.resize((s(2560), s(1670)), Image.Resampling.BICUBIC))
        self.draw = ImageDraw.Draw(self.img)
        self.bounds = []
        for x in (96, 132, 168):
            self.draw.polygon([(s(x + dx), s(y)) for dx, y in
                               [(0, 118), (21, 62), (46, 62), (25, 118)]], fill=ACCENT)
        self.label(238, 90, "chonk.cpp", 74, "mono_bold", end=870)
        self.label(900, 90, m["model"], 70, "semibold", TEXT_BODY, right=True)

    def label(self, x, cy, text, size, style="bold", color=TEXT_PRIMARY, *, end=2064, right=False):
        font = load_font(style, size)
        l, t, r, b = self.draw.textbbox((0, 0), text, font=font)
        x0 = s(end) - (r - l) if right else s(x)
        y0 = s(cy) - (b - t) // 2
        x1, y1 = x0 + r - l, y0 + b - t
        if not (s(x) <= x0 < x1 <= s(end) <= W and 0 <= y0 < y1 <= H):
            raise ValueError(f"Label {text!r} needs {(r-l)/SS:g}px in {end-x:g}px")
        for left, top, other_right, bottom, other in self.bounds:
            if x0 < other_right and x1 > left and y0 < bottom and y1 > top:
                raise ValueError(f"Overlapping labels: {text!r}, {other!r}")
        self.bounds.append((x0, y0, x1, y1, text))
        self.draw.text((x0 - l, y0 - t), text, fill=color, font=font)
        return x1 / SS

    def rule(self, y):
        self.draw.line((s(96), s(y), s(2064), s(y)), fill=RULE, width=s(3))

    def bar(self, y, fraction, highlight):
        # Shared zero, no minimum length, no rounded ends shifting the visible extent.
        width = s(1000 * fraction)
        strip = Image.new("RGB", (width, s(68)), BAR_MUTED)
        if highlight:
            gradient = Image.linear_gradient("L").transpose(Image.Transpose.ROTATE_90)
            strip.paste(ACCENT, (0, 0, width, s(68)))
            strip.paste((98, 236, 178), (0, 0, width, s(68)), gradient.resize(strip.size))
        self.img.paste(strip, (s(766), s(y - 34)))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.img.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS).save(path, format="PNG", optimize=True)


def render_card1_hero_speed(m: dict[str, Any], out_path: Path) -> None:
    card = Card(m)
    label = card.label
    x = label(82, 327, f"{m['decode']:.1f}", 292, "black", ACCENT, end=970)
    label(x + 32, 385, "tok/s", 117, "bold", ACCENT, end=1270)
    label(1280, 280, f"One {m['gpu']}", 100, right=True)
    label(1260, 403, f"{m['vram']:.1f} / {m['capacity']:g} GiB VRAM", 69, "semibold", TEXT_BODY, right=True)
    label(96, 540, f"Median decode   /   {m['prompt']:,} in   /   {m['output']} out", 64, "semibold", TEXT_BODY, end=1400)
    label(1420, 540, "Host RAM offload", 62, "semibold", TEXT_BODY, right=True)
    card.rule(629)

    stock, prefetch, cold = m["speeds"]
    label(96, 722, f"Cold decode (tok/s)   /   {m['limit']} tokens", 68, end=1290)
    label(1330, 722, f"{cold / stock:.2f}x vs stock", 75, "bold", ACCENT, right=True)
    rows = [("Stock llama.cpp", stock), ("Cache + prefetch", prefetch),
            (f"chonk.cpp MTP-{m['depth']}", cold)]
    for i, (name, speed) in enumerate(rows):
        y = 852 + 132 * i
        last = i == len(rows) - 1
        label(96, y, name, 69, "bold" if last else "semibold",
              TEXT_PRIMARY if last else TEXT_BODY, end=730)
        card.bar(y, speed / cold, last)
        label(1790, y, f"{speed:.1f}", 88, "mono_bold", ACCENT if last else TEXT_PRIMARY, right=True)
    card.save(out_path)


def render_card2_kld_and_arch(m: dict[str, Any], out_path: Path) -> None:
    card = Card(m)
    label = card.label
    label(96, 235, f"{m['dataset']}   /   Stock {m['q']} baseline", 74, end=1390)
    label(1410, 235, f"{m['chunks']} x {m['context']} tokens", 60, "semibold", TEXT_BODY, right=True)
    label(88, 425, f"{m['kld']:.5f}", 206, "black", ACCENT, end=1080)
    label(1160, 425, f"{m['agreement']:.2f}%", 206, "black")
    label(96, 591, "Mean KL divergence", 70, "semibold", TEXT_BODY, end=1100)
    label(1168, 591, "Same top token", 70, "semibold", TEXT_BODY)
    card.rule(692)
    label(96, 773, f"Perplexity vs {m['bf']}", 62, end=1010)
    label(1030, 773, f"{m['ppl']:.4f} vs {m['base']:.4f}  ({m['change']:+.2f}%)",
          66, "mono_bold", TEXT_BODY, right=True)
    card.rule(854)

    # Show what moves, where it lands and how it is decoded.
    stages = [
        ("Host RAM", f"{m['experts']} experts"),
        (f"{m['cache']:.1f} GiB cache", f"{m['hits']:.1f}% hit rate"),
        (f"MTP-{m['depth']} draft", "GPU argmax"),
    ]
    for i, (title, detail) in enumerate(stages):
        x = 96 + i * 710
        label(x, 978, title, 72, end=x + 548)
        label(x, 1090, detail, 60, "semibold", TEXT_BODY, end=x + 548)
        if i < len(stages) - 1:
            cx = x + 616
            card.draw.line((s(cx-42), s(1030), s(cx+40), s(1030)), fill=ACCENT, width=s(9))
            card.draw.line([(s(cx+8), s(998)), (s(cx+40), s(1030)), (s(cx+8), s(1062))],
                           fill=ACCENT, width=s(9), joint="curve")
    card.save(out_path)


def main() -> None:
    default_repo = Path(__file__).resolve().parents[2]
    default_receipts = default_repo / "docs" / "receipts"
    default_out = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--abc-receipt",
        type=Path,
        default=default_receipts / "rtx3090_abc_mtp_receipt.json",
    )
    parser.add_argument(
        "--finisher-receipt",
        type=Path,
        default=default_receipts / "rtx3090_arm_e_100tps_finisher_receipt.json",
    )
    parser.add_argument(
        "--kld-receipt",
        type=Path,
        default=default_receipts / "rtx3090_wikitext2_kld_receipt.json",
    )
    parser.add_argument("--out-dir", type=Path, default=default_out)
    args = parser.parse_args()

    abc_d = load_verified_receipt(args.abc_receipt)
    fin_d = load_verified_receipt(args.finisher_receipt)
    kld_d = load_verified_receipt(args.kld_receipt)

    metrics = extract_metrics(abc_d, fin_d, kld_d)

    card1 = args.out_dir / "card1_hero_speed.png"
    card2 = args.out_dir / "card2_kld_and_arch.png"
    render_card1_hero_speed(metrics, card1)
    render_card2_kld_and_arch(metrics, card2)

    print("VERIFIED_RECEIPTS: 3/3 signatures OK")
    print(f"CARD1_WRITTEN: {card1} ({OUT_W}x{OUT_H})")
    print(f"CARD2_WRITTEN: {card2} ({OUT_W}x{OUT_H})")


if __name__ == "__main__":
    main()
