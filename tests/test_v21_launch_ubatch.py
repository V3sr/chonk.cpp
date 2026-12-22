"""Issue #17: the default -ub shrinks at long context, an explicit --ubatch always wins. CPU only."""
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chonk_launch as cl

K = 1024
MODEL = Path("NemoChonk.gguf")


def flags(**kwargs):
    cmd = cl.create_launch_plan(bin_dir=Path("bin"), model=MODEL, dry_run=True, threads=2, **kwargs).cmd
    assert cmd.count("-ub") == cmd.count("-b") == 1
    return {f: int(cmd[cmd.index(f) + 1]) for f in ("-c", "-b", "-ub")}


@pytest.mark.parametrize("ctx, cap", [
    (32 * K, None), (64 * K, None), (128 * K - 1, None),
    (128 * K, 1024), (256 * K, 1024), (512 * K - 1, 1024),
    (512 * K, 512), (1024 * K, 512),
])
@pytest.mark.parametrize("tier, default", [
    ("12GB", 512), ("16GB", 1024), ("24GB", 4096), ("32GB", 4096), ("48GB", 4096), ("96GB", 4096),
])
def test_auto_ubatch(tier, default, ctx, cap):
    got = flags(vram_tier=tier, ctx=ctx)
    # min(): a tier that already runs a smaller tile is never raised
    assert got["-ub"] == (default if cap is None else min(default, cap))
    assert got["-c"] == ctx
    # the logical batch is a separate setting and keeps the tier value
    assert got["-b"] == flags(vram_tier=tier, ctx=32 * K)["-b"] >= got["-ub"]


@pytest.mark.parametrize("ctx", [32 * K, 128 * K, 512 * K, 1024 * K])
@pytest.mark.parametrize("ubatch", [256, 2048, 8192])
def test_explicit_ubatch_wins(ctx, ubatch):
    got = flags(vram_tier="24GB", ctx=ctx, ubatch=ubatch)
    assert got["-ub"] == ubatch and got["-b"] >= ubatch


def test_default_ctx_is_unchanged():
    for tier in ("12GB", "16GB", "24GB", "32GB", "48GB", "96GB"):
        plan = cl.create_launch_plan(bin_dir=Path("bin"), model=MODEL, dry_run=True, threads=2, vram_tier=tier)
        assert int(plan.cmd[plan.cmd.index("-ub") + 1]) == plan.profile.default_ubatch


def test_cli(monkeypatch):
    calls = []

    def capture(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Test GPU, 8.9, 24576\n", stderr="")

    monkeypatch.setattr(subprocess, "run", capture)
    args = ["-m", str(MODEL), "--skip-ram-check", "--ctx", str(512 * K)]
    for extra, want in ([], "512"), (["--ubatch", "2048"], "2048"):
        assert cl.main(args + extra) == 0
        assert calls[-1][calls[-1].index("-ub") + 1] == want
