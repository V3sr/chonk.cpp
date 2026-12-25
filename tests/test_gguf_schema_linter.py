"""Offline unit tests for scripts/lint_gguf_schema.py."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lint_gguf_schema as lgs  # noqa: E402


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_synthetic_gguf(
    path: Path,
    *,
    arch: str | None,
    tensors: list[tuple[str, tuple[int, ...], int]],
    extra_kv: list[tuple[str, int, bytes]] | None = None,
) -> Path:
    """Write a minimal valid GGUF v3 header with arbitrary tensor metadata."""
    kv_entries: list[bytes] = []
    if arch is not None:
        kv_entries.append(_gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str(arch))
    for key, val_type, payload in extra_kv or []:
        kv_entries.append(_gguf_str(key) + struct.pack("<I", val_type) + payload)

    tensor_entries: list[bytes] = []
    offset = 0
    for name, dims, type_id in tensors:
        entry = _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            entry += struct.pack("<Q", d)
        entry += struct.pack("<IQ", type_id, offset)
        tensor_entries.append(entry)
        offset += 64

    header = (
        b"GGUF"
        + struct.pack("<IQQ", 3, len(tensors), len(kv_entries))
        + b"".join(kv_entries)
        + b"".join(tensor_entries)
    )
    path.write_bytes(header)
    return path


def test_valid_hy41_multishard_passes_fast(tmp_path: Path) -> None:
    shard1 = write_synthetic_gguf(
        tmp_path / "Hy4.1-flash-IQ2_M-Q6p-00001-of-00002.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("token_embd.weight", (4096, 128000), 14),             # Q6_K
            ("output_norm.weight", (4096,), 0),                    # F32
            ("blk.0.attn_norm.weight", (4096,), 0),                # F32
            ("blk.0.engram_lookup_norm.weight", (4096,), 0),       # F32
            ("blk.0.ffn_gate_inp.weight", (4096, 256), 0),         # F32
            ("blk.0.exp_probs_b.bias", (256,), 0),                 # F32
            ("blk.0.indexer.proj.weight", (4096, 128), 0),         # F32
            ("blk.0.indexer.k_norm.weight", (128,), 0),            # F32
            ("blk.0.ffn_gate_exps.weight", (4096, 2048, 256), 22), # IQ2_S
            ("blk.0.ffn_down_exps.weight", (2048, 4096, 256), 18), # IQ3_XXS
        ],
    )
    shard2 = write_synthetic_gguf(
        tmp_path / "Hy4.1-flash-IQ2_M-Q6p-00002-of-00002.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("per_layer_token_embd.weight", (4096, 1000000), 20),  # IQ4_NL Engram
        ],
    )
    t0 = time.monotonic()
    report = lgs.lint_gguf_paths([shard1, shard2])
    elapsed = time.monotonic() - t0
    assert report.ok, report.to_dict()
    assert report.arch == "hy_v4_flash"
    assert report.total_tensors == 11
    assert elapsed < 1.0


def test_bare_and_missing_exp_probs_b_bias_fail_closed(tmp_path: Path) -> None:
    p = write_synthetic_gguf(
        tmp_path / "broken_bias.gguf",
        arch="hy_v4_flash",
        tensors=[
            ("blk.0.ffn_gate_inp.weight", (4096, 256), 0),
            ("blk.0.exp_probs_b", (256,), 0),               # bare (missing .bias)
            ("blk.1.ffn_gate_inp.weight", (4096, 256), 0),  # missing blk.1.exp_probs_b.bias
        ],
    )
    report = lgs.lint_gguf_paths([p])
    assert not report.ok
    assert any("blk.0.exp_probs_b" in item for item in report.bare_exp_probs_b)
    assert set(report.missing_exp_probs_b_bias) == {"blk.0.exp_probs_b.bias", "blk.1.exp_probs_b.bias"}


def test_non_f32_norms_routers_and_indexers_fail_closed(tmp_path: Path) -> None:
    p = write_synthetic_gguf(
        tmp_path / "broken_types.gguf",
        arch="nemochonk",
        tensors=[
            ("blk.0.attn_norm.weight", (4096,), 30),           # BF16 norm -> FAIL
            ("blk.0.engram_lookup_norm.weight", (4096,), 30),  # BF16 norm -> FAIL
            ("blk.0.ffn_gate_inp.weight", (4096, 512), 8),     # Q8_0 router -> FAIL
            ("blk.0.exp_probs_b.bias", (512,), 1),             # F16 router bias -> FAIL
            ("blk.0.indexer.proj.weight", (4096, 128), 1),     # F16 indexer -> FAIL
            ("blk.0.ffn_up_exps.weight", (4096, 2048, 512), 39),  # MXFP4 allowed
        ],
    )
    report = lgs.lint_gguf_paths([p])
    assert not report.ok
    assert len(report.non_f32_norms) == 2
    assert len(report.non_f32_routers) == 2
    assert len(report.non_f32_indexers) == 1
    assert not report.missing_exp_probs_b_bias


def test_cli_json_pass_and_fail_exit_codes(tmp_path: Path) -> None:
    ok_file = write_synthetic_gguf(
        tmp_path / "ok.gguf",
        arch="nemochonk",
        tensors=[
            ("blk.0.attn_norm.weight", (4096,), 0),
            ("blk.0.ffn_gate_inp.weight", (4096, 512), 0),
            ("blk.0.exp_probs_b.bias", (512,), 0),
        ],
    )
    bad_file = write_synthetic_gguf(
        tmp_path / "bad.gguf",
        arch="nemochonk",
        tensors=[
            ("blk.0.attn_norm.weight", (4096,), 30),
            ("blk.0.ffn_gate_inp.weight", (4096, 512), 0),
        ],
    )
    proc_ok = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "lint_gguf_schema.py"), str(ok_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert json.loads(proc_ok.stdout)["ok"] is True

    proc_bad = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "lint_gguf_schema.py"), str(bad_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    payload = json.loads(proc_bad.stdout)
    assert payload["ok"] is False
    assert payload["non_f32_norms"]
    assert payload["missing_exp_probs_b_bias"] == ["blk.0.exp_probs_b.bias"]


def test_linter_file_is_pure_ascii_and_lf() -> None:
    for rel in ("scripts/lint_gguf_schema.py", "tests/test_gguf_schema_linter.py"):
        raw = (ROOT / rel).read_bytes()
        assert raw.isascii(), f"non-ASCII byte in {rel}"
        assert b"\r" not in raw, f"CR byte found in {rel}"
