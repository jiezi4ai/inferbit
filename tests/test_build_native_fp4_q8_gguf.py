"""Unit tests for scripts/build_native_fp4_q8_gguf.py."""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_native_fp4_q8_gguf as builder  # noqa: E402

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q5_K = 13
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ2_0 = 35
GGML_TYPE_NVFP4 = 40


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    kv_entries: list[bytes] = [
        _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str("inkling2"),
        _pack_str("general.alignment") + struct.pack("<II", 4, alignment),
    ]
    header = bytearray()
    header.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_entries)))
    for kv in kv_entries:
        header.extend(kv)

    offset = 0
    padded_payloads: list[bytes] = []
    for name, dims, ttype, payload in tensors:
        header.extend(_pack_str(name))
        header.extend(struct.pack("<I", len(dims)))
        header.extend(struct.pack(f"<{len(dims)}Q", *dims))
        header.extend(struct.pack("<IQ", ttype, offset))
        span = builder.align_up(len(payload), alignment)
        padded_payloads.append(payload + b"\x00" * (span - len(payload)))
        offset += span

    data_start = builder.align_up(len(header), alignment)
    header.extend(b"\x00" * (data_start - len(header)))

    with open(path, "wb") as fout:
        fout.write(header)
        for chunk in padded_payloads:
            fout.write(chunk)


def test_grafts_sub_q8_tensors_and_preserves_native_fp4(tmp_path: Path) -> None:
    base_path = tmp_path / "base.gguf"
    donor_path = tmp_path / "donor.gguf"
    out_path = tmp_path / "hybrid.gguf"

    nvfp4_payload = bytes((i * 7) % 251 for i in range(128))
    scale_payload = struct.pack("<4f", 0.25, 0.5, 1.0, 2.0)
    bf16_gate_payload = bytes((i * 13) % 251 for i in range(64))
    q5k_stub_payload = bytes((i * 3) % 251 for i in range(176))  # smaller than Q8_0 (272B)
    q8_donor_payload = bytes((i * 19 + 5) % 251 for i in range(8 * 34))  # dims=(256,) -> 8 blocks * 34B = 272B
    tail_q8_payload = bytes((i * 11 + 3) % 251 for i in range(4 * 34))   # dims=(128,) -> 4 blocks * 34B = 136B

    _write_synthetic_gguf(
        base_path,
        [
            ("blk.0.ffn_gate_up_exps.weight", (256,), GGML_TYPE_NVFP4, nvfp4_payload),
            ("blk.0.ffn_gate_up_exps.weight.scale", (4,), GGML_TYPE_F32, scale_payload),
            ("blk.0.loop_attn_ctrl_gain.weight", (32,), GGML_TYPE_BF16, bf16_gate_payload),
            ("blk.20.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q5_K, q5k_stub_payload),
            ("output.weight", (128,), GGML_TYPE_Q8_0, tail_q8_payload),
        ],
        alignment=64,
    )
    _write_synthetic_gguf(
        donor_path,
        [
            ("blk.0.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q8_0, q8_donor_payload),
            ("blk.20.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q8_0, q8_donor_payload),
            ("output.weight", (128,), GGML_TYPE_Q8_0, tail_q8_payload),
        ],
        alignment=32,
    )

    grafted = builder.build_hybrid_gguf(
        str(base_path),
        str(donor_path),
        str(out_path),
        chunk_size=64,
    )
    assert grafted == ["blk.20.ffn_gate_up_exps.weight"]

    out_idx = builder.parse_gguf_header(str(out_path))
    assert out_idx.alignment == 64
    assert len(out_idx.tensors) == 5
    assert out_idx.by_name["blk.0.ffn_gate_up_exps.weight"].ttype == GGML_TYPE_NVFP4
    assert out_idx.by_name["blk.0.loop_attn_ctrl_gain.weight"].ttype == GGML_TYPE_BF16
    assert out_idx.by_name["blk.20.ffn_gate_up_exps.weight"].ttype == GGML_TYPE_Q8_0
    assert out_idx.by_name["output.weight"].ttype == GGML_TYPE_Q8_0

    with open(out_path, "rb") as fout:
        t_fp4 = out_idx.by_name["blk.0.ffn_gate_up_exps.weight"]
        fout.seek(out_idx.data_start + t_fp4.offset)
        assert fout.read(len(nvfp4_payload)) == nvfp4_payload

        t_graft = out_idx.by_name["blk.20.ffn_gate_up_exps.weight"]
        fout.seek(out_idx.data_start + t_graft.offset)
        assert fout.read(len(q8_donor_payload)) == q8_donor_payload

        t_out = out_idx.by_name["output.weight"]
        fout.seek(out_idx.data_start + t_out.offset)
        assert fout.read(len(tail_q8_payload)) == tail_q8_payload

    assert not [p for p in os.listdir(tmp_path) if ".tmp." in p]


def test_rejects_dimension_mismatch(tmp_path: Path) -> None:
    base_path = tmp_path / "base_bad.gguf"
    donor_path = tmp_path / "donor_bad.gguf"
    out_path = tmp_path / "out_bad.gguf"

    _write_synthetic_gguf(
        base_path,
        [("blk.21.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q5_K, b"\x01" * 176)],
    )
    _write_synthetic_gguf(
        donor_path,
        [("blk.21.ffn_gate_up_exps.weight", (128,), GGML_TYPE_Q8_0, b"\x02" * (4 * 34))],
    )

    with pytest.raises(ValueError, match="Dimension mismatch"):
        builder.build_hybrid_gguf(str(base_path), str(donor_path), str(out_path))
    assert not out_path.exists()


def test_rejects_missing_or_non_q8_donor_tensor(tmp_path: Path) -> None:
    base_path = tmp_path / "base_missing.gguf"
    donor_path = tmp_path / "donor_missing.gguf"
    out_path = tmp_path / "out_missing.gguf"

    _write_synthetic_gguf(
        base_path,
        [("blk.22.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q5_K, b"\x01" * 176)],
    )
    _write_synthetic_gguf(
        donor_path,
        [("blk.22.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q5_K, b"\x01" * 176)],
    )

    with pytest.raises(ValueError, match="expected Q8_0"):
        builder.build_hybrid_gguf(str(base_path), str(donor_path), str(out_path))


def test_grafts_iq_and_tq_sub_q8_tensors(tmp_path: Path) -> None:
    base_path = tmp_path / "base_iq.gguf"
    donor_path = tmp_path / "donor_iq.gguf"
    out_path = tmp_path / "out_iq.gguf"

    q8_payload = bytes((i * 23 + 1) % 251 for i in range(8 * 34))
    nvfp4_payload = bytes((i * 5) % 251 for i in range(128))

    _write_synthetic_gguf(
        base_path,
        [
            ("blk.0.ffn_gate_up_exps.weight", (256,), GGML_TYPE_NVFP4, nvfp4_payload),
            ("blk.21.ffn_gate_up_exps.weight", (256,), GGML_TYPE_IQ4_XS, b"\x03" * 136),
            ("blk.22.ffn_gate_up_exps.weight", (256,), GGML_TYPE_TQ2_0, b"\x04" * 66),
        ],
    )
    _write_synthetic_gguf(
        donor_path,
        [
            ("blk.0.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q8_0, q8_payload),
            ("blk.21.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q8_0, q8_payload),
            ("blk.22.ffn_gate_up_exps.weight", (256,), GGML_TYPE_Q8_0, q8_payload),
        ],
    )

    grafted = builder.build_hybrid_gguf(str(base_path), str(donor_path), str(out_path))
    assert grafted == ["blk.21.ffn_gate_up_exps.weight", "blk.22.ffn_gate_up_exps.weight"]

    out_idx = builder.parse_gguf_header(str(out_path))
    assert out_idx.by_name["blk.0.ffn_gate_up_exps.weight"].ttype == GGML_TYPE_NVFP4
    assert out_idx.by_name["blk.21.ffn_gate_up_exps.weight"].ttype == GGML_TYPE_Q8_0
    assert out_idx.by_name["blk.22.ffn_gate_up_exps.weight"].ttype == GGML_TYPE_Q8_0
