"""Unit tests for scripts/convert_loop_gates_bf16.py."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_native_fp4_q8_gguf as builder  # noqa: E402
import convert_loop_gates_bf16 as conv  # noqa: E402


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_gguf(
    path: Path,
    tensors: list[tuple[str, tuple[int, ...], int, int, bytes]],
    kv_entries: list[bytes] | None = None,
    alignment: int = 32,
) -> None:
    kvs = kv_entries if kv_entries is not None else [
        _pack_str("general.alignment") + struct.pack("<II", 4, alignment),
    ]
    header = bytearray()
    header.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
    for kv in kvs:
        header.extend(kv)
    for name, dims, ttype, offset, _ in tensors:
        header.extend(_pack_str(name))
        header.extend(struct.pack("<I", len(dims)))
        header.extend(struct.pack(f"<{len(dims)}Q", *dims))
        header.extend(struct.pack("<IQ", ttype, offset))
    data_start = builder.align_up(len(header), alignment)
    header.extend(b"\x00" * (data_start - len(header)))
    with open(path, "wb") as fout:
        fout.write(header)
        for _, _, _, _, payload in tensors:
            span = builder.align_up(len(payload), alignment)
            fout.write(payload + b"\x00" * (span - len(payload)))


def test_converts_lossless_bf16_loop_ctrl_tensors(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    # 8 exact BF16-representable F32 values (lower 16 bits == 0) -> 32 bytes
    vals = [1.0, -2.0, 0.5, 0.25, 0.0, 4.0, -0.5, 8.0]
    f32_bytes = struct.pack("<8f", *vals)
    other_bytes = b"\xab" * 32
    _write_gguf(
        src,
        [
            ("blk.0.loop_attn_ctrl_gain.weight", (8,), conv.GGML_TYPE_F32, 0, f32_bytes),
            ("blk.0.attn_norm.weight", (8,), conv.GGML_TYPE_F32, 32, other_bytes),
        ],
    )
    conv.convert_gguf_loop_gates_to_bf16(str(src), str(dst))
    idx = builder.parse_gguf_header(str(dst))
    assert idx.by_name["blk.0.loop_attn_ctrl_gain.weight"].ttype == conv.GGML_TYPE_BF16
    assert idx.by_name["blk.0.attn_norm.weight"].ttype == conv.GGML_TYPE_F32
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name]


def test_rejects_unknown_metadata_vtype(tmp_path: Path) -> None:
    src = tmp_path / "bad_vtype.gguf"
    dst = tmp_path / "dst.gguf"
    bad_kv = [_pack_str("bad.key") + struct.pack("<I", 99)]
    _write_gguf(src, [], kv_entries=bad_kv)
    with pytest.raises(ValueError, match="Unsupported GGUF metadata type"):
        conv.convert_gguf_loop_gates_to_bf16(str(src), str(dst))


def test_rejects_non_monotonic_tensor_offsets(tmp_path: Path) -> None:
    src = tmp_path / "bad_off.gguf"
    dst = tmp_path / "dst.gguf"
    _write_gguf(
        src,
        [
            ("t1", (8,), conv.GGML_TYPE_F32, 32, b"\x00" * 32),
            ("t2", (8,), conv.GGML_TYPE_F32, 0, b"\x00" * 32),
        ],
    )
    with pytest.raises(ValueError, match="Non-monotonic"):
        conv.convert_gguf_loop_gates_to_bf16(str(src), str(dst))
