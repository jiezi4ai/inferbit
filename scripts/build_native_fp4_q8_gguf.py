#!/usr/bin/env python3
"""Build lossless hybrid NativeFP4 + Q8_0 GGUF for Inkling-2-Mini.

Grafts full Q8_0 tensors from a donor Q8_0 GGUF onto any sub-Q8 K-quant/legacy-quant
tensors in the UD-Q4_K_M base GGUF (specifically blk.20..23.ffn_gate_up_exps.weight),
while preserving 100% official native NVFP4 experts (blk.0..19), BF16 loop gates/projections,
and existing Q8_0/F32 non-expert weights byte-for-byte.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import struct
import time
from dataclasses import dataclass
from typing import BinaryIO

LOGGER = logging.getLogger("build_native_fp4_q8_gguf")

GGML_TYPE_Q8_0 = 8
QK8_0 = 32
Q8_0_BLOCK_BYTES = 34

# Legacy, K-quant, I-quant, and T-quant types strictly below Q8_0 precision
# (intentionally excluding native NVFP4=40 and MXFP4=39 which are preserved):
# Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q2_K(10)..Q6_K(14),
# IQ2_XXS(16)..IQ4_XS(23), IQ1_M(29), TQ1_0(34), TQ2_0(35),
# Q1_0(41), Q2_0(42), IQ1_XS(64)..IQ1_XXXS(66)
SUB_Q8_QUANT_TYPES: frozenset[int] = frozenset(
    {2, 3, 6, 7, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 34, 35, 41, 42, 64, 65, 66}
)

SCALAR_KV_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


@dataclass
class TensorMeta:
    idx: int
    name: str
    dims: tuple[int, ...]
    ttype: int
    offset: int
    ttype_pos: int
    span: int = 0


@dataclass
class GgufIndex:
    path: str
    file_size: int
    version: int
    alignment: int
    data_start: int
    data_len: int
    header_bytes: bytearray
    tensors: list[TensorMeta]
    by_name: dict[str, TensorMeta]


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def compute_q8_0_nbytes(dims: tuple[int, ...]) -> int:
    if not dims or dims[0] <= 0 or dims[0] % QK8_0 != 0:
        raise ValueError(f"Invalid Q8_0 tensor dimensions: {dims}")
    n_elems = math.prod(dims)
    return (n_elems // QK8_0) * Q8_0_BLOCK_BYTES


def _read_exact(stream: BinaryIO, nbytes: int) -> bytes:
    buf = stream.read(nbytes)
    if len(buf) != nbytes:
        raise EOFError(f"Unexpected EOF: requested {nbytes} bytes, got {len(buf)}")
    return buf


def _read_str(stream: BinaryIO) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(stream, 8))
    return _read_exact(stream, slen).decode("utf-8")


def _skip_kv_val(stream: BinaryIO, vtype: int) -> None:
    if vtype in SCALAR_KV_SIZES:
        _read_exact(stream, SCALAR_KV_SIZES[vtype])
    elif vtype == 8:
        _read_str(stream)
    elif vtype == 9:
        atype, alen = struct.unpack("<IQ", _read_exact(stream, 12))
        if atype in SCALAR_KV_SIZES:
            _read_exact(stream, SCALAR_KV_SIZES[atype] * alen)
        else:
            for _ in range(alen):
                _skip_kv_val(stream, atype)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_header(path: str) -> GgufIndex:
    file_size = os.path.getsize(path)
    with open(path, "rb") as fin:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", _read_exact(fin, 24))
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {path}: {magic!r}")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version in {path}: {version}")

        alignment = 32
        for _ in range(n_kv):
            key = _read_str(fin)
            (vtype,) = struct.unpack("<I", _read_exact(fin, 4))
            if key == "general.alignment" and vtype == 4:
                (alignment,) = struct.unpack("<I", _read_exact(fin, 4))
            else:
                _skip_kv_val(fin, vtype)

        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid general.alignment={alignment} in {path}")

        tensors: list[TensorMeta] = []
        by_name: dict[str, TensorMeta] = {}
        for idx in range(n_tensors):
            name = _read_str(fin)
            (ndims,) = struct.unpack("<I", _read_exact(fin, 4))
            dims = struct.unpack(f"<{ndims}Q", _read_exact(fin, 8 * ndims))
            ttype_pos = fin.tell()
            ttype, offset = struct.unpack("<IQ", _read_exact(fin, 12))
            meta = TensorMeta(
                idx=idx,
                name=name,
                dims=dims,
                ttype=ttype,
                offset=offset,
                ttype_pos=ttype_pos,
            )
            tensors.append(meta)
            by_name[name] = meta

        header_end = fin.tell()
        data_start = align_up(header_end, alignment)
        if data_start > file_size:
            raise ValueError(f"Corrupt GGUF {path}: data_start={data_start} > file_size={file_size}")
        data_len = file_size - data_start

        fin.seek(0)
        header_bytes = bytearray(_read_exact(fin, data_start))

    ordered = sorted(tensors, key=lambda item: (item.offset, item.idx))
    for pos, cur in enumerate(ordered):
        if cur.offset % alignment != 0:
            raise ValueError(f"Unaligned tensor {cur.name} offset={cur.offset} in {path}")
        next_off = ordered[pos + 1].offset if pos + 1 < len(ordered) else data_len
        if next_off < cur.offset:
            raise ValueError(f"Non-monotonic tensor offsets near {cur.name} in {path}")
        cur.span = next_off - cur.offset

    # Require header order to match offset order for safe streaming coalescing
    for pos in range(len(tensors) - 1):
        if tensors[pos].offset > tensors[pos + 1].offset:
            raise ValueError(f"Tensor table in {path} is not ordered by data offset")

    return GgufIndex(
        path=path,
        file_size=file_size,
        version=version,
        alignment=alignment,
        data_start=data_start,
        data_len=data_len,
        header_bytes=header_bytes,
        tensors=tensors,
        by_name=by_name,
    )


def _copy_range(src: BinaryIO, dst: BinaryIO, start_pos: int, nbytes: int, chunk_size: int) -> None:
    src.seek(start_pos)
    remaining = nbytes
    while remaining > 0:
        chunk = src.read(min(chunk_size, remaining))
        if not chunk:
            raise EOFError(f"Unexpected EOF while copying {remaining} remaining bytes")
        dst.write(chunk)
        remaining -= len(chunk)


def verify_hybrid_gguf(
    output_path: str,
    base_idx: GgufIndex,
    donor_idx: GgufIndex,
    grafted_names: list[str],
) -> None:
    out_idx = parse_gguf_header(output_path)
    if len(out_idx.tensors) != len(base_idx.tensors):
        raise RuntimeError(
            f"Tensor count mismatch: got {len(out_idx.tensors)}, expected {len(base_idx.tensors)}"
        )

    sub_q8_left = [t.name for t in out_idx.tensors if t.ttype in SUB_Q8_QUANT_TYPES]
    if sub_q8_left:
        raise RuntimeError(f"Sub-Q8 tensors still present in output GGUF: {sub_q8_left}")

    grafted_set = set(grafted_names)
    sample_bytes = 4096
    with (
        open(output_path, "rb") as fout,
        open(base_idx.path, "rb") as fbase,
        open(donor_idx.path, "rb") as fdonor,
    ):
        for name in grafted_names:
            ot = out_idx.by_name[name]
            dt = donor_idx.by_name[name]
            if ot.ttype != GGML_TYPE_Q8_0:
                raise RuntimeError(f"Grafted tensor {name} has type {ot.ttype}, expected Q8_0(8)")
            nbytes = compute_q8_0_nbytes(ot.dims)
            head_n = min(sample_bytes, nbytes)
            fout.seek(out_idx.data_start + ot.offset)
            fdonor.seek(donor_idx.data_start + dt.offset)
            if fout.read(head_n) != fdonor.read(head_n):
                raise RuntimeError(f"Header payload mismatch on grafted tensor {name}")
            fout.seek(out_idx.data_start + ot.offset + nbytes - head_n)
            fdonor.seek(donor_idx.data_start + dt.offset + nbytes - head_n)
            if fout.read(head_n) != fdonor.read(head_n):
                raise RuntimeError(f"Tail payload mismatch on grafted tensor {name}")

        # Spot-check first, middle, and last non-grafted tensors against base GGUF
        kept = [t for t in out_idx.tensors if t.name not in grafted_set and t.span > 0]
        check_indices = sorted({0, len(kept) // 2, len(kept) - 1}) if kept else []
        for cidx in check_indices:
            ot = kept[cidx]
            bt = base_idx.by_name[ot.name]
            if ot.ttype != bt.ttype or ot.span != bt.span:
                raise RuntimeError(f"Unchanged tensor {ot.name} metadata altered unexpectedly")
            head_n = min(sample_bytes, ot.span)
            fout.seek(out_idx.data_start + ot.offset)
            fbase.seek(base_idx.data_start + bt.offset)
            if fout.read(head_n) != fbase.read(head_n):
                raise RuntimeError(f"Payload mismatch on preserved tensor {ot.name}")


def build_hybrid_gguf(
    base_path: str,
    donor_path: str,
    output_path: str,
    chunk_size: int = 64 * 1024 * 1024,
) -> list[str]:
    t0 = time.monotonic()
    base_idx = parse_gguf_header(base_path)
    donor_idx = parse_gguf_header(donor_path)

    header_buf = bytearray(base_idx.header_bytes)
    plan: list[tuple[bool, TensorMeta, int, int]] = []
    grafted_names: list[str] = []
    new_offset = 0
    delta_bytes = 0

    for t in base_idx.tensors:
        if t.ttype in SUB_Q8_QUANT_TYPES:
            if t.name not in donor_idx.by_name:
                raise ValueError(f"Sub-Q8 tensor {t.name} not found in donor GGUF {donor_path}")
            dt = donor_idx.by_name[t.name]
            if dt.ttype != GGML_TYPE_Q8_0:
                raise ValueError(
                    f"Donor tensor {t.name} has ggml_type={dt.ttype}, expected Q8_0({GGML_TYPE_Q8_0})"
                )
            if dt.dims != t.dims:
                raise ValueError(
                    f"Dimension mismatch for {t.name}: base={t.dims} vs donor={dt.dims}"
                )
            q8_nbytes = compute_q8_0_nbytes(dt.dims)
            if dt.span < q8_nbytes:
                raise ValueError(
                    f"Donor tensor {t.name} span={dt.span} smaller than Q8_0 nbytes={q8_nbytes}"
                )
            new_span = align_up(q8_nbytes, base_idx.alignment)
            struct.pack_into("<IQ", header_buf, t.ttype_pos, GGML_TYPE_Q8_0, new_offset)
            plan.append((True, dt, q8_nbytes, new_span))
            grafted_names.append(t.name)
            delta_bytes += new_span - t.span
            new_offset += new_span
            LOGGER.info(
                "Grafting %s: base_type=%d (%.2f MiB) -> Q8_0 (%.2f MiB)",
                t.name,
                t.ttype,
                t.span / (1024 * 1024),
                new_span / (1024 * 1024),
            )
        else:
            struct.pack_into("<IQ", header_buf, t.ttype_pos, t.ttype, new_offset)
            plan.append((False, t, t.span, t.span))
            new_offset += t.span

    LOGGER.info(
        "Planned %d Q8_0 tensor grafts across %d total tensors (net delta: %+.2f MiB)",
        len(grafted_names),
        len(base_idx.tensors),
        delta_bytes / (1024 * 1024),
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = f"{output_path}.tmp.{os.getpid()}"
    try:
        with (
            open(base_path, "rb") as fbase,
            open(donor_path, "rb") as fdonor,
            open(tmp_path, "wb") as fout,
        ):
            fout.write(header_buf)
            idx = 0
            n_items = len(plan)
            while idx < n_items:
                is_graft, meta, raw_nbytes, out_span = plan[idx]
                if is_graft:
                    _copy_range(
                        fdonor,
                        fout,
                        donor_idx.data_start + meta.offset,
                        raw_nbytes,
                        chunk_size,
                    )
                    pad = out_span - raw_nbytes
                    if pad > 0:
                        fout.write(b"\x00" * pad)
                    idx += 1
                else:
                    run_start = meta.offset
                    run_bytes = 0
                    while idx < n_items and not plan[idx][0]:
                        run_bytes += plan[idx][3]
                        idx += 1
                    _copy_range(
                        fbase,
                        fout,
                        base_idx.data_start + run_start,
                        run_bytes,
                        chunk_size,
                    )

        expected_size = base_idx.data_start + new_offset
        actual_size = os.path.getsize(tmp_path)
        if actual_size != expected_size:
            raise RuntimeError(
                f"Output size mismatch: actual={actual_size} vs expected={expected_size}"
            )

        verify_hybrid_gguf(tmp_path, base_idx, donor_idx, grafted_names)
        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    elapsed = time.monotonic() - t0
    LOGGER.info(
        "Wrote verified hybrid GGUF %s (%.4f GiB) in %.2fs",
        output_path,
        os.path.getsize(output_path) / (1024 ** 3),
        elapsed,
    )
    return grafted_names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Graft full Q8_0 expert tensors onto sub-Q8 tensors in a NativeFP4 GGUF."
    )
    parser.add_argument(
        "--base-gguf",
        default=os.environ.get(
            "INKLING2_BASE_GGUF",
            os.path.expanduser("~/Models/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf"),
        ),
        help="Path to base lbf16-UD-Q4_K_M GGUF containing native NVFP4 experts.",
    )
    parser.add_argument(
        "--donor-gguf",
        default=os.environ.get(
            "INKLING2_DONOR_GGUF",
            os.path.expanduser("~/Models/Inkling-2-Mini/Inkling-2-Mini-lbf16-Q8_0.gguf"),
        ),
        help="Path to donor lbf16-Q8_0 GGUF supplying Q8_0 tensors.",
    )
    parser.add_argument(
        "--output-gguf",
        default=os.environ.get(
            "INKLING2_OUTPUT_GGUF",
            os.path.expanduser("~/Models/Inkling-2-Mini/Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf"),
        ),
        help="Destination path for the lossless NativeFP4-Q8 hybrid GGUF.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = parse_args(argv)
    build_hybrid_gguf(args.base_gguf, args.donor_gguf, args.output_gguf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
