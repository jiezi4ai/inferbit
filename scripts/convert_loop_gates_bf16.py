#!/usr/bin/env python3
"""Losslessly convert the 144 loop gate F32 tensors in Inkling-2-Mini-UD-Q4_K_M.gguf to BF16.

Verifies that all 144 `loop_*_ctrl_{down,gain,forget}.weight` tensors have exact zero
in their lower 16 mantissa bits before writing `Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf`.
"""
import array
import os
import struct
import sys
import time

GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30


def convert_gguf_loop_gates_to_bf16(src_path: str, dst_path: str) -> None:
    t0 = time.time()
    src_size = os.path.getsize(src_path)
    src_DataLen = 0

    with open(src_path, "rb") as fin:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", fin.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic: {magic!r}")

        def read_str():
            n = struct.unpack("<Q", fin.read(8))[0]
            return fin.read(n).decode("utf-8")

        def skip_val(vtype):
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in sizes:
                fin.read(sizes[vtype])
            elif vtype == 8:
                read_str()
            elif vtype == 9:
                atype, alen = struct.unpack("<IQ", fin.read(12))
                if atype in sizes:
                    fin.read(sizes[atype] * alen)
                else:
                    for _ in range(alen):
                        skip_val(atype)
            else:
                raise ValueError(f"Unsupported GGUF metadata type: {vtype}")

        alignment = 32
        for _ in range(n_kv):
            k = read_str()
            vtype = struct.unpack("<I", fin.read(4))[0]
            if k == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", fin.read(4))[0]
                if alignment <= 0 or (alignment & (alignment - 1)) != 0:
                    raise ValueError(f"Invalid general.alignment value: {alignment}")
            else:
                skip_val(vtype)

        tensors = []
        for idx in range(n_tensors):
            name = read_str()
            ndims = struct.unpack("<I", fin.read(4))[0]
            dims = struct.unpack(f"<{ndims}Q", fin.read(8 * ndims))
            ttype_pos = fin.tell()
            ttype, offset = struct.unpack("<IQ", fin.read(12))
            tensors.append({
                "idx": idx,
                "name": name,
                "dims": dims,
                "ttype": ttype,
                "old_offset": offset,
                "ttype_pos": ttype_pos,
            })

        header_end = fin.tell()
        data_start = (header_end + alignment - 1) // alignment * alignment
        src_DataLen = src_size - data_start
        if src_DataLen < 0:
            raise ValueError(f"Truncated GGUF file: size={src_size} < data_start={data_start}")

        # Verify tensor offsets are monotonically non-decreasing and within file bounds
        prev_offset = 0
        for t in tensors:
            off = t["old_offset"]
            if off < prev_offset or off > src_DataLen:
                raise ValueError(
                    f"Non-monotonic or out-of-bounds tensor offset for {t['name']}: "
                    f"offset={off}, prev={prev_offset}, data_len={src_DataLen}"
                )
            prev_offset = off

        fin.seek(0)
        header_buf = bytearray(fin.read(data_start))

        # Compute old byte sizes and verify lossless BF16 property on loop ctrl tensors
        new_offset = 0
        converted_count = 0
        total_non_zero_low16 = 0
        saved_bytes = 0

        for i, t in enumerate(tensors):
            next_old_offset = tensors[i + 1]["old_offset"] if i + 1 < len(tensors) else src_DataLen
            old_span = next_old_offset - t["old_offset"]
            ne = 1
            for d in t["dims"]:
                ne *= d

            is_loop_ctrl = ("_ctrl_" in t["name"]) and t["ttype"] == GGML_TYPE_F32
            if is_loop_ctrl:
                expected_nbytes = ne * 4
                if old_span < expected_nbytes:
                    raise ValueError(
                        f"Unexpected span for {t['name']}: {old_span} < {expected_nbytes}"
                    )
                fin.seek(data_start + t["old_offset"])
                raw = fin.read(expected_nbytes)
                if len(raw) != expected_nbytes:
                    raise ValueError(
                        f"Unexpected EOF reading {t['name']}: got {len(raw)} of {expected_nbytes} bytes"
                    )
                u16 = array.array("H")
                u16.frombytes(raw)
                if sys.byteorder != "little":
                    u16.byteswap()
                low16 = u16[0::2]
                nz = sum(1 for x in low16 if x != 0)
                total_non_zero_low16 += nz
                if nz != 0:
                    raise ValueError(
                        f"Tensor {t['name']} has {nz} non-zero lower 16-bit elements!"
                    )

                hi16 = array.array("H", u16[1::2])
                if sys.byteorder != "little":
                    hi16.byteswap()
                t["is_conv"] = True
                t["bf16_bytes"] = hi16.tobytes()
                new_nbytes = ne * 2
                new_span = (new_nbytes + alignment - 1) // alignment * alignment
                t["new_span"] = new_span
                t["new_ttype"] = GGML_TYPE_BF16
                t["new_offset"] = new_offset
                new_offset += new_span
                converted_count += 1
                saved_bytes += (old_span - new_span)
            else:
                t["is_conv"] = False
                t["old_span"] = old_span
                t["new_span"] = old_span
                t["new_ttype"] = t["ttype"]
                t["new_offset"] = new_offset
                new_offset += old_span

            # Patch header_buf at ttype_pos with (new_ttype, new_offset)
            struct.pack_into("<IQ", header_buf, t["ttype_pos"], t["new_ttype"], t["new_offset"])

        print(f"[Check] Verified {converted_count} loop gate tensors: non_zero_low16 = {total_non_zero_low16} (100% lossless)")
        print(f"[Check] File size reduction: {saved_bytes / (1024*1024):.2f} MiB ({saved_bytes} bytes)")

        tmp_dst = f"{dst_path}.tmp.{os.getpid()}"
        try:
            with open(tmp_dst, "wb") as fout:
                fout.write(header_buf)
                chunk_size = 64 * 1024 * 1024
                i = 0
                while i < len(tensors):
                    t = tensors[i]
                    if t["is_conv"]:
                        fout.write(t["bf16_bytes"])
                        pad = t["new_span"] - len(t["bf16_bytes"])
                        if pad > 0:
                            fout.write(b"\x00" * pad)
                        i += 1
                    else:
                        # Coalesce contiguous non-converted tensors for fast streaming copy
                        run_start = t["old_offset"]
                        run_bytes = 0
                        while i < len(tensors) and not tensors[i]["is_conv"]:
                            run_bytes += tensors[i]["old_span"]
                            i += 1
                        fin.seek(data_start + run_start)
                        rem = run_bytes
                        while rem > 0:
                            blk = fin.read(min(chunk_size, rem))
                            if not blk:
                                raise RuntimeError("Unexpected EOF while copying tensor data")
                            fout.write(blk)
                            rem -= len(blk)
            os.replace(tmp_dst, dst_path)
        except Exception:
            if os.path.exists(tmp_dst):
                try:
                    os.unlink(tmp_dst)
                except OSError:
                    pass
            raise
        dt = time.time() - t0
        dst_size = os.path.getsize(dst_path)
        print(f"[Done] Wrote {dst_path} ({dst_size / (1024**3):.4f} GiB) in {dt:.1f}s")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Models/Inkling-2-Mini/Inkling-2-Mini-UD-Q4_K_M.gguf")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/Models/Inkling-2-Mini/Inkling-2-Mini-lbf16-UD-Q4_K_M.gguf")
    convert_gguf_loop_gates_to_bf16(src, dst)
