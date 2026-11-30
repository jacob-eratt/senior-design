"""CPU-only ResNet-8 baselines on the A53, all bit-exact with IntegerModel.run.

  CModel(ref, threads)  : r8cpu.c (gcc -O3 -mcpu=cortex-a53, OpenMP) conv/add kernels
  BlasModel(ref)        : NumPy im2col + float32 GEMM (exact: every partial sum is an
                          integer below 2**24, checked per layer at construction)

Both take a quantized INT8 HWC frame (32,32,3) and return {tensor name: array},
including "logits" (10,) INT8. Average pooling and the 104x10 dense layer use the
reference NumPy integer code (they are <0.1% of the MACs).
"""
import ctypes
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "r8cpu.c"
LIB = HERE / "build" / "libr8cpu.so"
CFLAGS = ["-O3", "-mcpu=cortex-a53", "-fopenmp", "-shared", "-fPIC"]

_i8 = np.ctypeslib.ndpointer(np.int8, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


def build_lib():
    if not LIB.exists() or LIB.stat().st_mtime < SRC.stat().st_mtime:
        LIB.parent.mkdir(exist_ok=True)
        subprocess.run(["gcc", *CFLAGS, str(SRC), "-o", str(LIB)], check=True)
    lib = ctypes.CDLL(str(LIB))
    c = ctypes.c_int
    lib.r8_conv.argtypes = [_i8, c, c, c, _i8, _i32, _i32, _i32, c, c, c, c, _i8, c]
    lib.r8_conv.restype = c
    lib.r8_add.argtypes = [_i8, _i8, c, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c, _i8]
    lib.r8_add.restype = None
    return lib


def _integer():
    from resnet8.integer import requantize_wide, saturate
    return requantize_wide, saturate


def _tail(layer, source):
    """avgpool / dense exactly as IntegerModel.run."""
    requantize_wide, saturate = _integer()
    if layer["op"] == "avgpool":
        acc = source.reshape(-1, source.shape[-1]).sum(axis=0, dtype=np.int32)
        return saturate(requantize_wide(acc, layer["multiplier"], layer["shift"]))
    acc = source.reshape(1, -1).astype(np.int32) @ layer["weights"].astype(np.int32) + layer["bias"]
    return saturate(requantize_wide(acc, layer["multiplier"], layer["shift"]), layer["relu"])[0]


def _out_name(layer):
    return layer.get("relu_name") or layer["name"]


class CModel:
    def __init__(self, ref, threads=1):
        self.lib, self.threads, self.layers = build_lib(), threads, []
        for l in ref.layers:
            d = dict(l)
            if l["op"] == "conv":
                k, _, ci, co = l["weights"].shape
                d["w_ok"] = np.ascontiguousarray(l["weights"].transpose(3, 0, 1, 2).reshape(co, -1))
                d["k"], d["co"] = k, co
                for key in ("bias", "multiplier", "shift"):
                    d[key] = np.ascontiguousarray(l[key], np.int32)
            self.layers.append(d)

    def run(self, q_hwc, times=None):
        """times: optional dict filled with {layer name: ms}."""
        v = {"input": np.ascontiguousarray(q_hwc, np.int8).reshape(32, 32, 3)}
        for l in self.layers:
            t0 = time.perf_counter()
            src = v[l["inputs"][0]]
            if l["op"] == "conv":
                h, w, ci = src.shape
                s = l["stride"]
                out = np.empty(((h + s - 1) // s, (w + s - 1) // s, l["co"]), np.int8)
                if self.lib.r8_conv(src, h, w, ci, l["w_ok"], l["bias"], l["multiplier"], l["shift"],
                                    l["co"], l["k"], s, int(bool(l["relu"])), out, self.threads):
                    raise ValueError("reduction too long for r8cpu.c")
            elif l["op"] == "add":
                other = v[l["inputs"][1]]
                out = np.empty_like(src)
                m, sh = l["multiplier"], l["shift"]
                self.lib.r8_add(src, other, src.size, int(m[0]), int(sh[0]), int(m[1]), int(sh[1]),
                                int(bool(l["relu"])), out)
            else:
                out = _tail(l, src)
            v[_out_name(l)] = out
            if times is not None:
                times[l["name"]] = (time.perf_counter() - t0) * 1e3
        return v


class BlasModel:
    def __init__(self, ref):
        self.layers = []
        for l in ref.layers:
            d = dict(l)
            if l["op"] == "conv":
                w = l["weights"].astype(np.int64)
                bound = 128 * np.abs(w).reshape(-1, w.shape[-1]).sum(axis=0).max()
                if bound >= 1 << 24:
                    raise OverflowError(f"{l['name']}: float32 GEMM would not be exact")
                d["w_f"] = np.ascontiguousarray(w.reshape(-1, w.shape[-1]), np.float32)
            self.layers.append(d)

    def run(self, q_hwc):
        requantize_wide, saturate = _integer()
        from resnet8.integer import same_padding
        v = {"input": np.asarray(q_hwc, np.int8).reshape(32, 32, 3)}
        for l in self.layers:
            src = v[l["inputs"][0]]
            if l["op"] == "conv":
                h, w, ci = src.shape
                k, s = l["weights"].shape[0], l["stride"]
                (t, b, le, r), (oh, ow) = same_padding(h, w, k, s)
                p = np.pad(src.astype(np.float32), ((t, b), (le, r), (0, 0)))
                cols = np.concatenate([p[ky:ky + oh * s:s, kx:kx + ow * s:s, :]
                                       for ky in range(k) for kx in range(k)], axis=2).reshape(oh * ow, -1)
                acc = (cols @ l["w_f"]).astype(np.int64) + l["bias"]
                out = saturate(requantize_wide(acc, l["multiplier"], l["shift"]), l["relu"]).reshape(oh, ow, -1)
            elif l["op"] == "add":
                a = requantize_wide(src, l["multiplier"][0], l["shift"][0])
                b = requantize_wide(v[l["inputs"][1]], l["multiplier"][1], l["shift"][1])
                out = saturate(a + b, bool(l["relu"]))
            else:
                out = _tail(l, src)
            v[_out_name(l)] = out
        return v
