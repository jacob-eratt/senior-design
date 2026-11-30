"""Hardware contract for the full-network R8 accelerator (interface version 1).

This module is shared by the fixture generator, the host tests and the board
application. It needs only NumPy and the exported model directory.

* `compile_model(model)` turns the 14 exported layer descriptors into the
  accelerator program, the tiled weight image and the per-channel parameter
  table, plus the activation-buffer allocation.
* `HwModel` executes that program with the exact tile order and integer
  arithmetic the RTL uses (27x26 K/C tiles, INT32 wrap-around accumulation,
  shared requantizer), recording every activation-memory write.
* `encode_*` produce the 32-byte DMA beats for each load kind.

Activation memory: 4 buffers x 1024 words, word = 26 INT8 lanes. A tensor of
shape HxWxC is stored as word (y*W + x)*G + g, lane l = channel g*26 + l,
G = ceil(C/26). Unused lanes are zero.
"""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import sys

import numpy as np

ROWS, COLS, LANES = 27, 26, 26
BUF_WORDS, NBUF = 1024, 4
ACT_WORDS = BUF_WORDS * NBUF
WMEM_ROWS = 12288
PMEM_ENTRIES = 1024
PROG_WORDS = 32
BEAT = 32
IFACE_ID = 0x52384E01  # "R8N" + interface version 1
MAGIC = 0xA5

OP_END, OP_CONV, OP_ADD, OP_POOL = 0, 1, 2, 3
KIND_PROG, KIND_WEIGHT, KIND_PARAM, KIND_ACT = 0, 1, 2, 3

LIVE_DEMO = Path(__file__).resolve().parents[2] / "live_demo"


def load_reference(model_dir=None):
    """Hash-checked export loader from the live_demo golden package."""
    if str(LIVE_DEMO) not in sys.path:
        sys.path.insert(0, str(LIVE_DEMO))
    from resnet8.export import load_export
    return load_export(Path(model_dir) if model_dir else LIVE_DEMO / "model")


def pil_compat():
    """Pillow < 9.1 (Ubuntu 22.04: 9.0.1) lacks Image.Resampling; alias the same LANCZOS filter."""
    from PIL import Image
    if not hasattr(Image, "Resampling"):
        import types
        Image.Resampling = types.SimpleNamespace(LANCZOS=Image.LANCZOS, BILINEAR=Image.BILINEAR,
                                                 NEAREST=Image.NEAREST, BICUBIC=Image.BICUBIC)


def groups(c):
    return (c + LANES - 1) // LANES


def wrap32(x):
    x = np.asarray(x, np.int64)
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def requant(x, m, s):
    """Exact RTL requantizer: INT32 x, positive multiplier, shift 0..63."""
    p = np.asarray(x, np.int64) * np.asarray(m, np.int64)   # |p| < 2**62
    s = np.asarray(s, np.int64)
    mag = np.abs(p)
    rnd = np.where(s == 0, 0, np.left_shift(np.int64(1), np.maximum(s, 1) - 1))
    r = np.right_shift(mag + rnd, s)
    return np.where(p < 0, -r, r)


def sat8(y, relu):
    return np.clip(np.asarray(y, np.int64), 0 if relu else -128, 127).astype(np.int8)


@dataclass
class Instr:
    op: int
    name: str = ""
    relu: bool = False
    k3: bool = False
    stride2: bool = False
    pad_top: int = 0
    pad_left: int = 0
    src: int = 0
    src2: int = 0
    dst: int = 0
    h: int = 0
    w: int = 0
    ho: int = 0
    wo: int = 0
    gin: int = 0
    gout: int = 0
    wbase: int = 0
    pbase: int = 0
    m0: int = 0
    s0: int = 0
    m1: int = 0
    s1: int = 0
    result_addr: int = 0

    def words(self):
        w0 = (self.op & 0xF) | (int(self.relu) << 4) | (int(self.k3) << 5) | (int(self.stride2) << 6) \
            | (self.pad_top << 7) | (self.pad_left << 8) | (self.src << 16) | (self.src2 << 18) \
            | (self.dst << 20) | (MAGIC << 24)
        w1 = self.h | (self.w << 8) | (self.ho << 16) | (self.wo << 24)
        w2 = self.gin | (self.gout << 8)
        w3 = self.wbase | (self.pbase << 16)
        w5 = self.s0 | (self.s1 << 8)
        return [w0, w1, w2, w3, self.m0, w5, self.m1, self.result_addr]


@dataclass
class Compiled:
    program: list
    weights: np.ndarray            # [rows, 26] int8, 27 rows per tile
    params: np.ndarray             # [entries, 3] int64: bias, mult, shift
    tensor_buf: dict               # tensor name -> buffer index
    tensor_shape: dict             # tensor name -> (h, w, c)
    passes: int = 0
    notes: list = field(default_factory=list)


def compile_model(model):
    layers = model.layers
    shapes = {"input": (32, 32, 3)}
    last_use = {}
    for i, layer in enumerate(layers):
        for n in layer["inputs"]:
            last_use[n] = i
    tensor_buf = {"input": 0}
    live = {"input"}
    program, tiles, params = [], [], []
    passes = 0

    def alloc(i, avoid):
        busy = {tensor_buf[t] for t in live if last_use.get(t, -1) >= i} | set(avoid)
        for b in range(NBUF):
            if b not in busy:
                return b
        raise RuntimeError("Out of activation buffers")

    for i, layer in enumerate(layers):
        op, name = layer["op"], layer["name"]
        srcs = layer["inputs"]
        h, w, ci = shapes[srcs[0]]
        src_bufs = [tensor_buf[s] for s in srcs]
        out_name = layer.get("relu_name", name)
        if op in ("conv", "dense"):
            wt = layer["weights"]
            if op == "dense":
                wt = wt.reshape(1, 1, *wt.shape)
                stride = 1
            else:
                stride = layer["stride"]
            k, co = wt.shape[0], wt.shape[3]
            oh, ow = (h + stride - 1) // stride, (w + stride - 1) // stride
            ph = max((oh - 1) * stride + k - h, 0)
            pw = max((ow - 1) * stride + k - w, 0)
            pt, pl = ph // 2, pw // 2
            gin, gout = groups(ci), groups(co)
            dst = alloc(i, src_bufs)
            ins = Instr(OP_CONV, name, relu=layer["relu"], k3=(k == 3), stride2=(stride == 2),
                        pad_top=pt, pad_left=pl, src=src_bufs[0], dst=dst, h=h, w=w, ho=oh, wo=ow,
                        gin=gin, gout=gout, wbase=len(tiles) * ROWS, pbase=len(params))
            for og in range(gout):
                for ky in range(k):
                    for kx in range(k):
                        for ig in range(gin):
                            t = np.zeros((ROWS, COLS), np.int8)
                            rs = slice(ig * LANES, min(ci, (ig + 1) * LANES))
                            cs = slice(og * COLS, min(co, (og + 1) * COLS))
                            blk = wt[ky, kx, rs, cs]
                            t[:blk.shape[0], :blk.shape[1]] = blk
                            tiles.append(t)
                            passes += 1
                for l in range(LANES):
                    ch = og * LANES + l
                    if ch < co:
                        params.append((int(layer["bias"][ch]), int(layer["multiplier"][ch]), int(layer["shift"][ch])))
                    else:
                        params.append((0, 0, 1))
            shapes[name] = (oh, ow, co)
        elif op == "add":
            dst = alloc(i, src_bufs)
            g = groups(ci)
            ins = Instr(OP_ADD, name, relu=True, src=src_bufs[0], src2=src_bufs[1], dst=dst, h=h, w=w,
                        ho=h, wo=w, gin=g, gout=g, m0=int(layer["multiplier"][0]), s0=int(layer["shift"][0]),
                        m1=int(layer["multiplier"][1]), s1=int(layer["shift"][1]))
            if shapes[srcs[1]] != shapes[srcs[0]]:
                raise ValueError("add shape mismatch")
            shapes[name] = shapes[out_name] = (h, w, ci)
        elif op == "avgpool":
            dst = alloc(i, src_bufs)
            g = groups(ci)
            ins = Instr(OP_POOL, name, relu=False, src=src_bufs[0], dst=dst, h=h, w=w, ho=1, wo=1,
                        gin=g, gout=g, m0=int(layer["multiplier"][0]), s0=int(layer["shift"][0]))
            shapes[name] = (1, 1, ci)
        else:
            raise ValueError(op)
        tensor_buf[out_name] = dst
        live.add(out_name)
        program.append(ins)
    final = layers[-1]["name"]
    program.append(Instr(OP_END, "end", result_addr=tensor_buf[final] * BUF_WORDS))
    if len(program) > PROG_WORDS:
        raise RuntimeError("Program too long")
    weights = np.concatenate(tiles).astype(np.int8)
    if len(weights) > WMEM_ROWS or len(params) > PMEM_ENTRIES:
        raise RuntimeError("Parameter memories too small")
    shapes["block1_relu"] = shapes["block1_add"]
    return Compiled(program, weights, np.asarray(params, np.int64), tensor_buf, shapes, passes)


def tensor_to_words(t):
    """HWC int8 tensor -> [H*W*G, 26] activation words."""
    t = np.asarray(t, np.int8)
    if t.ndim == 4:
        t = t[0]
    h, w, c = t.shape
    g = groups(c)
    out = np.zeros((h * w, g * LANES), np.int8)
    out[:, :c] = t.reshape(h * w, c)
    return out.reshape(h * w * g, LANES)


def words_to_tensor(words, shape):
    h, w, c = shape
    g = groups(c)
    a = np.asarray(words, np.int8).reshape(h * w, g * LANES)
    return a[:, :c].reshape(h, w, c)


class HwModel:
    """Instruction-level model of the RTL, tile by tile, with a write trace."""

    def __init__(self, compiled):
        self.c = compiled
        self.act = np.zeros((ACT_WORDS, LANES), np.int8)
        self.trace = []  # (instr index, address, word)
        self.stats = {"passes": 0, "vectors": 0, "ppu_ops": 0}

    def load_input(self, q_hwc):
        self.act[0:BUF_WORDS] = 0
        words = tensor_to_words(q_hwc)
        self.act[0:len(words)] = words

    def _write(self, idx, addr, word):
        self.act[addr] = word
        self.trace.append((idx, addr, np.asarray(word, np.int8).copy()))

    def run(self, max_instr=None):
        c = self.c
        for idx, ins in enumerate(c.program):
            if max_instr is not None and idx >= max_instr:
                break
            if ins.op == OP_END:
                return self.act[ins.result_addr].copy()
            sb, db = ins.src * BUF_WORDS, ins.dst * BUF_WORDS
            if ins.op == OP_CONV:
                k = 3 if ins.k3 else 1
                s = 2 if ins.stride2 else 1
                n = ins.ho * ins.wo
                tile = ins.wbase // ROWS
                pptr = ins.pbase
                for og in range(ins.gout):
                    acc = np.zeros((n, COLS), np.int64)
                    for ky in range(k):
                        for kx in range(k):
                            for ig in range(ins.gin):
                                wt = c.weights[tile * ROWS:(tile + 1) * ROWS].astype(np.int64)
                                tile += 1
                                vec = np.zeros((n, ROWS), np.int64)
                                for p in range(n):
                                    oy, ox = divmod(p, ins.wo)
                                    iy, ix = oy * s + ky - ins.pad_top, ox * s + kx - ins.pad_left
                                    if 0 <= iy < ins.h and 0 <= ix < ins.w:
                                        vec[p, :LANES] = self.act[sb + (iy * ins.w + ix) * ins.gin + ig]
                                acc = wrap32(acc + wrap32(vec @ wt))
                                self.stats["passes"] += 1
                                self.stats["vectors"] += n
                    prm = c.params[pptr:pptr + LANES]
                    pptr += LANES
                    x = wrap32(acc + prm[:, 0])
                    y = sat8(requant(x, prm[:, 1], prm[:, 2]), ins.relu)
                    for p in range(n):
                        self._write(idx, db + p * ins.gout + og, y[p])
                    self.stats["ppu_ops"] += n
            elif ins.op == OP_ADD:
                cnt = ins.h * ins.w * ins.gin
                a = self.act[sb:sb + cnt].astype(np.int64)
                b = self.act[ins.src2 * BUF_WORDS:ins.src2 * BUF_WORDS + cnt].astype(np.int64)
                part = wrap32(requant(a, ins.m0, ins.s0).astype(np.int64))
                tot = requant(b, ins.m1, ins.s1) + part
                y = sat8(tot, True)
                for a_ in range(cnt):
                    self._write(idx, db + a_, y[a_])
                self.stats["ppu_ops"] += 2 * cnt
            elif ins.op == OP_POOL:
                npos = ins.h * ins.w
                for g in range(ins.gin):
                    tot = np.zeros(LANES, np.int64)
                    for p in range(npos):
                        tot = wrap32(tot + self.act[sb + p * ins.gin + g])
                    y = sat8(requant(tot, ins.m0, ins.s0), False)
                    self._write(idx, db + g, y)
                self.stats["ppu_ops"] += ins.gin
        raise RuntimeError("Program ended without END")


def beat_words(words32):
    return np.asarray(words32, "<u4").tobytes().ljust(BEAT, b"\0")


def encode_program(compiled):
    return b"".join(beat_words(i.words()) for i in compiled.program)


def encode_rows(rows):
    rows = np.asarray(rows, np.int8)
    out = np.zeros((len(rows), BEAT), np.uint8)
    out[:, :rows.shape[1]] = rows.view(np.uint8)
    return out.tobytes()


def encode_params(params):
    out = np.zeros((len(params), BEAT), np.uint8)
    for i, (b, m, s) in enumerate(params):
        out[i, 0:4] = np.frombuffer(np.int32(b).tobytes(), np.uint8)
        out[i, 4:8] = np.frombuffer(np.uint32(m).tobytes(), np.uint8)
        out[i, 8] = s
    return out.tobytes()


def encode_input(q_hwc):
    return encode_rows(tensor_to_words(q_hwc))


def quantize_rgb(rgb_u8):
    """Input quantizer: scale 255/127, zero point 0, ties away -> q = round(x*127/255)."""
    x = np.asarray(rgb_u8, np.int64)
    q = (x * 127 * 2 + 255) // (2 * 255)   # exact ties-away for non-negative x
    return q.astype(np.int8)


def image_hash(blobs):
    h = hashlib.sha256()
    for b in blobs:
        h.update(b)
    return h.hexdigest()
