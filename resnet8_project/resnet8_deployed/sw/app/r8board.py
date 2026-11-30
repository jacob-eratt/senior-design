"""User-space access to the R8 accelerator through /dev/r8accel (r8accel.ko).

Structures mirror sw/kernel/r8accel_uapi.h. All numerics (program, tiling,
quantization) come from model/r8hw.py so host and fixtures cannot drift.
"""
import ctypes
import fcntl
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "model"))
import r8hw  # noqa: E402

TX_BYTES = 512 * 1024
RX_BYTES = 128 * 1024


class Load(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_uint32), ("addr", ctypes.c_uint32), ("count", ctypes.c_uint32),
                ("pad", ctypes.c_uint32), ("data", ctypes.c_uint64), ("dma_ns", ctypes.c_uint64)]


class Run(ctypes.Structure):
    _fields_ = [("start_pc", ctypes.c_uint32), ("max_instr", ctypes.c_uint32), ("timeout_ms", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("status", ctypes.c_uint32), ("error", ctypes.c_uint32),
                ("cycles", ctypes.c_uint32), ("feed", ctypes.c_uint32), ("passes", ctypes.c_uint32),
                ("ppu", ctypes.c_uint32), ("result", ctypes.c_uint32 * 7), ("pad", ctypes.c_uint32),
                ("run_ns", ctypes.c_uint64)]


class Infer(ctypes.Structure):
    _fields_ = [("frame", ctypes.c_uint64), ("timeout_ms", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("status", ctypes.c_uint32), ("error", ctypes.c_uint32), ("cycles", ctypes.c_uint32),
                ("pad", ctypes.c_uint32), ("result", ctypes.c_uint32 * 7), ("pad2", ctypes.c_uint32),
                ("load_ns", ctypes.c_uint64), ("run_ns", ctypes.c_uint64), ("total_ns", ctypes.c_uint64)]


class Dump(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_uint32), ("count", ctypes.c_uint32), ("data", ctypes.c_uint64),
                ("dma_ns", ctypes.c_uint64)]


class Reg(ctypes.Structure):
    _fields_ = [("offset", ctypes.c_uint32), ("value", ctypes.c_uint32)]


def _ioc(d, nr, size):
    return (d << 30) | (size << 16) | (ord("R") << 8) | nr


IOC_LOAD = _ioc(3, 1, ctypes.sizeof(Load))
IOC_RUN = _ioc(3, 2, ctypes.sizeof(Run))
IOC_INFER = _ioc(3, 3, ctypes.sizeof(Infer))
IOC_DUMP = _ioc(3, 4, ctypes.sizeof(Dump))
IOC_RESET = _ioc(0, 5, 0)
IOC_RDREG = _ioc(3, 6, ctypes.sizeof(Reg))
IOC_WRREG = _ioc(1, 7, ctypes.sizeof(Reg))

REG = {"ID": 0x00, "CONFIG": 0x04, "STATUS": 0x0C, "ERROR": 0x10, "RUN_CYCLES": 0x50, "FEED": 0x54,
       "PASSES": 0x58, "PPU": 0x5C, "RUNS": 0x60, "SCRATCH": 0x68}
CLOCK_HZ = 100_000_000


def result_lanes(words):
    raw = b"".join(int(w).to_bytes(4, "little") for w in words)[:26]
    return np.frombuffer(raw, np.int8).copy()


class R8Device:
    def __init__(self, path="/dev/r8accel"):
        self.fd = os.open(path, os.O_RDWR)
        self.param_load = {}

    def close(self):
        os.close(self.fd)

    def reg(self, name_or_off):
        r = Reg(REG.get(name_or_off, name_or_off), 0)
        fcntl.ioctl(self.fd, IOC_RDREG, r)
        return r.value

    def reset(self):
        fcntl.ioctl(self.fd, IOC_RESET)

    def load(self, kind, addr, beats):
        beats = bytes(beats)
        assert len(beats) % r8hw.BEAT == 0
        total_ns = 0
        step = TX_BYTES
        for off in range(0, len(beats), step):
            chunk = beats[off:off + step]
            buf = ctypes.create_string_buffer(chunk, len(chunk))
            a = Load(kind, addr + off // r8hw.BEAT, len(chunk) // r8hw.BEAT, 0, ctypes.addressof(buf), 0)
            fcntl.ioctl(self.fd, IOC_LOAD, a)
            total_ns += a.dma_ns
        return total_ns

    def load_parameters(self, compiled):
        """Cold path: program, weight tiles and channel parameters (once per boot/bitstream)."""
        t0 = time.perf_counter()
        prog, weights, params = (r8hw.encode_program(compiled), r8hw.encode_rows(compiled.weights),
                                 r8hw.encode_params(compiled.params))
        ns = {"prog": self.load(r8hw.KIND_PROG, 0, prog),
              "weights": self.load(r8hw.KIND_WEIGHT, 0, weights),
              "params": self.load(r8hw.KIND_PARAM, 0, params)}
        self.param_load = {"bytes": len(prog) + len(weights) + len(params),
                           "dma_ns": ns, "wall_s": time.perf_counter() - t0,
                           "sha256": r8hw.image_hash([prog, weights, params])}
        return self.param_load

    def infer(self, q_hwc, timeout_ms=0, mmio_input=False):
        """One quantized 32x32x3 frame in, ten INT8 logits out (plus hardware timing)."""
        px = np.ascontiguousarray(np.asarray(q_hwc, np.int8).reshape(32, 32, 3))
        a = Infer(px.ctypes.data, timeout_ms, 1 if mmio_input else 0)
        fcntl.ioctl(self.fd, IOC_INFER, a)
        lanes = result_lanes(a.result)
        return lanes[:10], {"cycles": a.cycles, "load_ns": a.load_ns, "run_ns": a.run_ns,
                            "ioctl_ns": a.total_ns, "status": a.status, "error": a.error}

    def run(self, start_pc=0, max_instr=0, timeout_ms=0):
        a = Run(start_pc, max_instr, timeout_ms, 0)
        fcntl.ioctl(self.fd, IOC_RUN, a)
        return a

    def dump(self, addr, count):
        buf = ctypes.create_string_buffer(count * r8hw.BEAT)
        a = Dump(addr, count, ctypes.addressof(buf), 0)
        fcntl.ioctl(self.fd, IOC_DUMP, a)
        words = np.frombuffer(buf.raw, np.uint8).reshape(count, r8hw.BEAT)[:, :r8hw.LANES]
        return words.view(np.int8).copy(), a.dma_ns


def load_model_and_program():
    ref = r8hw.load_reference()
    return ref, r8hw.compile_model(ref)
