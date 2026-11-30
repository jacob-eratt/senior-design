/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
/* User API of /dev/r8accel (R8 full-network accelerator, interface v1). */
#ifndef R8ACCEL_UAPI_H
#define R8ACCEL_UAPI_H
#include <linux/ioctl.h>
#include <linux/types.h>

#define R8_KIND_PROG   0
#define R8_KIND_WEIGHT 1
#define R8_KIND_PARAM  2
#define R8_KIND_ACT    3
#define R8_BEAT        32
#define R8_FRAME_BYTES 3072	/* 32x32x3 quantized INT8, HWC */

struct r8_load {		/* in: kind/addr/count beats, data -> count*32 bytes */
	__u32 kind, addr, count, pad;
	__u64 data;
	__u64 dma_ns;		/* out: MM2S submit -> completion + LOAD_DONE */
};

struct r8_run {
	__u32 start_pc, max_instr, timeout_ms, flags;
	__u32 status, error, cycles, feed, passes, ppu;	/* out */
	__u32 result[7];	/* out: RESULT0..6 (26 INT8 lanes) */
	__u32 pad;
	__u64 run_ns;		/* out: START write -> RUN_DONE observed */
};

#define R8_INFER_MMIO_INPUT 1u	/* diagnostic: write the frame via MMIO_DATA, no DMA */
struct r8_infer {
	__u64 frame;		/* in: 3072 bytes quantized INT8 HWC */
	__u32 timeout_ms, flags;
	__u32 status, error, cycles, pad;	/* out */
	__u32 result[7];	/* out: logits in lanes 0..9 */
	__u32 pad2;
	__u64 load_ns, run_ns, total_ns;	/* out */
};

struct r8_dump {		/* in: activation address/count words; data <- count*32 bytes */
	__u32 addr, count;
	__u64 data;
	__u64 dma_ns;		/* out */
};

struct r8_reg {
	__u32 offset, value;
};

#define R8_IOC_LOAD   _IOWR('R', 1, struct r8_load)
#define R8_IOC_RUN    _IOWR('R', 2, struct r8_run)
#define R8_IOC_INFER  _IOWR('R', 3, struct r8_infer)
#define R8_IOC_DUMP   _IOWR('R', 4, struct r8_dump)
#define R8_IOC_RESET  _IO('R', 5)
#define R8_IOC_RDREG  _IOWR('R', 6, struct r8_reg)
#define R8_IOC_WRREG  _IOW('R', 7, struct r8_reg)
#endif
