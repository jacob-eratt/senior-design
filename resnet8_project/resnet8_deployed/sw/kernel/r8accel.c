// SPDX-License-Identifier: GPL-2.0
/*
 * r8accel: Linux bridge for the R8 full-network INT8 ResNet-8 accelerator
 * (interface v1) on KV260. Uses the in-kernel Xilinx AXI DMA dmaengine driver
 * ("tx" = MM2S -> S_AXIS loader, "rx" = S2MM <- M_AXIS dump) with coherent
 * buffers owned by the DMA channel's device, and the accelerator AXI-Lite
 * registers. One user at a time is serialized by a mutex; every wait has a
 * timeout followed by DMA terminate + accelerator soft reset.
 */
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/dmaengine.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "r8accel_uapi.h"

#define R_ID         0x00
#define R_STATUS     0x0C
#define R_ERROR      0x10
#define R_IRQ_EN     0x14
#define R_IRQ_ST     0x18
#define R_CONTROL    0x08
#define R_LOAD_KIND  0x20
#define R_LOAD_ADDR  0x24
#define R_LOAD_COUNT 0x28
#define R_DUMP_ADDR  0x30
#define R_DUMP_COUNT 0x34
#define R_MMIO_DATA  0x3C
#define R_RUN_PC     0x40
#define R_RUN_MAX    0x44
#define R_RUN_CYCLES 0x50
#define R_FEED       0x54
#define R_PASSES     0x58
#define R_PPU        0x5C
#define R_RESULT0    0x80
#define IFACE_ID     0x52384E01

#define C_START BIT(0)
#define C_LOAD  BIT(1)
#define C_DUMP  BIT(2)
#define C_RESET BIT(3)
#define S_IDLE      BIT(0)
#define S_RUN_DONE  BIT(4)
#define S_LOAD_DONE BIT(5)
#define S_DUMP_DONE BIT(6)
#define S_ERROR     BIT(7)

#define TX_BYTES (512 * 1024)	/* >= 12288 weight beats * 32 */
#define RX_BYTES (128 * 1024)	/* 4096 activation words * 32 */

static unsigned int default_timeout_ms = 1000;
module_param(default_timeout_ms, uint, 0644);
MODULE_PARM_DESC(default_timeout_ms, "timeout for DMA and runs when the caller passes 0");
static bool use_irq = true;
module_param(use_irq, bool, 0644);
MODULE_PARM_DESC(use_irq, "wait for RUN_DONE with the accelerator interrupt (else poll)");

struct r8dev {
	struct device *dev;
	void __iomem *regs;
	struct dma_chan *tx, *rx;
	void *tx_buf, *rx_buf;
	dma_addr_t tx_dma, rx_dma;
	int irq;
	struct completion run_done;
	struct mutex lock;
	struct miscdevice misc;
	u8 frame[R8_FRAME_BYTES];	/* INFER staging, protected by lock */
};

static inline u32 rd(struct r8dev *r, u32 off) { return ioread32(r->regs + off); }
static inline void wr(struct r8dev *r, u32 off, u32 v) { iowrite32(v, r->regs + off); }

static void r8_soft_reset(struct r8dev *r)
{
	dmaengine_terminate_sync(r->tx);
	dmaengine_terminate_sync(r->rx);
	wr(r, R_CONTROL, C_RESET);
	(void)rd(r, R_STATUS);
}

static int r8_poll(struct r8dev *r, u32 bit, unsigned int timeout_ms)
{
	ktime_t end = ktime_add_ms(ktime_get(), timeout_ms);
	u32 s;

	for (;;) {
		s = rd(r, R_STATUS);
		if (s & S_ERROR)
			return -EIO;
		if (s & bit)
			return 0;
		if (ktime_after(ktime_get(), end))
			return -ETIMEDOUT;
		cpu_relax();
	}
}

static void r8_dma_cb(void *arg) { complete(arg); }

static int r8_dma(struct r8dev *r, struct dma_chan *ch, dma_addr_t a, size_t len,
		  enum dma_transfer_direction dir, unsigned int timeout_ms)
{
	struct dma_async_tx_descriptor *d;
	DECLARE_COMPLETION_ONSTACK(done);
	dma_cookie_t ck;

	d = dmaengine_prep_slave_single(ch, a, len, dir, DMA_PREP_INTERRUPT | DMA_CTRL_ACK);
	if (!d)
		return -ENOMEM;
	d->callback = r8_dma_cb;
	d->callback_param = &done;
	ck = dmaengine_submit(d);
	if (dma_submit_error(ck))
		return -EIO;
	dma_async_issue_pending(ch);
	if (!wait_for_completion_timeout(&done, msecs_to_jiffies(timeout_ms))) {
		dmaengine_terminate_sync(ch);
		return -ETIMEDOUT;
	}
	return dma_async_is_tx_complete(ch, ck, NULL, NULL) == DMA_COMPLETE ? 0 : -EIO;
}

/* Arm the loader and stream count beats already in tx_buf. */
static int r8_load_beats(struct r8dev *r, u32 kind, u32 addr, u32 count, unsigned int tmo)
{
	int ret;

	wr(r, R_LOAD_KIND, kind);
	wr(r, R_LOAD_ADDR, addr);
	wr(r, R_LOAD_COUNT, count);
	wr(r, R_CONTROL, C_LOAD);
	ret = r8_dma(r, r->tx, r->tx_dma, (size_t)count * R8_BEAT, DMA_MEM_TO_DEV, tmo);
	if (!ret)
		ret = r8_poll(r, S_LOAD_DONE, tmo);
	return ret;
}

static int r8_run(struct r8dev *r, u32 pc, u32 max, unsigned int tmo, u64 *ns)
{
	ktime_t t0;
	int ret;

	wr(r, R_RUN_PC, pc);
	wr(r, R_RUN_MAX, max);
	reinit_completion(&r->run_done);
	wr(r, R_IRQ_ST, 0xF);
	wr(r, R_IRQ_EN, (use_irq && r->irq > 0) ? 0x9 : 0);
	t0 = ktime_get();
	wr(r, R_CONTROL, C_START);
	if (use_irq && r->irq > 0) {
		if (!wait_for_completion_timeout(&r->run_done, msecs_to_jiffies(tmo)))
			ret = -ETIMEDOUT;
		else
			ret = (rd(r, R_STATUS) & S_ERROR) ? -EIO :
			      (rd(r, R_STATUS) & S_RUN_DONE) ? 0 : -EIO;
	} else {
		ret = r8_poll(r, S_RUN_DONE, tmo);
	}
	*ns = ktime_to_ns(ktime_sub(ktime_get(), t0));
	wr(r, R_IRQ_EN, 0);
	return ret;
}

static irqreturn_t r8_isr(int irq, void *p)
{
	struct r8dev *r = p;
	u32 st = rd(r, R_IRQ_ST) & rd(r, R_IRQ_EN);

	if (!st)
		return IRQ_NONE;
	wr(r, R_IRQ_EN, 0);
	wr(r, R_IRQ_ST, st);
	complete(&r->run_done);
	return IRQ_HANDLED;
}

static void r8_fill_result(struct r8dev *r, u32 *res)
{
	int i;

	for (i = 0; i < 7; i++)
		res[i] = rd(r, R_RESULT0 + 4 * i);
}

static long r8_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct r8dev *r = container_of(f->private_data, struct r8dev, misc);
	void __user *up = (void __user *)arg;
	long ret = 0;

	if (mutex_lock_interruptible(&r->lock))
		return -ERESTARTSYS;
	switch (cmd) {
	case R8_IOC_LOAD: {
		struct r8_load a;
		ktime_t t0;

		if (copy_from_user(&a, up, sizeof(a))) { ret = -EFAULT; break; }
		if (a.kind > 3 || !a.count || (u64)a.count * R8_BEAT > TX_BYTES) { ret = -EINVAL; break; }
		if (copy_from_user(r->tx_buf, u64_to_user_ptr(a.data), (size_t)a.count * R8_BEAT)) {
			ret = -EFAULT; break;
		}
		t0 = ktime_get();
		ret = r8_load_beats(r, a.kind, a.addr, a.count, default_timeout_ms);
		a.dma_ns = ktime_to_ns(ktime_sub(ktime_get(), t0));
		if (ret)
			r8_soft_reset(r);
		if (copy_to_user(up, &a, sizeof(a)))
			ret = -EFAULT;
		break;
	}
	case R8_IOC_RUN: {
		struct r8_run a;
		unsigned int tmo;

		if (copy_from_user(&a, up, sizeof(a))) { ret = -EFAULT; break; }
		tmo = a.timeout_ms ? a.timeout_ms : default_timeout_ms;
		ret = r8_run(r, a.start_pc, a.max_instr, tmo, &a.run_ns);
		a.status = rd(r, R_STATUS);
		a.error = rd(r, R_ERROR);
		a.cycles = rd(r, R_RUN_CYCLES);
		a.feed = rd(r, R_FEED);
		a.passes = rd(r, R_PASSES);
		a.ppu = rd(r, R_PPU);
		r8_fill_result(r, a.result);
		if (ret)
			r8_soft_reset(r);
		if (copy_to_user(up, &a, sizeof(a)))
			ret = -EFAULT;
		break;
	}
	case R8_IOC_INFER: {
		struct r8_infer a;
		u8 *px = r->frame;
		unsigned int tmo, i, w;
		ktime_t t0, t1;
		u8 *beat = r->tx_buf;

		if (copy_from_user(&a, up, sizeof(a))) { ret = -EFAULT; break; }
		tmo = a.timeout_ms ? a.timeout_ms : default_timeout_ms;
		t0 = ktime_get();
		if (copy_from_user(px, u64_to_user_ptr(a.frame), R8_FRAME_BYTES)) { ret = -EFAULT; break; }
		if (a.flags & R8_INFER_MMIO_INPUT) {
			wr(r, R_LOAD_KIND, R8_KIND_ACT);
			wr(r, R_LOAD_ADDR, 0);
			wr(r, R_LOAD_COUNT, 1024);
			wr(r, R_CONTROL, C_LOAD);
			for (i = 0; i < 1024; i++) {
				wr(r, R_MMIO_DATA, px[3 * i] | px[3 * i + 1] << 8 | px[3 * i + 2] << 16);
				for (w = 1; w < 8; w++)
					wr(r, R_MMIO_DATA, 0);
			}
			ret = r8_poll(r, S_LOAD_DONE, tmo);
		} else {
			memset(beat, 0, 1024 * R8_BEAT);
			for (i = 0; i < 1024; i++)
				memcpy(beat + i * R8_BEAT, px + 3 * i, 3);
			ret = r8_load_beats(r, R8_KIND_ACT, 0, 1024, tmo);
		}
		t1 = ktime_get();
		a.load_ns = ktime_to_ns(ktime_sub(t1, t0));
		if (!ret)
			ret = r8_run(r, 0, 0, tmo, &a.run_ns);
		a.status = rd(r, R_STATUS);
		a.error = rd(r, R_ERROR);
		a.cycles = rd(r, R_RUN_CYCLES);
		r8_fill_result(r, a.result);
		a.total_ns = ktime_to_ns(ktime_sub(ktime_get(), t0));
		if (ret)
			r8_soft_reset(r);
		if (copy_to_user(up, &a, sizeof(a)))
			ret = -EFAULT;
		break;
	}
	case R8_IOC_DUMP: {
		struct r8_dump a;
		ktime_t t0;

		if (copy_from_user(&a, up, sizeof(a))) { ret = -EFAULT; break; }
		if (!a.count || (u64)a.count * R8_BEAT > RX_BYTES) { ret = -EINVAL; break; }
		t0 = ktime_get();
		{
			struct dma_async_tx_descriptor *d;
			DECLARE_COMPLETION_ONSTACK(done);
			dma_cookie_t ck;

			/* S2MM must be armed before the stream starts. */
			d = dmaengine_prep_slave_single(r->rx, r->rx_dma, (size_t)a.count * R8_BEAT,
							DMA_DEV_TO_MEM, DMA_PREP_INTERRUPT | DMA_CTRL_ACK);
			if (!d) { ret = -ENOMEM; break; }
			d->callback = r8_dma_cb;
			d->callback_param = &done;
			ck = dmaengine_submit(d);
			dma_async_issue_pending(r->rx);
			wr(r, R_DUMP_ADDR, a.addr);
			wr(r, R_DUMP_COUNT, a.count);
			wr(r, R_CONTROL, C_DUMP);
			if (!wait_for_completion_timeout(&done, msecs_to_jiffies(default_timeout_ms)))
				ret = -ETIMEDOUT;
			else if (dma_async_is_tx_complete(r->rx, ck, NULL, NULL) != DMA_COMPLETE)
				ret = -EIO;
			else
				ret = r8_poll(r, S_DUMP_DONE, default_timeout_ms);
		}
		a.dma_ns = ktime_to_ns(ktime_sub(ktime_get(), t0));
		if (ret) {
			r8_soft_reset(r);
		} else if (copy_to_user(u64_to_user_ptr(a.data), r->rx_buf, (size_t)a.count * R8_BEAT)) {
			ret = -EFAULT;
		}
		if (copy_to_user(up, &a, sizeof(a)))
			ret = -EFAULT;
		break;
	}
	case R8_IOC_RESET:
		r8_soft_reset(r);
		break;
	case R8_IOC_RDREG:
	case R8_IOC_WRREG: {
		struct r8_reg a;

		if (copy_from_user(&a, up, sizeof(a))) { ret = -EFAULT; break; }
		if (a.offset > 0xFC || (a.offset & 3)) { ret = -EINVAL; break; }
		if (cmd == R8_IOC_WRREG) {
			wr(r, a.offset, a.value);
		} else {
			a.value = rd(r, a.offset);
			if (copy_to_user(up, &a, sizeof(a)))
				ret = -EFAULT;
		}
		break;
	}
	default:
		ret = -ENOTTY;
	}
	mutex_unlock(&r->lock);
	return ret;
}

static const struct file_operations r8_fops = {
	.owner = THIS_MODULE,
	.unlocked_ioctl = r8_ioctl,
	.compat_ioctl = compat_ptr_ioctl,
};

static int r8_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct r8dev *r;
	u32 id;
	int ret;

	r = devm_kzalloc(dev, sizeof(*r), GFP_KERNEL);
	if (!r)
		return -ENOMEM;
	r->dev = dev;
	mutex_init(&r->lock);
	init_completion(&r->run_done);
	r->regs = devm_platform_ioremap_resource(pdev, 0);
	if (IS_ERR(r->regs))
		return PTR_ERR(r->regs);
	id = rd(r, R_ID);
	if (id != IFACE_ID) {
		dev_err(dev, "interface ID %08x, expected %08x (wrong bitstream?)\n", id, IFACE_ID);
		return -ENODEV;
	}
	wr(r, R_CONTROL, C_RESET);
	r->tx = dma_request_chan(dev, "tx");
	if (IS_ERR(r->tx))
		return dev_err_probe(dev, PTR_ERR(r->tx), "no tx DMA channel\n");
	r->rx = dma_request_chan(dev, "rx");
	if (IS_ERR(r->rx)) {
		ret = dev_err_probe(dev, PTR_ERR(r->rx), "no rx DMA channel\n");
		goto err_tx;
	}
	r->tx_buf = dma_alloc_coherent(r->tx->device->dev, TX_BYTES, &r->tx_dma, GFP_KERNEL);
	r->rx_buf = dma_alloc_coherent(r->rx->device->dev, RX_BYTES, &r->rx_dma, GFP_KERNEL);
	if (!r->tx_buf || !r->rx_buf) {
		ret = -ENOMEM;
		goto err_buf;
	}
	r->irq = platform_get_irq_optional(pdev, 0);
	if (r->irq > 0) {
		ret = devm_request_irq(dev, r->irq, r8_isr, 0, "r8accel", r);
		if (ret)
			r->irq = 0;
	}
	r->misc.minor = MISC_DYNAMIC_MINOR;
	r->misc.name = "r8accel";
	r->misc.fops = &r8_fops;
	r->misc.parent = dev;
	r->misc.mode = 0660;
	ret = misc_register(&r->misc);
	if (ret)
		goto err_buf;
	platform_set_drvdata(pdev, r);
	dev_info(dev, "R8 accelerator id %08x, irq %d, tx %pad rx %pad\n", id, r->irq, &r->tx_dma, &r->rx_dma);
	return 0;
err_buf:
	if (r->tx_buf)
		dma_free_coherent(r->tx->device->dev, TX_BYTES, r->tx_buf, r->tx_dma);
	if (r->rx_buf)
		dma_free_coherent(r->rx->device->dev, RX_BYTES, r->rx_buf, r->rx_dma);
	dma_release_channel(r->rx);
err_tx:
	dma_release_channel(r->tx);
	return ret;
}

static int r8_remove(struct platform_device *pdev)
{
	struct r8dev *r = platform_get_drvdata(pdev);

	misc_deregister(&r->misc);
	r8_soft_reset(r);
	dma_free_coherent(r->tx->device->dev, TX_BYTES, r->tx_buf, r->tx_dma);
	dma_free_coherent(r->rx->device->dev, RX_BYTES, r->rx_buf, r->rx_dma);
	dma_release_channel(r->rx);
	dma_release_channel(r->tx);
	return 0;
}

static const struct of_device_id r8_of_match[] = {
	{ .compatible = "ece364d,r8-accel-1.0" },
	{ }
};
MODULE_DEVICE_TABLE(of, r8_of_match);

static struct platform_driver r8_driver = {
	.probe = r8_probe,
	.remove = r8_remove,
	.driver = { .name = "r8accel", .of_match_table = r8_of_match },
};
module_platform_driver(r8_driver);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("R8 INT8 ResNet-8 accelerator DMA bridge (interface v1)");
