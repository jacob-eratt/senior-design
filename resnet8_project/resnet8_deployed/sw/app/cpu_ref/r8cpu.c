/*
 * CPU-only ResNet-8 kernels for the Cortex-A53 baseline (bit-exact with
 * live_demo/resnet8/integer.py): INT8 x INT8 -> INT32 accumulate, INT64
 * requantization with round-half-away and saturation, TF SAME padding.
 * Build: gcc -O3 -mcpu=cortex-a53 -fopenmp -shared -fPIC r8cpu.c -o libr8cpu.so
 */
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_K 1024

static inline int64_t rq_wide(int64_t acc, int32_t m, int32_t s)
{
	int64_t p = acc * (int64_t)m;
	int64_t r = ((p < 0 ? -p : p) + ((int64_t)1 << (s - 1))) >> s;
	return p < 0 ? -r : r;
}

static inline int32_t rq(int64_t acc, int32_t m, int32_t s, int32_t lo)
{
	int64_t r = rq_wide(acc, m, s);
	if (r < lo)
		r = lo;
	if (r > 127)
		r = 127;
	return (int32_t)r;
}

/* x: HWC int8 [h][w][ci]; wt: [co][k*k*ci] (ky,kx,ci order); out: HWC int8 [oh][ow][co]. */
int r8_conv(const int8_t *x, int h, int w, int ci, const int8_t *wt, const int32_t *bias,
	    const int32_t *mult, const int32_t *shift, int co, int k, int stride, int relu,
	    int8_t *out, int nthreads)
{
	int oh = (h + stride - 1) / stride, ow = (w + stride - 1) / stride;
	int ph = (oh - 1) * stride + k - h, pw = (ow - 1) * stride + k - w;
	int top = (ph > 0 ? ph : 0) / 2, left = (pw > 0 ? pw : 0) / 2;
	int K = k * k * ci, lo = relu ? 0 : -128;
	if (K > MAX_K)
		return -1;
#pragma omp parallel for num_threads(nthreads) schedule(static)
	for (int oy = 0; oy < oh; oy++) {
		int8_t patch[MAX_K] __attribute__((aligned(16)));
		for (int ox = 0; ox < ow; ox++) {
			int8_t *p = patch;
			for (int ky = 0; ky < k; ky++) {
				int iy = oy * stride + ky - top;
				for (int kx = 0; kx < k; kx++, p += ci) {
					int ix = ox * stride + kx - left;
					if (iy < 0 || iy >= h || ix < 0 || ix >= w)
						memset(p, 0, ci);
					else
						memcpy(p, x + ((size_t)iy * w + ix) * ci, ci);
				}
			}
			int8_t *o = out + ((size_t)oy * ow + ox) * co;
			for (int oc = 0; oc < co; oc++) {
				const int8_t *wr = wt + (size_t)oc * K;
				int32_t acc = 0;
				for (int i = 0; i < K; i++)
					acc += (int32_t)patch[i] * (int32_t)wr[i];
				o[oc] = (int8_t)rq((int64_t)acc + bias[oc], mult[oc], shift[oc], lo);
			}
		}
	}
	return 0;
}

/* Residual add: requantize both INT8 branches to the common scale, add wide, then clip/ReLU. */
void r8_add(const int8_t *a, const int8_t *b, int n, int32_t m0, int32_t s0, int32_t m1, int32_t s1,
	    int relu, int8_t *out)
{
	int64_t lo = relu ? 0 : -128;
	for (int i = 0; i < n; i++) {
		int64_t t = rq_wide(a[i], m0, s0) + rq_wide(b[i], m1, s1);
		out[i] = (int8_t)(t < lo ? lo : t > 127 ? 127 : t);
	}
}
