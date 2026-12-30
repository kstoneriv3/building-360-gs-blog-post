// Build stable left/right masks, one word per warp. Prefix sums are computed
// by torch on the same stream. In particular a footprint may wrap both ways.
#include <cuda_runtime.h>

namespace {
__global__ void footprints(int n, int w, const float2 *uv, const float *xx,
                           const float *yy, const float *a, const float *d,
                           int2 *r, unsigned *mask, int *count, int tight) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int i = blockIdx.y * n + j;
  int warp = j >> 5, warps = (n + 31) >> 5;
  if (warp >= warps) return;
  bool left = false, right = false;
  if (j < n) {
    int2 radius = make_int2(0, 0);
    if (!(a[i] < 1.f / 255.f || d[i] < 1e-4f)) {
      // The rasterizer drops alpha below 1/255, so a faint splat ends at sqrt(2 ln(255 a)) deviations.
      // The small margin covers float rounding. 3.34 stays the upper limit, as in the reference.
      float m = tight ? fminf(3.34f, sqrtf(2.f * logf(fmaxf(1.f, 255.f * a[i]))) * 1.0001f + 1e-3f) : 3.34f;
      radius.x = int(fminf(float(w), ceilf(m * sqrtf(xx[i]))));
      radius.y = int(fminf(float(w), ceilf(m * sqrtf(yy[i]))));
    }
    r[i] = radius;
    float x = uv[i].x;
    left = x < radius.x;
    right = x + radius.x > w;
  }
  unsigned l = __ballot_sync(0xffffffff, left);
  unsigned h = __ballot_sync(0xffffffff, right);
  if ((j & 31) == 0) {
    int base = 2 * blockIdx.y * warps + warp;
    mask[base] = l;
    mask[base + warps] = h;
    count[base] = __popc(l);
    count[base + warps] = __popc(h);
  }
}

__global__ void scatter(int n, int w, int stride, const unsigned *mask,
                        const int *end, long long *idx, long long *dst,
                        float *shift) {
  int warps = (n + 31) >> 5;
  int base = 2 * blockIdx.y * warps;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= 2 * warps) return;
  unsigned m = mask[base + t];
  if (!m) return;
  int pos = end[base + t] - __popc(m);
  int start = base ? end[base - 1] : 0;
  while (m) {
    idx[pos] = blockIdx.y * n + (t % warps) * 32 + __ffs(m) - 1;
    dst[pos] = blockIdx.y * stride + n + pos - start;
    shift[pos++] = t < warps ? w : -w;
    m &= m - 1;
  }
}
} // namespace

extern "C" int seam_bounds(int b, int n, int w, const float2 *uv, const float *xx,
                           const float *yy, const float *a, const float *d,
                           int2 *r, unsigned *mask, int *count, int tight,
                           cudaStream_t stream) {
  footprints<<<dim3((n+255)/256, b), 256, 0, stream>>>(
      n,w,uv,xx,yy,a,d,r,mask,count,tight);
  return cudaGetLastError();
}

extern "C" int seam_indices(int b, int n, int w, int stride, const unsigned *mask,
                            const int *end, long long *idx, long long *dst,
                            float *shift, cudaStream_t stream) {
  scatter<<<dim3((2*((n+31)/32)+255)/256,b), 256, 0, stream>>>(
      n,w,stride,mask,end,idx,dst,shift);
  return cudaGetLastError();
}
