// Fused angular mean and covariance, fixed rotation and camera center.
// R stores camera-to-world. The two local Jacobian rows are A and B in world
// space.
#include <cmath>
#include <cuda_runtime.h>
namespace {
template <bool backward>
__global__ void erp(int count, float width, const float *delta,
                    const float *cov, const float *R, float *uv, float *v,
                    float *d, float *gd, float *gc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float f = width / 6.283185307179586f;
  const float *p = delta + i * 3, *C = cov + i * 9;
  float q[3] = {};
#pragma unroll
  for (int j = 0; j < 3; j++)
    q[j] = p[0] * R[j] + p[1] * R[3 + j] + p[2] * R[6 + j];
  float x = q[0], y = q[1], z = q[2], h2 = fmaxf(x * x + z * z, 1e-14f),
        h = sqrtf(h2), r = h2 + y * y;
  float a[3] = {f * z / h2, 0, -f * x / h2},
        b[3] = {-f * x * y / (h * r), f * h / r, -f * z * y / (h * r)};
  float A[3] = {}, B[3] = {};
#pragma unroll
  for (int j = 0; j < 3; j++) {
#pragma unroll
    for (int k = 0; k < 3; k++) {
      A[j] += R[3 * j + k] * a[k];
      B[j] += R[3 * j + k] * b[k];
    }
  }
  if constexpr (!backward) {
    uv[i * 2] = width * .5f + atan2f(x, z) * f;
    uv[i * 2 + 1] = width * .25f + atan2f(y, h) * f;
    d[i] = sqrtf(r);
    float xx = 0, yy = 0, xy = 0;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      float ca = 0, cb = 0;
#pragma unroll
      for (int k = 0; k < 3; k++) {
        ca += C[3 * j + k] * A[k];
        cb += C[3 * j + k] * B[k];
      }
      xx += A[j] * ca;
      yy += B[j] * cb;
      xy += A[j] * cb;
    }
    v[3 * i] = xx;
    v[3 * i + 1] = yy;
    v[3 * i + 2] = xy;
  } else {
    float u = v[3 * i], t = v[3 * i + 1], s = v[3 * i + 2], ga[3] = {},
          gb[3] = {};
#pragma unroll
    for (int j = 0; j < 3; j++) {
      float da = 0, db = 0;
#pragma unroll
      for (int k = 0; k < 3; k++) {
        float m = C[3 * j + k], n = C[3 * k + j];
        da += u * (m + n) * A[k] + s * m * B[k];
        db += t * (m + n) * B[k] + s * n * A[k];
        gc[9 * i + 3 * j + k] =
            u * A[j] * A[k] + t * B[j] * B[k] + s * A[j] * B[k];
      }
#pragma unroll
      for (int k = 0; k < 3; k++) {
        ga[k] += R[3 * j + k] * da;
        gb[k] += R[3 * j + k] * db;
      }
    }
    float xx = -2 * f * x * z / (h2 * h2), xz = f * (x * x - z * z) / (h2 * h2);
    float hh = 2 * f * h * y / (r * r), hy = f * (y * y - h2) / (r * r);
    float hx = x / h, hz = z / h, gh = hx * gb[0] + hz * gb[2],
          rad = hh * gh + hy * gb[1], perp = -f * y / (r * h);
    float g[3] = {xx * ga[0] + xz * ga[2] + hx * rad + perp * (gb[0] - hx * gh),
                  hy * gh - hh * gb[1],
                  xz * ga[0] - xx * ga[2] + hz * rad +
                      perp * (gb[2] - hz * gh)};
#pragma unroll
    for (int j = 0; j < 3; j++)
      g[j] += a[j] * uv[2 * i] + b[j] * uv[2 * i + 1] + d[i] * q[j] / sqrtf(r);
#pragma unroll
    for (int j = 0; j < 3; j++)
      gd[i * 3 + j] =
          R[j * 3] * g[0] + R[j * 3 + 1] * g[1] + R[j * 3 + 2] * g[2];
  }
}
} // namespace
extern "C" int angular(int count, float width, const float *delta,
                       const float *cov, const float *R, float *uv, float *v,
                       float *d, float *gd, float *gc, cudaStream_t stream) {
  if (count <= 0 || width <= 0)
    return cudaErrorInvalidValue;
  if (gd)
    erp<true><<<(count + 127) / 128, 128, 0, stream>>>(count, width, delta, cov,
                                                       R, uv, v, d, gd, gc);
  else
    erp<false><<<(count + 127) / 128, 128, 0, stream>>>(
        count, width, delta, cov, R, uv, v, d, nullptr, nullptr);
  return cudaGetLastError();
}
