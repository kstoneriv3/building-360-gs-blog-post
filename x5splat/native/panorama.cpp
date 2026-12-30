// Parts of the panorama that are plain arithmetic, one tile at a time. Built without fused or reordered operations, so that the values are those of
// the formulas in panorama.py.
#include <cmath>
#include <cstdint>

extern "C" {

// Linear interpolation of a coarse map (columns gw, two values), whose node k is output pixel (k - 1) * grid, for one tile of the output.
void tile_map(const float *m, int gw, int grid, int x0, int y0, int w, int h, float *out, float *work) {
  for (int y = 0; y < h; y++) {
    int j = (y0 + y) / grid + 1;
    float fy = float(((y0 + y) % grid) / double(grid)), gy = 1.f - fy;
    float *a = work, *b = work + 2 * w;
    if (y == 0 || (y0 + y) % grid == 0)
      for (int q = 0; q < 2; q++) {
        const float *r = m + size_t(j + q) * gw * 2;
        float *o = q ? b : a;
        for (int x = 0; x < w; x++) {
          int i = (x0 + x) / grid + 1;
          float fx = float(((x0 + x) % grid) / double(grid)), gx = 1.f - fx;
          o[2 * x] = r[2 * i] * gx + r[2 * i + 2] * fx;
          o[2 * x + 1] = r[2 * i + 1] * gx + r[2 * i + 3] * fx;
        }
      }
    float *o = out + size_t(y) * w * 2;
    for (int x = 0; x < 2 * w; x++) o[x] = a[x] * gy + b[x] * fy;
  }
}

// Brightness correction and blend. part: BGR tiles of the two lenses, null where the other lens owns the whole tile.
// factor: brightness correction of each value of the tiles, or null. weight: of the whole panorama (stride values per row), at the first pixel of the
// tile. w: at most 256.
void tile_blend(const uint8_t *const *part, const float *const *factor, const float *weight, int stride, int w, int h, uint8_t *out) {
  float value[2][256];
  for (int y = 0; y < h; y++) {
    const float *v = weight + size_t(y) * stride;
    uint8_t *o = out + size_t(y) * stride * 3;
    for (int c = 0; c < 3; c++) {
      for (int k = 0; k < 2; k++) {
        if (!part[k]) continue;
        const uint8_t *p = part[k] + size_t(y) * w * 3 + c;
        float *q = value[k];
        for (int x = 0; x < w; x++) q[x] = p[3 * x];
        if (factor[k]) {
          const float *f = factor[k] + size_t(y) * w * 3 + c;
          for (int x = 0; x < w; x++) q[x] *= f[3 * x];
          for (int x = 0; x < w; x++) q[x] = q[x] > 255.f ? 255.f : q[x];
        }
      }
      float *q = value[part[0] ? 0 : 1];
      if (part[0] && part[1])
        for (int x = 0; x < w; x++) q[x] = q[x] * v[x] + value[1][x] * (1.f - v[x]);
      int32_t whole[256];
      for (int x = 0; x < w; x++) whole[x] = int32_t(std::nearbyint(q[x]));
      for (int x = 0; x < w; x++) o[3 * x + c] = uint8_t(whole[x]);
    }
  }
}
}
