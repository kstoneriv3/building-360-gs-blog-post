// Splits tracks that hit a frame twice. Matches are taken best first (most third features that confirm it, then smallest own error); two parts are joined only when no frame is in both.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>
extern "C" void split_tracks(int64_t nf, int64_t ne, const int64_t* a, const int64_t* b, const double* err, const int32_t* im, int64_t* lab, int32_t* sup) {
  std::vector<int64_t> off(nf + 1, 0), adj(2 * ne);
  for (int64_t e = 0; e < ne; e++) { off[a[e] + 1]++; off[b[e] + 1]++; }
  for (int64_t i = 0; i < nf; i++) off[i + 1] += off[i];
  { std::vector<int64_t> p(off.begin(), off.end() - 1); for (int64_t e = 0; e < ne; e++) { adj[p[a[e]]++] = b[e]; adj[p[b[e]]++] = a[e]; } }
  for (int64_t i = 0; i < nf; i++) std::sort(adj.begin() + off[i], adj.begin() + off[i + 1]);
  for (int64_t e = 0; e < ne; e++) { int64_t i = off[a[e]], I = off[a[e] + 1], j = off[b[e]], J = off[b[e] + 1]; int c = 0; while (i < I && j < J) { if (adj[i] < adj[j]) i++; else if (adj[i] > adj[j]) j++; else { c++; i++; j++; } } sup[e] = c; }
  std::vector<int64_t> o(ne); std::iota(o.begin(), o.end(), 0);
  std::sort(o.begin(), o.end(), [&](int64_t x, int64_t y) { return sup[x] != sup[y] ? sup[x] > sup[y] : err[x] != err[y] ? err[x] < err[y] : x < y; });
  std::vector<int64_t> up(nf); std::iota(up.begin(), up.end(), 0);
  auto root = [&](int64_t x) { while (up[x] != x) { up[x] = up[up[x]]; x = up[x]; } return x; };
  std::vector<std::vector<int32_t>> fr(nf); for (int64_t i = 0; i < nf; i++) fr[i] = {im[i]};
  std::vector<int32_t> m;
  for (int64_t e : o) {
    int64_t x = root(a[e]), y = root(b[e]); if (x == y) continue;
    auto &p = fr[x], &q = fr[y]; size_t i = 0, j = 0; bool hit = false;
    while (i < p.size() && j < q.size()) { if (p[i] < q[j]) i++; else if (p[i] > q[j]) j++; else { hit = true; break; } }
    if (hit) continue;
    m.resize(p.size() + q.size()); std::merge(p.begin(), p.end(), q.begin(), q.end(), m.begin());
    if (p.size() < q.size()) std::swap(x, y);
    up[y] = x; fr[x] = m; std::vector<int32_t>().swap(fr[y]);
  }
  for (int64_t i = 0; i < nf; i++) lab[i] = root(i);
}
