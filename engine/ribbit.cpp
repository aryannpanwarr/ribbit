// Ribbit native engine. Layout: activations are (T, C) row-major; matrices are (out, in) row-major,
// so every product is a row-by-row dot (contiguous on both sides: the shape int8 NEON dot products want).
#include "ribbit.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace ribbit {
namespace {

using Vec = std::vector<float>;

struct Tensor {
  std::vector<int> dims;
  Vec f;                     // float data (dtype 0; dtype 2 is dequantised into this at load)
  std::vector<int8_t> q;     // int8 rows, each padded to ld (multiple of 16) with zeros (dtype 1)
  Vec scale;                 // one per row (dtype 1)
  int ld = 0;                // padded row length of q
  std::vector<int8_t> qi;    // i8mm layout: row pairs interleaved in 8-byte chunks (built only when the CPU has i8mm)
  int rows() const { return dims[0]; }
  int cols() const { int c = 1; for (size_t i = 1; i < dims.size(); i++) c *= dims[i]; return c; }
};

// ---------------------------------------------------------------- tiny thread pool: parallel_for over [0, n) in chunks
struct Pool {
  std::vector<std::thread> th; std::mutex mu; std::condition_variable cv, done;
  const std::function<void(int, int)>* job = nullptr; int n = 0, chunk = 1, gen = 0, busy = 0; std::atomic<int> next{0}; bool stop = false;
  explicit Pool(int threads) { for (int i = 1; i < threads; i++) th.emplace_back([this] { work(); }); }
  ~Pool() { { std::lock_guard<std::mutex> l(mu); stop = true; } cv.notify_all(); for (auto& t : th) t.join(); }
  void run_chunks() { for (int b; (b = next.fetch_add(chunk)) < n;) (*job)(b, std::min(n, b + chunk)); }
  void work() {
    int seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return stop || gen != seen; });
      if (stop) return; seen = gen; busy++; l.unlock();
      run_chunks();
      l.lock(); if (--busy == 0) done.notify_one();
    }
  }
  void parallel_for(int items, int grain, const std::function<void(int, int)>& f) {
    if (th.empty() || items <= grain) { f(0, items); return; }
    { std::lock_guard<std::mutex> l(mu); job = &f; n = items; chunk = std::max(grain, items / int(4 * (th.size() + 1)) + 1); next = 0; gen++; }
    cv.notify_all(); run_chunks();
    std::unique_lock<std::mutex> l(mu); done.wait(l, [&] { return busy == 0 && next >= n; });
  }
};
static Pool* g_pool = nullptr;
static void pfor(int n, int grain, const std::function<void(int, int)>& f) { if (g_pool) g_pool->parallel_for(n, grain, f); else f(0, n); }

// ---------------------------------------------------------------- matrix products y(T,out) = x(T,in) W^T + b
// Tiles of 4 frames x 4 outputs: each weight row is loaded once per 4 frames.
static std::vector<int8_t> g_xq;   // engine calls are serialised (one synth at a time)
static Vec g_xs;

// int8 kernel for one group of 4 frames against all outputs (4 at a time). Chosen at run time: sdot where the
// CPU has it (ARMv8.2 dotprod), plain NEON widening multiply-add on older mid-range cores (Cortex-A53/A73), scalar elsewhere.
struct GroupArgs { const int8_t* const* xa; const int8_t* q; int ld, out, rows; const float* xs; const float* sc; const float* b; float* y; const int8_t* qi; };
#define RIBBIT_GROUP_BODY(...)                                                                                \
  for (int o0 = 0; o0 < g.out; o0 += 4) {                                                                     \
    const int oc = std::min(4, g.out - o0);                                                                   \
    const int8_t* wr[4]; for (int c = 0; c < 4; c++) wr[c] = g.q + size_t(o0 + std::min(c, oc - 1)) * g.ld;   \
    int32_t acc[4][4]; __VA_ARGS__                                                                                   \
    for (int r = 0; r < g.rows; r++) {                                                                        \
      float* yr = g.y + size_t(r) * g.out;                                                                    \
      for (int c = 0; c < oc; c++) yr[o0 + c] = float(acc[r][c]) * g.xs[r] * g.sc[o0 + c] + (g.b ? g.b[o0 + c] : 0.f); \
    }                                                                                                         \
  }
#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
__attribute__((target("dotprod"))) static void group_dot(const GroupArgs& g) {
  RIBBIT_GROUP_BODY(
    int32x4_t a[4][4];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) a[r][c] = vdupq_n_s32(0);
    for (int i = 0; i < g.ld; i += 16) {
      int8x16_t w0 = vld1q_s8(wr[0] + i), w1 = vld1q_s8(wr[1] + i), w2 = vld1q_s8(wr[2] + i), w3 = vld1q_s8(wr[3] + i);
      for (int r = 0; r < 4; r++) {
        int8x16_t xv = vld1q_s8(g.xa[r] + i);
        a[r][0] = vdotq_s32(a[r][0], xv, w0); a[r][1] = vdotq_s32(a[r][1], xv, w1);
        a[r][2] = vdotq_s32(a[r][2], xv, w2); a[r][3] = vdotq_s32(a[r][3], xv, w3);
      }
    }
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = vaddvq_s32(a[r][c]);)
}
static void group_neon(const GroupArgs& g) {
  RIBBIT_GROUP_BODY(
    int32x4_t a[4][4];
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) a[r][c] = vdupq_n_s32(0);
    for (int i = 0; i < g.ld; i += 16) {
      int8x16_t w[4] = {vld1q_s8(wr[0] + i), vld1q_s8(wr[1] + i), vld1q_s8(wr[2] + i), vld1q_s8(wr[3] + i)};
      for (int r = 0; r < 4; r++) {
        int8x16_t xv = vld1q_s8(g.xa[r] + i);
        for (int c = 0; c < 4; c++) {   /* |q| <= 127, so two products fit int16 */
          int16x8_t p = vmull_s8(vget_low_s8(xv), vget_low_s8(w[c]));
          p = vmlal_s8(p, vget_high_s8(xv), vget_high_s8(w[c]));
          a[r][c] = vpadalq_s16(a[r][c], p);
        }
      }
    }
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = vaddvq_s32(a[r][c]);)
}
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
// i8mm: smmla does a 2x2 block of 8-long int8 dots per instruction (2x the multiplies of sdot).
// Weights are pre-interleaved by row pairs (qi); the 4 frames are interleaved the same way here, once per group.
__attribute__((target("i8mm"))) static void group_mmla(const GroupArgs& g) {
  const int ch = g.ld / 8;
  static thread_local std::vector<int8_t> xi; xi.resize(size_t(2) * ch * 16);
  for (int pr = 0; pr < 2; pr++) for (int j = 0; j < ch; j++) {
    std::memcpy(&xi[(size_t(pr) * ch + j) * 16], g.xa[2 * pr] + 8 * j, 8);
    std::memcpy(&xi[(size_t(pr) * ch + j) * 16 + 8], g.xa[2 * pr + 1] + 8 * j, 8);
  }
  const int8_t* x01 = &xi[0]; const int8_t* x23 = &xi[size_t(ch) * 16];
  for (int o0 = 0; o0 < g.out; o0 += 4) {
    const int oc = std::min(4, g.out - o0);
    const int8_t* w01 = g.qi + size_t(o0 / 2) * ch * 16;
    const int8_t* w23 = g.qi + size_t(std::min(o0 / 2 + 1, (g.out + 1) / 2 - 1)) * ch * 16;
    int32x4_t a00 = vdupq_n_s32(0), a01 = a00, a10 = a00, a11 = a00;   // [x pair][w pair] -> (r0c0 r0c1 r1c0 r1c1)
    for (int j = 0; j < ch; j++) {
      int8x16_t xa = vld1q_s8(x01 + 16 * j), xb = vld1q_s8(x23 + 16 * j), wa = vld1q_s8(w01 + 16 * j), wb = vld1q_s8(w23 + 16 * j);
      a00 = vmmlaq_s32(a00, xa, wa); a01 = vmmlaq_s32(a01, xa, wb); a10 = vmmlaq_s32(a10, xb, wa); a11 = vmmlaq_s32(a11, xb, wb);
    }
    int32_t acc[4][4];
    int32_t t[4];
    vst1q_s32(t, a00); acc[0][0] = t[0]; acc[0][1] = t[1]; acc[1][0] = t[2]; acc[1][1] = t[3];
    vst1q_s32(t, a01); acc[0][2] = t[0]; acc[0][3] = t[1]; acc[1][2] = t[2]; acc[1][3] = t[3];
    vst1q_s32(t, a10); acc[2][0] = t[0]; acc[2][1] = t[1]; acc[3][0] = t[2]; acc[3][1] = t[3];
    vst1q_s32(t, a11); acc[2][2] = t[0]; acc[2][3] = t[1]; acc[3][2] = t[2]; acc[3][3] = t[3];
    for (int r = 0; r < g.rows; r++) {
      float* yr = g.y + size_t(r) * g.out;
      for (int c = 0; c < oc; c++) yr[o0 + c] = float(acc[r][c]) * g.xs[r] * g.sc[o0 + c] + (g.b ? g.b[o0 + c] : 0.f);
    }
  }
}
static const bool g_dot = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0 && !std::getenv("RIBBIT_NODOT");
static const bool g_mmla = (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0 && !std::getenv("RIBBIT_NOMMLA") && !std::getenv("RIBBIT_NODOT");
static void group_i8(const GroupArgs& g) { if (g_mmla && g.qi) group_mmla(g); else if (g_dot) group_dot(g); else group_neon(g); }
#else
static void group_i8(const GroupArgs& g) {
  RIBBIT_GROUP_BODY(
    for (int c = 0; c < 4; c++) for (int r = 0; r < 4; r++) { int32_t s = 0; for (int i = 0; i < g.ld; i++) s += int32_t(g.xa[r][i]) * wr[c][i]; acc[r][c] = s; })
}
#endif
static bool mmla_ok() {
#if defined(__aarch64__)
  return g_mmla;
#else
  return false;
#endif
}
static bool dot_ok() {
#if defined(__aarch64__)
  return g_dot;
#else
  return false;
#endif
}

static void linear_i8(const Vec& x, int T, const Tensor& W, const Tensor* b, Vec& y) {
  const int in = W.cols(), out = W.rows(), ld = W.ld;
  const int Tp = (T + 3) & ~3;
  g_xq.assign(size_t(Tp) * ld, 0); g_xs.assign(Tp, 0.f);
  pfor(T, 8, [&](int ta, int tb) { for (int t = ta; t < tb; t++) {   // dynamic symmetric per-frame quantisation
    const float* xr = &x[size_t(t) * in];
    float mx = 1e-12f;
    for (int i = 0; i < in; i++) mx = std::max(mx, std::fabs(xr[i]));
    const float inv = 127.f / mx; g_xs[t] = mx / 127.f;
    int8_t* q = &g_xq[size_t(t) * ld];
    for (int i = 0; i < in; i++) q[i] = int8_t(std::lrintf(xr[i] * inv));
  } });
  pfor((T + 3) / 4, 1, [&](int ga, int gb) { for (int t0 = ga * 4; t0 < gb * 4; t0 += 4) {
    const int8_t* xa[4]; for (int r = 0; r < 4; r++) xa[r] = &g_xq[size_t(t0 + r) * ld];
    GroupArgs g{xa, W.q.data(), ld, out, std::min(4, T - t0), &g_xs[t0], W.scale.data(), b ? b->f.data() : nullptr, &y[size_t(t0) * out],
                W.qi.empty() ? nullptr : W.qi.data()};
    group_i8(g);
  } });
}

static void linear_f(const Vec& x, int T, const Tensor& W, const Tensor* b, Vec& y) {
  const int in = W.cols(), out = W.rows();
  pfor((T + 3) / 4, 1, [&](int ga, int gb) { for (int t0 = ga * 4; t0 < gb * 4; t0 += 4) {
    const int tc = std::min(4, T - t0);
    const float* xa[4]; for (int r = 0; r < 4; r++) xa[r] = &x[size_t(t0 + std::min(r, tc - 1)) * in];
    for (int o0 = 0; o0 < out; o0 += 4) {
      const int oc = std::min(4, out - o0);
      const float* wr[4]; for (int c = 0; c < 4; c++) wr[c] = &W.f[size_t(o0 + std::min(c, oc - 1)) * in];
      float acc[4][4] = {};
      int i = 0;
#if defined(__ARM_NEON)
      float32x4_t a[4][4];
      for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) a[r][c] = vdupq_n_f32(0);
      for (; i + 4 <= in; i += 4) {
        float32x4_t w0 = vld1q_f32(wr[0] + i), w1 = vld1q_f32(wr[1] + i), w2 = vld1q_f32(wr[2] + i), w3 = vld1q_f32(wr[3] + i);
        for (int r = 0; r < 4; r++) {
          float32x4_t xv = vld1q_f32(xa[r] + i);
          a[r][0] = vfmaq_f32(a[r][0], xv, w0); a[r][1] = vfmaq_f32(a[r][1], xv, w1);
          a[r][2] = vfmaq_f32(a[r][2], xv, w2); a[r][3] = vfmaq_f32(a[r][3], xv, w3);
        }
      }
      for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] = vaddvq_f32(a[r][c]);
#endif
      for (; i < in; i++) for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) acc[r][c] += xa[r][i] * wr[c][i];
      for (int r = 0; r < tc; r++) {
        float* yr = &y[size_t(t0 + r) * out];
        for (int c = 0; c < oc; c++) yr[o0 + c] = acc[r][c] + (b ? b->f[o0 + c] : 0.f);
      }
    }
  } });
}

static double g_lin_ms = 0;
void linear(const Vec& x, int T, const Tensor& W, const Tensor* b, Vec& y) {
  static const bool prof = std::getenv("RIBBIT_PROF") != nullptr;
  auto c0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  struct Acc { std::chrono::steady_clock::time_point c; bool on; ~Acc() { if (on) g_lin_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c).count(); } } acc{c0, prof};
  y.resize(size_t(T) * W.rows());
  if (!W.q.empty() || !W.qi.empty()) linear_i8(x, T, W, b, y); else linear_f(x, T, W, b, y);
}

static inline float dot_f(const float* a, const float* b, int n) {
  float s = 0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
}

// full conv over time (kernel K, 'same' padding) as a matrix product on stacked neighbours (kernel-major)
void conv_full(const Vec& x, int T, int in, int K, const Tensor& W, const Tensor& b, Vec& y) {
  Vec col(size_t(T) * K * in, 0.f);
  const int pad = K / 2;
  for (int t = 0; t < T; t++)
    for (int j = 0; j < K; j++) {
      const int s = t + j - pad;
      if (s >= 0 && s < T) std::memcpy(&col[(size_t(t) * K + j) * in], &x[size_t(s) * in], in * sizeof(float));
    }
  linear(col, T, W, &b, y);
}

// depthwise conv over time, 'same' padding: W (C, K)
void conv_dw(const Vec& x, int T, int C, const Tensor& W, const Tensor& b, Vec& y) {
  const int K = W.dims[1], pad = K / 2;
  y.assign(size_t(T) * C, 0.f);
  pfor(T, 16, [&](int ta, int tb) { for (int t = ta; t < tb; t++) {
    float* yr = &y[size_t(t) * C];
    for (int c = 0; c < C; c++) yr[c] = b.f[c];
    for (int j = 0; j < K; j++) {
      const int s = t + j - pad;
      if (s < 0 || s >= T) continue;
      const float* xr = &x[size_t(s) * C];
      for (int c = 0; c < C; c++) yr[c] += W.f[size_t(c) * K + j] * xr[c];
    }
  } });
}

void layernorm(Vec& x, int T, int C, const Tensor& g, const Tensor& b) {
  pfor(T, 16, [&](int ta, int tb) { for (int t = ta; t < tb; t++) {
    float* r = &x[size_t(t) * C];
    float m = 0, v = 0;
    for (int c = 0; c < C; c++) m += r[c];
    m /= C;
    for (int c = 0; c < C; c++) { const float d = r[c] - m; v += d * d; }
    const float inv = 1.f / std::sqrt(v / C + 1e-5f);
    for (int c = 0; c < C; c++) r[c] = (r[c] - m) * inv * g.f[c] + b.f[c];
  } });
}

inline float fast_exp(float x) {               // e^x, rel. error ~2e-7 on [-87, 88]
  x = std::min(88.f, std::max(-87.f, x));
  const float k = std::nearbyint(x * 1.44269504f), r = x - k * 0.693147181f;
  const float p = 1.f + r * (1.f + r * (0.5f + r * (0.166666672f + r * (0.0416666679f + r * (0.00833333377f + r * 0.00138888892f)))));
  int32_t bits; std::memcpy(&bits, &p, 4); bits += int32_t(k) << 23; float out; std::memcpy(&out, &bits, 4); return out;
}
inline float gelu(float v) {                    // exact-erf GELU to ~1e-7 (Abramowitz-Stegun 7.1.26)
  const float z = std::fabs(v) * 0.70710678f, t = 1.f / (1.f + 0.3275911f * z);
  const float y = 1.f - t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * fast_exp(-z * z);
  return 0.5f * v * (1.f + (v < 0 ? -y : y));
}
static void gelu_all(Vec& a) {
  float* p = a.data(); const int n = int(a.size());
  pfor(n, 4096, [&](int i0, int i1) { for (int i = i0; i < i1; i++) p[i] = gelu(p[i]); });
}

// ---------------------------------------------------------------- real inverse FFT (n = 1024) via one complex FFT of n/2
struct IRFFT {
  int n, h;
  std::vector<std::complex<float>> tw, rot, buf;
  std::vector<int> rev;
  explicit IRFFT(int n_) : n(n_), h(n_ / 2), tw(h / 2), rot(h), buf(h), rev(h) {
    for (int k = 0; k < h / 2; k++) tw[k] = std::polar(1.f, float(2 * M_PI * k / h));          // inverse: +i
    for (int k = 0; k < h; k++) rot[k] = std::polar(1.f, float(2 * M_PI * k / n));
    int bits = 0; while ((1 << bits) < h) bits++;
    for (int i = 0; i < h; i++) { int r = 0; for (int b = 0; b < bits; b++) if (i >> b & 1) r |= 1 << (bits - 1 - b); rev[i] = r; }
  }
  // re, im: n/2+1 bins (imag of DC and Nyquist ignored, like irfft); out: n samples = sum_k ... / n
  void run(const float* re, const float* im, float* out) {
    auto X = [&](int k) { return std::complex<float>(re[k], (k == 0 || k == h) ? 0.f : im[k]); };
    for (int k = 0; k < h; k++) {
      std::complex<float> a = X(k), b = std::conj(X(h - k));
      buf[rev[k]] = (a + b) + std::complex<float>(0, 1) * rot[k] * (a - b);
    }
    for (int len = 2; len <= h; len <<= 1) {
      const int half = len / 2, step = h / len;
      for (int i = 0; i < h; i += len)
        for (int j = 0; j < half; j++) {
          std::complex<float> u = buf[i + j], v = buf[i + j + half] * tw[j * step];
          buf[i + j] = u + v; buf[i + j + half] = u - v;
        }
    }
    const float s = 1.f / n;
    for (int m = 0; m < h; m++) { out[2 * m] = buf[m].real() * s; out[2 * m + 1] = buf[m].imag() * s; }
  }
};

// forward real FFT (n = 1024) via one complex FFT of n/2
struct RFFT {
  int n, h;
  std::vector<std::complex<float>> tw, rot, buf;
  std::vector<int> rev;
  explicit RFFT(int n_) : n(n_), h(n_ / 2), tw(h / 2), rot(h + 1), buf(h), rev(h) {
    for (int k = 0; k < h / 2; k++) tw[k] = std::polar(1.f, -float(2 * M_PI * k / h));
    for (int k = 0; k <= h; k++) rot[k] = std::polar(1.f, -float(2 * M_PI * k / n));
    int bits = 0; while ((1 << bits) < h) bits++;
    for (int i = 0; i < h; i++) { int r = 0; for (int b = 0; b < bits; b++) if (i >> b & 1) r |= 1 << (bits - 1 - b); rev[i] = r; }
  }
  void run(const float* x, float* re, float* im) {                 // n samples -> n/2+1 bins
    for (int m = 0; m < h; m++) buf[rev[m]] = {x[2 * m], x[2 * m + 1]};
    for (int len = 2; len <= h; len <<= 1) {
      const int half = len / 2, step = h / len;
      for (int i = 0; i < h; i += len)
        for (int j = 0; j < half; j++) {
          std::complex<float> u = buf[i + j], v = buf[i + j + half] * tw[j * step];
          buf[i + j] = u + v; buf[i + j + half] = u - v;
        }
    }
    for (int k = 0; k <= h; k++) {
      const std::complex<float> a = buf[k % h], b = std::conj(buf[(h - k) % h]), o = rot[k] * (a - b);
      re[k] = 0.5f * (a.real() + b.real() + o.imag()); im[k] = 0.5f * (a.imag() + b.imag() - o.real());
    }
  }
};

// standard normals: xorshift + Box-Muller
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  float u() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return float((s >> 11) * (1.0 / 9007199254740992.0)); }
  float normal() { float a = std::max(u(), 1e-12f), b = u(); return std::sqrt(-2.f * std::log(a)) * std::cos(float(2 * M_PI) * b); }
};

}  // namespace

// ---------------------------------------------------------------- model
struct Engine::Impl {
  std::map<std::string, Tensor> w;
  IRFFT fft{1024};
  int threads = 1;
  const Tensor& t(const std::string& k) const {
    auto it = w.find(k);
    if (it == w.end()) throw std::runtime_error("missing tensor " + k);
    return it->second;
  }
  bool has(const std::string& k) const { return w.count(k) != 0; }
  int count(const std::string& a, const std::string& b) const { int n = 0; while (has(a + std::to_string(n) + b)) n++; return n; }
  const Tensor& t(const std::string& a, int i, const std::string& b) const { return t(a + std::to_string(i) + b); }

  void convnext(Vec& x, int T, int C, const std::string& p, const float* film) {
    Vec h, u, d;
    conv_dw(x, T, C, t(p + "dw.weight"), t(p + "dw.bias"), h);
    layernorm(h, T, C, t(p + "norm.weight"), t(p + "norm.bias"));
    if (film)
      for (int r = 0; r < T; r++) for (int c = 0; c < C; c++) { float& v = h[size_t(r) * C + c]; v = v * (1.f + film[c]) + film[C + c]; }
    linear(h, T, t(p + "up.weight"), &t(p + "up.bias"), u);
    gelu_all(u);
    linear(u, T, t(p + "down.weight"), &t(p + "down.bias"), d);
    const Tensor& g = t(p + "gamma");
    for (int r = 0; r < T; r++) for (int c = 0; c < C; c++) x[size_t(r) * C + c] += g.f[c] * d[size_t(r) * C + c];
  }
};

static std::map<std::string, Tensor> load_bin(const std::string& path, std::map<std::string, std::string>* text = nullptr) {
  std::map<std::string, Tensor> w;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  auto rd = [&](void* d, size_t n) { if (std::fread(d, 1, n, f) != n) { std::fclose(f); throw std::runtime_error("short read"); } };
  char magic[4]; rd(magic, 4);
  if (std::memcmp(magic, "RBT1", 4)) { std::fclose(f); throw std::runtime_error("not a ribbit file"); }
  uint32_t n; rd(&n, 4);
  for (uint32_t i = 0; i < n; i++) {
    uint16_t len; rd(&len, 2); std::string name(len, '\0'); rd(&name[0], len);
    uint8_t dt, nd; rd(&dt, 1); rd(&nd, 1);
    Tensor T; T.dims.resize(nd);
    size_t cnt = 1;
    for (int d = 0; d < nd; d++) { uint32_t v; rd(&v, 4); T.dims[d] = int(v); cnt *= v; }
    if (dt == 3) { std::string b(cnt, '\0'); rd(&b[0], cnt); if (text) (*text)[name] = b; continue; }
    if (dt == 0) { T.f.resize(cnt); rd(T.f.data(), cnt * 4); }
    else {
      const int R = T.dims[0], C = int(cnt / R);
      T.scale.resize(R); rd(T.scale.data(), R * 4);
      std::vector<int8_t> raw(cnt); rd(raw.data(), cnt);
      if (dt == 2) { T.f.resize(cnt); for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) T.f[size_t(r) * C + c] = raw[size_t(r) * C + c] * T.scale[r]; T.scale.clear(); }
      else {
        T.ld = (C + 15) & ~15; T.q.assign(size_t(R) * T.ld, 0);
        for (int r = 0; r < R; r++) std::memcpy(&T.q[size_t(r) * T.ld], &raw[size_t(r) * C], C);
        if (mmla_ok()) {                                  // row pairs, 8-byte chunks interleaved: [r0 0..7 | r1 0..7 | r0 8..15 | ...]
          const int ch = T.ld / 8, P = (R + 1) / 2;
          T.qi.assign(size_t(P) * ch * 16, 0);
          for (int p = 0; p < P; p++) for (int j = 0; j < ch; j++) for (int h = 0; h < 2; h++)
            if (2 * p + h < R) std::memcpy(&T.qi[(size_t(p) * ch + j) * 16 + 8 * h], &T.q[size_t(2 * p + h) * T.ld + 8 * j], 8);
          std::vector<int8_t>().swap(T.q);                // the mmla kernel reads only qi
        }
      }
    }
    w[name] = std::move(T);
  }
  std::fclose(f);
  return w;
}

Engine::Engine(const std::string& path, int threads) : p_(new Impl) {
  p_->threads = threads;
  if (threads > 1 && !g_pool) g_pool = new Pool(threads);
  p_->w = load_bin(path);
}

Engine::~Engine() { delete p_; }

// gelu(Linear(cat[time_embed(t, D), voice]))
static void time_cond(const Tensor& W, const Tensor& b, int D, float tt, const Vec& vemb, Vec& cond) {
  Vec ce(D + vemb.size());
  for (int k = 0; k < D / 2; k++) {
    const float fr = std::exp(-std::log(1000.f) * k / (D / 2)), ang = tt * 1000.f * fr;
    ce[k] = std::sin(ang); ce[D / 2 + k] = std::cos(ang);
  }
  std::memcpy(&ce[D], vemb.data(), vemb.size() * 4);
  linear(ce, 1, W, &b, cond);
  for (float& v : cond) v = gelu(v);
}

Result Engine::synth(const std::vector<int64_t>& ids, float male, float female, float speed, uint64_t seed, const Vec* noise,
                     float expression, const Vec* plan_noise) {
  Impl& m = *p_;
  static const bool prof = std::getenv("RIBBIT_PROF") != nullptr;
  auto clk = std::chrono::steady_clock::now();
  auto lap = [&](const char* what) {
    if (!prof) return;
    auto n = std::chrono::steady_clock::now();
    std::fprintf(stderr, "  %-10s %7.1f ms\n", what, std::chrono::duration<double, std::milli>(n - clk).count()); clk = n;
  };
  const int P = int(ids.size()), E = 192, M = 100, DD = 192, VC = 256, NB = 513;
  Result R;
  if (P == 0) return R;
  // voice embedding (mix)
  const Tensor& vw = m.t("enc.voice.weight");
  Vec vemb(E);
  for (int c = 0; c < E; c++) vemb[c] = male * vw.f[c] + female * vw.f[E + c];
  // ---- text encoder
  const Tensor& emb = m.t("enc.emb.weight");
  Vec x(size_t(P) * E), h, a, y;
  for (int i = 0; i < P; i++) for (int c = 0; c < E; c++) x[size_t(i) * E + c] = emb.f[size_t(ids[i]) * E + c] + vemb[c];
  for (int L = 0; L < 4; L++) {
    std::string p = "enc.layers." + std::to_string(L) + ".";
    conv_dw(x, P, E, m.t(p + "pos.weight"), m.t(p + "pos.bias"), h);
    for (size_t i = 0; i < x.size(); i++) x[i] += h[i];
    h = x; layernorm(h, P, E, m.t(p + "n1.weight"), m.t(p + "n1.bias"));
    Vec qkv; linear(h, P, m.t(p + "qkv.weight"), &m.t(p + "qkv.bias"), qkv);
    const int H = 2, hd = E / H; const float sc = 1.f / std::sqrt(float(hd));
    a.assign(size_t(P) * E, 0.f);
    Vec s(P);
    for (int hh = 0; hh < H; hh++)
      for (int i = 0; i < P; i++) {
        const float* q = &qkv[size_t(i) * 3 * E + hh * hd];
        float mx = -1e30f;
        for (int j = 0; j < P; j++) { s[j] = dot_f(q, &qkv[size_t(j) * 3 * E + E + hh * hd], hd) * sc; mx = std::max(mx, s[j]); }
        float z = 0; for (int j = 0; j < P; j++) { s[j] = std::exp(s[j] - mx); z += s[j]; }
        float* o = &a[size_t(i) * E + hh * hd];
        for (int j = 0; j < P; j++) { const float wgt = s[j] / z; const float* v = &qkv[size_t(j) * 3 * E + 2 * E + hh * hd]; for (int d = 0; d < hd; d++) o[d] += wgt * v[d]; }
      }
    linear(a, P, m.t(p + "proj.weight"), &m.t(p + "proj.bias"), y);
    for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
    h = x; layernorm(h, P, E, m.t(p + "n2.weight"), m.t(p + "n2.bias"));
    Vec f1; linear(h, P, m.t(p + "ff1.weight"), &m.t(p + "ff1.bias"), f1);
    gelu_all(f1);
    linear(f1, P, m.t(p + "ff2.weight"), &m.t(p + "ff2.bias"), y);
    for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
  }
  layernorm(x, P, E, m.t("enc.norm.weight"), m.t("enc.norm.bias"));       // x = h (encoder output)
  lap("encoder");
  R.dur.resize(P);
  int T = 0;
  auto punct = [&](int i) { const int64_t c = ids[i]; return (c >= 1 && c <= 6) || c == 9 || c == 10; };
  const float wm = male / std::max(1e-6f, male + female), wf = 1.f - wm;
  Rng rng(seed);
  if (m.has("pros.inp.weight")) {
    // ---- delivery planner: sample length, pitch and loudness of every sound together (flow model, 4 midpoint steps)
    const int C = m.t("pros.inp.weight").rows(), nb = m.count("pros.blocks.", ".gamma");
    const float e = std::max(0.f, expression), el = std::min(e, 0.6f + (e - 0.6f) * 0.25f);   // lengths vary less than pitch: words stay clear
    Vec pz(size_t(P) * 3), k1, k2, mid(pz.size());
    for (size_t i = 0; i < pz.size(); i++) pz[i] = (i % 3 ? e : el) * (plan_noise && plan_noise->size() == pz.size() ? (*plan_noise)[i] : rng.normal());
    auto slope = [&](const Vec& q, float tt, Vec& o) {
      Vec in(size_t(P) * (3 + E)), hd, cond, film;
      for (int i = 0; i < P; i++) { std::memcpy(&in[size_t(i) * (3 + E)], &q[size_t(i) * 3], 12); std::memcpy(&in[size_t(i) * (3 + E) + 3], &x[size_t(i) * E], E * 4); }
      time_cond(m.t("pros.cond.0.weight"), m.t("pros.cond.0.bias"), C, tt, vemb, cond);
      linear(in, P, m.t("pros.inp.weight"), &m.t("pros.inp.bias"), hd);
      for (int b = 0; b < nb; b++) {
        const std::string p = "pros.blocks." + std::to_string(b) + ".";
        linear(cond, 1, m.t(p + "cond.weight"), &m.t(p + "cond.bias"), film); m.convnext(hd, P, C, p, film.data());
      }
      layernorm(hd, P, C, m.t("pros.norm.weight"), m.t("pros.norm.bias"));
      linear(hd, P, m.t("pros.out.weight"), &m.t("pros.out.bias"), o);
    };
    const int S = 4; const float d = 1.f / S;
    for (int s = 0; s < S; s++) {
      slope(pz, s * d, k1);
      for (size_t i = 0; i < pz.size(); i++) mid[i] = pz[i] + k1[i] * d / 2;
      slope(mid, (s + 0.5f) * d, k2);
      for (size_t i = 0; i < pz.size(); i++) pz[i] += k2[i] * d;
    }
    // no sound shorter than 60% of its average length (the first step from zero noise is the average plan)
    std::fill(mid.begin(), mid.end(), 0.f); slope(mid, 0.f, k1);
    { const float sd0 = wm * m.t("pstd").f[0] + wf * m.t("pstd").f[3];
      for (int i = 0; i < P; i++) if (ids[i] != 0 && ids[i] != 16 && !punct(i)) pz[size_t(i) * 3] = std::max(pz[size_t(i) * 3], k1[size_t(i) * 3] - 0.5108256f / sd0); }
    // sampled lengths come out slightly short, pauses most (factors: ribbit/expr.py stretch())
    auto at = [&](const float* v) { const float u = std::min(3.f, std::max(0.f, (el - 0.4f) / 0.2f)); const int i = std::min(2, int(u)); return v[i] + (u - i) * (v[i + 1] - v[i]); };
    static const float SND[4] = {1.079f, 1.067f, 1.048f, 1.022f}, PM[4] = {1.387f, 1.308f, 1.232f, 1.156f}, PF[4] = {1.18f, 1.119f, 1.065f, 1.01f};
    const float snd = at(SND), pau = wm * at(PM) + wf * at(PF);
    const Tensor &mn = m.t("pmean"), &sd = m.t("pstd");
    const float lm = wm * mn.f[0] + wf * mn.f[3], ls = wm * sd.f[0] + wf * sd.f[3];
    for (int i = 0; i < P; i++) {
      const float k = (i == 0 || i == P - 1) ? 1.f : (punct(i) || (ids[i] == 16 && punct(i - 1))) ? pau : snd;
      R.dur[i] = std::min(200, std::max(1, int(std::nearbyint(std::exp(pz[size_t(i) * 3] * ls + lm) * k / speed)))); T += R.dur[i];
    }
    Vec add; linear(pz, P, m.t("pin.weight"), &m.t("pin.bias"), add);           // the decoder follows the plan
    for (size_t i = 0; i < x.size(); i++) x[i] += add[i];
    lap("delivery");
  } else {
  // ---- durations (older models: average length, no planner)
  Vec d1, d2, ld;
  conv_full(x, P, E, 3, m.t("dur.c1.weight"), m.t("dur.c1.bias"), d1);
  for (float& v : d1) v = std::max(v, 0.f);
  layernorm(d1, P, E, m.t("dur.n1.weight"), m.t("dur.n1.bias"));
  conv_full(d1, P, E, 3, m.t("dur.c2.weight"), m.t("dur.c2.bias"), d2);
  for (float& v : d2) v = std::max(v, 0.f);
  layernorm(d2, P, E, m.t("dur.n2.weight"), m.t("dur.n2.bias"));
  linear(d2, P, m.t("dur.out.weight"), &m.t("dur.out.bias"), ld);
  // the duration model predicts mean log-durations, which undershoots: a little for sounds, about half for pauses (see model.py pace())
  const float pause = (2.5f * male + 2.0f * female) / std::max(1e-6f, male + female);
  for (int i = 0; i < P; i++) {
    const float k = (punct(i) || (ids[i] == 16 && i && punct(i - 1))) ? pause : ids[i] == 16 ? 1.13f : 1.11f;
    R.dur[i] = std::max(1, int(std::nearbyint((std::exp(ld[i]) - 1.f) * k / speed))); T += R.dur[i];
  }
  lap("durations");
  }
  // ---- regulate + flow decoder (2 Euler steps)
  Vec hr(size_t(T) * E);
  for (int i = 0, f = 0; i < P; i++) for (int r = 0; r < R.dur[i]; r++, f++) std::memcpy(&hr[size_t(f) * E], &x[size_t(i) * E], E * 4);
  Vec z(size_t(T) * M);
  if (noise && noise->size() == z.size()) for (size_t i = 0; i < z.size(); i++) z[i] = (*noise)[i] * 0.667f;
  else for (float& v : z) v = rng.normal() * 0.667f;
  const int steps = 2;
  Vec cin(size_t(T) * (M + E)), hd, out;
  for (int st = 0; st < steps; st++) {
    // cond = gelu(Linear(cat[time_embed(t), vemb]))
    Vec cond; time_cond(m.t("dec.cond.0.weight"), m.t("dec.cond.0.bias"), DD, float(st) / steps, vemb, cond);
    for (int f = 0; f < T; f++) { std::memcpy(&cin[size_t(f) * (M + E)], &z[size_t(f) * M], M * 4); std::memcpy(&cin[size_t(f) * (M + E) + M], &hr[size_t(f) * E], E * 4); }
    linear(cin, T, m.t("dec.inp.weight"), &m.t("dec.inp.bias"), hd);
    for (int b = 0; b < 6; b++) {
      std::string p = "dec.blocks." + std::to_string(b) + ".";
      Vec film; linear(cond, 1, m.t(p + "cond.weight"), &m.t(p + "cond.bias"), film);
      m.convnext(hd, T, DD, p, film.data());
    }
    layernorm(hd, T, DD, m.t("dec.norm.weight"), m.t("dec.norm.bias"));
    linear(hd, T, m.t("dec.out.weight"), &m.t("dec.out.bias"), out);
    for (size_t i = 0; i < z.size(); i++) z[i] += out[i] / steps;
  }
  const float mean = m.t("mel_mean").f[0], sd = m.t("mel_std").f[0];
  for (float& v : z) v = v * sd + mean;                                     // log-mel (T, 100)
  lap("decoder");
  // ---- vocoder
  const bool pitched = m.has("voc.head2.weight");       // pitch-driven: pulses at the right pitch carry the voice, the network shapes them
  Vec f0, voiced, pulse;
  if (pitched) {
    Vec q, o;
    conv_full(z, T, M, 7, m.t("voc.f0.inp.weight"), m.t("voc.f0.inp.bias"), q);
    const int C = m.t("voc.f0.inp.weight").rows(), nb = m.count("voc.f0.blocks.", ".gamma");
    layernorm(q, T, C, m.t("voc.f0.n0.weight"), m.t("voc.f0.n0.bias"));
    for (int b = 0; b < nb; b++) m.convnext(q, T, C, "voc.f0.blocks." + std::to_string(b) + ".", nullptr);
    layernorm(q, T, C, m.t("voc.f0.norm.weight"), m.t("voc.f0.norm.bias"));
    linear(q, T, m.t("voc.f0.out.weight"), &m.t("voc.f0.out.bias"), o);
    f0.resize(T); voiced.resize(T);
    for (int t = 0; t < T; t++) { voiced[t] = o[2 * t] > 0 ? 1.f : 0.f; f0[t] = 100.f * std::exp2(std::min(2.7f, std::max(-1.2f, o[2 * t + 1]))); }
    pulse.assign(size_t(T) * 256 + 1024, 0.f);           // 384 samples of lead-in, as the frames are cut below
    double ph = 0; float* e = &pulse[384];
    for (int n = 0; n < T * 256; n++) {
      const int i = n >> 8; const double a = (n & 255) / 256.0, f = f0[i] * (1 - a) + f0[std::min(i + 1, T - 1)] * a, st = f / 24000.0;
      const double was = ph; ph += st; const double k = std::floor(ph);
      if (k > std::floor(was)) {                         // a pulse fell `late` samples ago: split it over the two nearest samples
        const double late = (ph - k) / st; const float amp = float(std::sqrt(24000.0 / f / 384.0));
        e[n] += amp * float(1 - late); if (n > 0) e[n - 1] += amp * float(late);
      }
    }
    lap("pitch");
  }
  Vec v;
  conv_full(z, T, M, 7, m.t("voc.inp.weight"), m.t("voc.inp.bias"), v);
  if (pitched) {
    const Tensor &W = m.t("voc.pin.weight"), &b = m.t("voc.pin.bias");
    for (int t = 0; t < T; t++) { const float g = voiced[t] * std::log2(f0[t] / 150.f); float* r = &v[size_t(t) * VC]; for (int c = 0; c < VC; c++) r[c] += W.f[2 * c] * voiced[t] + W.f[2 * c + 1] * g + b.f[c]; }
  }
  layernorm(v, T, VC, m.t("voc.n0.weight"), m.t("voc.n0.bias"));
  for (int b = 0, n = m.count("voc.blocks.", ".gamma"); b < n; b++) m.convnext(v, T, VC, "voc.blocks." + std::to_string(b) + ".", nullptr);
  layernorm(v, T, VC, m.t("voc.norm.weight"), m.t("voc.norm.bias"));
  lap("voc body");
  Vec spec; linear(v, T, m.t("voc.head.weight"), &m.t("voc.head.bias"), spec);  // (T, 1026): log-mag | phase
  Vec spec2; if (pitched) linear(v, T, m.t("voc.head2.weight"), &m.t("voc.head2.bias"), spec2);   // filter applied to the pulses
  lap("voc head");
  // inverse FFT per frame, hann window, overlap-add (hop 256 = n/4), centre trim, /1.5
  const int N = 1024, hop = 256, trim = (N - hop) / 2;
  static const Vec win = [] { Vec w(1024); for (int i = 0; i < 1024; i++) w[i] = 0.5f - 0.5f * std::cos(float(2 * M_PI * i / 1024)); return w; }();
  // frames are independent: inverse FFTs in parallel into a frame buffer, then a cheap serial overlap-add
  Vec frames(size_t(T) * N);
  pfor(T, 8, [&](int fa, int fb) {
    IRFFT fft(N); Vec re(NB), im(NB); RFFT fwd(N); Vec er(NB), ei(NB), buf(N), duck(NB);
    for (int k = 0; k < NB; k++) duck[k] = 1.f - (0.97f - 0.57f * std::min(1.f, std::max(0.f, (k * 24000.f / N - 2000.f) / 5000.f)));
    for (int f = fa; f < fb; f++) {
      const float* s = &spec[size_t(f) * 2 * NB];
      const bool on = pitched && voiced[f] > 0;
      const float cap = pitched ? 99.484316f : 100.f;                                  // e^4.6, as in voc_pitch.py
      for (int k = 0; k < NB; k++) { const float mg = std::min(fast_exp(s[k]), cap) * (on ? duck[k] : 1.f); re[k] = mg * std::cos(s[NB + k]); im[k] = mg * std::sin(s[NB + k]); }
      if (on) {
        const float* e = &pulse[size_t(f) * hop]; for (int i = 0; i < N; i++) buf[i] = e[i] * win[i];
        fwd.run(buf.data(), er.data(), ei.data());
        const float* h2 = &spec2[size_t(f) * 2 * NB];
        for (int k = 0; k < NB; k++) {
          const float mg = std::min(fast_exp(h2[k]), cap), a = mg * std::cos(h2[NB + k]), b = mg * std::sin(h2[NB + k]);
          re[k] += a * er[k] - b * ei[k]; im[k] += a * ei[k] + b * er[k];
        }
      }
      float* fr = &frames[size_t(f) * N];
      fft.run(re.data(), im.data(), fr);
      for (int i = 0; i < N; i++) fr[i] *= win[i];
    }
  });
  Vec full(size_t(T + 3) * hop, 0.f);
  for (int f = 0; f < T; f++) { float* o = &full[size_t(f) * hop]; const float* fr = &frames[size_t(f) * N]; for (int i = 0; i < N; i++) o[i] += fr[i]; }
  lap("fft+ola");
  if (prof) { std::fprintf(stderr, "  (matrix products: %.1f ms of the above)\n", g_lin_ms); g_lin_ms = 0; }
  R.audio.resize(size_t(T) * hop);
  for (size_t i = 0; i < R.audio.size(); i++) R.audio[i] = full[i + trim] / 1.5f;
  return R;
}


// ---------------------------------------------------------------- unknown-word guesser (char transformer, greedy)
namespace {
// multi-head attention: q from xq (Tq, d), k/v from xkv (Tk, d); in_proj (3d, d) split by rows; optional causal mask
void mha(const Vec& xq, int Tq, const Vec& xkv, int Tk, const Tensor& Wi, const Tensor& bi, const Tensor& Wo, const Tensor& bo,
         int heads, bool causal, Vec& out) {
  const int d = Wi.cols(), hd = d / heads;
  Vec q(size_t(Tq) * d), k(size_t(Tk) * d), v(size_t(Tk) * d);
  for (int t = 0; t < Tq; t++) for (int o = 0; o < d; o++) q[size_t(t) * d + o] = dot_f(&xq[size_t(t) * d], &Wi.f[size_t(o) * d], d) + bi.f[o];
  for (int t = 0; t < Tk; t++) for (int o = 0; o < d; o++) {
    k[size_t(t) * d + o] = dot_f(&xkv[size_t(t) * d], &Wi.f[size_t(d + o) * d], d) + bi.f[d + o];
    v[size_t(t) * d + o] = dot_f(&xkv[size_t(t) * d], &Wi.f[size_t(2 * d + o) * d], d) + bi.f[2 * d + o];
  }
  Vec a(size_t(Tq) * d, 0.f), s(Tk);
  const float sc = 1.f / std::sqrt(float(hd));
  for (int h = 0; h < heads; h++)
    for (int i = 0; i < Tq; i++) {
      const int lim = causal ? i + 1 : Tk;
      float mx = -1e30f;
      for (int j = 0; j < lim; j++) { s[j] = dot_f(&q[size_t(i) * d + h * hd], &k[size_t(j) * d + h * hd], hd) * sc; mx = std::max(mx, s[j]); }
      float z = 0; for (int j = 0; j < lim; j++) { s[j] = std::exp(s[j] - mx); z += s[j]; }
      for (int j = 0; j < lim; j++) { const float w = s[j] / z; for (int c = 0; c < hd; c++) a[size_t(i) * d + h * hd + c] += w * v[size_t(j) * d + h * hd + c]; }
    }
  linear(a, Tq, Wo, &bo, out);
}
}  // namespace

struct G2P::Impl {
  std::map<std::string, Tensor> w;
  std::map<std::string, int> in;      // input symbol (utf-8) -> id
  std::vector<std::string> out;       // output id -> phoneme symbol (utf-8)
  const Tensor& t(const std::string& k) const { auto it = w.find(k); if (it == w.end()) throw std::runtime_error("g2p: missing " + k); return it->second; }
  void ff(Vec& x, int T, const std::string& p, const std::string& norm) {
    Vec h = x, u, d; layernorm(h, T, 192, t(p + norm + ".weight"), t(p + norm + ".bias"));
    linear(h, T, t(p + "linear1.weight"), &t(p + "linear1.bias"), u);
    for (float& v : u) v = std::max(v, 0.f);
    linear(u, T, t(p + "linear2.weight"), &t(p + "linear2.bias"), d);
    for (size_t i = 0; i < x.size(); i++) x[i] += d[i];
  }
};

G2P::G2P(const std::string& path) : p_(new Impl) {
  std::map<std::string, std::string> text;
  p_->w = load_bin(path, &text);
  auto split = [](const std::string& s) { std::vector<std::string> v; size_t a = 0, b; while ((b = s.find('\n', a)) != std::string::npos) { v.push_back(s.substr(a, b - a)); a = b + 1; } v.push_back(s.substr(a)); return v; };
  auto in = split(text["IN"]); for (size_t i = 0; i < in.size(); i++) p_->in[in[i]] = int(i);
  p_->out = split(text["OUT"]);
}
G2P::~G2P() { delete p_; }

std::string G2P::guess(const std::string& word) const {
  Impl& m = *p_;
  const int d = 192, H = 4;
  std::vector<int> x{1};
  bool alpha = false;
  for (size_t i = 0; i < word.size(); i++) {               // lower-case ASCII; any other symbol -> no guess
    char c = word[i]; if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    auto it = m.in.find(std::string(1, c));
    if (it == m.in.end() || (unsigned char)word[i] >= 0x80) return "";
    alpha |= (c >= 'a' && c <= 'z'); x.push_back(it->second);
  }
  x.push_back(2);
  const int S = int(x.size());
  if (!alpha || S > 40) return "";
  const Tensor &ie = m.t("ie.weight"), &oe = m.t("oe.weight"), &pos = m.t("pos.weight");
  Vec mem(size_t(S) * d), h, a;
  for (int i = 0; i < S; i++) for (int c = 0; c < d; c++) mem[size_t(i) * d + c] = ie.f[size_t(x[i]) * d + c] + pos.f[size_t(i) * d + c];
  for (int L = 0; L < 3; L++) {
    std::string p = "encoder.layers." + std::to_string(L) + ".";
    h = mem; layernorm(h, S, d, m.t(p + "norm1.weight"), m.t(p + "norm1.bias"));
    mha(h, S, h, S, m.t(p + "self_attn.in_proj_weight"), m.t(p + "self_attn.in_proj_bias"), m.t(p + "self_attn.out_proj.weight"), m.t(p + "self_attn.out_proj.bias"), H, false, a);
    for (size_t i = 0; i < mem.size(); i++) mem[i] += a[i];
    m.ff(mem, S, p, "norm2");
  }
  layernorm(mem, S, d, m.t("encoder.norm.weight"), m.t("encoder.norm.bias"));
  std::vector<int> y{1};
  std::string res;
  for (int step = 0; step < 38; step++) {
    const int T = int(y.size());
    Vec z(size_t(T) * d);
    for (int i = 0; i < T; i++) for (int c = 0; c < d; c++) z[size_t(i) * d + c] = oe.f[size_t(y[i]) * d + c] + pos.f[size_t(i) * d + c];
    for (int L = 0; L < 3; L++) {
      std::string p = "decoder.layers." + std::to_string(L) + ".";
      h = z; layernorm(h, T, d, m.t(p + "norm1.weight"), m.t(p + "norm1.bias"));
      mha(h, T, h, T, m.t(p + "self_attn.in_proj_weight"), m.t(p + "self_attn.in_proj_bias"), m.t(p + "self_attn.out_proj.weight"), m.t(p + "self_attn.out_proj.bias"), H, true, a);
      for (size_t i = 0; i < z.size(); i++) z[i] += a[i];
      h = z; layernorm(h, T, d, m.t(p + "norm2.weight"), m.t(p + "norm2.bias"));
      mha(h, T, mem, S, m.t(p + "multihead_attn.in_proj_weight"), m.t(p + "multihead_attn.in_proj_bias"), m.t(p + "multihead_attn.out_proj.weight"), m.t(p + "multihead_attn.out_proj.bias"), H, false, a);
      for (size_t i = 0; i < z.size(); i++) z[i] += a[i];
      m.ff(z, T, p, "norm3");
    }
    Vec last(z.end() - d, z.end());
    layernorm(last, 1, d, m.t("decoder.norm.weight"), m.t("decoder.norm.bias"));
    Vec logits; linear(last, 1, m.t("out.weight"), &m.t("out.bias"), logits);
    const int nxt = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (nxt == 0 || nxt == 2) break;
    if (nxt > 2) res += m.out[nxt];
    y.push_back(nxt);
  }
  return res;
}

bool has_dotprod() { return dot_ok(); }
const char* kernel_name() {
#if defined(__aarch64__)
  return mmla_ok() ? "i8mm" : dot_ok() ? "sdot" : "neon";
#else
  return "scalar";
#endif
}

}  // namespace ribbit
