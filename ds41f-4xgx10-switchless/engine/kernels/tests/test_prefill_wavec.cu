// Standalone 0-ULP parity, CUDA-graph safety, and latency verification for Wave C prefill speedups:
//   1. Persistent 48-CTA 4-stage K64 warp-specialized k_moe_up_96x192_pipe (DSGB10_PF_W1W3_PIPE=0 vs =1)
//      for BOTH fp4_act=true and fp4_act=false (hq_perm=0 and hq_perm=1) across M = 4096, 8192, 16384.
//   2. Single-weight-read multi-M-tile gemm_fp8_p & gemm_woa_fp8_p (DSGB10_WIDE_GEMM_MM=0 vs =1)
//      across M = 80, 96, 112, 128, 144, 160, 176, 192 (plus CUDA-graph capture/replay check).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace {

constexpr int kDim = 5120;
constexpr int kInter = 576;
constexpr int kExperts = 384;

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}

__global__ void k_fill_bf16(__nv_bfloat16* out, size_t n, float scale, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t h = mix64(seed + i * 0x9E3779B97F4A7C15ull);
    const float u = (float)(int32_t)(h >> 32) * (scale / 2147483648.0f);
    out[i] = __float2bfloat16_rn(u);
  }
}

__global__ void k_fill_e4m3(uint8_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t h = mix64(seed + i * 0x9E3779B97F4A7C15ull);
    // Avoid NaN (0x7F / 0xFF) in e4m3
    uint8_t b = (uint8_t)(h & 0x7Eu) | (uint8_t)((h >> 8) & 0x80u);
    if ((b & 0x7Fu) > 0x68u) b = (uint8_t)((b & 0x80u) | 0x38u);  // keep finite moderate magnitudes
    out[i] = b;
  }
}

__global__ void k_fill_fp4_bytes(uint8_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t h = mix64(seed + i * 0x9E3779B97F4A7C15ull);
    out[i] = (uint8_t)(h & 0xFFu);
  }
}

// Fill ue8m0 scales mostly in {126, 127} with ~2% outliers in {124, 125, 128, 129}
// so ScaleCode exercises BOTH the 1-bit coded fast path AND the raw_at13 fallback path.
__global__ void k_fill_ue8m0(uint8_t* out, size_t n, uint8_t base, bool outliers, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t h = mix64(seed + i * 0xD1B54A32D192ED03ull);
    uint8_t v = base + (uint8_t)(h & 1u);
    if (outliers && ((h >> 8) & 63u) == 0u) {
      const int delta = (int)((h >> 16) & 3u) - 2;  // -2, -1, 0, +1
      v = (uint8_t)(base + (delta >= 0 ? delta + 2 : delta));
    }
    out[i] = v;
  }
}

__global__ void k_count_u8_diffs(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* diffs) {
  unsigned long long loc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    if (a[i] != b[i]) ++loc;
  }
  if (loc) atomicAdd(diffs, loc);
}

uint64_t count_diffs(const void* a, const void* b, size_t bytes, unsigned long long* d_cnt, cudaStream_t st) {
  CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned long long), st));
  k_count_u8_diffs<<<256, 256, 0, st>>>(static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), bytes, d_cnt);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long h = 0;
  CUDA_CHECK(cudaMemcpyAsync(&h, d_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  return (uint64_t)h;
}

// Skewed routing covering multi-tile experts (> 300 rows), full 96-row tiles, partial tiles (1..47 & 49..95),
// and empty experts (0 rows) so every branch of k_moe_up_96x192_pipe is exercised.
void make_skewed_routing(int M, int E, std::vector<int>& idx, std::vector<float>& wts) {
  idx.resize((size_t)M * dsk::kTopK);
  wts.resize((size_t)M * dsk::kTopK);
  uint64_t s = 0x123456789ABCDEF0ull ^ (uint64_t)M;
  auto next = [&]() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1Dull;
  };
  for (int m = 0; m < M; ++m) {
    int chosen[dsk::kTopK];
    float sum = 0.f;
    for (int k = 0; k < dsk::kTopK; ++k) {
      int e = 0;
      for (;;) {
        const uint64_t r = next();
        // 50% hot (experts 0..31 -> multi-tile), 45% warm (32..351), 5% rare (352..379); 380..383 empty
        const uint32_t bucket = (uint32_t)(r % 100u);
        if (bucket < 50u) e = (int)((r >> 8) % 32u);
        else if (bucket < 95u) e = 32 + (int)((r >> 8) % (E - 64));
        else e = (E - 32) + (int)((r >> 8) % 28u);
        bool dup = false;
        for (int j = 0; j < k; ++j)
          if (chosen[j] == e) dup = true;
        if (!dup) break;
      }
      chosen[k] = e;
      const float w = 0.1f + (float)((next() >> 40) & 0xFFFFu) * (0.9f / 65536.0f);
      idx[(size_t)m * dsk::kTopK + k] = e;
      wts[(size_t)m * dsk::kTopK + k] = w;
      sum += w;
    }
    for (int k = 0; k < dsk::kTopK; ++k) wts[(size_t)m * dsk::kTopK + k] /= sum;
  }
}

template <class Fn>
double bench_stream_ms(cudaStream_t st, Fn&& fn, int warmup = 3, int iters = 10) {
  for (int i = 0; i < warmup; ++i) fn(st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  std::vector<double> ts;
  ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(a, st));
    fn(st);
    CUDA_CHECK(cudaEventRecord(b, st));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    ts.push_back((double)ms);
  }
  std::sort(ts.begin(), ts.end());
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ts[ts.size() / 2];
}

template <class Fn>
double bench_graph_ms(cudaStream_t st, Fn&& fn, int warmup = 5, int iters = 30) {
  for (int i = 0; i < warmup; ++i) fn(st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaGraph_t g;
  cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < iters; ++i) fn(st);
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  std::vector<double> ts;
  for (int r = 0; r < 7; ++r) {
    CUDA_CHECK(cudaEventRecord(a, st));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaEventRecord(b, st));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    ts.push_back((double)ms / iters);
  }
  std::sort(ts.begin(), ts.end());
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(g);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ts[ts.size() / 2];
}

int test_moe_up_pipe(cudaStream_t st, unsigned long long* d_cnt) {
  std::printf("\n=== 1. k_moe_up_96x192_pipe (DSGB10_PF_W1W3_PIPE=0 vs =1) ===\n");
  setenv("DSGB10_PF_UP96", "1", 1);  // ensure PIPE=0 runs k_moe_up_96x192 for clean A/B

  const int Mmax = 16384;
  const size_t w13_raw_bytes = (size_t)kExperts * kInter * (kDim / 2);
  const size_t s13_raw_bytes = (size_t)kExperts * kInter * (kDim / 32);
  const size_t w2_raw_bytes = (size_t)kExperts * kDim * (kInter / 2);
  const size_t s2_raw_bytes = (size_t)kExperts * kDim * (kInter / 32);

  uint8_t *w1_raw = nullptr, *s1_raw = nullptr, *w3_raw = nullptr, *s3_raw = nullptr;
  uint8_t *w2_raw = nullptr, *s2_raw = nullptr;
  uint8_t *w1 = nullptr, *s1 = nullptr, *w3 = nullptr, *s3 = nullptr, *w2 = nullptr, *s2 = nullptr;
  CUDA_CHECK(cudaMalloc(&w1_raw, w13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&s1_raw, s13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&w3_raw, w13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&s3_raw, s13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&w2_raw, w2_raw_bytes));
  CUDA_CHECK(cudaMalloc(&s2_raw, s2_raw_bytes));
  CUDA_CHECK(cudaMalloc(&w1, w13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&s1, s13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&w3, w13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&s3, s13_raw_bytes));
  CUDA_CHECK(cudaMalloc(&w2, w2_raw_bytes));
  CUDA_CHECK(cudaMalloc(&s2, s2_raw_bytes));

  k_fill_fp4_bytes<<<512, 256, 0, st>>>(w1_raw, w13_raw_bytes, 101);
  k_fill_ue8m0<<<512, 256, 0, st>>>(s1_raw, s13_raw_bytes, 126, true, 102);
  k_fill_fp4_bytes<<<512, 256, 0, st>>>(w3_raw, w13_raw_bytes, 103);
  k_fill_ue8m0<<<512, 256, 0, st>>>(s3_raw, s13_raw_bytes, 126, true, 104);
  k_fill_fp4_bytes<<<512, 256, 0, st>>>(w2_raw, w2_raw_bytes, 105);
  k_fill_ue8m0<<<512, 256, 0, st>>>(s2_raw, s2_raw_bytes, 126, true, 106);

  for (int e = 0; e < kExperts; ++e) {
    dsk::tile_fp4(w1_raw + (size_t)e * kInter * (kDim / 2), s1_raw + (size_t)e * kInter * (kDim / 32),
                  w1 + (size_t)e * kInter * (kDim / 2), s1 + (size_t)e * kInter * (kDim / 32), kInter, kDim, st);
    dsk::tile_fp4(w3_raw + (size_t)e * kInter * (kDim / 2), s3_raw + (size_t)e * kInter * (kDim / 32),
                  w3 + (size_t)e * kInter * (kDim / 2), s3 + (size_t)e * kInter * (kDim / 32), kInter, kDim, st);
    dsk::tile_fp4(w2_raw + (size_t)e * kDim * (kInter / 2), s2_raw + (size_t)e * kDim * (kInter / 32),
                  w2 + (size_t)e * kDim * (kInter / 2), s2 + (size_t)e * kDim * (kInter / 32), kDim, kInter, st);
  }
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaFree(w1_raw); cudaFree(s1_raw); cudaFree(w3_raw); cudaFree(s3_raw); cudaFree(w2_raw); cudaFree(s2_raw);

  dsk::MoeWeights mw{};
  mw.w1 = w1; mw.s1 = s1; mw.w3 = w3; mw.s3 = s3; mw.w2 = w2; mw.s2 = s2;
  dsk::CodedScales cs = dsk::code_scales(mw, kExperts, st);
  std::printf("  ScaleCode built: share=(%.3f, %.3f, %.3f) code=%.2f MB raw=%.2f MB\n",
              cs.share[0], cs.share[1], cs.share[2], cs.code_bytes / 1e6, cs.raw_bytes / 1e6);

  __nv_bfloat16* xbf = nullptr;
  uint8_t *xq8 = nullptr, *xs8 = nullptr, *xq4 = nullptr, *xs4 = nullptr;
  CUDA_CHECK(cudaMalloc(&xbf, (size_t)Mmax * kDim * 2));
  CUDA_CHECK(cudaMalloc(&xq8, (size_t)Mmax * kDim));
  CUDA_CHECK(cudaMalloc(&xs8, (size_t)Mmax * (kDim / 32)));
  CUDA_CHECK(cudaMalloc(&xq4, (size_t)Mmax * (kDim / 2)));
  CUDA_CHECK(cudaMalloc(&xs4, (size_t)Mmax * (kDim / 32)));
  k_fill_bf16<<<512, 256, 0, st>>>(xbf, (size_t)Mmax * kDim, 1.5f, 201);
  dsk::act_quant(xbf, Mmax, kDim, xq8, xs8, st);
  dsk::quant_mxf4_perm_p(xbf, Mmax, kDim, xq4, xs4, st);

  int* d_idx = nullptr;
  float* d_wts = nullptr;
  CUDA_CHECK(cudaMalloc(&d_idx, (size_t)Mmax * dsk::kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_wts, (size_t)Mmax * dsk::kTopK * sizeof(float)));

  const size_t ws_bytes_max = dsk::moe_prefill_workspace_bytes(Mmax, kExperts);
  void *ws0 = nullptr, *ws1 = nullptr;
  CUDA_CHECK(cudaMalloc(&ws0, ws_bytes_max));
  CUDA_CHECK(cudaMalloc(&ws1, ws_bytes_max));

  int fails = 0;
  const int Ms[] = {4096, 8192, 16384};
  struct Mode { bool fp4; bool perm; const char* name; };
  const Mode modes[] = {
      {true, false, "fp4_act=1"},
      {false, false, "fp4_act=0 hq_perm=0"},
      {false, true, "fp4_act=0 hq_perm=1"},
  };

  for (int M : Ms) {
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    make_skewed_routing(M, kExperts, h_idx, h_wts);
    CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, kExperts);
    for (const auto& mode : modes) {
      const uint8_t* xq = mode.fp4 ? xq4 : xq8;
      const uint8_t* xs = mode.fp4 ? xs4 : xs8;

      // Zero both workspaces, run bucketing (phase 1) ONCE, then copy identical bucket layout to ws1.
      CUDA_CHECK(cudaMemsetAsync(ws0, 0, ws_bytes, st));
      dsk::MoePCfg cfg_b{};
      cfg_b.phases = 1;
      cfg_b.fp4_act = mode.fp4;
      cfg_b.hq_perm = mode.perm;
      dsk::moe_prefill(xq, xs, M, d_idx, d_wts, kExperts, mw, ws0, nullptr, st, cfg_b);
      CUDA_CHECK(cudaMemcpyAsync(ws1, ws0, ws_bytes, cudaMemcpyDeviceToDevice, st));

      dsk::MoePCfg cfg_u{};
      cfg_u.phases = 4;  // routed up only
      cfg_u.fp4_act = mode.fp4;
      cfg_u.hq_perm = mode.perm;

      setenv("DSGB10_PF_W1W3_PIPE", "0", 1);
      dsk::moe_prefill(xq, xs, M, d_idx, d_wts, kExperts, mw, ws0, nullptr, st, cfg_u);
      setenv("DSGB10_PF_W1W3_PIPE", "1", 1);
      dsk::moe_prefill(xq, xs, M, d_idx, d_wts, kExperts, mw, ws1, nullptr, st, cfg_u);

      const uint64_t diffs = count_diffs(ws0, ws1, ws_bytes, d_cnt, st);
      if (diffs != 0) ++fails;

      setenv("DSGB10_PF_W1W3_PIPE", "0", 1);
      const double ms_base = bench_stream_ms(st, [&](cudaStream_t s) {
        dsk::moe_prefill(xq, xs, M, d_idx, d_wts, kExperts, mw, ws0, nullptr, s, cfg_u);
      });
      setenv("DSGB10_PF_W1W3_PIPE", "1", 1);
      const double ms_pipe = bench_stream_ms(st, [&](cudaStream_t s) {
        dsk::moe_prefill(xq, xs, M, d_idx, d_wts, kExperts, mw, ws1, nullptr, s, cfg_u);
      });
      std::printf("  M=%5d  %-20s  diffs=%-6llu  base=%6.3f ms  pipe=%6.3f ms  speedup=%.2fx  %s\n",
                  M, mode.name, (unsigned long long)diffs, ms_base, ms_pipe, ms_base / ms_pipe,
                  diffs == 0 ? "PASS" : "FAIL");
    }
  }

  cudaFree(ws0); cudaFree(ws1); cudaFree(d_idx); cudaFree(d_wts);
  cudaFree(xbf); cudaFree(xq8); cudaFree(xs8); cudaFree(xq4); cudaFree(xs4);
  cudaFree(cs.mem);
  cudaFree(w1); cudaFree(s1); cudaFree(w3); cudaFree(s3); cudaFree(w2); cudaFree(s2);
  return fails;
}

int test_wide_gemm_mm(cudaStream_t st, unsigned long long* d_cnt) {
  std::printf("\n=== 2. gemm_fp8_p & gemm_woa_fp8_p (DSGB10_WIDE_GEMM_MM=0 vs =1) ===\n");
  const int Ms[] = {80, 96, 112, 128, 144, 160, 176, 192};
  const int Mmax = 192;
  int fails = 0;

  // Allocate max-sized input/weight/output buffers.
  const int Kmax = 8192;
  const int Nmax = 16384;
  uint8_t *xq = nullptr, *xs = nullptr, *w_raw = nullptr, *w_t = nullptr, *ws_sc = nullptr;
  uint8_t *w2_raw = nullptr, *w2_t = nullptr, *ws2_sc = nullptr;
  __nv_bfloat16 *y0 = nullptr, *y1 = nullptr, *y0_b = nullptr, *y1_b = nullptr;
  uint8_t *q0 = nullptr, *qs0 = nullptr, *q1 = nullptr, *qs1 = nullptr;

  CUDA_CHECK(cudaMalloc(&xq, (size_t)Mmax * Kmax));
  CUDA_CHECK(cudaMalloc(&xs, (size_t)Mmax * (Kmax / 32)));
  CUDA_CHECK(cudaMalloc(&w_raw, (size_t)Nmax * 4096));
  CUDA_CHECK(cudaMalloc(&w_t, (size_t)Nmax * 4096));
  CUDA_CHECK(cudaMalloc(&ws_sc, (size_t)(Nmax / 32) * (4096 / 32)));
  CUDA_CHECK(cudaMalloc(&w2_raw, (size_t)2048 * 5120));
  CUDA_CHECK(cudaMalloc(&w2_t, (size_t)2048 * 5120));
  CUDA_CHECK(cudaMalloc(&ws2_sc, (size_t)(2048 / 32) * (5120 / 32)));
  CUDA_CHECK(cudaMalloc(&y0, (size_t)Mmax * Nmax * 2));
  CUDA_CHECK(cudaMalloc(&y1, (size_t)Mmax * Nmax * 2));
  CUDA_CHECK(cudaMalloc(&y0_b, (size_t)Mmax * 2048 * 2));
  CUDA_CHECK(cudaMalloc(&y1_b, (size_t)Mmax * 2048 * 2));
  CUDA_CHECK(cudaMalloc(&q0, (size_t)Mmax * 4096));
  CUDA_CHECK(cudaMalloc(&qs0, (size_t)Mmax * (4096 / 32)));
  CUDA_CHECK(cudaMalloc(&q1, (size_t)Mmax * 4096));
  CUDA_CHECK(cudaMalloc(&qs1, (size_t)Mmax * (4096 / 32)));

  k_fill_e4m3<<<512, 256, 0, st>>>(xq, (size_t)Mmax * Kmax, 301);
  k_fill_ue8m0<<<256, 256, 0, st>>>(xs, (size_t)Mmax * (Kmax / 32), 125, false, 302);
  k_fill_e4m3<<<512, 256, 0, st>>>(w_raw, (size_t)Nmax * 4096, 303);
  k_fill_ue8m0<<<256, 256, 0, st>>>(ws_sc, (size_t)(Nmax / 32) * (4096 / 32), 126, false, 304);
  k_fill_e4m3<<<512, 256, 0, st>>>(w2_raw, (size_t)2048 * 5120, 305);
  k_fill_ue8m0<<<256, 256, 0, st>>>(ws2_sc, (size_t)(2048 / 32) * (5120 / 32), 126, false, 306);

  struct Fp8Shape { const char* name; int N0; int N1; int K; };
  const Fp8Shape shapes[] = {
      {"wq_b(8192x1280)", 8192, 0, 1280},
      {"wq_b+ix(8192+2048x1280)", 8192, 2048, 1280},
      {"wq_b_24M(16384x1536)", 16384, 0, 1536},
      {"wo_b(5120x2048)", 5120, 0, 2048},
      {"wo_b_16M(5120x3072)", 5120, 0, 3072},
      {"wqa+wkv(320+128x5120)", 320, 128, 5120},
  };

  for (const auto& sh : shapes) {
    dsk::tile_fp8(w_raw, w_t, sh.N0, sh.K, st);
    if (sh.N1 > 0) dsk::tile_fp8(w2_raw, w2_t, sh.N1, sh.K, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    for (int M : Ms) {
      CUDA_CHECK(cudaMemsetAsync(y0, 0, (size_t)M * sh.N0 * 2, st));
      CUDA_CHECK(cudaMemsetAsync(y1, 0, (size_t)M * sh.N0 * 2, st));
      if (sh.N1 > 0) {
        CUDA_CHECK(cudaMemsetAsync(y0_b, 0, (size_t)M * sh.N1 * 2, st));
        CUDA_CHECK(cudaMemsetAsync(y1_b, 0, (size_t)M * sh.N1 * 2, st));
      }
      const dsk::Fp8Seg seg0[2] = {{w_t, ws_sc, y0, sh.N0}, {w2_t, ws2_sc, y0_b, sh.N1}};
      const dsk::Fp8Seg seg1[2] = {{w_t, ws_sc, y1, sh.N0}, {w2_t, ws2_sc, y1_b, sh.N1}};
      const int nseg = sh.N1 > 0 ? 2 : 1;

      setenv("DSGB10_WIDE_GEMM_MM", "0", 1);
      dsk::gemm_fp8_p(xq, xs, M, seg0, nseg, sh.K, st);
      setenv("DSGB10_WIDE_GEMM_MM", "1", 1);
      dsk::gemm_fp8_p(xq, xs, M, seg1, nseg, sh.K, st);

      uint64_t diffs = count_diffs(y0, y1, (size_t)M * sh.N0 * 2, d_cnt, st);
      if (sh.N1 > 0) diffs += count_diffs(y0_b, y1_b, (size_t)M * sh.N1 * 2, d_cnt, st);

      // Verify CUDA-graph capture & replay with DSGB10_WIDE_GEMM_MM=1
      setenv("DSGB10_WIDE_GEMM_MM", "0", 1);
      const double ms_base = bench_graph_ms(st, [&](cudaStream_t s) {
        dsk::gemm_fp8_p(xq, xs, M, seg0, nseg, sh.K, s);
      });
      setenv("DSGB10_WIDE_GEMM_MM", "1", 1);
      CUDA_CHECK(cudaMemsetAsync(y1, 0, (size_t)M * sh.N0 * 2, st));
      if (sh.N1 > 0) CUDA_CHECK(cudaMemsetAsync(y1_b, 0, (size_t)M * sh.N1 * 2, st));
      const double ms_opt = bench_graph_ms(st, [&](cudaStream_t s) {
        dsk::gemm_fp8_p(xq, xs, M, seg1, nseg, sh.K, s);
      });
      diffs += count_diffs(y0, y1, (size_t)M * sh.N0 * 2, d_cnt, st);
      if (sh.N1 > 0) diffs += count_diffs(y0_b, y1_b, (size_t)M * sh.N1 * 2, d_cnt, st);
      if (diffs != 0) ++fails;

      std::printf("  gemm_fp8_p      %-24s M=%3d  diffs=%-4llu  base=%6.3f ms  opt=%6.3f ms  speedup=%.2fx  %s\n",
                  sh.name, M, (unsigned long long)diffs, ms_base, ms_opt, ms_base / ms_opt,
                  diffs == 0 ? "PASS" : "FAIL");
    }
  }

  // Test gemm_woa_fp8_p for both fp4_out=false and fp4_out=true at per-rank (N=2048, K=4096, 8MB)
  // and 16MB (N=4096, K=4096, group_rows=1024) shapes.
  struct WoaShape { const char* name; int N; int K; int group_rows; bool fp4_out; };
  const WoaShape woa_shapes[] = {
      {"woa_8M(2048x4096) fp8", 2048, 4096, 1024, false},
      {"woa_8M(2048x4096) fp4", 2048, 4096, 1024, true},
      {"woa_16M(4096x4096) fp8", 4096, 4096, 1024, false},
      {"woa_16M(4096x4096) fp4", 4096, 4096, 1024, true},
  };

  for (const auto& sh : woa_shapes) {
    dsk::tile_fp8(w_raw, w_t, sh.N, sh.K, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const int groups = sh.N / sh.group_rows;
    // Ensure xq/xs covers ldx = K * groups (for N=4096, groups=4 -> ldx=16384; re-use a dedicated buffer if > Kmax)
    uint8_t *wxq = xq, *wxs = xs;
    uint8_t *wxq_own = nullptr, *wxs_own = nullptr;
    if (sh.K * groups > Kmax) {
      CUDA_CHECK(cudaMalloc(&wxq_own, (size_t)Mmax * sh.K * groups));
      CUDA_CHECK(cudaMalloc(&wxs_own, (size_t)Mmax * (sh.K * groups / 32)));
      k_fill_e4m3<<<512, 256, 0, st>>>(wxq_own, (size_t)Mmax * sh.K * groups, 401);
      k_fill_ue8m0<<<256, 256, 0, st>>>(wxs_own, (size_t)Mmax * (sh.K * groups / 32), 125, false, 402);
      wxq = wxq_own;
      wxs = wxs_own;
    }

    for (int M : Ms) {
      const size_t q_bytes = (size_t)M * (sh.fp4_out ? (sh.N / 2) : sh.N);
      const size_t qs_bytes = (size_t)M * (sh.N / 32);
      CUDA_CHECK(cudaMemsetAsync(q0, 0, q_bytes, st));
      CUDA_CHECK(cudaMemsetAsync(qs0, 0, qs_bytes, st));
      CUDA_CHECK(cudaMemsetAsync(q1, 0, q_bytes, st));
      CUDA_CHECK(cudaMemsetAsync(qs1, 0, qs_bytes, st));

      setenv("DSGB10_WIDE_GEMM_MM", "0", 1);
      dsk::gemm_woa_fp8_p(wxq, wxs, M, w_t, ws_sc, sh.N, sh.K, sh.group_rows, q0, qs0, st, sh.fp4_out);
      setenv("DSGB10_WIDE_GEMM_MM", "1", 1);
      dsk::gemm_woa_fp8_p(wxq, wxs, M, w_t, ws_sc, sh.N, sh.K, sh.group_rows, q1, qs1, st, sh.fp4_out);

      uint64_t diffs = count_diffs(q0, q1, q_bytes, d_cnt, st) + count_diffs(qs0, qs1, qs_bytes, d_cnt, st);

      setenv("DSGB10_WIDE_GEMM_MM", "0", 1);
      const double ms_base = bench_graph_ms(st, [&](cudaStream_t s) {
        dsk::gemm_woa_fp8_p(wxq, wxs, M, w_t, ws_sc, sh.N, sh.K, sh.group_rows, q0, qs0, s, sh.fp4_out);
      });
      setenv("DSGB10_WIDE_GEMM_MM", "1", 1);
      CUDA_CHECK(cudaMemsetAsync(q1, 0, q_bytes, st));
      CUDA_CHECK(cudaMemsetAsync(qs1, 0, qs_bytes, st));
      const double ms_opt = bench_graph_ms(st, [&](cudaStream_t s) {
        dsk::gemm_woa_fp8_p(wxq, wxs, M, w_t, ws_sc, sh.N, sh.K, sh.group_rows, q1, qs1, s, sh.fp4_out);
      });
      diffs += count_diffs(q0, q1, q_bytes, d_cnt, st) + count_diffs(qs0, qs1, qs_bytes, d_cnt, st);
      if (diffs != 0) ++fails;

      std::printf("  gemm_woa_fp8_p  %-24s M=%3d  diffs=%-4llu  base=%6.3f ms  opt=%6.3f ms  speedup=%.2fx  %s\n",
                  sh.name, M, (unsigned long long)diffs, ms_base, ms_opt, ms_base / ms_opt,
                  diffs == 0 ? "PASS" : "FAIL");
    }

    if (wxq_own) cudaFree(wxq_own);
    if (wxs_own) cudaFree(wxs_own);
  }

  cudaFree(xq); cudaFree(xs); cudaFree(w_raw); cudaFree(w_t); cudaFree(ws_sc);
  cudaFree(w2_raw); cudaFree(w2_t); cudaFree(ws2_sc);
  cudaFree(y0); cudaFree(y1); cudaFree(y0_b); cudaFree(y1_b);
  cudaFree(q0); cudaFree(qs0); cudaFree(q1); cudaFree(qs1);
  return fails;
}

}  // namespace

int main() {
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== test_prefill_wavec on %s (SM %d.%d, %d SMs) ===\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  unsigned long long* d_cnt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(unsigned long long)));

  int fails = 0;
  fails += test_moe_up_pipe(st, d_cnt);
  fails += test_wide_gemm_mm(st, d_cnt);

  cudaFree(d_cnt);
  cudaStreamDestroy(st);
  std::printf("\n=== SUMMARY: %s (%d failures) ===\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}
