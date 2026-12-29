// Standalone 0-ULP parity, CUDA-graph replay, and latency test for Wave C MoE decode speedups:
//   1. Per-expert red.async W1/W3 -> W2 overlap (DSGB10_MOE_REDASYNC=0 vs =1) across R = 1,2,3,4,6,8
//   2. moe_rows128 monolithic vs moe_rows128_up + multi-strip moe_rows128_down_strip across M = 65,80,96,112,128
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

constexpr int kDim = 5120;
constexpr int kInter = 576;
constexpr int kE = 64;
constexpr int kMaxM = dsk::kWRows128;  // 128

__host__ __device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}

__global__ void k_fill_bytes(uint8_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    out[i] = (uint8_t)(h & 0xFFu);
  }
}

// Fill ue8m0 scales mostly in {base, base+1} with ~2% outliers so ScaleCode tests both coded and raw groups.
__global__ void k_fill_scales(uint8_t* out, size_t n, uint8_t base, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    uint8_t v = (h % 53u == 0u) ? (uint8_t)(base + 2u + (h >> 8) % 3u) : (uint8_t)(base + (h & 1u));
    out[i] = v;
  }
}

// Fill finite e4m3 weights (avoid NaN 0x7F / 0xFF and extreme exponents).
__global__ void k_fill_e4m3(uint8_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    uint8_t sign = (uint8_t)((h & 1u) << 7);
    uint8_t exp = (uint8_t)(4u + ((h >> 1) % 7u));  // exp in 4..10 (finite, well-scaled)
    uint8_t man = (uint8_t)((h >> 8) & 7u);
    out[i] = (uint8_t)(sign | (exp << 3) | man);
  }
}

__global__ void k_fill_bf16(uint16_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    float u0 = (float)(uint16_t)(h) * (1.0f / 65536.0f) - 0.5f;
    float u1 = (float)(uint16_t)(h >> 16) * (1.0f / 65536.0f) - 0.5f;
    __nv_bfloat16 b = __float2bfloat16_rn((u0 + u1) * 0.5f);
    out[i] = *reinterpret_cast<uint16_t*>(&b);
  }
}

template <class T>
T* dalloc_zero(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return static_cast<T*>(p);
}

template <class T>
std::vector<T> to_host(const T* d, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b, size_t* nans = nullptr) {
  size_t diffs = 0, nn = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) || std::isnan(b[i])) ++nn;
    uint32_t ua, ub;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    diffs += (ua != ub);
  }
  if (nans) *nans = nn;
  return diffs;
}

void build_routing(int M, int E, uint64_t seed, std::vector<int>& idx, std::vector<float>& wts) {
  idx.resize((size_t)M * dsk::kTopK);
  wts.resize((size_t)M * dsk::kTopK);
  for (int m = 0; m < M; ++m) {
    int chosen[dsk::kTopK];
    int c = 0;
    uint64_t s = seed + (uint64_t)m * 1315423911ull;
    while (c < dsk::kTopK) {
      s = mix64(s + 1);
      // Mix hot shared experts (0..15) and cold experts (0..E-1)
      int e = ((s & 3u) == 0u) ? (int)((s >> 4) % 16u) : (int)((s >> 4) % (uint64_t)E);
      bool dup = false;
      for (int j = 0; j < c; ++j) dup |= (chosen[j] == e);
      if (!dup) chosen[c++] = e;
    }
    float sum = 0.f;
    for (int k = 0; k < dsk::kTopK; ++k) {
      s = mix64(s + 7);
      float w = 0.1f + 0.9f * (float)((s >> 8) & 0xFFFFu) / 65535.f;
      idx[(size_t)m * dsk::kTopK + k] = chosen[k];
      wts[(size_t)m * dsk::kTopK + k] = w;
      sum += w;
    }
    for (int k = 0; k < dsk::kTopK; ++k) wts[(size_t)m * dsk::kTopK + k] *= 2.5f / sum;
  }
}

}  // namespace

int main() {
  int fail = 0;
  dsk::moe_init();

  cudaStream_t st = nullptr, sa = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking));

  printf("test_moe_wavec: synthesizing E=%d routed experts + shared expert (D=%d, I=%d)\n", kE, kDim, kInter);

  // Synthesize routed FP4 weights + scales and tile them with dsk::tile_fp4
  auto make_fp4 = [&](int N, int K, uint64_t seed, uint8_t sbase, const uint8_t*& wt_out, const uint8_t*& st_out) {
    const size_t wb = (size_t)N * (K / 2), sb = (size_t)N * (K / 32);
    uint8_t* raw_w = dalloc_zero<uint8_t>(wb);
    uint8_t* raw_s = dalloc_zero<uint8_t>(sb);
    uint8_t* tw = dalloc_zero<uint8_t>(wb);
    uint8_t* ts = dalloc_zero<uint8_t>(sb);
    k_fill_bytes<<<256, 256, 0, st>>>(raw_w, wb, seed);
    k_fill_scales<<<256, 256, 0, st>>>(raw_s, sb, sbase, seed + 1000);
    dsk::tile_fp4(raw_w, raw_s, tw, ts, N, K, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(raw_w));
    CUDA_CHECK(cudaFree(raw_s));
    wt_out = tw;
    st_out = ts;
  };
  auto make_fp8 = [&](int N, int K, uint64_t seed, uint8_t sbase, const uint8_t*& wt_out, const uint8_t*& s_out) {
    const size_t wb = (size_t)N * K, sb = (size_t)(N / 32) * (K / 32);
    uint8_t* raw_w = dalloc_zero<uint8_t>(wb);
    uint8_t* tw = dalloc_zero<uint8_t>(wb);
    uint8_t* sc = dalloc_zero<uint8_t>(sb);
    k_fill_e4m3<<<256, 256, 0, st>>>(raw_w, wb, seed);
    k_fill_scales<<<256, 256, 0, st>>>(sc, sb, sbase, seed + 2000);
    dsk::tile_fp8(raw_w, tw, N, K, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(raw_w));
    wt_out = tw;
    s_out = sc;
  };

  dsk::MoeWeights mw_raw{};
  make_fp4(kE * kInter, kDim, 101, 121, mw_raw.w1, mw_raw.s1);
  make_fp4(kE * kInter, kDim, 202, 121, mw_raw.w3, mw_raw.s3);
  make_fp4(kE * kDim, kInter, 303, 120, mw_raw.w2, mw_raw.s2);
  make_fp8(kInter, kDim, 404, 121, mw_raw.sh_w1, mw_raw.sh_s1);
  make_fp8(kInter, kDim, 505, 121, mw_raw.sh_w3, mw_raw.sh_s3);
  make_fp8(kDim, kInter, 606, 120, mw_raw.sh_w2, mw_raw.sh_s2);

  dsk::MoeWeights mw_cs = mw_raw;
  dsk::CodedScales cs_mem = dsk::code_scales(mw_cs, kE, st);
  mw_cs.s1 = mw_cs.s3 = mw_cs.s2 = nullptr;  // verify coded-scale path never touches raw scales
  printf("  code_scales share: w1=%.2f%% w3=%.2f%% w2=%.2f%%\n",
         100.0 * cs_mem.share[0], 100.0 * cs_mem.share[1], 100.0 * cs_mem.share[2]);

  // Activations [kMaxM][kDim]
  uint16_t* dx = dalloc_zero<uint16_t>((size_t)kMaxM * kDim);
  uint8_t* dxq = dalloc_zero<uint8_t>((size_t)kMaxM * kDim);
  uint8_t* dxs = dalloc_zero<uint8_t>((size_t)kMaxM * (kDim / 32));
  k_fill_bf16<<<256, 256, 0, st>>>(dx, (size_t)kMaxM * kDim, 707);
  dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(dx), kMaxM, kDim, dxq, dxs, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  int* didx = dalloc_zero<int>((size_t)kMaxM * dsk::kTopK);
  float* dwts = dalloc_zero<float>((size_t)kMaxM * dsk::kTopK);
  uint8_t* ws = dalloc_zero<uint8_t>(dsk::moe_workspace_bytes());
  const size_t ws128_bytes = (size_t)(dsk::kWRows128 * dsk::kTopK + dsk::kWRows128) * (kInter + kInter / 32);
  uint8_t* ws128 = dalloc_zero<uint8_t>(ws128_bytes);
  float* y_ref = dalloc_zero<float>((size_t)kMaxM * kDim);
  float* y_got = dalloc_zero<float>((size_t)kMaxM * kDim);

  // =========================================================================
  // Test 1: moe with redasync=0 vs redasync=1 across R = 1, 2, 3, 4, 6, 8
  //         (0-ULP parity, 10x CUDA graph capture/replay, latency benchmark)
  // =========================================================================
  printf("\n[Test 1] dsk::moe redasync=0 vs redasync=1 (R=1,2,3,4,6,8; raw & coded scales; CUDA graph x10)\n");
  for (int use_cs : {0, 1}) {
    const dsk::MoeWeights& mw = use_cs ? mw_cs : mw_raw;
    const char* tag = use_cs ? "CS" : "RAW";
    for (int R : {1, 2, 3, 4, 6, 8}) {
      std::vector<int> hidx;
      std::vector<float> hwts;
      build_routing(R, kE, 10000 + 37 * R + 997 * use_cs, hidx, hwts);
      CUDA_CHECK(cudaMemcpyAsync(didx, hidx.data(), hidx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(dwts, hwts.data(), hwts.size() * sizeof(float), cudaMemcpyHostToDevice, st));

      dsk::MoeCfg c0{};
      c0.down = (R == 1) ? 2 : 4;
      c0.pdl = true;
      c0.phases = 3;
      c0.redasync = 0;

      dsk::MoeCfg c1 = c0;
      c1.redasync = 1;

      // Eager 0-ULP parity
      CUDA_CHECK(cudaMemsetAsync(y_ref, 0xFF, (size_t)R * kDim * sizeof(float), st));
      dsk::moe(dxq, dxs, R, didx, dwts, mw, ws, y_ref, c0, st);
      CUDA_CHECK(cudaMemsetAsync(y_got, 0xFF, (size_t)R * kDim * sizeof(float), st));
      dsk::moe(dxq, dxs, R, didx, dwts, mw, ws, y_got, c1, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      auto href = to_host(y_ref, (size_t)R * kDim);
      auto hgot = to_host(y_got, (size_t)R * kDim);
      size_t nans = 0;
      size_t diffs = count_bit_diffs(href, hgot, &nans);

      // CUDA Graph capture (2 consecutive calls in graph) + 10 replays (20 back-to-back self-resets)
      cudaGraph_t g0 = nullptr, g1 = nullptr;
      cudaGraphExec_t ge0 = nullptr, ge1 = nullptr;
      constexpr int kGraphCalls = 10;

      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int k = 0; k < kGraphCalls; ++k) dsk::moe(dxq, dxs, R, didx, dwts, mw, ws, y_ref, c0, st);
      CUDA_CHECK(cudaStreamEndCapture(st, &g0));
      CUDA_CHECK(cudaGraphInstantiate(&ge0, g0, nullptr, nullptr, 0));

      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      for (int k = 0; k < kGraphCalls; ++k) dsk::moe(dxq, dxs, R, didx, dwts, mw, ws, y_got, c1, st);
      CUDA_CHECK(cudaStreamEndCapture(st, &g1));
      CUDA_CHECK(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));

      size_t graph_diffs = 0;
      for (int rep = 0; rep < 10; ++rep) {
        CUDA_CHECK(cudaMemsetAsync(y_got, 0xFF, (size_t)R * kDim * sizeof(float), st));
        CUDA_CHECK(cudaGraphLaunch(ge1, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        auto hg = to_host(y_got, (size_t)R * kDim);
        graph_diffs += count_bit_diffs(href, hg);
      }

      // Warmed-up latency comparison (CS only, or both)
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0));
      CUDA_CHECK(cudaEventCreate(&e1));
      constexpr int kWarm = 5, kBench = 40;
      for (int i = 0; i < kWarm; ++i) CUDA_CHECK(cudaGraphLaunch(ge0, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaEventRecord(e0, st));
      for (int i = 0; i < kBench; ++i) CUDA_CHECK(cudaGraphLaunch(ge0, st));
      CUDA_CHECK(cudaEventRecord(e1, st));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms0 = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms0, e0, e1));

      for (int i = 0; i < kWarm; ++i) CUDA_CHECK(cudaGraphLaunch(ge1, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaEventRecord(e0, st));
      for (int i = 0; i < kBench; ++i) CUDA_CHECK(cudaGraphLaunch(ge1, st));
      CUDA_CHECK(cudaEventRecord(e1, st));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms1 = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms1, e0, e1));

      const double us0 = (double)ms0 * 1000.0 / (kBench * kGraphCalls);
      const double us1 = (double)ms1 * 1000.0 / (kBench * kGraphCalls);
      const bool ok = (diffs == 0 && graph_diffs == 0 && nans == 0);
      fail += !ok;
      printf("  [%3s] R=%d  %s  eager_diffs=%zu  graph10x10_diffs=%zu  nans=%zu  | stock=%.1f us  redasync=%.1f us  delta=%+.1f us (40L: %+.2f ms)\n",
             tag, R, ok ? "PASS" : "FAIL", diffs, graph_diffs, nans, us0, us1, us1 - us0, (us1 - us0) * 40.0 / 1000.0);

      CUDA_CHECK(cudaEventDestroy(e0));
      CUDA_CHECK(cudaEventDestroy(e1));
      CUDA_CHECK(cudaGraphExecDestroy(ge0));
      CUDA_CHECK(cudaGraphExecDestroy(ge1));
      CUDA_CHECK(cudaGraphDestroy(g0));
      CUDA_CHECK(cudaGraphDestroy(g1));
    }
  }

  // =========================================================================
  // Test 2: moe_rows128 monolithic vs moe_rows128_up + N-strip moe_rows128_down_strip
  //         across M = 65, 80, 96, 112, 128 (0-ULP parity + CUDA graph capture/replay)
  // =========================================================================
  printf("\n[Test 2] moe_rows128 monolithic vs moe_rows128_up + strip moe_rows128_down_strip (M=65,80,96,112,128)\n");
  cudaEvent_t ev_pipe[8];
  for (auto& e : ev_pipe) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

  for (int use_cs : {0, 1}) {
    const dsk::MoeWeights& mw = use_cs ? mw_cs : mw_raw;
    const char* tag = use_cs ? "CS" : "RAW";
    for (int M : {65, 80, 96, 112, 128}) {
      std::vector<int> hidx;
      std::vector<float> hwts;
      build_routing(M, kE, 50000 + 41 * M + 997 * use_cs, hidx, hwts);
      CUDA_CHECK(cudaMemcpyAsync(didx, hidx.data(), hidx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(dwts, hwts.data(), hwts.size() * sizeof(float), cudaMemcpyHostToDevice, st));

      // Monolithic reference
      CUDA_CHECK(cudaMemsetAsync(ws128, 0xAB, ws128_bytes, st));
      CUDA_CHECK(cudaMemsetAsync(y_ref, 0xFF, (size_t)M * kDim * sizeof(float), st));
      dsk::moe_rows128(dxq, dxs, M, didx, dwts, mw, ws128, y_ref, st, 0);
      CUDA_CHECK(cudaStreamSynchronize(st));
      auto href = to_host(y_ref, (size_t)M * kDim);

      for (int nstrips : {2, 4, 5}) {
        const int scols = kDim / nstrips;
        CUDA_CHECK(cudaMemsetAsync(ws128, 0xCD, ws128_bytes, st));
        CUDA_CHECK(cudaMemsetAsync(y_got, 0xFF, (size_t)M * kDim * sizeof(float), st));
        dsk::moe_rows128_up(dxq, dxs, M, didx, dwts, mw, ws128, st, 0);
        for (int c = 0; c < nstrips; ++c) {
          dsk::moe_rows128_down_strip(M, didx, mw, ws128, y_got, c * scols, scols, st, 0);
          CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
          CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaStreamSynchronize(sa));
        auto hgot = to_host(y_got, (size_t)M * kDim);
        size_t nans = 0;
        size_t diffs = count_bit_diffs(href, hgot, &nans);

        // CUDA graph capture/replay for 4-strip (mimicking model.cu strip event fork/join)
        size_t graph_diffs = 0;
        if (nstrips == 4) {
          cudaEvent_t ev_join;
          CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
          cudaGraph_t g = nullptr;
          cudaGraphExec_t ge = nullptr;
          CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
          dsk::moe_rows128_up(dxq, dxs, M, didx, dwts, mw, ws128, st, 0);
          for (int c = 0; c < nstrips; ++c) {
            dsk::moe_rows128_down_strip(M, didx, mw, ws128, y_got, c * scols, scols, st, 0);
            CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
            CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
          }
          CUDA_CHECK(cudaEventRecord(ev_join, sa));
          CUDA_CHECK(cudaStreamWaitEvent(st, ev_join, 0));
          CUDA_CHECK(cudaStreamEndCapture(st, &g));
          CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

          for (int rep = 0; rep < 5; ++rep) {
            CUDA_CHECK(cudaMemsetAsync(y_got, 0xFF, (size_t)M * kDim * sizeof(float), st));
            CUDA_CHECK(cudaGraphLaunch(ge, st));
            CUDA_CHECK(cudaStreamSynchronize(st));
            auto hg = to_host(y_got, (size_t)M * kDim);
            graph_diffs += count_bit_diffs(href, hg);
          }
          CUDA_CHECK(cudaGraphExecDestroy(ge));
          CUDA_CHECK(cudaGraphDestroy(g));
          CUDA_CHECK(cudaEventDestroy(ev_join));
        }

        const bool ok = (diffs == 0 && graph_diffs == 0 && nans == 0);
        fail += !ok;
        printf("  [%3s] M=%3d  strips=%d (scols=%4d)  %s  eager_diffs=%zu  graph5x_diffs=%zu  nans=%zu\n",
               tag, M, nstrips, scols, ok ? "PASS" : "FAIL", diffs, graph_diffs, nans);
      }
    }
  }

  for (auto& e : ev_pipe) CUDA_CHECK(cudaEventDestroy(e));
  CUDA_CHECK(cudaFree(cs_mem.mem));
  for (auto p : {mw_raw.w1, mw_raw.s1, mw_raw.w3, mw_raw.s3, mw_raw.w2, mw_raw.s2,
                 mw_raw.sh_w1, mw_raw.sh_s1, mw_raw.sh_w3, mw_raw.sh_s3, mw_raw.sh_w2, mw_raw.sh_s2})
    CUDA_CHECK(cudaFree((void*)p));
  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dxq));
  CUDA_CHECK(cudaFree(dxs));
  CUDA_CHECK(cudaFree(didx));
  CUDA_CHECK(cudaFree(dwts));
  CUDA_CHECK(cudaFree(ws));
  CUDA_CHECK(cudaFree(ws128));
  CUDA_CHECK(cudaFree(y_ref));
  CUDA_CHECK(cudaFree(y_got));
  CUDA_CHECK(cudaStreamDestroy(st));
  CUDA_CHECK(cudaStreamDestroy(sa));

  printf("\ntest_moe_wavec: %s (fail=%d)\n", fail == 0 ? "ALL PASSED" : "FAILED", fail);
  return fail == 0 ? 0 : 1;
}
