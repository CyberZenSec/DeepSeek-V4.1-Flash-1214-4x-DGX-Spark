// Standalone 0-ULP parity, CUDA-graph replay, PDL race-safety, and cold-DRAM latency test for Wave D-1:
//   1. Lossless kBF16X 12-bit router gate (bf16x_encode + gemv_bf16x_norm with q_out/qs_out vs gemv_bf16_norm)
//      on N=384, K=5120 across M=1..8 (plus unfused16 gemv_bf16x & fused M=9..16, and raw_tiles > 0 fallback).
//   2. 48-CTA persistent wq_b + ix (DSGB10_GEMV_NORM_P_WQB=0 vs =1) across M=2..8 (and M=9..16) with
//      skip_seg1=0 and skip_seg1=1 (including prior-kernel device write of *skip_seg1 under PDL).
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

__host__ __device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}

// Fill realistic BF16 weights whose tile exponents stay within a 16-value window (matching real router gate weights),
// plus optional wide-exponent outliers in every `outlier_stride`-th element to exercise raw_tiles > 0 fallback.
__global__ void k_fill_bf16_weights(uint16_t* out, size_t n, uint64_t seed, int outlier_stride) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    if (outlier_stride > 0 && (i % (size_t)outlier_stride) == 0) {
      // Exponent 100 (~2^-27) vs normal ~120..127 -> span > 15 forces raw tile
      uint16_t sign = (uint16_t)((h & 1u) << 15);
      uint16_t man = (uint16_t)((h >> 1) & 0x7Fu);
      out[i] = (uint16_t)(sign | (100u << 7) | man);
      continue;
    }
    uint16_t sign = (uint16_t)((h & 1u) << 15);
    uint16_t exp = (uint16_t)(116u + ((h >> 1) % 12u));  // 12 exponents: fits in 4-bit offset
    uint16_t man = (uint16_t)((h >> 8) & 0x7Fu);
    out[i] = (uint16_t)(sign | (exp << 7) | man);
  }
}

__global__ void k_fill_bf16_act(uint16_t* out, size_t n, uint64_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    float u0 = (float)(uint16_t)(h) * (1.0f / 65536.0f) - 0.5f;
    float u1 = (float)(uint16_t)(h >> 16) * (1.0f / 65536.0f) - 0.5f;
    __nv_bfloat16 b = __float2bfloat16_rn((u0 + u1) * scale);
    out[i] = *reinterpret_cast<uint16_t*>(&b);
  }
}

__global__ void k_fill_bf16_normw(uint16_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    float v = 0.5f + 1.0f * (float)(uint16_t)(h) * (1.0f / 65536.0f);
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    out[i] = *reinterpret_cast<uint16_t*>(&b);
  }
}

__global__ void k_fill_e4m3(uint8_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    uint8_t sign = (uint8_t)((h & 1u) << 7);
    uint8_t exp = (uint8_t)(4u + ((h >> 1) % 7u));
    uint8_t man = (uint8_t)((h >> 8) & 7u);
    out[i] = (uint8_t)(sign | (exp << 3) | man);
  }
}

__global__ void k_fill_scales(uint8_t* out, size_t n, uint8_t base, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = mix64(seed + i);
    out[i] = (uint8_t)(base + (h & 3u));
  }
}

// Prior-kernel writer for skip_seg1 (with slight work so PDL overlap with k_gemv_fp8_norm_p is actively stressed).
__global__ void k_write_skip_flag(uint8_t* flag, uint8_t val, uint32_t* sink, int spin) {
  uint32_t acc = val;
  for (int i = 0; i < spin; ++i) acc = acc * 1664525u + 1013904223u;
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *flag = val;
    if (sink) *sink = acc;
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

size_t diff_f32(const std::vector<float>& a, const std::vector<float>& b, size_t* nans = nullptr) {
  size_t d = 0, nn = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::isnan(a[i]) || std::isnan(b[i])) ++nn;
    uint32_t ua, ub;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    d += (ua != ub);
  }
  if (nans) *nans = nn;
  return d;
}

size_t diff_u8(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += (a[i] != b[i]);
  return d;
}

size_t diff_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += (a[i] != b[i]);
  return d;
}

template <class Fn>
double bench_us(cudaStream_t st, int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn(i);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; ++i) fn(i);
  CUDA_CHECK(cudaEventRecord(e1, st));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return (double)ms * 1000.0 / (double)iters;
}

}  // namespace

int main() {
  int fail = 0;
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  // =========================================================================
  // TEST 1: Lossless kBF16X 12-bit Router Gate (N=384, K=5120)
  // =========================================================================
  {
    constexpr int N = 384;
    constexpr int K = 5120;
    constexpr float kEps = 1e-20f;
    constexpr int kRing = 12;  // 12 * 3.93 MB = 47.2 MB > 24 MB GB10 L2 -> cold DRAM bench
    const size_t raw_bytes = (size_t)N * K * 2;
    const dsk::GemvCfg cgate{1, 1, 8, true, false, -1, 0};

    std::printf("=== [Test 1] Lossless kBF16X Router Gate (N=%d, K=%d) ===\n", N, K);

    std::vector<uint8_t*> w_raw(kRing, nullptr);
    std::vector<uint8_t*> w_x(kRing, nullptr);
    size_t x_bytes = 0;
    int x_raw_tiles = 0;

    uint16_t* tmp_nat = dalloc_zero<uint16_t>((size_t)N * K);
    for (int r = 0; r < kRing; ++r) {
      w_raw[r] = dalloc_zero<uint8_t>(raw_bytes);
      // Slot 1 injects wide-exponent outliers to exercise raw_tiles > 0 fallback seamlessly
      const int outlier_stride = (r == 1) ? 4099 : 0;
      k_fill_bf16_weights<<<256, 256, 0, st>>>(tmp_nat, (size_t)N * K, 1001ull + 777ull * r, outlier_stride);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(tmp_nat), w_raw[r], N, K * 2, st);
      size_t xb = 0;
      int raw = 0;
      w_x[r] = dsk::bf16x_encode(w_raw[r], N, K, &xb, &raw, st);
      const uint64_t bad = dsk::bf16x_check(w_x[r], w_raw[r], N, K, st);
      if (bad != 0) {
        std::printf("  FAIL: slot %d bf16x_check reported %llu bad 16B chunks!\n", r, (unsigned long long)bad);
        ++fail;
      }
      if (r == 0) x_bytes = xb, x_raw_tiles = raw;
      if (r == 1) {
        std::printf("  raw_tiles fallback check (slot 1): %zu B (raw_tiles=%d), bf16x_check=%llu\n",
                    xb, raw, (unsigned long long)bad);
        if (raw == 0) {
          std::printf("  FAIL: expected raw_tiles > 0 on slot 1!\n");
          ++fail;
        }
      }
    }
    CUDA_CHECK(cudaFree(tmp_nat));
    std::printf("  slot 0 coded: %zu B vs %zu B raw (40L: %.2f MB -> %.2f MB, -%.2f MB/step, raw_tiles=%d)\n",
                x_bytes, raw_bytes, 40.0 * raw_bytes / 1e6, 40.0 * x_bytes / 1e6,
                40.0 * (raw_bytes - x_bytes) / 1e6, x_raw_tiles);

    __nv_bfloat16* dx = reinterpret_cast<__nv_bfloat16*>(dalloc_zero<uint16_t>((size_t)dsk::kMaxRows * K));
    __nv_bfloat16* dnw = reinterpret_cast<__nv_bfloat16*>(dalloc_zero<uint16_t>(K));
    __nv_bfloat16* dy_norm = reinterpret_cast<__nv_bfloat16*>(dalloc_zero<uint16_t>((size_t)dsk::kMaxRows * K));
    k_fill_bf16_act<<<256, 256, 0, st>>>(reinterpret_cast<uint16_t*>(dx), (size_t)dsk::kMaxRows * K, 3333, 1.5f);
    k_fill_bf16_normw<<<64, 256, 0, st>>>(reinterpret_cast<uint16_t*>(dnw), K, 4444);
    CUDA_CHECK(cudaStreamSynchronize(st));

    float* gl_ref = dalloc_zero<float>((size_t)dsk::kMaxRows * N);
    float* gl_got = dalloc_zero<float>((size_t)dsk::kMaxRows * N);
    uint8_t* yq_ref = dalloc_zero<uint8_t>((size_t)dsk::kMaxRows * K);
    uint8_t* ys_ref = dalloc_zero<uint8_t>((size_t)dsk::kMaxRows * (K / 32));
    uint8_t* yq_got = dalloc_zero<uint8_t>((size_t)dsk::kMaxRows * K);
    uint8_t* ys_got = dalloc_zero<uint8_t>((size_t)dsk::kMaxRows * (K / 32));

    // Parity across M = 1..8 (both slot 0 [raw_tiles=0] and slot 1 [raw_tiles>0]) + M = 9, 12, 16 (fused & unfused16)
    for (int slot : {0, 1}) {
      for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
        CUDA_CHECK(cudaMemsetAsync(gl_ref, 0xA5, (size_t)M * N * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(gl_got, 0x5A, (size_t)M * N * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(yq_ref, 0xA5, (size_t)M * K, st));
        CUDA_CHECK(cudaMemsetAsync(yq_got, 0x5A, (size_t)M * K, st));
        CUDA_CHECK(cudaMemsetAsync(ys_ref, 0xA5, (size_t)M * (K / 32), st));
        CUDA_CHECK(cudaMemsetAsync(ys_got, 0x5A, (size_t)M * (K / 32), st));

        dsk::gemv_bf16_norm(dx, dnw, kEps, M, w_raw[slot], N, K, gl_ref, nullptr, cgate, st, yq_ref, ys_ref);
        dsk::gemv_bf16x_norm(dx, dnw, kEps, M, w_x[slot], N, K, gl_got, nullptr, cgate, st, yq_got, ys_got);
        CUDA_CHECK(cudaStreamSynchronize(st));

        size_t nans = 0;
        const size_t dg = diff_f32(to_host(gl_ref, (size_t)M * N), to_host(gl_got, (size_t)M * N), &nans);
        const size_t dq = diff_u8(to_host(yq_ref, (size_t)M * K), to_host(yq_got, (size_t)M * K));
        const size_t ds = diff_u8(to_host(ys_ref, (size_t)M * (K / 32)), to_host(ys_got, (size_t)M * (K / 32)));
        if (dg || dq || ds || nans) {
          std::printf("  FAIL fused slot=%d M=%2d: gl_diff=%zu yq_diff=%zu ys_diff=%zu nans=%zu\n",
                      slot, M, dg, dq, ds, nans);
          ++fail;
        }

        if (M > dsk::kLowRows) {
          // Also verify unfused16 path: rmsnorm + gemv_bf16 vs gemv_bf16x
          dsk::rmsnorm(dx, dnw, M, K, kEps, dy_norm, nullptr, nullptr, st, 32 * cgate.wn * cgate.wk);
          CUDA_CHECK(cudaMemsetAsync(gl_ref, 0xA5, (size_t)M * N * sizeof(float), st));
          CUDA_CHECK(cudaMemsetAsync(gl_got, 0x5A, (size_t)M * N * sizeof(float), st));
          dsk::gemv_bf16(dy_norm, M, w_raw[slot], N, K, gl_ref, nullptr, cgate, false, st);
          dsk::gemv_bf16x(dy_norm, M, w_x[slot], N, K, gl_got, nullptr, cgate, st);
          CUDA_CHECK(cudaStreamSynchronize(st));
          size_t nans2 = 0;
          const size_t dg2 = diff_f32(to_host(gl_ref, (size_t)M * N), to_host(gl_got, (size_t)M * N), &nans2);
          if (dg2 || nans2) {
            std::printf("  FAIL unfused16 slot=%d M=%2d: gl_diff=%zu nans=%zu\n", slot, M, dg2, nans2);
            ++fail;
          }
        }
      }
    }

    // CUDA Graph capture & replay check for gemv_bf16x_norm (M=1, M=4, M=8)
    for (int M : {1, 4, 8}) {
      dsk::gemv_bf16_norm(dx, dnw, kEps, M, w_raw[0], N, K, gl_ref, nullptr, cgate, st, yq_ref, ys_ref);
      CUDA_CHECK(cudaStreamSynchronize(st));
      auto href_g = to_host(gl_ref, (size_t)M * N);
      auto href_q = to_host(yq_ref, (size_t)M * K);
      auto href_s = to_host(ys_ref, (size_t)M * (K / 32));

      cudaGraph_t gr = nullptr;
      cudaGraphExec_t ge = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      dsk::gemv_bf16x_norm(dx, dnw, kEps, M, w_x[0], N, K, gl_got, nullptr, cgate, st, yq_got, ys_got);
      CUDA_CHECK(cudaStreamEndCapture(st, &gr));
      CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

      for (int rep = 0; rep < 4; ++rep) {
        CUDA_CHECK(cudaMemsetAsync(gl_got, 0x5A, (size_t)M * N * sizeof(float), st));
        CUDA_CHECK(cudaMemsetAsync(yq_got, 0x5A, (size_t)M * K, st));
        CUDA_CHECK(cudaMemsetAsync(ys_got, 0x5A, (size_t)M * (K / 32), st));
        CUDA_CHECK(cudaGraphLaunch(ge, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        if (diff_f32(href_g, to_host(gl_got, (size_t)M * N)) ||
            diff_u8(href_q, to_host(yq_got, (size_t)M * K)) ||
            diff_u8(href_s, to_host(ys_got, (size_t)M * (K / 32)))) {
          std::printf("  FAIL graph replay M=%d rep=%d\n", M, rep);
          ++fail;
        }
      }
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(gr));
    }
    std::printf("  0-ULP parity (M=1..8, 9, 12, 16; raw_tiles=0 & >0; CUDA graph): %s\n", fail == 0 ? "PASS" : "FAIL");

    // Cold-DRAM latency comparison (cycling kRing=12 slots -> 47.2 MB / 35.8 MB > 24 MB L2)
    std::printf("  Latency (cold DRAM ring=%d):  M | bf16_norm (us) | bf16x_norm (us) | 40L delta (ms)\n", kRing);
    for (int M : {1, 2, 4, 6, 8}) {
      const double us_raw = bench_us(st, 24, 120, [&](int i) {
        dsk::gemv_bf16_norm(dx, dnw, kEps, M, w_raw[i % kRing], N, K, gl_ref, nullptr, cgate, st, yq_ref, ys_ref);
      });
      const double us_x = bench_us(st, 24, 120, [&](int i) {
        dsk::gemv_bf16x_norm(dx, dnw, kEps, M, w_x[i % kRing], N, K, gl_got, nullptr, cgate, st, yq_got, ys_got);
      });
      std::printf("                               %2d | %14.2f | %15.2f | %+13.3f\n",
                  M, us_raw, us_x, 40.0 * (us_x - us_raw) / 1000.0);
    }

    for (int r = 0; r < kRing; ++r) {
      CUDA_CHECK(cudaFree(w_raw[r]));
      CUDA_CHECK(cudaFree(w_x[r]));
    }
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dnw));
    CUDA_CHECK(cudaFree(dy_norm));
    CUDA_CHECK(cudaFree(gl_ref));
    CUDA_CHECK(cudaFree(gl_got));
    CUDA_CHECK(cudaFree(yq_ref));
    CUDA_CHECK(cudaFree(ys_ref));
    CUDA_CHECK(cudaFree(yq_got));
    CUDA_CHECK(cudaFree(ys_got));
  }

  // =========================================================================
  // TEST 2: 48-CTA Persistent wq_b + ix (DSGB10_GEMV_NORM_P_WQB=0 vs =1)
  // =========================================================================
  {
    constexpr int K = 1280;
    constexpr float kEps = 1e-20f;
    constexpr int kRing = 4;  // 4 * (8192+4096)*1280 = 62.9 MB > 24 MB L2

    auto run_wqb_case = [&](int N0, int N1, const char* label) {
      std::printf("\n=== [Test 2: %s] gemv_fp8_norm (N0=%d, N1=%d, K=%d) DSGB10_GEMV_NORM_P_WQB=0 vs =1 ===\n",
                  label, N0, N1, K);

      std::vector<uint8_t*> W0(kRing), S0(kRing), W1(kRing), S1(kRing);
      uint8_t* tmp = dalloc_zero<uint8_t>((size_t)std::max(N0, N1) * K);
      for (int r = 0; r < kRing; ++r) {
        W0[r] = dalloc_zero<uint8_t>((size_t)N0 * K);
        S0[r] = dalloc_zero<uint8_t>((size_t)(N0 / 32) * (K / 32));
        W1[r] = dalloc_zero<uint8_t>((size_t)N1 * K);
        S1[r] = dalloc_zero<uint8_t>((size_t)(N1 / 32) * (K / 32));
        k_fill_e4m3<<<256, 256, 0, st>>>(tmp, (size_t)N0 * K, 5001ull + 131ull * r);
        dsk::tile_fp8(tmp, W0[r], N0, K, st);
        k_fill_scales<<<64, 256, 0, st>>>(S0[r], (size_t)(N0 / 32) * (K / 32), 121, 6001ull + 131ull * r);
        k_fill_e4m3<<<256, 256, 0, st>>>(tmp, (size_t)N1 * K, 7001ull + 131ull * r);
        dsk::tile_fp8(tmp, W1[r], N1, K, st);
        k_fill_scales<<<64, 256, 0, st>>>(S1[r], (size_t)(N1 / 32) * (K / 32), 121, 8001ull + 131ull * r);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
      CUDA_CHECK(cudaFree(tmp));

      __nv_bfloat16* dx = reinterpret_cast<__nv_bfloat16*>(dalloc_zero<uint16_t>((size_t)dsk::kMaxRows * K));
      __nv_bfloat16* dnw = reinterpret_cast<__nv_bfloat16*>(dalloc_zero<uint16_t>(K));
      k_fill_bf16_act<<<128, 256, 0, st>>>(reinterpret_cast<uint16_t*>(dx), (size_t)dsk::kMaxRows * K, 9191, 1.5f);
      k_fill_bf16_normw<<<32, 256, 0, st>>>(reinterpret_cast<uint16_t*>(dnw), K, 9292);

      uint16_t* y0_ref = dalloc_zero<uint16_t>((size_t)dsk::kMaxRows * N0);
      uint16_t* y1_ref = dalloc_zero<uint16_t>((size_t)dsk::kMaxRows * N1);
      uint16_t* y0_got = dalloc_zero<uint16_t>((size_t)dsk::kMaxRows * N0);
      uint16_t* y1_got = dalloc_zero<uint16_t>((size_t)dsk::kMaxRows * N1);
      uint8_t* skip_d = dalloc_zero<uint8_t>(1);
      uint32_t* spin_sink = dalloc_zero<uint32_t>(1);
      CUDA_CHECK(cudaStreamSynchronize(st));

      int case_fail = 0;
      for (int skip_val : {0, 1}) {
        for (int M : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
          // Match model.cu's cq config: mt=2 for R=2..8, mt=1 for R=9..16; wn=1, wk=8, tiled=true, pdl=true
          dsk::GemvCfg cq{M <= dsk::kLowRows ? 2 : 1, 1, 8, true, true, -1, 0};
          const dsk::Fp8Seg seg_ref[2] = {
              {W0[0], S0[0], reinterpret_cast<__nv_bfloat16*>(y0_ref), N0},
              {W1[0], S1[0], reinterpret_cast<__nv_bfloat16*>(y1_ref), N1}};
          const dsk::Fp8Seg seg_got[2] = {
              {W0[0], S0[0], reinterpret_cast<__nv_bfloat16*>(y0_got), N0},
              {W1[0], S1[0], reinterpret_cast<__nv_bfloat16*>(y1_got), N1}};

          // Initialize sentinel 0x7777 in y1 so we verify skip_seg1=1 leaves y1 completely untouched
          CUDA_CHECK(cudaMemsetAsync(y0_ref, 0xA5, (size_t)M * N0 * 2, st));
          CUDA_CHECK(cudaMemsetAsync(y1_ref, 0x77, (size_t)M * N1 * 2, st));
          CUDA_CHECK(cudaMemsetAsync(y0_got, 0x5A, (size_t)M * N0 * 2, st));
          CUDA_CHECK(cudaMemsetAsync(y1_got, 0x77, (size_t)M * N1 * 2, st));

          // Reference: DSGB10_GEMV_NORM_P_WQB=0 (original multi-wave launch_fp8)
          setenv("DSGB10_GEMV_NORM_P_WQB", "0", 1);
          // Start with opposite flag in skip_d, flip via prior kernel to stress PDL ordering!
          const uint8_t opp = (uint8_t)(1 - skip_val);
          CUDA_CHECK(cudaMemcpyAsync(skip_d, &opp, 1, cudaMemcpyHostToDevice, st));
          k_write_skip_flag<<<1, 32, 0, st>>>(skip_d, (uint8_t)skip_val, spin_sink, 500);
          dsk::gemv_fp8_norm(dx, dnw, kEps, M, seg_ref, 2, K, cq, st, nullptr, nullptr, nullptr, skip_d);
          CUDA_CHECK(cudaStreamSynchronize(st));

          // Candidate: DSGB10_GEMV_NORM_P_WQB=1 (48-CTA persistent k_gemv_fp8_norm_p)
          setenv("DSGB10_GEMV_NORM_P_WQB", "1", 1);
          CUDA_CHECK(cudaMemcpyAsync(skip_d, &opp, 1, cudaMemcpyHostToDevice, st));
          k_write_skip_flag<<<1, 32, 0, st>>>(skip_d, (uint8_t)skip_val, spin_sink, 500);
          dsk::gemv_fp8_norm(dx, dnw, kEps, M, seg_got, 2, K, cq, st, nullptr, nullptr, nullptr, skip_d);
          CUDA_CHECK(cudaStreamSynchronize(st));

          const auto h0_ref = to_host(y0_ref, (size_t)M * N0);
          const auto h0_got = to_host(y0_got, (size_t)M * N0);
          const auto h1_ref = to_host(y1_ref, (size_t)M * N1);
          const auto h1_got = to_host(y1_got, (size_t)M * N1);
          const size_t d0 = diff_u16(h0_ref, h0_got);
          const size_t d1 = diff_u16(h1_ref, h1_got);
          size_t sentinel_bad = 0;
          if (skip_val == 1) {
            for (uint16_t v : h1_got) sentinel_bad += (v != 0x7777u);
          }
          if (d0 || d1 || sentinel_bad) {
            std::printf("  FAIL skip=%d M=%2d: y0_diff=%zu y1_diff=%zu sentinel_bad=%zu\n",
                        skip_val, M, d0, d1, sentinel_bad);
            ++case_fail;
            ++fail;
          }
        }
      }

      // CUDA Graph capture & replay with dynamic *skip_seg1 toggling between replays (0 -> 1 -> 0 -> 1)
      {
        const int M = 6;
        dsk::GemvCfg cq{2, 1, 8, true, true, -1, 0};
        const dsk::Fp8Seg seg_ref[2] = {
            {W0[0], S0[0], reinterpret_cast<__nv_bfloat16*>(y0_ref), N0},
            {W1[0], S1[0], reinterpret_cast<__nv_bfloat16*>(y1_ref), N1}};
        const dsk::Fp8Seg seg_got[2] = {
            {W0[0], S0[0], reinterpret_cast<__nv_bfloat16*>(y0_got), N0},
            {W1[0], S1[0], reinterpret_cast<__nv_bfloat16*>(y1_got), N1}};

        setenv("DSGB10_GEMV_NORM_P_WQB", "1", 1);
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        dsk::gemv_fp8_norm(dx, dnw, kEps, M, seg_got, 2, K, cq, st, nullptr, nullptr, nullptr, skip_d);
        CUDA_CHECK(cudaStreamEndCapture(st, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

        for (int sv : {0, 1, 0, 1}) {
          uint8_t b = (uint8_t)sv;
          CUDA_CHECK(cudaMemcpyAsync(skip_d, &b, 1, cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemsetAsync(y0_ref, 0xA5, (size_t)M * N0 * 2, st));
          CUDA_CHECK(cudaMemsetAsync(y1_ref, 0x77, (size_t)M * N1 * 2, st));
          setenv("DSGB10_GEMV_NORM_P_WQB", "0", 1);
          dsk::gemv_fp8_norm(dx, dnw, kEps, M, seg_ref, 2, K, cq, st, nullptr, nullptr, nullptr, skip_d);

          CUDA_CHECK(cudaMemsetAsync(y0_got, 0x5A, (size_t)M * N0 * 2, st));
          CUDA_CHECK(cudaMemsetAsync(y1_got, 0x77, (size_t)M * N1 * 2, st));
          CUDA_CHECK(cudaGraphLaunch(ge, st));
          CUDA_CHECK(cudaStreamSynchronize(st));

          if (diff_u16(to_host(y0_ref, (size_t)M * N0), to_host(y0_got, (size_t)M * N0)) ||
              diff_u16(to_host(y1_ref, (size_t)M * N1), to_host(y1_got, (size_t)M * N1))) {
            std::printf("  FAIL graph replay skip=%d\n", sv);
            ++case_fail;
            ++fail;
          }
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(gr));
      }
      std::printf("  0-ULP parity (M=2..8, 9, 12, 16; skip=0/1; PDL stress; CUDA graph): %s\n",
                  case_fail == 0 ? "PASS" : "FAIL");

      // Cold-DRAM latency comparison across M = 2..8 for skip=0 and skip=1
      for (int skip_val : {0, 1}) {
        uint8_t b = (uint8_t)skip_val;
        CUDA_CHECK(cudaMemcpy(skip_d, &b, 1, cudaMemcpyHostToDevice));
        std::printf("  Latency (skip_seg1=%d, ring=%d): M | WQB=0 (us) | WQB=1 (us) | 40L delta (ms) | 8L delta (ms)\n",
                    skip_val, kRing);
        for (int M : {2, 4, 6, 8}) {
          dsk::GemvCfg cq{2, 1, 8, true, true, -1, 0};
          setenv("DSGB10_GEMV_NORM_P_WQB", "0", 1);
          const double us0 = bench_us(st, 16, 80, [&](int i) {
            const int s = i % kRing;
            const dsk::Fp8Seg seg[2] = {
                {W0[s], S0[s], reinterpret_cast<__nv_bfloat16*>(y0_ref), N0},
                {W1[s], S1[s], reinterpret_cast<__nv_bfloat16*>(y1_ref), N1}};
            dsk::gemv_fp8_norm(dx, dnw, kEps, M, seg, 2, K, cq, st, nullptr, nullptr, nullptr, skip_d);
          });
          setenv("DSGB10_GEMV_NORM_P_WQB", "1", 1);
          const double us1 = bench_us(st, 16, 80, [&](int i) {
            const int s = i % kRing;
            const dsk::Fp8Seg seg[2] = {
                {W0[s], S0[s], reinterpret_cast<__nv_bfloat16*>(y0_got), N0},
                {W1[s], S1[s], reinterpret_cast<__nv_bfloat16*>(y1_got), N1}};
            dsk::gemv_fp8_norm(dx, dnw, kEps, M, seg, 2, K, cq, st, nullptr, nullptr, nullptr, skip_d);
          });
          std::printf("                                 %2d | %10.2f | %10.2f | %+14.3f | %+13.3f\n",
                      M, us0, us1, 40.0 * (us1 - us0) / 1000.0, 8.0 * (us1 - us0) / 1000.0);
        }
      }

      for (int r = 0; r < kRing; ++r) {
        CUDA_CHECK(cudaFree(W0[r]));
        CUDA_CHECK(cudaFree(S0[r]));
        CUDA_CHECK(cudaFree(W1[r]));
        CUDA_CHECK(cudaFree(S1[r]));
      }
      CUDA_CHECK(cudaFree(dx));
      CUDA_CHECK(cudaFree(dnw));
      CUDA_CHECK(cudaFree(y0_ref));
      CUDA_CHECK(cudaFree(y1_ref));
      CUDA_CHECK(cudaFree(y0_got));
      CUDA_CHECK(cudaFree(y1_got));
      CUDA_CHECK(cudaFree(skip_d));
      CUDA_CHECK(cudaFree(spin_sink));
    };

    run_wqb_case(8192, 2048, "8192+2048");
    run_wqb_case(8192, 4096, "8192+4096 model");
  }

  CUDA_CHECK(cudaStreamDestroy(st));
  if (fail) {
    std::printf("\ntest_waved_c1: FAILED (%d failures)\n", fail);
    return 1;
  }
  std::printf("\ntest_waved_c1: ALL PASS (0 bit diffs)\n");
  return 0;
}
