// Standalone 0-ULP parity, invariant, and latency verification for Wave D-3:
//   128-col L2-resident DMR band support in engine/kernels/prefill.cu (DSGB10_PF_DMR_BAND128).
//
// Verifies:
//   1. dmr_band_bytes / moe_down_p24a_dmr_can / moe_prefill_paired_fits invariants across
//      cap = 4/8/16 MiB, M = 8192/16384, and DSGB10_PF_DMR_BAND128 = -1 (auto), 0 (256), 1 (128).
//   2. 0-ULP bit-exactness (0 byte diffs) between BandCols=256 and BandCols=128 across:
//      - moe_down_p24a_dmr (FP4+BF16w+BF16b with sh_sub & with b.shout, raw s2 vs coded c2,
//        FP4+FP32w, FP8 non-perm, FP8 hq_perm, non-multiple-of-128 rows with padding)
//      - moe_down_p24a_dmr_paired_both (asymmetric + padding, 16K paired, 32K paired at 8 MiB & 4 MiB auto)
//      - moe_down_p24a_dmr_paired (part 0 & part 1, FP32 band)
//   3. Microbenchmark timing of k_moe_down_p24a + RS finish via moe_down_p24a_dmr_paired_both
//      at Mtot = 16384 (8K+8K) and Mtot = 32768 (16K+16K).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "comm/ring.h"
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

__global__ void k_fill_fp4_bytes(uint8_t* out, size_t n, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t h = mix64(seed + i * 0x9E3779B97F4A7C15ull);
    out[i] = (uint8_t)(h & 0xFFu);
  }
}

__global__ void k_fill_ue8m0(uint8_t* out, size_t n, uint8_t base, bool outliers, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t h = mix64(seed + i * 0xD1B54A32D192ED03ull);
    uint8_t v = base + (uint8_t)(h & 1u);
    if (outliers && ((h >> 8) & 63u) == 0u) {
      const int delta = (int)((h >> 16) & 3u) - 2;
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

void make_skewed_routing(int M, int E, std::vector<int>& idx, std::vector<float>& wts, uint64_t salt = 0) {
  idx.resize((size_t)M * dsk::kTopK);
  wts.resize((size_t)M * dsk::kTopK);
  uint64_t s = 0x123456789ABCDEF0ull ^ (uint64_t)M ^ (salt * 0x9E3779B97F4A7C15ull);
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

// Self-contained single-GPU loopback DevChannel: every wait flag aliases post[slot] and every rank
// reads the published send buffer, so k_rs_finish_bf16_* executes the exact reduce-scatter finish
// path concurrently with k_moe_down_p24a without requiring RDMA or a CPU proxy thread.
struct LoopChannel {
  size_t max_cap = 0;
  uint8_t* bufs = nullptr;
  comm::Flag* flags = nullptr;
  unsigned long long* d_seq = nullptr;
  unsigned int* d_cnt = nullptr;
  comm::DevChannel ch{};

  void init(size_t max_cap_bytes) {
    max_cap = max_cap_bytes;
    CUDA_CHECK(cudaMalloc(&bufs, (size_t)comm::kSlots * max_cap));
    CUDA_CHECK(cudaMalloc(&flags, (size_t)comm::kSlots * sizeof(comm::Flag)));
    CUDA_CHECK(cudaMalloc(&d_seq, 2 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_cnt, 2 * sizeof(unsigned int)));
    reset(0, (uint32_t)max_cap);
  }

  void reset(int rank, uint32_t cap_bytes, cudaStream_t st = nullptr) {
    CUDA_CHECK(cudaMemsetAsync(flags, 0, (size_t)comm::kSlots * sizeof(comm::Flag), st));
    CUDA_CHECK(cudaMemsetAsync(d_seq, 0, 2 * sizeof(unsigned long long), st));
    CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 2 * sizeof(unsigned int), st));
    if (st) CUDA_CHECK(cudaStreamSynchronize(st));
    else CUDA_CHECK(cudaDeviceSynchronize());

    ch = {};
    ch.rank = rank;
    ch.cap = cap_bytes;
    for (int p = 0; p < comm::kSlots; ++p) {
      for (int r = 0; r < comm::kRanks; ++r) ch.src[p][r] = bufs + (size_t)p * max_cap;
      for (int w = 0; w < comm::kNumWait; ++w) ch.wait[p][w] = flags + p;
      ch.post[p] = flags + p;
      ch.sent[p] = nullptr;
    }
    ch.seq = d_seq;
    ch.ready = d_seq + 1;
    ch.arrive = d_cnt;
    ch.depart = d_cnt + 1;
  }

  uint64_t read_seq(cudaStream_t st) const {
    unsigned long long v = 0;
    CUDA_CHECK(cudaMemcpyAsync(&v, d_seq, sizeof(v), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    return (uint64_t)v;
  }

  uint32_t read_flag_nbytes(uint64_t s, cudaStream_t st) const {
    comm::Flag f{};
    CUDA_CHECK(cudaMemcpyAsync(&f, flags + (s % comm::kSlots), sizeof(f), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    return f.nbytes;
  }

  void destroy() {
    cudaFree(bufs);
    cudaFree(flags);
    cudaFree(d_seq);
    cudaFree(d_cnt);
  }
};

template <class Fn>
double bench_stream_ms(cudaStream_t st, Fn&& fn, int warmup = 3, int iters = 10) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  std::vector<double> ts;
  ts.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(a, st));
    fn();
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

int test_invariants() {
  std::printf("\n=== 1. dmr_can / band_bytes / paired_fits invariants ===\n");
  int fails = 0;
  auto expect = [&](const char* name, bool got, bool want) {
    if (got != want) {
      std::printf("  FAIL: %-56s got=%d want=%d\n", name, (int)got, (int)want);
      ++fails;
    } else {
      std::printf("  PASS: %-56s = %d\n", name, (int)got);
    }
  };

  comm::DevChannel ch{};
  // M=16384, rq=4096, fp4+bf16_wire, default 4 MiB ring cap:
  //   256-col wire = 8 MiB (> 4 MiB), 128-col wire = 4 MiB (<= 4 MiB)
  ch.cap = 4u << 20;
  setenv("DSGB10_PF_DMR_BAND128", "0", 1);
  expect("dmr_can(M=16384,rq=4096,cap=4M,fp4,bf16w,BAND128=0)",
         dsk::moe_down_p24a_dmr_can(ch, 16384, 4096, nullptr, true, true), false);
  setenv("DSGB10_PF_DMR_BAND128", "1", 1);
  expect("dmr_can(M=16384,rq=4096,cap=4M,fp4,bf16w,BAND128=1)",
         dsk::moe_down_p24a_dmr_can(ch, 16384, 4096, nullptr, true, true), true);
  unsetenv("DSGB10_PF_DMR_BAND128");
  expect("dmr_can(M=16384,rq=4096,cap=4M,fp4,bf16w,auto)",
         dsk::moe_down_p24a_dmr_can(ch, 16384, 4096, nullptr, true, true), true);

  // M=16384, rq=4096, fp4+bf16_wire, 8 MiB ring cap: fits both 256 and 128
  ch.cap = 8u << 20;
  setenv("DSGB10_PF_DMR_BAND128", "0", 1);
  expect("dmr_can(M=16384,rq=4096,cap=8M,fp4,bf16w,BAND128=0)",
         dsk::moe_down_p24a_dmr_can(ch, 16384, 4096, nullptr, true, true), true);
  setenv("DSGB10_PF_DMR_BAND128", "1", 1);
  expect("dmr_can(M=16384,rq=4096,cap=8M,fp4,bf16w,BAND128=1)",
         dsk::moe_down_p24a_dmr_can(ch, 16384, 4096, nullptr, true, true), true);

  // M=8192, rq=2048, fp4+bf16_wire, 4 MiB ring cap: fits both 256 (4M) and 128 (2M)
  ch.cap = 4u << 20;
  setenv("DSGB10_PF_DMR_BAND128", "0", 1);
  expect("dmr_can(M=8192,rq=2048,cap=4M,fp4,bf16w,BAND128=0)",
         dsk::moe_down_p24a_dmr_can(ch, 8192, 2048, nullptr, true, true), true);
  setenv("DSGB10_PF_DMR_BAND128", "1", 1);
  expect("dmr_can(M=8192,rq=2048,cap=4M,fp4,bf16w,BAND128=1)",
         dsk::moe_down_p24a_dmr_can(ch, 8192, 2048, nullptr, true, true), true);

  // M=16384, rq=4096, FP32 wire (fp4=0, bf16w=0), 8 MiB cap:
  //   256-col wire = 16 MiB (> 8 MiB), 128-col wire = 8 MiB (<= 8 MiB)
  ch.cap = 8u << 20;
  setenv("DSGB10_PF_DMR_BAND128", "0", 1);
  expect("dmr_can(M=16384,rq=4096,cap=8M,fp8,fp32w,BAND128=0)",
         dsk::moe_down_p24a_dmr_can(ch, 16384, 4096, nullptr, false, false), false);
  unsetenv("DSGB10_PF_DMR_BAND128");
  expect("dmr_can(M=16384,rq=4096,cap=8M,fp8,fp32w,auto)",
         dsk::moe_down_p24a_dmr_can(ch, 16384, 4096, nullptr, false, false), true);

  // Paired workspace fits for 16K paired (cap=8192) and 32K paired (cap=16384)
  expect("moe_prefill_paired_fits(cap=8192, 8192, 8192)",
         dsk::moe_prefill_paired_fits(8192, 8192, 8192, kExperts), true);
  expect("moe_prefill_paired_fits(cap=16384, 16384, 16384)",
         dsk::moe_prefill_paired_fits(16384, 16384, 16384, kExperts), true);

  unsetenv("DSGB10_PF_DMR_BAND128");
  return fails;
}

}  // namespace

int main() {
  setenv("DSGB10_PF_W2_DMR", "1", 1);
  setenv("DSGB10_PF_UP96", "1", 1);
  setenv("DSGB10_PF_LDSM_A", "1", 1);
  setenv("DSGB10_PF_NO_DOUT", "1", 1);

  int fails = test_invariants();

  cudaStream_t st = nullptr, cs = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  int lo = 0, hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&cs, cudaStreamNonBlocking, hi));

  unsigned long long* d_cnt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(unsigned long long)));

  // Build synthetic tiled MXFP4 weights + ScaleCode once for all DMR tests.
  const size_t w13_bytes = (size_t)kExperts * kInter * (kDim / 2);
  const size_t s13_bytes = (size_t)kExperts * kInter * (kDim / 32);
  const size_t w2_bytes = (size_t)kExperts * kDim * (kInter / 2);
  const size_t s2_bytes = (size_t)kExperts * kDim * (kInter / 32);

  uint8_t *w1_raw = nullptr, *s1_raw = nullptr, *w3_raw = nullptr, *s3_raw = nullptr;
  uint8_t *w2_raw = nullptr, *s2_raw = nullptr;
  uint8_t *w1 = nullptr, *s1 = nullptr, *w3 = nullptr, *s3 = nullptr, *w2 = nullptr, *s2 = nullptr;
  CUDA_CHECK(cudaMalloc(&w1_raw, w13_bytes));
  CUDA_CHECK(cudaMalloc(&s1_raw, s13_bytes));
  CUDA_CHECK(cudaMalloc(&w3_raw, w13_bytes));
  CUDA_CHECK(cudaMalloc(&s3_raw, s13_bytes));
  CUDA_CHECK(cudaMalloc(&w2_raw, w2_bytes));
  CUDA_CHECK(cudaMalloc(&s2_raw, s2_bytes));
  CUDA_CHECK(cudaMalloc(&w1, w13_bytes));
  CUDA_CHECK(cudaMalloc(&s1, s13_bytes));
  CUDA_CHECK(cudaMalloc(&w3, w13_bytes));
  CUDA_CHECK(cudaMalloc(&s3, s13_bytes));
  CUDA_CHECK(cudaMalloc(&w2, w2_bytes));
  CUDA_CHECK(cudaMalloc(&s2, s2_bytes));

  k_fill_fp4_bytes<<<512, 256, 0, st>>>(w1_raw, w13_bytes, 301);
  k_fill_ue8m0<<<512, 256, 0, st>>>(s1_raw, s13_bytes, 126, true, 302);
  k_fill_fp4_bytes<<<512, 256, 0, st>>>(w3_raw, w13_bytes, 303);
  k_fill_ue8m0<<<512, 256, 0, st>>>(s3_raw, s13_bytes, 126, true, 304);
  k_fill_fp4_bytes<<<512, 256, 0, st>>>(w2_raw, w2_bytes, 305);
  k_fill_ue8m0<<<512, 256, 0, st>>>(s2_raw, s2_bytes, 126, true, 306);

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
  dsk::CodedScales coded = dsk::code_scales(mw, kExperts, st);
  dsk::MoeWeights mw_raw = mw;
  mw_raw.c2 = {};

  constexpr int kMaxM = 16384;
  constexpr int kMaxMtot = 32768;
  constexpr int kMaxRq = 4096;

  __nv_bfloat16* xbf = nullptr;
  uint8_t *xq8 = nullptr, *xs8 = nullptr, *xq4 = nullptr, *xs4 = nullptr;
  CUDA_CHECK(cudaMalloc(&xbf, (size_t)kMaxMtot * kDim * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&xq8, (size_t)kMaxMtot * kDim));
  CUDA_CHECK(cudaMalloc(&xs8, (size_t)kMaxMtot * (kDim / 32)));
  CUDA_CHECK(cudaMalloc(&xq4, (size_t)kMaxMtot * (kDim / 2)));
  CUDA_CHECK(cudaMalloc(&xs4, (size_t)kMaxMtot * (kDim / 32)));
  k_fill_bf16<<<512, 256, 0, st>>>(xbf, (size_t)kMaxMtot * kDim, 1.5f, 401);
  dsk::act_quant(xbf, kMaxMtot, kDim, xq8, xs8, st);
  dsk::quant_mxf4_perm_p(xbf, kMaxMtot, kDim, xq4, xs4, st);

  int* d_idx = nullptr;
  float* d_wts = nullptr;
  CUDA_CHECK(cudaMalloc(&d_idx, (size_t)kMaxMtot * dsk::kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_wts, (size_t)kMaxMtot * dsk::kTopK * sizeof(float)));

  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(kMaxM, kExperts);
  void* ws = nullptr;
  CUDA_CHECK(cudaMalloc(&ws, ws_bytes));

  __nv_bfloat16 *sh_sub0 = nullptr, *sh_sub1 = nullptr;
  __nv_bfloat16 *out0_ref = nullptr, *out1_ref = nullptr, *out0_128 = nullptr, *out1_128 = nullptr;
  const size_t out_bytes_max = (size_t)kMaxRq * kDim * sizeof(__nv_bfloat16);
  CUDA_CHECK(cudaMalloc(&sh_sub0, out_bytes_max));
  CUDA_CHECK(cudaMalloc(&sh_sub1, out_bytes_max));
  CUDA_CHECK(cudaMalloc(&out0_ref, out_bytes_max));
  CUDA_CHECK(cudaMalloc(&out1_ref, out_bytes_max));
  CUDA_CHECK(cudaMalloc(&out0_128, out_bytes_max));
  CUDA_CHECK(cudaMalloc(&out1_128, out_bytes_max));
  k_fill_bf16<<<512, 256, 0, st>>>(sh_sub0, (size_t)kMaxRq * kDim, 0.5f, 501);
  k_fill_bf16<<<512, 256, 0, st>>>(sh_sub1, (size_t)kMaxRq * kDim, 0.5f, 502);
  CUDA_CHECK(cudaStreamSynchronize(st));

  LoopChannel loop;
  loop.init(16u << 20);

  // === 2. Single-chunk moe_down_p24a_dmr 0-ULP parity ===
  std::printf("\n=== 2. Single-chunk moe_down_p24a_dmr 0-ULP parity (256 vs 128) ===\n");
  struct SingleCase {
    const char* name;
    int M, rq, rank;
    bool fp4, bf16_wire, hq_perm, use_sh_sub, use_coded;
  };
  const SingleCase single_cases[] = {
      {"FP4+BF16w+BF16b pad M=4098 r=2 coded", 4098, 1025, 2, true, true, false, true, true},
      {"FP4+BF16w+BF16b shout M=2048 r=0 coded", 2048, 512, 0, true, true, false, false, true},
      {"FP4+BF16w+BF16b M=4096 r=3 raw_s2", 4096, 1024, 3, true, true, false, true, false},
      {"FP4+FP32w+FP32b M=4096 r=1 coded", 4096, 1024, 1, true, false, false, true, true},
      {"FP8+FP32w non-perm M=4096 r=0 coded", 4096, 1024, 0, false, false, false, true, true},
      {"FP8+FP32w hq_perm M=4096 r=1 coded", 4096, 1024, 1, false, false, true, true, true},
      {"FP4+BF16w+BF16b M=8192 r=3 coded", 8192, 2048, 3, true, true, false, true, true},
  };

  for (int ci = 0; ci < (int)(sizeof(single_cases) / sizeof(single_cases[0])); ++ci) {
    const auto& tc = single_cases[ci];
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    make_skewed_routing(tc.M, kExperts, h_idx, h_wts, (uint64_t)ci + 1);
    CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    const dsk::MoeWeights& wuse = tc.use_coded ? mw : mw_raw;
    const uint8_t* xq = tc.fp4 ? xq4 : xq8;
    const uint8_t* xs = tc.fp4 ? xs4 : xs8;

    dsk::MoePCfg cfg{};
    cfg.phases = 1 | 4;
    cfg.fp4_act = tc.fp4;
    cfg.hq_perm = tc.hq_perm;
    dsk::moe_prefill(xq, xs, tc.M, d_idx, d_wts, kExperts, wuse, ws, nullptr, st, cfg);
    if (!tc.use_sh_sub) {
      __nv_bfloat16* shout = dsk::moe_prefill_shout(ws, tc.M, kExperts);
      k_fill_bf16<<<512, 256, 0, st>>>(shout, (size_t)tc.M * kDim, 0.25f, 600 + ci);
    }
    const __nv_bfloat16* sh_ptr = tc.use_sh_sub ? sh_sub0 : nullptr;

    const size_t ob = (size_t)tc.rq * kDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemsetAsync(out0_ref, 0xAA, ob, st));
    CUDA_CHECK(cudaMemsetAsync(out0_128, 0x55, ob, st));

    loop.reset(tc.rank, 16u << 20, st);
    setenv("DSGB10_PF_DMR_BAND128", "0", 1);
    const bool ok256 = dsk::moe_down_p24a_dmr(loop.ch, ws, tc.M, kExperts, tc.rq, wuse, out0_ref, kDim, sh_ptr, st, cs,
                                              1, tc.hq_perm, tc.fp4, tc.bf16_wire);
    const uint64_t seq256 = loop.read_seq(st);
    const uint32_t nb256 = loop.read_flag_nbytes(seq256, st);

    loop.reset(tc.rank, 16u << 20, st);
    setenv("DSGB10_PF_DMR_BAND128", "1", 1);
    const bool ok128 = dsk::moe_down_p24a_dmr(loop.ch, ws, tc.M, kExperts, tc.rq, wuse, out0_128, kDim, sh_ptr, st, cs,
                                              1, tc.hq_perm, tc.fp4, tc.bf16_wire);
    const uint64_t seq128 = loop.read_seq(st);
    const uint32_t nb128 = loop.read_flag_nbytes(seq128, st);

    const uint64_t diffs = count_diffs(out0_ref, out0_128, ob, d_cnt, st);
    const uint32_t exp_nb256 = (uint32_t)((size_t)comm::kRanks * tc.rq * 256 * (tc.bf16_wire ? 2 : 4));
    const uint32_t exp_nb128 = (uint32_t)((size_t)comm::kRanks * tc.rq * 128 * (tc.bf16_wire ? 2 : 4));
    const bool pass = ok256 && ok128 && diffs == 0 && seq256 == 20 && seq128 == 40 && nb256 == exp_nb256 &&
                      nb128 == exp_nb128;
    if (!pass) ++fails;
    std::printf("  %-40s  ok=(%d,%d) seq=(%2llu,%2llu) nbytes=(%u,%u) diffs=%-6llu  %s\n", tc.name, (int)ok256,
                (int)ok128, (unsigned long long)seq256, (unsigned long long)seq128, nb256, nb128,
                (unsigned long long)diffs, pass ? "PASS" : "FAIL");
  }

  // === 3. Paired moe_down_p24a_dmr_paired_both & moe_down_p24a_dmr_paired 0-ULP parity ===
  std::printf("\n=== 3. Paired DMR 0-ULP parity (256 vs 128 & auto) ===\n");
  struct PairedCase {
    const char* name;
    int M0, M1, rq0, rq1, rank;
    uint32_t cap_auto;
    uint64_t exp_seq_auto;
  };
  const PairedCase paired_cases[] = {
      {"paired_both asym+pad 4096+4100 r=2", 4096, 4100, 1024, 1025, 2, 4u << 20, 40},
      {"paired_both 16K (8192+8192) r=1 cap=4M", 8192, 8192, 2048, 2048, 1, 4u << 20, 40},
      {"paired_both 32K (16384+16384) r=3 cap=4M", 16384, 16384, 4096, 4096, 3, 4u << 20, 80},
  };

  for (int ci = 0; ci < (int)(sizeof(paired_cases) / sizeof(paired_cases[0])); ++ci) {
    const auto& tc = paired_cases[ci];
    const int Mtot = tc.M0 + tc.M1;
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    make_skewed_routing(Mtot, kExperts, h_idx, h_wts, 100u + (uint64_t)ci);
    CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st));

    dsk::moe_prefill_paired_up(xq4, xs4, tc.M0, tc.M1, d_idx, d_wts, kExperts, mw, ws, st, false, true);

    const size_t ob0 = (size_t)tc.rq0 * kDim * sizeof(__nv_bfloat16);
    const size_t ob1 = (size_t)tc.rq1 * kDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemsetAsync(out0_ref, 0xAA, ob0, st));
    CUDA_CHECK(cudaMemsetAsync(out1_ref, 0xAA, ob1, st));
    CUDA_CHECK(cudaMemsetAsync(out0_128, 0x55, ob0, st));
    CUDA_CHECK(cudaMemsetAsync(out1_128, 0x55, ob1, st));

    loop.reset(tc.rank, 8u << 20, st);
    setenv("DSGB10_PF_DMR_BAND128", "0", 1);
    const bool ok256 = dsk::moe_down_p24a_dmr_paired_both(loop.ch, ws, tc.M0, tc.M1, kExperts, tc.rq0, tc.rq1, mw,
                                                          out0_ref, out1_ref, kDim, sh_sub0, sh_sub1, st, cs, 1);
    const uint64_t seq256 = loop.read_seq(st);

    loop.reset(tc.rank, 8u << 20, st);
    setenv("DSGB10_PF_DMR_BAND128", "1", 1);
    const bool ok128 = dsk::moe_down_p24a_dmr_paired_both(loop.ch, ws, tc.M0, tc.M1, kExperts, tc.rq0, tc.rq1, mw,
                                                          out0_128, out1_128, kDim, sh_sub0, sh_sub1, st, cs, 1);
    const uint64_t seq128 = loop.read_seq(st);
    const uint64_t d0 = count_diffs(out0_ref, out0_128, ob0, d_cnt, st);
    const uint64_t d1 = count_diffs(out1_ref, out1_128, ob1, d_cnt, st);

    // Also verify auto (-1) at cap_auto (4 MiB default ring cap!)
    CUDA_CHECK(cudaMemsetAsync(out0_128, 0x33, ob0, st));
    CUDA_CHECK(cudaMemsetAsync(out1_128, 0x33, ob1, st));
    loop.reset(tc.rank, tc.cap_auto, st);
    unsetenv("DSGB10_PF_DMR_BAND128");
    const bool ok_auto = dsk::moe_down_p24a_dmr_paired_both(loop.ch, ws, tc.M0, tc.M1, kExperts, tc.rq0, tc.rq1, mw,
                                                            out0_128, out1_128, kDim, sh_sub0, sh_sub1, st, cs, 1);
    const uint64_t seq_auto = loop.read_seq(st);
    const uint64_t da0 = count_diffs(out0_ref, out0_128, ob0, d_cnt, st);
    const uint64_t da1 = count_diffs(out1_ref, out1_128, ob1, d_cnt, st);

    const bool pass = ok256 && ok128 && ok_auto && seq256 == 40 && seq128 == 80 && seq_auto == tc.exp_seq_auto &&
                      d0 == 0 && d1 == 0 && da0 == 0 && da1 == 0;
    if (!pass) ++fails;
    std::printf("  %-42s  seq=(%2llu,%2llu,auto=%2llu) diffs=(%llu,%llu) auto=(%llu,%llu)  %s\n", tc.name,
                (unsigned long long)seq256, (unsigned long long)seq128, (unsigned long long)seq_auto,
                (unsigned long long)d0, (unsigned long long)d1, (unsigned long long)da0, (unsigned long long)da1,
                pass ? "PASS" : "FAIL");
  }

  // Also test moe_down_p24a_dmr_paired (part 0 & part 1, FP32 band)
  {
    const int M0 = 4096, M1 = 4096, rq = 1024;
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    make_skewed_routing(M0 + M1, kExperts, h_idx, h_wts, 200u);
    CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    dsk::moe_prefill_paired_up(xq4, xs4, M0, M1, d_idx, d_wts, kExperts, mw, ws, st, false, true);
    const size_t ob = (size_t)rq * kDim * sizeof(__nv_bfloat16);
    for (int part = 0; part < 2; ++part) {
      loop.reset(part, 8u << 20, st);
      setenv("DSGB10_PF_DMR_BAND128", "0", 1);
      const bool ok256 = dsk::moe_down_p24a_dmr_paired(loop.ch, ws, M0, M1, part, kExperts, rq, mw, out0_ref, kDim,
                                                       sh_sub0, st, cs, 1, false, true, true);
      const uint64_t seq256 = loop.read_seq(st);
      loop.reset(part, 8u << 20, st);
      setenv("DSGB10_PF_DMR_BAND128", "1", 1);
      const bool ok128 = dsk::moe_down_p24a_dmr_paired(loop.ch, ws, M0, M1, part, kExperts, rq, mw, out0_128, kDim,
                                                       sh_sub0, st, cs, 1, false, true, true);
      const uint64_t seq128 = loop.read_seq(st);
      const uint64_t d = count_diffs(out0_ref, out0_128, ob, d_cnt, st);
      const bool pass = ok256 && ok128 && seq256 == 20 && seq128 == 40 && d == 0;
      if (!pass) ++fails;
      std::printf("  paired_single part=%d 4096+4096 FP32-band   seq=(%2llu,%2llu) diffs=%-6llu  %s\n", part,
                  (unsigned long long)seq256, (unsigned long long)seq128, (unsigned long long)d,
                  pass ? "PASS" : "FAIL");
    }
  }

  // === 4. Microbenchmark: k_moe_down_p24a + RS finish at Mtot = 16384 and Mtot = 32768 ===
  std::printf("\n=== 4. Microbenchmark: moe_down_p24a_dmr_paired_both (BandCols=256 vs 128) ===\n");
  for (int Mhalf : {8192, 16384}) {
    const int Mtot = 2 * Mhalf, rq = Mhalf / comm::kRanks;
    std::vector<int> h_idx;
    std::vector<float> h_wts;
    make_skewed_routing(Mtot, kExperts, h_idx, h_wts, 300u + (uint64_t)Mhalf);
    CUDA_CHECK(cudaMemcpyAsync(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    dsk::moe_prefill_paired_up(xq4, xs4, Mhalf, Mhalf, d_idx, d_wts, kExperts, mw, ws, st, false, true);
    CUDA_CHECK(cudaStreamSynchronize(st));

    loop.reset(0, 8u << 20, st);
    setenv("DSGB10_PF_DMR_BAND128", "0", 1);
    const double ms256 = bench_stream_ms(st, [&] {
      if (!dsk::moe_down_p24a_dmr_paired_both(loop.ch, ws, Mhalf, Mhalf, kExperts, rq, rq, mw, out0_ref, out1_ref,
                                              kDim, sh_sub0, sh_sub1, st, cs, 1))
        die("bench 256 failed");
    });

    loop.reset(0, 8u << 20, st);
    setenv("DSGB10_PF_DMR_BAND128", "1", 1);
    const double ms128 = bench_stream_ms(st, [&] {
      if (!dsk::moe_down_p24a_dmr_paired_both(loop.ch, ws, Mhalf, Mhalf, kExperts, rq, rq, mw, out0_128, out1_128,
                                              kDim, sh_sub0, sh_sub1, st, cs, 1))
        die("bench 128 failed");
    });

    const double band256_mib = (double)Mtot * 256.0 * 2.0 / (1024.0 * 1024.0);
    const double band128_mib = (double)Mtot * 128.0 * 2.0 / (1024.0 * 1024.0);
    std::printf("  Mtot=%5d (%5d+%5d): band256=%6.3f ms (%.1f MiB)  band128=%6.3f ms (%.1f MiB)  speedup=%.2fx (%+.1f%%)\n",
                Mtot, Mhalf, Mhalf, ms256, band256_mib, ms128, band128_mib, ms256 / ms128,
                (ms256 - ms128) / ms256 * 100.0);
  }

  loop.destroy();
  cudaFree(out0_ref); cudaFree(out1_ref); cudaFree(out0_128); cudaFree(out1_128);
  cudaFree(sh_sub0); cudaFree(sh_sub1);
  cudaFree(ws); cudaFree(d_idx); cudaFree(d_wts);
  cudaFree(xbf); cudaFree(xq8); cudaFree(xs8); cudaFree(xq4); cudaFree(xs4);
  cudaFree(w1); cudaFree(s1); cudaFree(w3); cudaFree(s3); cudaFree(w2); cudaFree(s2);
  cudaFree(d_cnt);
  cudaStreamDestroy(cs);
  cudaStreamDestroy(st);

  std::printf("\nSUMMARY: %s (%d failures)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}
