// Wave C standalone unit test & microbenchmark:
//   1. sparse_attn_p64 (BF16 & direct MXFP8 out_q/out_s):
//      - 0-bit exact parity between sparse_attn_p64(FP8_OUT=true) and sparse_attn_p64(BF16) + dsk::act_quant
//      - Accuracy vs sparse_attn_dp_p (exact FP16 baseline) across kmax=0, 64 (odd nb=5), 512, p<96, win_lo>0
//      - Timing comparison vs sparse_attn_dp32_p (out_fmt=1) at M=4096 (n=1024 rows/rank) & M=8192 (n=2048 rows/rank)
//   2. index_topk_p_cached (SB Bounds Cache + fused k_init_subbatch + grid-capped dead-wave skip):
//      - 0-bit exact parity (0/N mismatches on out_pos & out_key) vs brute-force (DSGB10_PF_IDX_PRUNE=0)
//        across clustered (mode=0/3), unclustered (mode=1 direct), and all-tie overflow (Stage 5) distributions
//      - Multi-chunk 64K->128K incremental SB cache reuse + cache invalidation on buffer rewrite with new tag
//      - Timing comparison: SBCACHE=1 vs SBCACHE=0 vs brute-force across 5 chunks of 64K->128K
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "attn/attn.h"
#include "attn/tests/testutil.h"
#include "common/check.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

namespace dsk {
void index_topk_p_cached(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n,
                         int batch, uint16_t* keys, int keys_stride, int kmax, int* out_pos, uint16_t* out_key,
                         uint16_t* bkeys, int pool_k, int* pool_pos, uint16_t* pool_key, cudaStream_t s,
                         uint32_t* gh, uint16_t* bmax_scratch, uint64_t cache_tag, int prev_valid_entries,
                         int cur_rank_entries);
}

using namespace attn_test;

namespace {

__device__ __forceinline__ uint32_t hash32(uint64_t i, uint32_t seed) {
  uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)seed * 0xD1B54A32D192ED03ull;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return (uint32_t)(x >> 16);
}

__global__ void fill_u8(uint8_t* p, size_t n, uint32_t seed, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint8_t)((hash32(i, seed) & mask) + add);
}

__global__ void fill_bf16(uint16_t* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
    uint32_t b = __float_as_uint(v);
    p[i] = (uint16_t)((b + 0x7fff + ((b >> 16) & 1)) >> 16);
  }
}

__global__ void fill_f32(float* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
}

// Clustered FP4 index keys: each superblock of 256 entries shares a base pattern + small per-entry perturbation
// so c_l2 >= 0.22 * k_l2 (triggers PRUNED mode=0/3 + lazy ReLU-Chord).
__global__ void fill_clustered_ik(uint8_t* ik_k, uint32_t* ik_sc, int n_entries, uint32_t seed) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_entries) return;
  const int sb = e >> 8;
  uint8_t* dst = ik_k + (size_t)e * 64;
  for (int b = 0; b < 64; ++b) {
    uint32_t base = hash32((uint64_t)sb * 64 + b, seed);
    uint32_t pert = hash32((uint64_t)e * 64 + b, seed + 17);
    // Keep 7/8 nibbles identical within each SB -> strong clusterability while varying per entry
    uint8_t lo = ((pert & 7u) == 0u) ? (uint8_t)(pert >> 8) : (uint8_t)(base & 0xFu);
    uint8_t hi = ((pert & 56u) == 0u) ? (uint8_t)(pert >> 12) : (uint8_t)((base >> 4) & 0xFu);
    dst[b] = (lo & 0xFu) | ((hi & 0xFu) << 4);
  }
  uint32_t sb_s = hash32((uint64_t)sb, seed + 33);
  uint32_t s0 = 123u + (sb_s & 3u);
  uint32_t s1 = 123u + ((sb_s >> 2) & 3u);
  uint32_t s2 = 123u + ((sb_s >> 4) & 3u);
  uint32_t s3 = 123u + ((sb_s >> 6) & 3u);
  ik_sc[e] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

__global__ void fill_random_ik(uint8_t* ik_k, uint32_t* ik_sc, int n_entries, uint32_t seed) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_entries) return;
  uint8_t* dst = ik_k + (size_t)e * 64;
  for (int b = 0; b < 64; ++b) dst[b] = (uint8_t)(hash32((uint64_t)e * 64 + b, seed) & 0xFFu);
  uint32_t s = hash32((uint64_t)e, seed + 99);
  ik_sc[e] = (123u + (s & 3u)) | ((123u + ((s >> 2) & 3u)) << 8) |
             ((123u + ((s >> 4) & 3u)) << 16) | ((123u + ((s >> 6) & 3u)) << 24);
}

__global__ void fill_const_ik(uint8_t* ik_k, uint32_t* ik_sc, int n_entries) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_entries) return;
  uint8_t* dst = ik_k + (size_t)e * 64;
  for (int b = 0; b < 64; ++b) dst[b] = 0x22u;  // constant positive nibble -> all-tie overflow!
  ik_sc[e] = 0x7F7F7F7Fu;
}

__global__ void fill_idx_q(uint8_t* q_fp4, uint32_t* q_sc, float* q_w, int rows, uint32_t seed) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  for (int i = threadIdx.x; i < 32 * 64; i += blockDim.x)
    q_fp4[(size_t)r * 2048 + i] = (uint8_t)(hash32((uint64_t)r * 2048 + i, seed) & 0xFFu);
  if (threadIdx.x < 32) {
    uint32_t s = hash32((uint64_t)r * 32 + threadIdx.x, seed + 5);
    q_sc[(size_t)r * 32 + threadIdx.x] = (124u + (s & 3u)) | ((124u + ((s >> 2) & 3u)) << 8) |
                                         ((124u + ((s >> 4) & 3u)) << 16) | ((124u + ((s >> 6) & 3u)) << 24);
    float w = ((hash32((uint64_t)r * 32 + threadIdx.x, seed + 11) & 0xFFFFu) * (1.0f / 65536.0f)) + 0.05f;
    uint32_t bw = __float_as_uint(w) & 0xffff0000u;
    q_w[(size_t)r * 32 + threadIdx.x] = __uint_as_float(bw);
  }
}

template <class F>
float time_ms(F&& fn, int warm, int reps) {
  for (int i = 0; i < warm; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t t0, t1;
  CUDA_CHECK(cudaEventCreate(&t0));
  CUDA_CHECK(cudaEventCreate(&t1));
  CUDA_CHECK(cudaEventRecord(t0, 0));
  for (int i = 0; i < reps; ++i) fn();
  CUDA_CHECK(cudaEventRecord(t1, 0));
  CUDA_CHECK(cudaEventSynchronize(t1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
  CUDA_CHECK(cudaEventDestroy(t0));
  CUDA_CHECK(cudaEventDestroy(t1));
  return ms / reps;
}

int g_fail = 0;

void test_sparse_attn_p64_case(int R, int ctx, int kmax, int win_lo, bool bench) {
  const int p0 = ctx - R;
  const int maxpos = ctx + 16;
  const int ncap = std::max(64, ctx / 2 + 1);
  Dev<float2> table((size_t)maxpos * 32);
  attn::rope_table_build(table.p, maxpos, true, 0);

  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = p0 + r;
  Dev<int> pos(ph.data(), R);

  constexpr int kH = 64, kD = 512;
  Dev<uint16_t> q((size_t)R * kH * kD);
  Dev<uint16_t> out_dp((size_t)R * kH * kD);
  Dev<uint16_t> out_p64((size_t)R * kH * kD);
  Dev<uint8_t> out_p64_q((size_t)R * kH * kD);
  Dev<uint8_t> out_p64_s((size_t)R * kH * (kD / 32));
  Dev<uint8_t> ref_q((size_t)R * kH * kD);
  Dev<uint8_t> ref_s((size_t)R * kH * (kD / 32));
  fill_bf16<<<512, 256>>>(q.p, q.n, 101 + R + kmax, 2.5f);

  const int base = std::max(0, p0 - 127);
  const int slots = ctx - base + 1;
  Dev<uint8_t> wkv((size_t)slots * kD), wsc((size_t)slots * 16);
  Dev<uint8_t> ckv((size_t)ncap * (kD / 2)), csc((size_t)ncap * 32);
  fill_u8<<<512, 256>>>(wkv.p, wkv.n, 201 + R, 0x77, 0);
  fill_u8<<<512, 256>>>(wsc.p, wsc.n, 202 + R, 7, 123);
  fill_u8<<<512, 256>>>(ckv.p, ckv.n, 203 + R, 0xFF, 0);
  fill_u8<<<512, 256>>>(csc.p, csc.n, 204 + R, 0x1F, 0x18);
  Dev<float> sink(kH);
  fill_f32<<<1, 64>>>(sink.p, sink.n, 205 + R, 2.0f);

  std::vector<int> th((size_t)R * std::max(kmax, 1), -1);
  std::mt19937 rng(4242 + R + kmax);
  for (int r = 0; r < R && kmax > 0; ++r) {
    const int avail = (ph[r] + 1) / 2;
    int k = std::min(kmax, avail);
    if (r % 53 == 7) k = std::min(k, 19);
    std::uniform_int_distribution<int> u(0, std::max(0, avail - 1));
    std::vector<int> pick;
    pick.reserve(k);
    for (int i = 0; i < k; ++i) pick.push_back(u(rng));
    std::sort(pick.begin(), pick.end());
    for (int i = 0; i < k; ++i) th[(size_t)r * kmax + i] = pick[i];
  }
  Dev<int> topk(th.data(), th.size());

  attn::Window win{wkv.p, wsc.p, -1, base};
  attn::Compressed cc{ckv.p, csc.p, ncap};
  const int* tkp = kmax > 0 ? topk.p : nullptr;

  dsk::sparse_attn_dp_p(q.p, pos.p, R, table.p, win, cc, tkp, kmax, sink.p, out_dp.p, 0, win_lo);
  dsk::sparse_attn_p64(q.p, (size_t)16 * kD, (size_t)kH * kD, pos.p, R, table.p, win, cc, tkp, kmax, sink.p,
                       out_p64.p, 0, win_lo);
  dsk::sparse_attn_p64(q.p, (size_t)16 * kD, (size_t)kH * kD, pos.p, R, table.p, win, cc, tkp, kmax, sink.p,
                       nullptr, 0, win_lo, out_p64_q.p, out_p64_s.p);
  dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(out_p64.p), R, kH * kD, ref_q.p, ref_s.p, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  // 1) Check 0-bit exact parity between sparse_attn_p64(FP8_OUT=true) and sparse_attn_p64(BF16) + act_quant
  auto hq_got = out_p64_q.host(), hq_ref = ref_q.host();
  auto hs_got = out_p64_s.host(), hs_ref = ref_s.host();
  size_t bad_q = 0, bad_s = 0;
  for (size_t i = 0; i < hq_got.size(); ++i) bad_q += (hq_got[i] != hq_ref[i]);
  for (size_t i = 0; i < hs_got.size(); ++i) bad_s += (hs_got[i] != hs_ref[i]);

  // 2) Check BF16 accuracy of sparse_attn_p64 vs exact FP16 sparse_attn_dp_p
  auto h_dp = out_dp.host(), h_64 = out_p64.host();
  double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < h_dp.size(); ++i) {
    double a = bf2f(h_64[i]), b = bf2f(h_dp[i]);
    double d = a - b;
    err2 += d * d;
    ref2 += b * b;
    max_abs = std::max(max_abs, std::fabs(d));
  }
  double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
  bool ok = (bad_q == 0 && bad_s == 0 && rel_l2 <= 2e-3);
  if (!ok) ++g_fail;
  std::printf("[p64] R=%-4d ctx=%-6d kmax=%-3d win_lo=%-4d | fp8_diff=(q:%zu s:%zu) | vs dp_p relL2=%.2e max=%.2e %s\n",
              R, ctx, kmax, win_lo, bad_q, bad_s, rel_l2, max_abs, ok ? "PASS" : "FAIL");

  if (bench) {
    Dev<uint16_t> out_p32_buf((size_t)R * kH * kD);
    float t_p64_bf16 = time_ms([&] {
      dsk::sparse_attn_p64(q.p, (size_t)16 * kD, (size_t)kH * kD, pos.p, R, table.p, win, cc, tkp, kmax, sink.p,
                           out_p64.p, 0, win_lo);
    }, 3, 20);
    float t_p64_fp8 = time_ms([&] {
      dsk::sparse_attn_p64(q.p, (size_t)16 * kD, (size_t)kH * kD, pos.p, R, table.p, win, cc, tkp, kmax, sink.p,
                           nullptr, 0, win_lo, out_p64_q.p, out_p64_s.p);
    }, 3, 20);
    float t_p32_fp8 = time_ms([&] {
      dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, tkp, kmax, sink.p, out_p32_buf.p, 0, win_lo, 1);
    }, 3, 20);
    std::printf("  timing R=%d kmax=%d: p64(bf16)=%.3f ms | p64(mxfp8)=%.3f ms | dp32_nvf4(mxfp8)=%.3f ms (x20L: p64=%.1f ms vs dp32=%.1f ms)\n",
                R, kmax, t_p64_bf16, t_p64_fp8, t_p32_fp8, 20.f * t_p64_fp8, 20.f * t_p32_fp8);
  }
}

void test_index_sbcache(const char* label, int dist_kind, bool bench) {
  // Simulate 5 chunks from 64K to 128K context (ratio=2 -> max_n = 32768..65536, rows=2048/chunk)
  constexpr int ratio = 2;
  constexpr int kmax = 512;
  constexpr int rows = 2048;
  constexpr int max_ctx = 131072;
  constexpr int max_entries = max_ctx / ratio;  // 65536
  constexpr int kstride = max_entries;          // 65536
  constexpr int batch = 128;

  Dev<uint8_t> ik_k((size_t)max_entries * 64);
  Dev<uint32_t> ik_sc(max_entries);
  if (dist_kind == 0)
    fill_clustered_ik<<<(max_entries + 255) / 256, 256>>>(ik_k.p, ik_sc.p, max_entries, 777);
  else if (dist_kind == 1)
    fill_random_ik<<<(max_entries + 255) / 256, 256>>>(ik_k.p, ik_sc.p, max_entries, 888);
  else
    fill_const_ik<<<(max_entries + 255) / 256, 256>>>(ik_k.p, ik_sc.p, max_entries);

  Dev<uint8_t> q_fp4((size_t)rows * 32 * 64);
  Dev<uint32_t> q_sc((size_t)rows * 32);
  Dev<float> q_w((size_t)rows * 32);
  fill_idx_q<<<rows, 256>>>(q_fp4.p, q_sc.p, q_w.p, rows, 555 + dist_kind);

  Dev<uint16_t> keys((size_t)batch * kstride);
  Dev<uint16_t> bkeys((size_t)batch * (kstride / 8));
  Dev<uint32_t> gh((size_t)256 * 2048);

  Dev<int> ref_pos((size_t)rows * kmax), noc_pos((size_t)rows * kmax), cac_pos((size_t)rows * kmax);
  Dev<uint16_t> ref_key((size_t)rows * kmax), noc_key((size_t)rows * kmax), cac_key((size_t)rows * kmax);

  attn::IndexQ q{q_fp4.p, q_sc.p, q_w.p};
  attn::IndexKeys ik{ik_k.p, reinterpret_cast<uint8_t*>(ik_sc.p), max_entries};

  const int chunk_starts[5] = {57344, 73728, 90112, 106496, 122880};
  const int chunk_M = 8192;  // 1 rank owns rows=2048 at r0=0 -> [a, a+2048)
  const uint64_t tag = 1000ull + (uint64_t)dist_kind;

  float ms_brute = 0.f, ms_nocache = 0.f, ms_cache = 0.f;
  size_t total_bad_noc = 0, total_bad_cac = 0;

  for (int ci = 0; ci < 5; ++ci) {
    const int a = chunk_starts[ci];
    const int max_n = ((a + chunk_M) / ratio + 255) / 256 * 256;
    const int ks = std::max(256, max_n);
    const int b_eff = std::max(1, std::min({rows, 256, (int)((size_t)batch * kstride / ks)}));
    std::vector<int> ph(rows);
    for (int r = 0; r < rows; ++r) ph[r] = a + r;
    Dev<int> pos(ph.data(), rows);

    const int prev_valid = (ci == 0) ? 0 : (a / ratio);
    const int cur_rank = (a + rows) / ratio;

    // 1. Brute-force reference (DSGB10_PF_IDX_PRUNE=0)
    setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
    dsk::index_topk_p_cached(q, pos.p, rows, ratio, ik, max_n, b_eff, keys.p, ks, kmax, ref_pos.p, ref_key.p,
                             nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, 0ull, 0, 0);
    // 2. Sublinear without SB cache
    setenv("DSGB10_PF_IDX_PRUNE", "2", 1);
    setenv("DSGB10_PF_IDX_SBCACHE", "0", 1);
    dsk::index_topk_p_cached(q, pos.p, rows, ratio, ik, max_n, b_eff, keys.p, ks, kmax, noc_pos.p, noc_key.p,
                             nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, tag, prev_valid, cur_rank);
    // 3. Sublinear WITH SB cache (incremental across chunks!)
    setenv("DSGB10_PF_IDX_SBCACHE", "1", 1);
    dsk::index_topk_p_cached(q, pos.p, rows, ratio, ik, max_n, b_eff, keys.p, ks, kmax, cac_pos.p, cac_key.p,
                             nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, tag, prev_valid, cur_rank);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto rp = ref_pos.host(), np = noc_pos.host(), cp = cac_pos.host();
    auto rk = ref_key.host(), nk = noc_key.host(), ck = cac_key.host();
    for (size_t i = 0; i < rp.size(); ++i) {
      if (np[i] != rp[i] || nk[i] != rk[i]) ++total_bad_noc;
      if (cp[i] != rp[i] || ck[i] != rk[i]) ++total_bad_cac;
    }

    if (bench) {
      setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
      ms_brute += time_ms([&] {
        dsk::index_topk_p_cached(q, pos.p, rows, ratio, ik, max_n, b_eff, keys.p, ks, kmax, ref_pos.p, ref_key.p,
                                 nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, 0ull, 0, 0);
      }, 1, 5);
      setenv("DSGB10_PF_IDX_PRUNE", "2", 1);
      setenv("DSGB10_PF_IDX_SBCACHE", "0", 1);
      ms_nocache += time_ms([&] {
        dsk::index_topk_p_cached(q, pos.p, rows, ratio, ik, max_n, b_eff, keys.p, ks, kmax, noc_pos.p, noc_key.p,
                                 nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, tag, prev_valid, cur_rank);
      }, 1, 5);
      setenv("DSGB10_PF_IDX_SBCACHE", "1", 1);
      ms_cache += time_ms([&] {
        dsk::index_topk_p_cached(q, pos.p, rows, ratio, ik, max_n, b_eff, keys.p, ks, kmax, cac_pos.p, cac_key.p,
                                 nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, tag, prev_valid, cur_rank);
      }, 1, 5);
    }
  }

  // Verify cache invalidation when ik_k is rewritten in place with a new tag!
  fill_clustered_ik<<<(max_entries + 255) / 256, 256>>>(ik_k.p, ik_sc.p, max_entries, 9999 + dist_kind);
  std::vector<int> ph(rows);
  for (int r = 0; r < rows; ++r) ph[r] = 122880 + r;
  Dev<int> pos_inv(ph.data(), rows);
  setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
  dsk::index_topk_p_cached(q, pos_inv.p, rows, ratio, ik, max_entries, batch, keys.p, kstride, kmax, ref_pos.p,
                           ref_key.p, nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, 0ull, 0, 0);
  setenv("DSGB10_PF_IDX_PRUNE", "2", 1);
  setenv("DSGB10_PF_IDX_SBCACHE", "1", 1);
  dsk::index_topk_p_cached(q, pos_inv.p, rows, ratio, ik, max_entries, batch, keys.p, kstride, kmax, cac_pos.p,
                           cac_key.p, nullptr, 0, nullptr, nullptr, 0, gh.p, bkeys.p, tag + 500ull, 0,
                           (122880 + rows) / ratio);
  CUDA_CHECK(cudaDeviceSynchronize());
  size_t bad_inv = 0;
  {
    auto rp = ref_pos.host(), cp = cac_pos.host();
    auto rk = ref_key.host(), ck = cac_key.host();
    for (size_t i = 0; i < rp.size(); ++i)
      if (cp[i] != rp[i] || ck[i] != rk[i]) ++bad_inv;
  }

  bool ok = (total_bad_noc == 0 && total_bad_cac == 0 && bad_inv == 0);
  if (!ok) ++g_fail;
  std::printf("[idx %-10s] 5 chunks 64K->128K | diff(nocache:%zu cache:%zu inv:%zu) %s\n",
              label, total_bad_noc, total_bad_cac, bad_inv, ok ? "PASS" : "FAIL");
  if (bench) {
    std::printf("  5-chunk sum (1 layer): brute=%.2f ms | prune_nocache=%.2f ms | prune_sbcache=%.2f ms (x3L: %.2f -> %.2f ms)\n",
                ms_brute, ms_nocache, ms_cache, 3.f * ms_nocache, 3.f * ms_cache);
  }
}

}  // namespace

int main() {
  std::printf("=== Wave C: sparse_attn_p64 + prefill_index SB-cache parity & timing ===\n");
  test_sparse_attn_p64_case(96, 96, 0, 0, false);        // window-only, empty early window blocks (p < 96)
  test_sparse_attn_p64_case(128, 2048, 64, 0, false);    // odd a.nb = 5 (tests st parity across rows!)
  test_sparse_attn_p64_case(128, 4096, 512, 3968, false);// win_lo > 0
  test_sparse_attn_p64_case(1024, 65536, 512, 0, true);  // M=4096 (1024 rows/rank)
  test_sparse_attn_p64_case(2048, 65536, 512, 0, true);  // M=8192 (2048 rows/rank)

  test_index_sbcache("clustered", 0, true);
  test_index_sbcache("random", 1, true);
  test_index_sbcache("all_tie", 2, false);

  std::printf("=== Summary: %d failures ===\n", g_fail);
  return g_fail ? 1 : 0;
}
