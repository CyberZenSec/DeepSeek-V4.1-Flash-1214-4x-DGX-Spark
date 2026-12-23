// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// One CTA per row (K/8 threads, at most 1024).
__global__ void __launch_bounds__(1024) k_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int D, float eps, __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q,
                                                  uint8_t* __restrict__ s) {
  __shared__ float red[264];
  const size_t row = blockIdx.x;
  pdl_wait();
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y ? y + row * D : nullptr, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
  pdl_launch_dependents();
}

// One warp per row (generic E <= 512).
__global__ void __launch_bounds__(128) k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                                                     int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                     float route_scale, const float* __restrict__ bias_bos,
                                                     const int32_t* __restrict__ pos) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_wait();
  if (warp >= M) {
    pdl_launch_dependents();
    return;
  }
  const float* b = (bias_bos && pos && pos[warp] == 0) ? bias_bos : bias;
  int id;
  float wv;
  router_row(logits + (size_t)warp * E, b, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
  pdl_launch_dependents();
}

// Adapted from knapcio/ds41-fast v0.9.0 (MIT) via MiaAI-Lab v1.7 (089faea).
// Replaces the 6x scan in E=384 routing with 3x4 integer-key sorting networks while preserving exact
// NaN, -inf/+inf, missing-ID, signed-zero tie semantics, and 6-term weight normalization (0-ULP).
struct RouterSort4 {
  static constexpr int kMissing = 1 << 30;

  __device__ static __forceinline__ uint32_t order_key(float v) {
    if (!(v > -INFINITY)) return 0;
    if (v == 0.f) return 0x80000000u;
    const uint32_t u = __float_as_uint(v);
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
  }

  __device__ static __forceinline__ void compare(uint32_t& a, unsigned& ia, uint32_t& b, unsigned& ib) {
    if (b > a || (b == a && ib < ia)) {
      const uint32_t key = a;
      const unsigned id = ia;
      a = b;
      ia = ib;
      b = key;
      ib = id;
    }
  }

  __device__ static __forceinline__ void select(const float (&score)[12], int lane, int (&ids)[kTopK]) {
    uint32_t key[3][4], perm[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      auto& q = key[g];
#pragma unroll
      for (int j = 0; j < 4; ++j) q[j] = order_key(score[4 * g + j]);
      unsigned a = 0, b = 1, c = 2, d = 3;
      compare(q[0], a, q[1], b);
      compare(q[2], c, q[3], d);
      compare(q[0], a, q[2], c);
      compare(q[1], b, q[3], d);
      compare(q[1], b, q[2], c);
      perm[g] = a | (b << 2) | (c << 4) | (d << 6);
    }
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      uint32_t best = key[0][0];
      unsigned j = perm[0] & 3u;
#pragma unroll
      for (int g = 1; g < 3; ++g) {
        if (key[g][0] > best) {
          best = key[g][0];
          j = 4 * g + (perm[g] & 3u);
        }
      }
      const int id = lane + 32 * j;
      const uint32_t peak = __reduce_max_sync(0xffffffffu, best);
      const int win = __reduce_min_sync(0xffffffffu, best && best == peak ? id : kMissing);
      ids[k] = win;
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        const bool advance = win == id && j / 4 == g;
        key[g][0] = advance ? key[g][1] : key[g][0];
        key[g][1] = advance ? key[g][2] : key[g][1];
        key[g][2] = advance ? key[g][3] : key[g][2];
        key[g][3] = advance ? 0u : key[g][3];
        perm[g] = advance ? perm[g] >> 2 : perm[g];
      }
    }
  }
};

bool router_sort4_enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("DSGB10_ROUTER_SORT4");
    return !v || !*v || std::atoi(v) != 0;
  }();
  return enabled;
}

// Fast E=384 router_topk: KPER=12 (25% fewer SFU ops & zero bounds checks), bias preloaded before pdl_wait,
// preserves DSGB10_NON_BOS_GUARD (bias_bos when pos[warp] == 0), pdl_launch_dependents right before stores (0-bit diff).
template <int WPC, bool Sort4 = false>
__global__ void __launch_bounds__(32 * WPC) k_router_topk_384(const float* __restrict__ logits,
                                                              const float* __restrict__ bias, int M,
                                                              int* __restrict__ idx, float* __restrict__ wts,
                                                              float route_scale, const float* __restrict__ bias_bos,
                                                              const int32_t* __restrict__ pos) {
  constexpr int kPer = 12;
  const int lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  float breg[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) breg[j] = __ldg(bias + lane + 32 * j);
  pdl_wait();
  if (warp >= M) {
    pdl_launch_dependents();
    return;
  }
  if (bias_bos && pos && pos[warp] == 0) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) breg[j] = __ldg(bias_bos + lane + 32 * j);
  }
  const float* lr = logits + (size_t)warp * 384;
  float sc[kPer], key[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) sc[j] = __ldcg(lr + lane + 32 * j);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const float l = sc[j];
    const float sv = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    sc[j] = sv;
    key[j] = sv + breg[j];
  }
  int my_id = 0;
  float my_sc = 0.f;
  if constexpr (Sort4) {
    int ids[kTopK];
    RouterSort4::select(key, lane, ids);
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < kPer; ++j)
        if (lane + 32 * j == ids[k]) s = sc[j];
      const float sb = (ids[k] < 384) ? __shfl_sync(0xffffffffu, s, ids[k] & 31) : 0.f;
      if (lane == k) my_id = ids[k], my_sc = sb;
    }
  } else {
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      float bv = -INFINITY, bs = 0.f;
      int bj = 0;
#pragma unroll
      for (int j = 0; j < kPer; ++j)
        if (key[j] > bv) {
          bv = key[j];
          bs = sc[j];
          bj = j;
        }
      int be = bv == -INFINITY ? (1 << 30) : (lane + 32 * bj);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
      }
      const float sb = (be < 384) ? __shfl_sync(0xffffffffu, bs, be & 31) : 0.f;
      if (lane == k) my_id = be, my_sc = sb;
      if (lane == (be & 31) && be < 384) {
#pragma unroll
        for (int j = 0; j < kPer; ++j)
          if (j == bj) key[j] = -INFINITY;
      }
    }
  }
  const float p0 = __shfl_sync(0xffffffffu, my_sc, 0);
  const float p1 = __shfl_sync(0xffffffffu, my_sc, 1);
  const float p2 = __shfl_sync(0xffffffffu, my_sc, 2);
  const float p3 = __shfl_sync(0xffffffffu, my_sc, 3);
  const float p4 = __shfl_sync(0xffffffffu, my_sc, 4);
  const float p5 = __shfl_sync(0xffffffffu, my_sc, 5);
  const float sum = (((p0 + p4) + p2) + ((p1 + p5) + p3)) + 1e-20f;
  pdl_launch_dependents();
  if (lane < kTopK) idx[warp * kTopK + lane] = (unsigned)my_id < 384u ? my_id : lane, wts[warp * kTopK + lane] = my_sc / sum * route_scale;
}

// fq: 0 a plain row, 1 inside <think> (when check_think), 2 exact (an exact session's, or a DSML block's when dsml_guard)
__device__ __forceinline__ int oea_row_kind(int r, int M, const int* sess, const int* rows, const int32_t* tok,
                                            const int32_t* pos, const int32_t* slot, const int32_t* state,
                                            int max_units, bool dsml_guard, bool check_think) {
  if (!state || !tok || !pos || !slot || max_units <= 0 || (!dsml_guard && !check_think)) return 0;
  const int live_end = rows ? min(max(*rows, 1), M) : M;
  if (r >= live_end) return 0;
  const int my_sess = sess ? sess[r] : 0;
  int r0 = r;
  if (sess) {
    while (r0 > 0 && sess[r0 - 1] == my_sess) --r0;
  } else {
    r0 = 0;
  }
  const int u = min(max(slot[r0], 0), max_units - 1);
  if (state[4 * max_units + u] == 1) return 2;  // fq: an exact session (Model::guard_seed)
  if (dsml_guard) {
    const int dp = state[u];
    if (dp >= 0 && dp == pos[r0] && state[max_units + u] == tok[r0]) return 2;
    for (int j = r0; j <= r; ++j)
      if (tok[j] == 128825) return 2;
  }
  if (check_think) {
    const int tp = state[2 * max_units + u];
    bool th = (tp >= 0 && tp == pos[r0] && state[3 * max_units + u] == tok[r0]);
    for (int j = r0; j <= r; ++j) {
      const int tj = tok[j];
      if (tj == 128821) th = true;
      else if (tj == 128822 || tj == 1) th = false;
    }
    if (th) return 1;
  }
  return 0;
}

// Row r's own top picks that stay, and that the batch's core takes: k0; a <think> row's thk when set (DSGB10_THINK_OEA's K0
// on steps whose <think> rows are not routed exactly, else fq's DSGB10_FQ_THINK_K0); fq (DSGB10_FQ_ROW0_K0=K): at least K
// for a session's first row (the token committed whatever the drafts)
__device__ __forceinline__ int fq_row_k0(int r, const int* sess, int k0, int k0r, int kind = 0, int thk = 0) {
  int k = (kind == 1 && thk > 0) ? thk : k0;
  if (k0r > k && (r == 0 || (sess && sess[r - 1] != sess[r]))) k = k0r;
  return k;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp.
__global__ void __launch_bounds__(512, 1) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, int k0, int kp, int thk, int thp,
                                                          const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                          int core_only, const int32_t* tok, const int32_t* pos,
                                                          const int32_t* slot, const int32_t* state, int max_units,
                                                          bool dsml_guard, bool think_guard, float alpha, int k0r, int ak,
                                                          float ath, const float* __restrict__ bias_bos) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_wait();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  const bool check_think = think_guard || thk > 0;
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    const float* b = (bias_bos && pos && pos[r] == 0) ? bias_bos : bias;
    int id;
    float w;
    router_row(logits + (size_t)r * E, b, E, route_scale, id, w);
    const int kind = thk > 0 ? oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, false, true) : 0;
    if (fq_core_lane(lane, fq_row_k0(r, sess, k0, k0r, kind, thk), w, ak, ath)) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    const float* b = (bias_bos && pos && pos[r] == 0) ? bias_bos : bias;
    const int kind = oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, check_think);
    const bool row_ex = kind == 2 || (kind == 1 && think_guard && thk <= 0);
    int id;
    float w;
    if (multi && !row_ex)
      router_row_oea(logits + (size_t)r * E, b, E, route_scale, cmask, fq_row_k0(r, sess, k0, k0r, kind, thk),
                     (kind == 1 && thk > 0) ? thp : kp, id, w, alpha);
    else
      router_row(logits + (size_t)r * E, b, E, route_scale, id, w);  // exact: one session's or <think>/DSML rows
    // a <think> row re-routed gently (DSGB10_THINK_OEA, or fq's DSGB10_FQ_THINK_K0) keeps its picks: no pruning
    const bool do_prune = !row_ex && !(kind == 1 && thk > 0) &&
                          ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
    if (do_prune) {
      float allw[kTopK];
      int allid[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        allw[k] = __shfl_sync(0xffffffffu, w, k);
        allid[k] = __shfl_sync(0xffffffffu, id, k);
      }
      if (lane < kTopK) {
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) tot += allw[k];
        const float thresh = prune_tau * tot;
        float ksum = 0.f;
        bool keep_me = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          int rkj = 0;
#pragma unroll
          for (int j = 0; j < kTopK; ++j)
            if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
          const int ek = allid[k];
          const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
          bool kp_k = true;
          if (core_only >= 2 && multi) {
            kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
          } else if (core_only == 1 && multi) {
            kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
          } else {
            kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
          }
          if (kp_k) ksum += allw[k];
          if (k == lane) keep_me = kp_k;
        }
        if (keep_me) {
          idx[r * kTopK + lane] = id;
          wts[r * kTopK + lane] = ksum > 0.f ? w * fq_renorm(tot / ksum, alpha) : w;
        } else {
          idx[r * kTopK + lane] = -1;
          wts[r * kTopK + lane] = 0.f;
        }
      }
    } else {
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
  }
  pdl_launch_dependents();
}

// Multi-CTA OEA router for wide steps (M > 32): 1 warp per row across all SMs, bit-identical to k_router_topk_oea.
__device__ uint32_t g_oea_cmask[16];
__device__ uint32_t g_oea_done = 0u;

__global__ void k_oea_zero() {
  if (threadIdx.x < 16) g_oea_cmask[threadIdx.x] = 0u;
}

// Specialized E=384 top-k0 core discovery (KPER=12, zero bounds checks, CTA-aggregated cmask, PDL).
// Preserves DSGB10_FQ_ROW0_K0 (k0r), DSGB10_THINK_OEA / DSGB10_FQ_THINK_K0 (thk), DSGB10_FQ_OEA_ADAPT (kAdapt),
// and DSGB10_NON_BOS_GUARD (bias_bos when pos[r] == 0). Bit-identical core mask to k_oea_pass1.
template <int WPC, bool kAdapt>
__global__ void __launch_bounds__(32 * WPC) k_oea_pass1_384(const float* __restrict__ logits, const float* __restrict__ bias,
                                                            int M, float route_scale, int k0, int thk, const int* sess,
                                                            const int* rows, int k0r, const int32_t* tok, const int32_t* pos,
                                                            const int32_t* slot, const int32_t* state, int max_units,
                                                            int ak, float ath, const float* __restrict__ bias_bos) {
  constexpr int kPer = 12;
  __shared__ uint32_t s_cmask[12];
  const int tid = threadIdx.x, lane = tid & 31;
  float breg[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) breg[j] = __ldg(bias + lane + 32 * j);
  if (tid < 12) s_cmask[tid] = 0u;
  pdl_wait();
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  if (!multi) {
    pdl_launch_dependents();
    return;
  }
  if constexpr (WPC > 1) __syncthreads();
  const int r = (blockIdx.x * blockDim.x + tid) >> 5;
  if (r < M) {
    if (bias_bos && pos && pos[r] == 0) {
#pragma unroll
      for (int j = 0; j < kPer; ++j) breg[j] = __ldg(bias_bos + lane + 32 * j);
    }
    const int kind = thk > 0 ? oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, false, true) : 0;
    const int rk0 = fq_row_k0(r, sess, k0, k0r, kind, thk);
    const float* lr = logits + (size_t)r * 384;
    if constexpr (!kAdapt) {
      float key[kPer];
#pragma unroll
      for (int j = 0; j < kPer; ++j) key[j] = __ldg(lr + lane + 32 * j);
      float lv = -INFINITY;
      int lj = 0;
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        const float l = key[j];
        const float kv = sqrtf(l > 20.f ? l : log1pf(expf(l))) + breg[j];
        key[j] = kv;
        if (kv > lv) lv = kv, lj = j;
      }
      for (int k = 0; k < rk0; ++k) {
        float bv = lv;
        int be = bv == -INFINITY ? (1 << 30) : (lane + 32 * lj);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
        }
        if (lane == 0) {
          const int cid = (unsigned)be < 384u ? be : k;
          if constexpr (WPC == 1) atomicOr(&g_oea_cmask[cid >> 5], 1u << (cid & 31));
          else atomicOr(&s_cmask[cid >> 5], 1u << (cid & 31));
        }
        if (k + 1 < rk0 && lane == (be & 31) && be < 384) {
          float nv = -INFINITY;
          int nj = 0;
#pragma unroll
          for (int j = 0; j < kPer; ++j) {
            if (j == lj) key[j] = -INFINITY;
            if (key[j] > nv) nv = key[j], nj = j;
          }
          lv = nv;
          lj = nj;
        }
      }
    } else {
      float sc[kPer], key[kPer];
#pragma unroll
      for (int j = 0; j < kPer; ++j) sc[j] = __ldg(lr + lane + 32 * j);
      float lv = -INFINITY, lsc = 0.f;
      int lj = 0;
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        const float l = sc[j];
        const float sv = sqrtf(l > 20.f ? l : log1pf(expf(l)));
        const float kv = sv + breg[j];
        sc[j] = sv;
        key[j] = kv;
        if (kv > lv) lv = kv, lsc = sv, lj = j;
      }
      int my_id = 0;
      float my_sc = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        float bv = lv;
        int be = bv == -INFINITY ? (1 << 30) : (lane + 32 * lj);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
        }
        const float sb = (be < 384) ? __shfl_sync(0xffffffffu, lsc, be & 31) : 0.f;
        if (lane == k) my_id = be, my_sc = sb;
        if (k + 1 < kTopK && lane == (be & 31) && be < 384) {
          float nv = -INFINITY, nsc = 0.f;
          int nj = 0;
#pragma unroll
          for (int j = 0; j < kPer; ++j) {
            if (j == lj) key[j] = -INFINITY;
            if (key[j] > nv) nv = key[j], nsc = sc[j], nj = j;
          }
          lv = nv;
          lsc = nsc;
          lj = nj;
        }
      }
      const float p0 = __shfl_sync(0xffffffffu, my_sc, 0);
      const float p1 = __shfl_sync(0xffffffffu, my_sc, 1);
      const float p2 = __shfl_sync(0xffffffffu, my_sc, 2);
      const float p3 = __shfl_sync(0xffffffffu, my_sc, 3);
      const float p4 = __shfl_sync(0xffffffffu, my_sc, 4);
      const float p5 = __shfl_sync(0xffffffffu, my_sc, 5);
      const float sum = (((p0 + p4) + p2) + ((p1 + p5) + p3)) + 1e-20f;
      const int id = lane < kTopK ? ((unsigned)my_id < 384u ? my_id : lane) : 0;
      const float w = lane < kTopK ? my_sc / sum * route_scale : 0.f;
      if (fq_core_lane(lane, rk0, w, ak, ath)) {
        if constexpr (WPC == 1) atomicOr(&g_oea_cmask[id >> 5], 1u << (id & 31));
        else atomicOr(&s_cmask[id >> 5], 1u << (id & 31));
      }
    }
  }
  if constexpr (WPC > 1) {
    __syncthreads();
    if (tid < 12 && s_cmask[tid]) atomicOr(&g_oea_cmask[tid], s_cmask[tid]);
  }
  pdl_launch_dependents();
}

// Specialized E=384 OEA pass2 (KPER=12, cached per-lane max, Wave 4B early-exit top-k, L2::evict_first on dead logits,
// self-zeroing g_oea_cmask on last CTA completion — eliminates k_oea_zero launch, 0-bit diff vs k_oea_pass2).
// Preserves FQ_RENORM (alpha via natural top-6 nat_sc), FQ_ROW0_K0 (k0r), THINK_OEA / FQ_THINK_K0 (thk/thp),
// NON_BOS_GUARD (bias_bos), THINK_EXACT, and DSML_EXACT.
template <int WPC>
__global__ void __launch_bounds__(32 * WPC) k_oea_pass2_384(const float* __restrict__ logits, const float* __restrict__ bias,
                                                            int M, int* __restrict__ idx, float* __restrict__ wts,
                                                            float route_scale, int k0, int kp, int thk, int thp,
                                                            const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                            int core_only, const int32_t* tok, const int32_t* pos,
                                                            const int32_t* slot, const int32_t* state, int max_units,
                                                            bool dsml_guard, bool think_guard, float alpha, int k0r,
                                                            const float* __restrict__ bias_bos) {
  constexpr int kPer = 12;
  __shared__ uint32_t cmask[12];
  const int tid = threadIdx.x, lane = tid & 31;
  float breg[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) breg[j] = __ldg(bias + lane + 32 * j);
  pdl_wait();
  if (tid < 12) cmask[tid] = __ldcg(&g_oea_cmask[tid]);
  __syncthreads();
  // Last CTA to finish reading g_oea_cmask zeroes it for the next launch (race-free, graph-replay safe).
  if (tid == 0 && atomicAdd(&g_oea_done, 1u) == gridDim.x - 1u) {
#pragma unroll
    for (int i = 0; i < 12; ++i) g_oea_cmask[i] = 0u;
    g_oea_done = 0u;
    __threadfence();
  }
  const int r = (blockIdx.x * blockDim.x + tid) >> 5;
  if (r < M) {
    if (bias_bos && pos && pos[r] == 0) {
#pragma unroll
      for (int j = 0; j < kPer; ++j) breg[j] = __ldg(bias_bos + lane + 32 * j);
    }
    const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
    const int kind = oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, think_guard || thk > 0);
    const bool row_ex = kind == 2 || (kind == 1 && think_guard && thk <= 0);
    const bool use_oea = multi && !row_ex;
    const int use_k0 = fq_row_k0(r, sess, k0, k0r, kind, thk);
    const int use_kp = use_oea ? ((kind == 1 && thk > 0) ? thp : kp) : kTopK;

    const float* lr = logits + (size_t)r * 384;
    const uint64_t pol_ef = l2_policy_ef();
    float sc[kPer], key[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) sc[j] = ldg_ef32(lr + lane + 32 * j, pol_ef);
    float lv = -INFINITY, lsc = 0.f;
    int lj = 0;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const float l = sc[j];
      const float sv = sqrtf(l > 20.f ? l : log1pf(expf(l)));
      const float kv = sv + breg[j];
      sc[j] = sv;
      key[j] = kv;
      if (kv > lv) lv = kv, lsc = sv, lj = j;
    }
    // Wave 4B: Early-exit 0-bit-diff OEA top-k selection (exits as soon as kTopK - use_k0 core experts are found;
    // k=0..5 always completes before n_core == kTopK - use_k0, so nat_sc captures exact natural top-6 for FQ_RENORM).
    int my_id = 0;
    float my_sc = 0.f;
    float nat_sc = 0.f;
    int n_core = 0, n_rem = 0;
    const int need_core = kTopK - use_k0;
    for (int k = 0; k < use_kp; ++k) {
      float bv = lv;
      int be = bv == -INFINITY ? (1 << 30) : (lane + 32 * lj);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (ov > bv || (ov == bv && oe < be)) bv = ov, be = oe;
      }
      const float sb = (be < 384) ? __shfl_sync(0xffffffffu, lsc, be & 31) : 0.f;
      if (k < kTopK && lane == k) nat_sc = sb;
      if (!use_oea || k < use_k0) {
        if (lane == k) my_id = be, my_sc = sb;
      } else {
        const bool ic = (be < 384) && (((cmask[be >> 5] >> (be & 31)) & 1u) != 0u);
        if (ic) {
          if (lane == use_k0 + n_core) my_id = be, my_sc = sb;
          ++n_core;
          if (n_core == need_core) break;
        } else if (n_rem < need_core) {
          if (lane == kTopK + n_rem) my_id = be, my_sc = sb;
          ++n_rem;
        }
      }
      if (k + 1 < use_kp && lane == (be & 31) && be < 384) {
        float nv = -INFINITY, nsc = 0.f;
        int nj = 0;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
          if (j == lj) key[j] = -INFINITY;
          if (key[j] > nv) nv = key[j], nsc = sc[j], nj = j;
        }
        lv = nv;
        lsc = nsc;
        lj = nj;
      }
    }
    if (use_oea && n_core < need_core) {
      const int src_lane = min(31, kTopK + max(0, lane - (use_k0 + n_core)));
      const int rid = __shfl_sync(0xffffffffu, my_id, src_lane);
      const float rsc = __shfl_sync(0xffffffffu, my_sc, src_lane);
      if (lane >= use_k0 + n_core && lane < kTopK) my_id = rid, my_sc = rsc;
    }
    const float p0 = __shfl_sync(0xffffffffu, my_sc, 0);
    const float p1 = __shfl_sync(0xffffffffu, my_sc, 1);
    const float p2 = __shfl_sync(0xffffffffu, my_sc, 2);
    const float p3 = __shfl_sync(0xffffffffu, my_sc, 3);
    const float p4 = __shfl_sync(0xffffffffu, my_sc, 4);
    const float p5 = __shfl_sync(0xffffffffu, my_sc, 5);
    float sum = (((p0 + p4) + p2) + ((p1 + p5) + p3)) + 1e-20f;
    if (use_oea && alpha < 1.f) {
      const float n0 = __shfl_sync(0xffffffffu, nat_sc, 0);
      const float n1 = __shfl_sync(0xffffffffu, nat_sc, 1);
      const float n2 = __shfl_sync(0xffffffffu, nat_sc, 2);
      const float n3 = __shfl_sync(0xffffffffu, nat_sc, 3);
      const float n4 = __shfl_sync(0xffffffffu, nat_sc, 4);
      const float n5 = __shfl_sync(0xffffffffu, nat_sc, 5);
      const float nat = (((n0 + n4) + n2) + ((n1 + n5) + n3)) + 1e-20f;
      sum = alpha <= 0.f ? nat : expf(alpha * logf(sum) + (1.f - alpha) * logf(nat));
    }
    const int id = lane < kTopK ? ((unsigned)my_id < 384u ? my_id : lane) : 0;
    const float w = lane < kTopK ? my_sc / sum * route_scale : 0.f;
    const bool do_prune = !row_ex && !(kind == 1 && thk > 0) &&
                          ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
    if (do_prune) {
      float allw[kTopK];
      int allid[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        allw[k] = __shfl_sync(0xffffffffu, w, k);
        allid[k] = __shfl_sync(0xffffffffu, id, k);
      }
      if (lane < kTopK) {
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) tot += allw[k];
        const float thresh = prune_tau * tot;
        float ksum = 0.f;
        bool keep_me = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          int rkj = 0;
#pragma unroll
          for (int j = 0; j < kTopK; ++j)
            if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
          const int ek = allid[k];
          const bool in_core = (ek >= 0 && ek < 384) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
          bool kp_k = true;
          if (core_only >= 2 && multi) {
            kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
          } else if (core_only == 1 && multi) {
            kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
          } else {
            kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
          }
          if (kp_k) ksum += allw[k];
          if (k == lane) keep_me = kp_k;
        }
        if (keep_me) {
          idx[r * kTopK + lane] = id;
          wts[r * kTopK + lane] = ksum > 0.f ? w * fq_renorm(tot / ksum, alpha) : w;
        } else {
          idx[r * kTopK + lane] = -1;
          wts[r * kTopK + lane] = 0.f;
        }
      }
    } else {
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128) k_oea_pass1(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, float route_scale, int k0, int thk, const int* sess,
                                                   const int* rows, int k0r, const int32_t* tok, const int32_t* pos,
                                                   const int32_t* slot, const int32_t* state, int max_units, int ak,
                                                   float ath, const float* __restrict__ bias_bos) {
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  if (!multi) return;
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  const float* b = (bias_bos && pos && pos[r] == 0) ? bias_bos : bias;
  int id;
  float w;
  router_row(logits + (size_t)r * E, b, E, route_scale, id, w);
  const int kind = thk > 0 ? oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, false, true) : 0;
  if (fq_core_lane(lane, fq_row_k0(r, sess, k0, k0r, kind, thk), w, ak, ath)) atomicOr(&g_oea_cmask[id >> 5], 1u << (id & 31));
}

__global__ void __launch_bounds__(128) k_oea_pass2(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                   float route_scale, int k0, int kp, int thk, int thp,
                                                   const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                   int core_only, const int32_t* tok, const int32_t* pos,
                                                   const int32_t* slot, const int32_t* state, int max_units,
                                                   bool dsml_guard, bool think_guard, float alpha, int k0r, bool race,
                                                   const float* __restrict__ bias_bos) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  // fq: pass 1's core is visible only after griddepcontrol.wait (this kernel is a programmatic dependent launch); it
  // was read without, so a step could see part of the core or none, and its rows kept little more than their top 2
  // (core_only pruning) at random. DSGB10_FQ_OEA_RACE=1: the old read (A/B only).
  if (!race) pdl_wait();
  if (tid < 16) cmask[tid] = g_oea_cmask[tid];
  __syncthreads();
  const int r = (blockIdx.x * blockDim.x + tid) >> 5;
  if (r >= M) {
    pdl_launch_dependents();
    return;
  }
  const float* b = (bias_bos && pos && pos[r] == 0) ? bias_bos : bias;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  const int kind = oea_row_kind(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, think_guard || thk > 0);
  const bool row_ex = kind == 2 || (kind == 1 && think_guard && thk <= 0);
  int id;
  float w;
  if (multi && !row_ex)
    router_row_oea(logits + (size_t)r * E, b, E, route_scale, cmask, fq_row_k0(r, sess, k0, k0r, kind, thk),
                   (kind == 1 && thk > 0) ? thp : kp, id, w, alpha);
  else
    router_row(logits + (size_t)r * E, b, E, route_scale, id, w);
  // a <think> row re-routed gently (DSGB10_THINK_OEA, or fq's DSGB10_FQ_THINK_K0) keeps its picks: no pruning
  const bool do_prune = !row_ex && !(kind == 1 && thk > 0) &&
                        ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
  if (do_prune) {
    float allw[kTopK];
    int allid[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      allw[k] = __shfl_sync(0xffffffffu, w, k);
      allid[k] = __shfl_sync(0xffffffffu, id, k);
    }
    if (lane < kTopK) {
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) tot += allw[k];
      const float thresh = prune_tau * tot;
      float ksum = 0.f;
      bool keep_me = false;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        int rkj = 0;
#pragma unroll
        for (int j = 0; j < kTopK; ++j)
          if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
        const int ek = allid[k];
        const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
        bool kp_k = true;
        if (core_only >= 2 && multi) {
          kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
        } else if (core_only == 1 && multi) {
          kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
        } else {
          kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
        }
        if (kp_k) ksum += allw[k];
        if (k == lane) keep_me = kp_k;
      }
      if (keep_me) {
        idx[r * kTopK + lane] = id;
        wts[r * kTopK + lane] = ksum > 0.f ? w * fq_renorm(tot / ksum, alpha) : w;
      } else {
        idx[r * kTopK + lane] = -1;
        wts[r * kTopK + lane] = 0.f;
      }
    }
  } else {
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
  pdl_launch_dependents();
}

}  // namespace

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale, int k0,
                     int kp, cudaStream_t st, const int* sess, const int* rows, const int32_t* tok, const int32_t* pos,
                     const int32_t* slot, const int32_t* state, int max_units, const float* bias_bos) {
  if (E > 512 || k0 < 1 || k0 >= kTopK || kp < kTopK || kp > 24) die("router_topk_oea: E=%d k0=%d kp=%d", E, k0, kp);
  struct Wp {
    float tau;
    int min_k;
    int core_only;
  };
  static const Wp wp = [] {
    float t = 0.f;
    int mk = kTopK, co = 0;
    if (const char* e = std::getenv("DSGB10_MOE_PRUNE_WIDE")) {
      std::sscanf(e, "%f,%d,%d", &t, &mk, &co);
      if (mk < 1) mk = 1;
      if (mk > kTopK) mk = kTopK;
    }
    return Wp{t, mk, co};
  }();
  static const bool dsml_exact = [] {
    const char* e = std::getenv("DSGB10_DSML_EXACT");
    return !e || std::atoi(e) != 0;
  }();
  static const bool think_exact = [] {
    const char* e = std::getenv("DSGB10_THINK_EXACT");
    int v = e ? std::atoi(e) : 1;
    return (v & 4) != 0;
  }();
  static const int think_wide_maxr = [] {
    const char* e = std::getenv("DSGB10_THINK_EXACT_WIDE_MAXR");
    return e ? std::atoi(e) : 128;
  }();
  static const float alpha = getenv("DSGB10_FQ_RENORM") ? (float)atof(getenv("DSGB10_FQ_RENORM")) : 1.f;  // fq
  static const int k0r = getenv("DSGB10_FQ_ROW0_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_ROW0_K0")), 0), kTopK - 1) : 0;
  static const bool race = getenv("DSGB10_FQ_OEA_RACE") && atoi(getenv("DSGB10_FQ_OEA_RACE"));
  static const std::pair<int, float> adapt = [] {  // fq: DSGB10_FQ_OEA_ADAPT=K,T (common.cuh fq_core_lane)
    int k = 0;
    float t = 2.f;
    if (const char* e = getenv("DSGB10_FQ_OEA_ADAPT")) std::sscanf(e, "%d,%f", &k, &t);
    return std::make_pair(std::min(std::max(k, 0), kTopK), t);
  }();
  static const int k0t = getenv("DSGB10_FQ_THINK_K0") ? std::min(std::max(atoi(getenv("DSGB10_FQ_THINK_K0")), 0), kTopK - 1) : 0;
  struct ThinkOea {
    int k0;
    int kp;
  };
  static const ThinkOea toea = [] {
    ThinkOea t{0, 0};
    if (const char* e = std::getenv("DSGB10_THINK_OEA")) {
      int a = 0, b = 0;
      if (std::sscanf(e, "%d,%d", &a, &b) == 2 && a >= 1 && a < kTopK && b >= kTopK && b <= 24) {
        t = {a, b};
        std::fprintf(stderr, "router: DSGB10_THINK_OEA=%d,%d (per-row gentle OEA inside <think>; DSML stays 6/6 exact)\n", a, b);
      } else {
        die("DSGB10_THINK_OEA=%s: expected K0,KP with 1 <= K0 < 6, 6 <= KP <= 24", e);
      }
    }
    return t;
  }();
  const bool use_think = think_exact && (think_wide_maxr == 0 || M <= think_wide_maxr);
  // a <think> row's own picks: DSGB10_FQ_THINK_K0 where <think> rows would route exactly, DSGB10_THINK_OEA elsewhere
  const int thk = use_think ? k0t : toea.k0;
  const int thp = use_think ? kp : toea.kp;
  const int32_t* st_ptr = (dsml_exact || use_think || thk > 0) ? state : nullptr;
  if (M > 32) {
    if (E == 384 && !race) {
      auto launch_384 = [&](auto wpc_tag) {
        constexpr int W = decltype(wpc_tag)::value;
        const dim3 grid((M + W - 1) / W);
        const dim3 blk(32 * W);
        if (adapt.first > 0)
          launch_pdl(k_oea_pass1_384<W, true>, grid, blk, 0, st, true, logits, bias, M, route_scale, k0, thk, sess, rows,
                     k0r, tok, pos, slot, st_ptr, max_units, adapt.first, adapt.second, bias_bos);
        else
          launch_pdl(k_oea_pass1_384<W, false>, grid, blk, 0, st, true, logits, bias, M, route_scale, k0, thk, sess, rows,
                     k0r, tok, pos, slot, st_ptr, max_units, adapt.first, adapt.second, bias_bos);
        launch_pdl(k_oea_pass2_384<W>, grid, blk, 0, st, true, logits, bias, M, idx, wts, route_scale, k0, kp, thk, thp,
                   sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think,
                   alpha, k0r, bias_bos);
      };
      if (M <= 96)
        launch_384(std::integral_constant<int, 1>{});
      else if (M <= 256)
        launch_384(std::integral_constant<int, 2>{});
      else
        launch_384(std::integral_constant<int, 4>{});
    } else {
      const dim3 grid((M + 3) / 4);
      k_oea_zero<<<1, 32, 0, st>>>();
      k_oea_pass1<<<grid, 128, 0, st>>>(logits, bias, E, M, route_scale, k0, thk, sess, rows, k0r, tok, pos, slot, st_ptr,
                                        max_units, adapt.first, adapt.second, bias_bos);
      launch_pdl(k_oea_pass2, grid, dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, thk, thp,
                 sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think,
                 alpha, k0r, race, bias_bos);
    }
    CUDA_CHECK(cudaGetLastError());
  } else {
    launch_pdl(k_router_topk_oea, dim3(1), dim3(512), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, thk,
               thp, sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think,
               alpha, k0r, adapt.first, adapt.second, bias_bos);
  }
}

// Wave 8A + Wave 1F + Wave 2: 1-read 320-thread RMSNorm for D=5120.
// Preloads static weight w before pdl_wait, streams dead x with L2::evict_first, software-pipelines next row
// across persistent CTAs when PIPE=true, 0-bit diff.
template <bool PIPE>
__global__ void __launch_bounds__(320) k_rmsnorm_5120(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, int M, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q,
                                                      uint8_t* __restrict__ qs) {
  __shared__ float ws[10];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4 w0 = *reinterpret_cast<const uint4*>(w + 8 * tid);
  const uint4 w1 = *reinterpret_cast<const uint4*>(w + 8 * (tid + 320));
  pdl_wait();
  pdl_launch_dependents();
  size_t row = blockIdx.x;
  if (row >= (size_t)M) return;
  auto acc8 = [](const uint4& v, float& ss) {
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
  };
  auto emit8 = [&](size_t r_idx, const uint4& v, const uint4& wv, int c, float r) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = pack_bf16x2(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r),
                         bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r));
    }
    if (yb) {
      *reinterpret_cast<uint4*>(yb + r_idx * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);
    }
    if (q) {
      float y[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        y[2 * j] = bf16_lo(p[j]);
        y[2 * j + 1] = bf16_hi(p[j]);
      }
      float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                         fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(q + r_idx * 5120 + 8 * c) = qv;
      if ((tid & 3) == 0 && qs) qs[r_idx * 160 + (c >> 2)] = (uint8_t)e;
    }
  };

  const uint64_t pol_ef = l2_policy_ef();
  uint4 v0 = ldg_ef128(x + row * 5120 + 8 * tid, pol_ef);
  uint4 v1 = ldg_ef128(x + row * 5120 + 8 * (tid + 320), pol_ef);
  for (;;) {
    float ss = 0.f;
    acc8(v0, ss);
    acc8(v1, ss);
    ss = warp_sum(ss);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
#pragma unroll
      for (int i = 0; i < 10; ++i) tot += ws[i];
      ws[0] = rsqrtf(tot * (1.0f / 5120.f) + eps);
    }
    __syncthreads();
    const float r = ws[0];
    if constexpr (PIPE) {
      const size_t next_row = row + gridDim.x;
      uint4 nv0, nv1;
      if (next_row < (size_t)M) {
        nv0 = ldg_ef128(x + next_row * 5120 + 8 * tid, pol_ef);
        nv1 = ldg_ef128(x + next_row * 5120 + 8 * (tid + 320), pol_ef);
      }
      emit8(row, v0, w0, tid, r);
      emit8(row, v1, w1, tid + 320, r);
      if (next_row >= (size_t)M) break;
      __syncthreads();  // Bug #12 invariant: all warps finished reading ws[0] before next iteration writes ws[warp]
      row = next_row;
      v0 = nv0;
      v1 = nv1;
    } else {
      emit8(row, v0, w0, tid, r);
      emit8(row, v1, w1, tid + 320, r);
      break;
    }
  }
}

// Wave 10B + Wave 1F: 1-read 160-thread RMSNorm for D=1280 with fused BF16 / FP8 / MXFP4 outputs.
// Preloads w before pdl_wait, persistent pipelining when PIPE=true, 0-bit diff.
template <bool PIPE>
__global__ void __launch_bounds__(160) k_rmsnorm_1280(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, int M, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q8,
                                                      uint8_t* __restrict__ s8, uint8_t* __restrict__ q4,
                                                      uint8_t* __restrict__ s4) {
  __shared__ float ws[5];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * tid);
  pdl_wait();
  pdl_launch_dependents();
  size_t row = blockIdx.x;
  if (row >= (size_t)M) return;
  uint4 v = *reinterpret_cast<const uint4*>(x + row * 1280 + 8 * tid);
  const uint32_t* wp = &wv.x;
  const int blk = tid >> 2, t = tid & 3;
  for (;;) {
    const uint32_t* vv = &v.x;
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (tid == 0) {
      float tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4];
      ws[0] = rsqrtf(tot * (1.0f / 1280.f) + eps);
    }
    __syncthreads();
    const float r = ws[0];
    size_t next_row = row + gridDim.x;
    uint4 nv;
    if constexpr (PIPE) {
      if (next_row < (size_t)M) nv = *reinterpret_cast<const uint4*>(x + next_row * 1280 + 8 * tid);
    }
    uint32_t p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = pack_bf16x2(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r),
                         bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r));
    }
    if (yb) *reinterpret_cast<uint4*>(yb + row * 1280 + 8 * tid) = make_uint4(p[0], p[1], p[2], p[3]);
    if (q8 || q4) {
      float y[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) y[2 * j] = bf16_lo(p[j]), y[2 * j + 1] = bf16_hi(p[j]);
      float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                         fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      if (q8) {
        const uint32_t e = act_scale_byte(amax);
        const float inv = __uint_as_float((254u - e) << 23);
        const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
        *reinterpret_cast<uint2*>(q8 + row * 1280 + 8 * tid) = qv;
        if (t == 0 && s8) s8[row * 40 + blk] = (uint8_t)e;
      }
      if (q4) {
        const uint32_t ex = act_scale_byte_fp4(amax);
        const float inv = __uint_as_float((254u - ex) << 23);
        const uint32_t w4 = e2m1x2_pack(y[0] * inv, y[1] * inv) | (e2m1x2_pack(y[2] * inv, y[3] * inv) << 8) |
                            (e2m1x2_pack(y[4] * inv, y[5] * inv) << 16) | (e2m1x2_pack(y[6] * inv, y[7] * inv) << 24);
        reinterpret_cast<uint32_t*>(q4 + row * 640 + blk * 16)[t] = w4;
        if (t == 0 && s4) s4[row * 40 + blk] = (uint8_t)ex;
      }
    }
    if constexpr (PIPE) {
      if (next_row >= (size_t)M) break;
      __syncthreads();
      row = next_row;
      v = nv;
    } else {
      break;
    }
  }
}

// Wave 1F + Wave 2: Fused RMSNorm(5120) + BF16 out + FP8 act_quant + exact ||x||_2 and ||x - x8||_2 row norms
// for Wide CERT=2 Cauchy-Schwarz bounds (bit-identical yb/q/qs to k_rmsnorm_5120, STACK: 0).
__global__ void __launch_bounds__(320) k_rmsnorm_5120_cert_fp8(const __nv_bfloat16* __restrict__ x,
                                                               const __nv_bfloat16* __restrict__ w, int M, float eps,
                                                               float bscale, __nv_bfloat16* __restrict__ yb,
                                                               uint8_t* __restrict__ q, uint8_t* __restrict__ qs,
                                                               float* __restrict__ xn, float* __restrict__ xd) {
  __shared__ float ws[10], wn[10], wd[10];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint4 w0 = *reinterpret_cast<const uint4*>(w + 8 * tid);
  const uint4 w1 = *reinterpret_cast<const uint4*>(w + 8 * (tid + 320));
  pdl_wait();
  const size_t row = blockIdx.x;
  if (row >= (size_t)M) return;

  const uint64_t pol_ef = l2_policy_ef();
  const uint4 v0 = ldg_ef128(x + row * 5120 + 8 * tid, pol_ef);
  const uint4 v1 = ldg_ef128(x + row * 5120 + 8 * (tid + 320), pol_ef);
  float ss = 0.f;
  auto acc8 = [&](const uint4& v) {
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
  };
  acc8(v0);
  acc8(v1);
  ss = warp_sum(ss);
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += ws[i];
    ws[0] = rsqrtf(tot * (1.0f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];

  float sn2 = 0.f, sd2 = 0.f;
  auto emit_and_norm = [&](const uint4& v, const uint4& wv, int c) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = pack_bf16x2(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r),
                         bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r));
      y[2 * j] = bf16_lo(p[j]);
      y[2 * j + 1] = bf16_hi(p[j]);
    }
    *reinterpret_cast<uint4*>(yb + row * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                       fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t e = act_scale_byte(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint32_t q0 = e4m3x4_hw(y[0], y[1], y[2], y[3], inv);
    const uint32_t q1 = e4m3x4_hw(y[4], y[5], y[6], y[7], inv);
    *reinterpret_cast<uint2*>(q + row * 5120 + 8 * c) = make_uint2(q0, q1);
    if ((tid & 3) == 0) qs[row * 160 + (c >> 2)] = (uint8_t)e;

    // Exact dequantization of e4m3 * 2^(e-127) to measure ||x - x8||_2 and ||x||_2
    const float sc = ue8m0_to_f32(e);
    const uint32_t qw[2] = {q0, q1};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = (uint16_t)(qw[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float a = y[2 * j], b = y[2 * j + 1];
      const float da = a - dq.x * sc, db = b - dq.y * sc;
      sn2 = fmaf(a, a, fmaf(b, b, sn2));
      sd2 = fmaf(da, da, fmaf(db, db, sd2));
    }
  };
  emit_and_norm(v0, w0, tid);
  emit_and_norm(v1, w1, tid + 320);

  sn2 = warp_sum(sn2);
  sd2 = warp_sum(sd2);
  if (lane == 0) wn[warp] = sn2, wd[warp] = sd2;
  __syncthreads();
  if (tid == 0) {
    float tn = 0.f, td = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tn += wn[i], td += wd[i];
    const float rn = sqrtf(tn) * 1.001f * bscale;
    const float rd = sqrtf(td) * 1.001f * bscale;
    xn[row] = isfinite(rn) ? nextafterf(rn, INFINITY) : INFINITY;
    xd[row] = isfinite(rd) ? nextafterf(rd, INFINITY) : INFINITY;
  }
}

void rmsnorm_5120_cert_fp8(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, float bscale,
                           __nv_bfloat16* yb, uint8_t* q, uint8_t* qs, float* xn, float* xd, cudaStream_t st) {
  launch_pdl(k_rmsnorm_5120_cert_fp8, dim3(M), dim3(320), 0, st, true, x, w, M, eps, bscale, yb, q, qs, xn, xd);
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  if (D == 5120 && threads == 0) {
    launch_pdl(k_rmsnorm_5120<false>, dim3(M), dim3(320), 0, st, true, x, w, M, eps, y, q, s);
    return;
  }
  if (D == 1280 && threads == 0) {
    launch_pdl(k_rmsnorm_1280<false>, dim3(M), dim3(160), 0, st, true, x, w, M, eps, y, q, s, (uint8_t*)nullptr, (uint8_t*)nullptr);
    return;
  }
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void rmsnorm_1280_mxf4(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, uint8_t* q4, uint8_t* s4,
                       uint8_t* q8, uint8_t* s8, cudaStream_t st) {
  launch_pdl(k_rmsnorm_1280<false>, dim3(M), dim3(160), 0, st, true, x, w, M, eps, (__nv_bfloat16*)nullptr, q8, s8, q4, s4);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st, const float* bias_bos, const int32_t* pos) {
  if (E > 512) die("router_topk: E=%d", E);
  if (E == 384) {
    const bool s4 = router_sort4_enabled();
    if (M <= 48)
      launch_pdl(s4 ? k_router_topk_384<1, true> : k_router_topk_384<1, false>, dim3(M), dim3(32), 0, st, true, logits,
                 bias, M, idx, wts, route_scale, bias_bos, pos);
    else if (M <= 256)
      launch_pdl(s4 ? k_router_topk_384<2, true> : k_router_topk_384<2, false>, dim3((M + 1) / 2), dim3(64), 0, st,
                 true, logits, bias, M, idx, wts, route_scale, bias_bos, pos);
    else
      launch_pdl(s4 ? k_router_topk_384<4, true> : k_router_topk_384<4, false>, dim3((M + 3) / 4), dim3(128), 0, st,
                 true, logits, bias, M, idx, wts, route_scale, bias_bos, pos);
    return;
  }
  launch_pdl(k_router_topk, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale,
             bias_bos, pos);
}

}  // namespace dsk
