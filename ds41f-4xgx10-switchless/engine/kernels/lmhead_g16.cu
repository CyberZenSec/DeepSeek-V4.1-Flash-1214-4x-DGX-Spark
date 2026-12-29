// Two-plane 4-bit group-16 certified LM head (lmhead_g16) for GB10 (sm_121a).
// Adapted from knapcio/ds41-fast (MIT License).
//
// Codec: 16 consecutive weights share one 8-bit scale s = (8 + (c&7)) * 2^((c>>3)-35)
// and store sign + 3-bit non-uniform level in {1, 3, 5, 7, 9, 11, 14, 18}.
// Both level and scale have <= 4 significant bits, so level * s is an exact BF16 number
// with 0 rounding error before mma.m16n8k16.
//
// Exact compatibility with dsgb10:
//   - Sampling noise: exact model::ops::mix64 + model::ops::gumbel_noise (FP32)
//   - CJK ban mask:   cjk_mask::is_banned(vocab0 + v)
//   - Exact target:   wk=8 split-K mma_bf16 matching gemv_bf16x_norm bit-for-bit
//                     (supports both kBF16X-coded and raw L2-tiled BF16 heads)
//   - CUDA graphs:    fixed addresses, fixed grids, zero host syncs in stage1 / finish
#include "kernels/lmhead_g16.h"

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include <math_constants.h>

#include "common/check.h"
#include "kernels/common.cuh"
#include "model/cjk_ban_mask.h"

namespace dsk {
namespace {

constexpr int kK          = kG16Hidden;       // 5120
constexpr int kGroup      = kG16Group;        // 16
constexpr int kGroups     = kG16Groups;       // 320
constexpr int kTileRows   = kG16TileRows;     // 8
constexpr int kSupers     = kG16Supers;       // 20
constexpr int kSuperBytes = kG16SuperBytes;   // 1152
constexpr int kTileBytes  = kG16TileBytes;    // 23040
constexpr int kRowBytes   = kG16RowBytes;     // 2880
constexpr int kBlocks     = kK / 32;          // 160
constexpr int kXRow       = kK / 8;           // 640 uint4 per BF16 row
constexpr int kSeeds      = kG16Seeds;        // 8
constexpr uint32_t kScaleBase = 0x2F80u;      // BF16 bits of 2^-32

// ---- exact model::ops::mix64 & gumbel_noise (ops.h:15-32) ------------------------------------------
__host__ __device__ __forceinline__ uint64_t g16_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}

__host__ __device__ __forceinline__ float g16_gumbel_noise(uint64_t h) {
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}

// ---- bit / rounding helpers ------------------------------------------------------------------------
__device__ __forceinline__ uint32_t f32_bits(float f) { return __float_as_uint(f); }
__device__ __forceinline__ float bits_f32(uint32_t u) { return __uint_as_float(u); }

__device__ __forceinline__ float f32_next_up(float x) {
  if (!isfinite(x)) return x;
  if (x == 0.0f) return 1.40129846e-45f;
  int32_t bits = __float_as_int(x);
  bits = (bits >= 0) ? (bits + 1) : (bits - 1);
  return __int_as_float(bits);
}

__device__ __forceinline__ float f32_next_down(float x) {
  if (!isfinite(x)) return x;
  if (x == 0.0f) return -1.40129846e-45f;
  int32_t bits = __float_as_int(x);
  bits = (bits > 0) ? (bits - 1) : (bits + 1);
  return __int_as_float(bits);
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
  if (f == 0.0f) f = 0.0f;  // canonicalize -0.0f
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t ord) {
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  return __uint_as_float(u);
}

// Ordered uint64 key for exact atomicMax tie-breaking: higher score wins, equal score -> lower gid.
// Sentinel {-INFINITY, INT_MAX}: f32_to_ordered_u32(-INFINITY) = 0x007FFFFF, ~(uint32_t)INT_MAX = 0x80000000.
constexpr uint64_t kG16WinSentinel = (uint64_t(0x007FFFFFu) << 32) | (~uint32_t(INT_MAX));

__device__ __forceinline__ uint64_t pack_win_key(float score, int gid) {
  return (static_cast<uint64_t>(f32_to_ordered_u32(score)) << 32) | (~static_cast<uint32_t>(gid));
}

__device__ __forceinline__ comm::ArgMax unpack_win_key(uint64_t key) {
  return comm::ArgMax{ordered_u32_to_f32(static_cast<uint32_t>(key >> 32)),
                      static_cast<int>(~static_cast<uint32_t>(key))};
}

__device__ __forceinline__ uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

// ---- 4-bit group-16 codec & layout (adapted from knapcio/ds41-fast) --------------------------------
__device__ __forceinline__ uint32_t scale_bf16x2(uint32_t code) {
  return code * 0x00100010u + (kScaleBase * 0x00010001u);
}

__device__ __forceinline__ float scale_f32(uint32_t code) {
  return bits_f32(((code << 4) + kScaleBase) << 16);
}

__device__ __forceinline__ float level_f32(uint32_t idx) {
  return static_cast<float>((idx < 6u) ? 2u * idx + 1u : (idx == 6u ? 14u : 18u));
}

__device__ __forceinline__ uint32_t nearest_level(float a) {
  return static_cast<uint32_t>(a > 2.0f) + static_cast<uint32_t>(a > 4.0f) +
         static_cast<uint32_t>(a > 6.0f) + static_cast<uint32_t>(a > 8.0f) +
         static_cast<uint32_t>(a > 10.0f) + static_cast<uint32_t>(a > 12.5f) +
         static_cast<uint32_t>(a > 16.0f);
}

__device__ __forceinline__ uint32_t pack_weight(int pair, int elem, uint32_t level, uint32_t negative) {
  return (level << (4 * (2 * pair + elem))) | (negative << (4 * pair + 3 + 16 * elem));
}

__device__ __forceinline__ void unpack_word(uint32_t w, uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3) {
  constexpr uint32_t lo0 = 0xE0A04080u, lo1 = 0x90603010u;
  constexpr uint32_t hi0 = 0x4040403Fu, hi1 = 0x41414141u;
  const uint32_t c = w & 0x77777777u, d = c >> 16;
  const uint32_t l0 = prmt32(lo0, lo1, c), h0 = prmt32(hi0, hi1, c);
  const uint32_t l1 = prmt32(lo0, lo1, d), h1 = prmt32(hi0, hi1, d);
  p0 = prmt32(l0, h0, 0x5140u) | ((w << 12) & 0x80008000u);
  p1 = prmt32(l0, h0, 0x7362u) | ((w << 8) & 0x80008000u);
  p2 = prmt32(l1, h1, 0x5140u) | ((w << 4) & 0x80008000u);
  p3 = prmt32(l1, h1, 0x7362u) | (w & 0x80008000u);
}

__device__ __forceinline__ int tile_scale_offset(int c, int s) { return s * kSuperBytes + c * 16; }
__device__ __forceinline__ int tile_nibble_offset(int c, int s, int j, int t) {
  return s * kSuperBytes + 128 + j * 512 + (c * 4 + t) * 16;
}
__device__ __forceinline__ int row_scale_offset(int s) { return s * 16; }
__device__ __forceinline__ int row_nibble_offset(int s, int j, int t) {
  return kGroups + (2 * s + j) * 64 + t * 16;
}

__device__ __forceinline__ int xfrag_index(int words, int m, int step, int half, int t) {
  return (step * 32 + (m & 7) * 4 + t) * words + half * (words / 2) + (m >> 3);
}

struct BlockCode {
  uint32_t words[4];
  uint8_t scale[2];
};

__device__ __forceinline__ uint32_t encode_group(const float* w, float* residual, uint32_t* level, uint32_t* negative) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kGroup; ++i) amax = fmaxf(amax, fabsf(w[i]));
  const uint32_t need = f32_bits(amax * (1.0f / 18.0f));
  int top = static_cast<int>(need >> 20) - static_cast<int>(kScaleBase >> 4) + ((need & 0xFFFFFu) != 0u ? 1 : 0);
  top = top < 0 ? 0 : (top > 255 ? 255 : top);
  uint32_t best = static_cast<uint32_t>(top);
  float best_err = CUDART_INF_F;
  for (int code = top; code >= 0 && code >= top - 8; --code) {
    const float s = scale_f32(static_cast<uint32_t>(code)), inv = 1.0f / s;
    float err = 0.0f;
#pragma unroll
    for (int i = 0; i < kGroup; ++i) {
      const float a = fabsf(w[i]);
      const float d = a * inv - level_f32(nearest_level(a * inv));
      err += d * d;
    }
    err *= s * s;
    if (err < best_err) {
      best_err = err;
      best = static_cast<uint32_t>(code);
    }
  }
  const float s = scale_f32(best), inv = 1.0f / s;
#pragma unroll
  for (int i = 0; i < kGroup; ++i) {
    level[i] = nearest_level(fabsf(w[i]) * inv);
    negative[i] = w[i] < 0.0f ? 1u : 0u;
    const float q = level_f32(level[i]) * s;
    residual[i] = w[i] - (negative[i] ? -q : q);
  }
  return best;
}

__device__ __forceinline__ BlockCode encode_block(const float* w, float* residual) {
  BlockCode out{};
  for (int g = 0; g < 2; ++g) {
    uint32_t level[kGroup], negative[kGroup];
    out.scale[g] = static_cast<uint8_t>(encode_group(w + g * kGroup, residual + g * kGroup, level, negative));
    for (int i = 0; i < kGroup; ++i) {
      const int half = i >> 3, t = (i >> 1) & 3;
      out.words[t] |= pack_weight(2 * g + half, i & 1, level[i], negative[i]);
    }
  }
  return out;
}

// Higham certification bounds (K = 5120, gamma_5120 = 3.0527e-4):
//   stage 1: |r1| + gamma*(|w| + |A1|)        <= 1.001*|r1| + 6.5e-4*|w|
//   stage 2: |r2| + gamma*(|w| + |A1| + |A2|) <= 1.001*|r2| + 6.5e-4*(|w| + |r1|)
__device__ __forceinline__ float row_bound1(double w_norm, double r1_norm) {
  return f32_next_up(__double2float_ru(1.001 * r1_norm + 6.5e-4 * w_norm + 1e-35));
}
__device__ __forceinline__ float row_bound2(double w_norm, double r1_norm, double r2_norm) {
  return f32_next_up(__double2float_ru(1.001 * r2_norm + 6.5e-4 * (w_norm + r1_norm) + 1e-35));
}

// ---- kBF16X exact decode helpers (matching gemv16.cu bit-for-bit) ----------------------------------
__host__ __device__ constexpr size_t g16_bf16x_raw_off(size_t T) { return (T * 388 + 255) & ~(size_t)255; }

template <uint32_t M>
__device__ __forceinline__ uint32_t g16_mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}

__device__ __forceinline__ uint4 g16_bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | g16_mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | g16_mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | g16_mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | g16_mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}

__device__ __forceinline__ uint4 g16_ldg_bf16x(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e,
                                               uint64_t pol) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%5], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%6], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %2, [%7], %8;\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e), "l"(pol));
  return v;
}

// ---- per-row sampling helper -----------------------------------------------------------------------
struct RowCfg {
  uint64_t base;
  float invT;
  float xn;
  uint32_t flags;
  int32_t force_id;
  bool use_gum;
  bool no_cjk;
  bool fallback_all;

  __device__ __forceinline__ RowCfg(const LmHeadG16Row* rows_d, const float* x_norms, int m) {
    xn = x_norms[m];
    if (rows_d) {
      const LmHeadG16Row r = rows_d[m];
      base = r.gumbel_base;
      invT = r.invT;
      flags = r.flags;
      force_id = r.force_vocab_id;
    } else {
      base = 0ull;
      invT = 1.0f;
      flags = 0u;
      force_id = -1;
    }
    use_gum = ((flags & kG16FlagGumbel) != 0u) && isfinite(invT) && (invT > 0.0f);
    no_cjk = (flags & kG16FlagNoCjk) != 0u;
    fallback_all = (flags & kG16FlagFallbackAll) != 0u;
  }

  __device__ __forceinline__ void score_ub_mid(float y, float bound, int gid, float& ub_out, float& mid_out) const {
    if (!isfinite(y)) {
      ub_out = CUDART_INF_F;
      mid_out = -CUDART_INF_F;
      return;
    }
    const float err = __fmul_ru(bound, xn);
    const float y_hi = __fadd_ru(y, err);
    if (!isfinite(err) || err >= 2.0e35f || !isfinite(y_hi)) {
      ub_out = CUDART_INF_F;
      mid_out = -CUDART_INF_F;
      return;
    }
    if (!use_gum) {
      ub_out = y_hi;
      mid_out = y;
      return;
    }
    const float gn = g16_gumbel_noise(g16_mix64(base + (uint64_t)(uint32_t)gid * 0xD1B54A32D192ED03ull));
    const float t_hi = __fmul_ru(y_hi, invT);
    const float ub_raw = __fadd_ru(t_hi, gn);
    ub_out = isfinite(ub_raw) ? f32_next_up(ub_raw) : CUDART_INF_F;
    mid_out = y * invT + gn;
  }

  __device__ __forceinline__ float exact_score(float y, int gid) const {
    if (!isfinite(y)) return -CUDART_INF_F;
    if (!use_gum) return y;
    const float gn = g16_gumbel_noise(g16_mix64(base + (uint64_t)(uint32_t)gid * 0xD1B54A32D192ED03ull));
    return y * invT + gn;
  }
};

// ---- GPU encoder kernel ----------------------------------------------------------------------------
// One CTA per vocab row v in [0, N), 160 threads (one per 32-column block b in [0, 159]).
// Reads either L2-tiled BF16 [N/8][K/32][8][64 B] (matching dspark::head_fp8) or row-major BF16 [N][K].
template <bool L2_TILED>
__global__ void __launch_bounds__(kBlocks) k_g16_build(
    const uint8_t* __restrict__ head_raw, uint8_t* __restrict__ coarse, uint8_t* __restrict__ residual,
    float* __restrict__ bound1, float* __restrict__ bound2) {
  __shared__ double sm[kBlocks][3];
  const int v = blockIdx.x, b = threadIdx.x;
  const int s = b >> 3, j = (b >> 2) & 1, word = b & 3, c = v & 7;

  const uint8_t* src = L2_TILED ? (head_raw + ((size_t)(v >> 3) * kBlocks + b) * 512 + (v & 7) * 64)
                                : (head_raw + ((size_t)v * kK + b * 32) * 2);
  float w[32], r1[32], r2[32];
  const uint4* src4 = reinterpret_cast<const uint4*>(src);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint4 u = src4[q];
    w[8 * q + 0] = bf16_lo(u.x);
    w[8 * q + 1] = bf16_hi(u.x);
    w[8 * q + 2] = bf16_lo(u.y);
    w[8 * q + 3] = bf16_hi(u.y);
    w[8 * q + 4] = bf16_lo(u.z);
    w[8 * q + 5] = bf16_hi(u.z);
    w[8 * q + 6] = bf16_lo(u.w);
    w[8 * q + 7] = bf16_hi(u.w);
  }

  const BlockCode c1 = encode_block(w, r1);
  const BlockCode c2 = encode_block(r1, r2);

  uint8_t* tile = coarse + static_cast<size_t>(v >> 3) * kTileBytes;
  uint8_t* row  = residual + static_cast<size_t>(v) * kRowBytes;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    reinterpret_cast<uint32_t*>(tile + tile_nibble_offset(c, s, j, t))[word] = c1.words[t];
    reinterpret_cast<uint32_t*>(row + row_nibble_offset(s, j, t))[word] = c2.words[t];
  }
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    tile[tile_scale_offset(c, s) + (b & 7) * 2 + g] = c1.scale[g];
    row[row_scale_offset(s) + (b & 7) * 2 + g] = c2.scale[g];
  }

  double sum[3] = {0.0, 0.0, 0.0};
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    sum[0] += static_cast<double>(w[i]) * w[i];
    sum[1] += static_cast<double>(r1[i]) * r1[i];
    sum[2] += static_cast<double>(r2[i]) * r2[i];
  }
  sm[b][0] = sum[0];
  sm[b][1] = sum[1];
  sm[b][2] = sum[2];
  __syncthreads();
  if (b == 0) {
    for (int k = 1; k < kBlocks; ++k) {
      sum[0] += sm[k][0];
      sum[1] += sm[k][1];
      sum[2] += sm[k][2];
    }
    const double wn = sqrt(sum[0]), n1 = sqrt(sum[1]), n2 = sqrt(sum[2]);
    const bool ok = isfinite(wn) && isfinite(n1) && isfinite(n2);
    bound1[v] = ok ? row_bound1(wn, n1) : CUDART_INF_F;
    bound2[v] = ok ? row_bound2(wn, n1, n2) : CUDART_INF_F;
  }
}

// ---- x_norm + n_surv init kernel -------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_g16_xnorm_init(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ x_norms, int32_t* __restrict__ n_surv,
    int R, float bscale) {
  __shared__ double sm[8];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_wait();
  if (m == 0 && tid < 4) n_surv[tid] = 0;
  double ss = 0.0;
  if (m < R) {
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * kK);
    for (int i = tid; i < kXRow; i += 256) {
      const uint4 v = __ldg(xr + i);
      const float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x);
      const float f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
      const float f4 = bf16_lo(v.z), f5 = bf16_hi(v.z);
      const float f6 = bf16_lo(v.w), f7 = bf16_hi(v.w);
      ss += (double)f0 * f0 + (double)f1 * f1 + (double)f2 * f2 + (double)f3 * f3 +
            (double)f4 * f4 + (double)f5 * f5 + (double)f6 * f6 + (double)f7 * f7;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (tid == 0 && m < R) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm[w];
    const double xn_d = sqrt(tot) * 1.000001 * (double)bscale;
    x_norms[m] = isfinite(xn_d) ? f32_next_up(__double2float_ru(xn_d)) : CUDART_INF_F;
  }
  pdl_launch_dependents();
}

// ---- 4-bit tensor-core scan engine (adapted from knapcio/ds41-fast) --------------------------------
template <int MT> inline constexpr int kTiles     = MT <= 16 ? 1 : MT / 16;
template <int MT> inline constexpr int kFragWords = MT == 8 ? 2 : 4;
template <int MT> inline constexpr int kXParts    = MT == 8 ? 1 : MT == 16 ? 2 : MT == 32 ? 5 : 10;
template <int MT> inline constexpr size_t kXSmem  = static_cast<size_t>(kK) * 2 * MT / kXParts<MT>;

struct Chunk { uint4 scale, nib[2]; };

struct CoarsePlane {
  const uint8_t* plane;
  const uint8_t* base = nullptr;
  __device__ __forceinline__ void open(int group, int) { base = plane + static_cast<size_t>(group) * kTileBytes; }
  __device__ __forceinline__ void load(Chunk& q, int s, int c, int t, uint64_t pol) const {
    q.scale  = ldg_ef128(base + tile_scale_offset(c, s), pol);
    q.nib[0] = ldg_ef128(base + tile_nibble_offset(c, s, 0, t), pol);
    q.nib[1] = ldg_ef128(base + tile_nibble_offset(c, s, 1, t), pol);
  }
};

struct ResidualPlane {
  const uint8_t* plane;
  const int32_t* ids;
  int n;
  const uint8_t* base = nullptr;
  __device__ __forceinline__ void open(int group, int c) {
    base = plane + static_cast<size_t>(ids[min(group * 8 + c, n - 1)]) * kRowBytes;
  }
  __device__ __forceinline__ void load(Chunk& q, int s, int, int t, uint64_t pol) const {
    q.scale  = ldg_ef128(base + row_scale_offset(s), pol);
    q.nib[0] = ldg_ef128(base + row_nibble_offset(s, 0, t), pol);
    q.nib[1] = ldg_ef128(base + row_nibble_offset(s, 1, t), pol);
  }
};

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a),
                                   *reinterpret_cast<const __nv_bfloat162*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

template <int MT>
__device__ __forceinline__ void mma_chunk(const Chunk& q, const uint32_t* xf, float (&d)[kTiles<MT>][4]) {
  constexpr int WORDS = kFragWords<MT>, TILES = kTiles<MT>;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint4 n = q.nib[w >> 2];
    const uint32_t word = (w & 3) == 0 ? n.x : (w & 3) == 1 ? n.y : (w & 3) == 2 ? n.z : n.w;
    const uint32_t sc = (w >> 1) == 0 ? q.scale.x : (w >> 1) == 1 ? q.scale.y : (w >> 1) == 2 ? q.scale.z : q.scale.w;
    uint32_t p[4];
    unpack_word(word, p[0], p[1], p[2], p[3]);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int step = 2 * w + e;
      const uint32_t s = scale_bf16x2((sc >> (8 * (step & 3))) & 0xFFu);
      const uint32_t b0 = mul_bf16x2(p[2 * e], s);
      const uint32_t b1 = mul_bf16x2(p[2 * e + 1], s);
#pragma unroll
      for (int j = 0; j < TILES; ++j) {
        const uint32_t* xp = xf + (step * TILES + j) * 32 * WORDS;
        if constexpr (WORDS == 2) {
          const uint2 a = *reinterpret_cast<const uint2*>(xp);
          mma_bf16(d[j], a.x, 0u, a.y, 0u, b0, b1);
        } else {
          const uint4 a = *reinterpret_cast<const uint4*>(xp);
          mma_bf16(d[j], a.x, a.y, a.z, a.w, b0, b1);
        }
      }
    }
  }
}

template <int MT, int DEPTH, bool WAIT, class Plane, class Emit>
__device__ __forceinline__ void scan_groups(Plane plane, const uint4* X, int M, int groups, Emit emit) {
  constexpr int WORDS = kFragWords<MT>, TILES = kTiles<MT>, PARTS = kXParts<MT>, CHUNKS = kSupers / PARTS;
  static_assert(kSupers % PARTS == 0 && CHUNKS % DEPTH == 0);
  extern __shared__ __align__(16) uint32_t xf[];
  const int tid = threadIdx.x, lane = tid & 31, c = lane >> 2, t = lane & 3, threads = blockDim.x;
  const int stride = (threads >> 5) * gridDim.x;
  const uint64_t pol = l2_policy_ef();

  int group = (tid >> 5) * gridDim.x + blockIdx.x;
  int next = group, next_s = 0;
  Chunk q[DEPTH];
  if (next < groups) plane.open(next, c);
  auto fetch = [&](Chunk& slot) {
    if (next < groups) plane.load(slot, next_s, c, t, pol);
    if (++next_s == kSupers) {
      next_s = 0;
      next += stride;
      if (next < groups) plane.open(next, c);
    }
  };
#pragma unroll
  for (int i = 0; i < DEPTH; ++i) fetch(q[i]);
  if constexpr (WAIT) pdl_wait();

  auto load_x = [&](int part) {
    constexpr int PER_ROW = kXRow / PARTS;
    const int n = M * PER_ROW;
    for (int i = tid; i < n; i += 4 * threads) {
      uint4 v[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int j = i + b * threads;
        if (j < n) v[b] = __ldg(X + (j / PER_ROW) * kXRow + part * PER_ROW + j % PER_ROW);
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const int j = i + b * threads;
        if (j >= n) break;
        const int m = j / PER_ROW, k = j % PER_ROW;
        uint32_t* dst = xf + (TILES == 1 ? xfrag_index(WORDS, m, k >> 1, k & 1, 0)
                                         : xfrag_index(WORDS, m & 15, (k >> 1) * TILES + (m >> 4), k & 1, 0));
        dst[0] = v[b].x;
        dst[WORDS] = v[b].y;
        dst[2 * WORDS] = v[b].z;
        dst[3 * WORDS] = v[b].w;
      }
    }
  };
  load_x(0);
  __syncthreads();

  const int rounds = (groups + stride - 1) / stride;
  for (int r = 0; r < rounds; ++r, group += stride) {
    const bool active = group < groups;
    if constexpr (PARTS == 1) {
      if (!active) break;
    } else {
      if (r * stride + static_cast<int>(blockIdx.x) >= groups) break;
    }
    float d[TILES][4] = {};
    for (int part = 0; part < PARTS; ++part) {
      if constexpr (PARTS > 1) {
        if (r + part > 0) {
          __syncthreads();
          load_x(part);
          __syncthreads();
        }
      }
      if (!active) continue;
      for (int s = 0; s < CHUNKS; s += DEPTH) {
#pragma unroll
        for (int i = 0; i < DEPTH; ++i) {
          mma_chunk<MT>(q[i], xf + ((s + i) * 16 * TILES * 32 + lane) * WORDS, d);
          fetch(q[i]);
        }
      }
    }
    if (active) emit(group, d);
  }
}

// ---- Stage 1 coarse scan kernel --------------------------------------------------------------------
template <int MT, int WARPS, int DEPTH>
__global__ __launch_bounds__(WARPS * 32, 1) void k_g16_stage1(
    const uint4* __restrict__ X, const uint8_t* __restrict__ coarse, const float* __restrict__ bound1,
    const LmHeadG16Row* __restrict__ rows_d, const float* __restrict__ x_norms, int vocab0,
    float* __restrict__ y1, float* __restrict__ ub1, uint64_t* __restrict__ cand_warp, int R, int N) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  uint64_t best[MT / 8] = {};
  scan_groups<MT, DEPTH, true>(CoarsePlane{coarse}, X, R, N / kTileRows,
                               [&](int tile, const float (&d)[kTiles<MT>][4]) {
    const int p = tile * kTileRows + 2 * t;
#pragma unroll
    for (int h = 0; h < MT / 8; ++h) {
      const int m = g + 8 * h;
      if (m >= R) continue;
      const RowCfg rc(rows_d, x_norms, m);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int v = p + e;
        const int gid = vocab0 + v;
        const float y = d[h >> 1][2 * (h & 1) + e];
        y1[(size_t)m * N + v] = y;
        if (rc.no_cjk && cjk_mask::is_banned(gid)) {
          ub1[(size_t)m * N + v] = -CUDART_INF_F;
          continue;
        }
        float ub, mid;
        rc.score_ub_mid(y, bound1[v], gid, ub, mid);
        ub1[(size_t)m * N + v] = ub;
        if (isfinite(mid)) {
          const uint64_t key = ((uint64_t)f32_to_ordered_u32(mid) << 32) | (~(uint32_t)v);
          if (key > best[h]) best[h] = key;
        }
      }
    }
  });
  const int warp_id = (threadIdx.x >> 5) * gridDim.x + blockIdx.x;
  const int warps_total = WARPS * gridDim.x;
#pragma unroll
  for (int h = 0; h < MT / 8; ++h) {
    best[h] = max(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 1));
    best[h] = max(best[h], __shfl_xor_sync(0xFFFFFFFFu, best[h], 2));
    if (t == 0 && g + 8 * h < R) cand_warp[(size_t)(g + 8 * h) * warps_total + warp_id] = best[h];
  }
  pdl_launch_dependents();
}

// ---- Exact wk=8 BF16 dot-product helper (bit-identical to gemv_bf16x_norm / gemv_bf16) -------------
// 8 warps split K (P = 160 chunks of 32 -> 20 chunks/warp).
// Lane (g, t) owns column g (vocab row sm_id[g]) and K-offset 8*t within each 32-col chunk.
// Supports both kBF16X-coded head and raw L2-tiled BF16 head.
template <int TILES, bool HAVE_HI, bool CODED>
__device__ __forceinline__ void exact_wk8_rows(
    const __nv_bfloat16* __restrict__ X, int M, const uint8_t* __restrict__ head, int N,
    const int32_t sm_id[8], uint64_t any_mask, float (*sm_red)[8]) {
  constexpr int P = kK / 32;  // 160
  const size_t T = static_cast<size_t>(N / 8) * P;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int p0 = (P * warp) / 8, p1 = (P * (warp + 1)) / 8;
  const uint64_t pol_ef = l2_policy_ef();

  const int v = sm_id[g];
  const bool v_ok = (v >= 0);
  const int tile = v_ok ? (v >> 3) : 0;
  const int wlane = v_ok ? ((v & 7) * 4 + t) : 0;

  const uint8_t* w_base = nullptr;
  const uint8_t* s_base = nullptr;
  const uint32_t* h_base = nullptr;
  const uint8_t* raw_base = nullptr;
  if constexpr (CODED) {
    w_base = head + static_cast<size_t>(tile) * P * 256 + 8 * wlane;
    s_base = head + T * 256 + static_cast<size_t>(tile) * P * 128 + 4 * wlane;
    h_base = reinterpret_cast<const uint32_t*>(head + T * 384) + static_cast<size_t>(tile) * P;
    raw_base = head + g16_bf16x_raw_off(T) + 16 * wlane;
  } else {
    w_base = head + static_cast<size_t>(tile) * P * 512 + 16 * wlane;
  }

  float c[TILES][4];
#pragma unroll
  for (int q = 0; q < TILES; ++q) c[q][0] = c[q][1] = c[q][2] = c[q][3] = 0.0f;

  for (int p = p0; p < p1; ++p) {
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    if (v_ok) {
      if constexpr (CODED) {
        const uint32_t h = __ldg(h_base + p);
        wv = g16_ldg_bf16x(h, raw_base + static_cast<size_t>(h & 0x7FFFFFFFu) * 512,
                           w_base + static_cast<size_t>(p) * 256,
                           s_base + static_cast<size_t>(p) * 128, pol_ef);
        if ((int)h >= 0) wv = g16_bf16x_dec(wv.x, wv.y, wv.z, h);
      } else {
        wv = ldg_ef128(w_base + static_cast<size_t>(p) * 512, pol_ef);
      }
    }
#pragma unroll
    for (int q = 0; q < TILES; ++q) {
      if (((any_mask >> (16 * q)) & 0xFFFFull) == 0ull) continue;
      const int m0 = 16 * q + g;
      const int m1 = m0 + 8;
      const uint4 a0 = (m0 < M)
                           ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m0) * kK + p * 32 + 8 * t))
                           : make_uint4(0u, 0u, 0u, 0u);
      const uint4 a1 = (HAVE_HI && m1 < M)
                           ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m1) * kK + p * 32 + 8 * t))
                           : make_uint4(0u, 0u, 0u, 0u);
      mma_bf16(c[q], a0.x, a1.x, a0.y, a1.y, wv.x, wv.y);
      mma_bf16(c[q], a0.z, a1.z, a0.w, a1.w, wv.z, wv.w);
    }
  }

  // Write partial sums to sm_red[(warp * stride_m + m)][col]
  constexpr int kStrideM = HAVE_HI ? (16 * TILES) : 8;
  const int woff = warp * kStrideM;
#pragma unroll
  for (int q = 0; q < TILES; ++q) {
    if (((any_mask >> (16 * q)) & 0xFFFFull) == 0ull) continue;
    const int m0 = 16 * q + g;
    if (m0 < M) {
      sm_red[woff + m0][2 * t] = c[q][0];
      sm_red[woff + m0][2 * t + 1] = c[q][1];
    }
    if constexpr (HAVE_HI) {
      const int m1 = m0 + 8;
      if (m1 < M) {
        sm_red[woff + m1][2 * t] = c[q][2];
        sm_red[woff + m1][2 * t + 1] = c[q][3];
      }
    }
  }
}

// ---- Exact seed kernel (top-8 candidates -> tight lower bound comm::ArgMax) ------------------------
template <bool CODED>
__global__ __launch_bounds__(256) void k_g16_seed(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ head, int N, int R, int vocab0,
    const LmHeadG16Row* __restrict__ rows_d, const float* __restrict__ x_norms,
    const uint64_t* __restrict__ cand_warp, int n_cand, comm::ArgMax* __restrict__ cand_out, float eps_slack) {
  __shared__ uint64_t sm_best[8];
  __shared__ uint64_t sm_prev;
  __shared__ int32_t sm_id[8];
  __shared__ float sm_red[8 * 8][8];  // only sm_red[warp * 8 + 0][0..7] used (2 KB)
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  pdl_wait();
  if (m >= R) {
    if (tid == 0) cand_out[m] = comm::ArgMax{-CUDART_INF_F, INT_MAX};
    pdl_launch_dependents();
    return;
  }

  const RowCfg rc(rows_d, x_norms, m);
  if (rc.fallback_all) {
    if (tid == 0) cand_out[m] = comm::ArgMax{-CUDART_INF_F, INT_MAX};
    pdl_launch_dependents();
    return;
  }

  // Pick top-8 distinct candidates by descending packed uint64 key (mid desc, v asc)
  uint64_t prev = ~0ull;
  for (int i = 0; i < kSeeds; ++i) {
    uint64_t best = 0ull;
    for (int j = tid; j < n_cand; j += 256) {
      const uint64_t k = cand_warp[(size_t)m * n_cand + j];
      if (k != 0ull && k < prev && k > best) best = k;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xFFFFFFFFu, best, o));
    if (lane == 0) sm_best[warp] = best;
    __syncthreads();
    if (tid == 0) {
      uint64_t b = 0ull;
#pragma unroll
      for (int w = 0; w < 8; ++w) b = max(b, sm_best[w]);
      sm_id[i] = (b != 0ull) ? static_cast<int32_t>(~(uint32_t)b) : -1;
      sm_prev = b;
    }
    __syncthreads();
    prev = sm_prev;
  }

  exact_wk8_rows<1, false, CODED>(X + static_cast<size_t>(m) * kK, 1, head, N, sm_id, 1ull, sm_red);
  __syncthreads();

  if (tid == 0) {
    float best_s = -CUDART_INF_F;
    int best_gid = INT_MAX;
    for (int i = 0; i < kSeeds; ++i) {
      const int id = sm_id[i];
      if (id < 0) continue;
      const int gid = vocab0 + id;
      if (rc.no_cjk && cjk_mask::is_banned(gid)) continue;
      float val = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) val += sm_red[j * 8 + 0][i];
      if (!isfinite(val)) continue;
      const float sc = rc.exact_score(val, gid);
      if (sc > best_s || (sc == best_s && gid < best_gid)) {
        best_s = sc;
        best_gid = gid;
      }
    }
    float thresh = -CUDART_INF_F;
    if (isfinite(best_s)) {
      if (eps_slack > 0.0f) {
        const float sl = rc.use_gum ? fmaxf(eps_slack, eps_slack * rc.invT) : eps_slack;
        thresh = __fsub_rd(best_s, sl);
      } else {
        thresh = f32_next_down(best_s);
      }
    }
    cand_out[m] = comm::ArgMax{thresh, best_gid};
  }
  pdl_launch_dependents();
}

// ---- Filter 1 kernel (compacts stage-1 survivors, clears logits to -inf, optionally clears mask) ---
__global__ void __launch_bounds__(256) k_g16_filter1(
    const float* __restrict__ ub1, const comm::ArgMax* __restrict__ gcand,
    const LmHeadG16Row* __restrict__ rows_d, const float* __restrict__ x_norms,
    int R, int N, int vocab0,
    int32_t* __restrict__ ids1, uint64_t* __restrict__ masks1, int32_t* __restrict__ n_surv,
    float* __restrict__ logits, uint8_t* __restrict__ mask_out, int cta_rows) {
  __shared__ float s_thresh[kG16MaxRows];
  __shared__ uint8_t s_all[kG16MaxRows];
  __shared__ uint8_t s_nocjk[kG16MaxRows];
  __shared__ int32_t s_force[kG16MaxRows];
  __shared__ uint32_t s_any_nocjk;

  const int tid = threadIdx.x, lane = tid & 31, v = blockIdx.x * 256 + tid;
  pdl_wait();

  if (blockIdx.x == 0 && mask_out && cta_rows > 0) {
    const int n_ctas = N / cta_rows;
    for (int i = tid; i < n_ctas; i += 256) mask_out[i] = 0;
  }

  if (tid == 0) s_any_nocjk = 0u;
  __syncthreads();
  if (tid < R) {
    const float T = gcand[tid].v;
    const float xn = x_norms[tid];
    const uint32_t fl = rows_d ? rows_d[tid].flags : 0u;
    s_thresh[tid] = T;
    s_all[tid] = (((fl & kG16FlagFallbackAll) != 0u) || !(fabsf(T) < CUDART_INF_F) || !(xn < CUDART_INF_F)) ? 1 : 0;
    const uint8_t nc = (fl & kG16FlagNoCjk) != 0u ? 1 : 0;
    s_nocjk[tid] = nc;
    if (nc) atomicOr(&s_any_nocjk, 1u);
    s_force[tid] = rows_d ? rows_d[tid].force_vocab_id : -1;
  }
  __syncthreads();

  uint64_t mask = 0ull;
  if (v < N) {
    const bool banned = (s_any_nocjk != 0u) && cjk_mask::is_banned(vocab0 + v);
    for (int m = 0; m < R; ++m) {
      if (logits) logits[(size_t)m * N + v] = -CUDART_INF_F;
      if (s_nocjk[m] && banned) continue;
      if (s_all[m] || v == s_force[m] || !(ub1[(size_t)m * N + v] < s_thresh[m])) mask |= (1ull << m);
    }
  }
  const unsigned active = __ballot_sync(0xFFFFFFFFu, mask != 0ull);
  if (active != 0u) {
    const int first = __ffs(static_cast<int>(active)) - 1;
    int slot = (lane == first) ? atomicAdd(n_surv, __popc(active)) : 0;
    slot = __shfl_sync(0xFFFFFFFFu, slot, first) + __popc(active & ((1u << lane) - 1u));
    if (mask != 0ull) {
      ids1[slot] = v;
      masks1[slot] = mask;
    }
  }
  pdl_launch_dependents();
}

// ---- Stage 2 residual scan kernel ------------------------------------------------------------------
template <int MT>
struct KeepRows {
  uint64_t rows[2] = {};
  __device__ __forceinline__ void add(int m, int e) { rows[e] |= (1ull << m); }
  __device__ __forceinline__ void merge(int off) {
    rows[0] |= __shfl_xor_sync(0xFFFFFFFFu, rows[0], off);
    rows[1] |= __shfl_xor_sync(0xFFFFFFFFu, rows[1], off);
  }
  __device__ __forceinline__ uint64_t get(int e) const { return rows[e]; }
};

struct KeepRows16 {
  uint32_t rows = 0u;
  __device__ __forceinline__ void add(int m, int e) { rows |= (1u << (m + 16 * e)); }
  __device__ __forceinline__ void merge(int off) { rows |= __shfl_xor_sync(0xFFFFFFFFu, rows, off); }
  __device__ __forceinline__ uint64_t get(int e) const { return static_cast<uint64_t>((rows >> (16 * e)) & 0xFFFFu); }
};
template <> struct KeepRows<8> : KeepRows16 {};
template <> struct KeepRows<16> : KeepRows16 {};

template <int MT>
__global__ __launch_bounds__(512, 1) void k_g16_stage2(
    const uint4* __restrict__ X, const uint8_t* __restrict__ residual, const float* __restrict__ bound2,
    const LmHeadG16Row* __restrict__ rows_d, const float* __restrict__ x_norms, int vocab0,
    const float* __restrict__ y1, const comm::ArgMax* __restrict__ gcand,
    const int32_t* __restrict__ ids1, const uint64_t* __restrict__ masks1, int32_t* __restrict__ n_surv,
    int32_t* __restrict__ ids2, uint64_t* __restrict__ masks2,
    uint8_t* __restrict__ mask_out, int cta_rows, float* __restrict__ y2_out, int R, int N) {
  pdl_wait();
  const int n = n_surv[0];
  if (n == 0) {
    pdl_launch_dependents();
    return;
  }
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  scan_groups<MT, 2, false>(ResidualPlane{residual, ids1, n}, X, R, (n + 7) / 8,
                            [&](int group, const float (&d)[kTiles<MT>][4]) {
    KeepRows<MT> keep;
#pragma unroll
    for (int h = 0; h < MT / 8; ++h) {
      const int m = g + 8 * h;
      if (m >= R) continue;
      const RowCfg rc(rows_d, x_norms, m);
      const float T = gcand[m].v;
      const bool all_m = rc.fallback_all || !(fabsf(T) < CUDART_INF_F) || !(rc.xn < CUDART_INF_F);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int i = group * 8 + 2 * t + e;
        if (i >= n || ((masks1[i] >> m) & 1ull) == 0ull) continue;
        const int v = ids1[i];
        const float y = y1[(size_t)m * N + v] + d[h >> 1][2 * (h & 1) + e];
        if (y2_out) y2_out[(size_t)m * N + v] = y;
        float ub, mid;
        rc.score_ub_mid(y, bound2[v], vocab0 + v, ub, mid);
        if (all_m || v == rc.force_id || !(ub < T)) keep.add(m, e);
      }
    }
#pragma unroll
    for (int off = 4; off < 32; off <<= 1) keep.merge(off);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const uint64_t km = keep.get(e);
      if (g != 0 || km == 0ull) continue;
      const int v = ids1[group * 8 + 2 * t + e];
      const int slot = atomicAdd(n_surv + 1, 1);
      if (mask_out && cta_rows > 0) {
        mask_out[v / cta_rows] = 1;
      } else {
        ids2[slot] = v;
        masks2[slot] = km;
      }
    }
  });
  pdl_launch_dependents();
}

// ---- Stage 3 exact BF16 evaluation kernel (wk=8 MMA matching gemv_bf16x_norm bit-for-bit) ----------
template <int MT, bool CODED>
__global__ __launch_bounds__(256, 2) void k_g16_exact(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ head, int N, int R,
    const int32_t* __restrict__ ids2, const uint64_t* __restrict__ masks2,
    const int32_t* __restrict__ n_surv, float* __restrict__ logits) {
  constexpr int TILES = kTiles<MT>;
  constexpr bool HAVE_HI = (MT > 8);
  constexpr int kStrideM = HAVE_HI ? (16 * TILES) : 8;
  __shared__ int32_t sm_id[8];
  __shared__ uint64_t sm_mask[8];
  __shared__ float sm_red[8 * kStrideM][8];  // <= 16 KB for MT=64

  pdl_wait();
  const int n = n_surv[1];
  const int tid = threadIdx.x;
  for (int first = blockIdx.x * 8; first < n; first += gridDim.x * 8) {
    if (tid < 8) {
      const bool ok = (first + tid < n);
      sm_id[tid] = ok ? ids2[first + tid] : -1;
      sm_mask[tid] = ok ? masks2[first + tid] : 0ull;
    }
    __syncthreads();
    const uint64_t any_mask = sm_mask[0] | sm_mask[1] | sm_mask[2] | sm_mask[3] |
                              sm_mask[4] | sm_mask[5] | sm_mask[6] | sm_mask[7];
    exact_wk8_rows<TILES, HAVE_HI, CODED>(X, R, head, N, sm_id, any_mask, sm_red);
    __syncthreads();
    const int tot = R * 8;
    for (int idx = tid; idx < tot; idx += 256) {
      const int m = idx >> 3, col = idx & 7;
      const int id = sm_id[col];
      if (id >= 0 && ((sm_mask[col] >> m) & 1ull) != 0ull) {
        float val = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) val += sm_red[j * kStrideM + m][col];
        logits[static_cast<size_t>(m) * N + id] = val;
      }
    }
    __syncthreads();
  }
  pdl_launch_dependents();
}

// ---- Stage 3 direct certified winner kernel (0-ULP exact BF16 dot + score -> local_win[0..R_pad-1]) -
// Reuses exact_wk8_rows bit-for-bit, never touches logits[R, N], and reduces survivors directly into
// comm::ArgMax local_win[0..R_pad-1]. Uses h.cand_warp (free after k_g16_seed) and n_surv[2] (zeroed by
// k_g16_xnorm_init and reset by the last CTA) when n_surv[1] > 8; for n_surv[1] <= 8 (99.9% of steps)
// executes in a single CTA with zero global scratch traffic and zero cross-CTA atomics.
template <int MT, bool CODED>
__global__ __launch_bounds__(256, 2) void k_g16_exact_direct(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ head, int N, int R, int R_pad, int vocab0,
    const LmHeadG16Row* __restrict__ rows_d, const float* __restrict__ x_norms,
    const int32_t* __restrict__ ids2, const uint64_t* __restrict__ masks2,
    int32_t* __restrict__ n_surv, uint64_t* __restrict__ cta_best, comm::ArgMax* __restrict__ local_win) {
  constexpr int TILES = kTiles<MT>;
  constexpr bool HAVE_HI = (MT > 8);
  constexpr int kStrideM = HAVE_HI ? (16 * TILES) : 8;
  __shared__ int32_t sm_id[8];
  __shared__ uint64_t sm_mask[8];
  __shared__ float sm_red[8 * kStrideM][8];  // <= 16 KB for MT=64
  __shared__ uint64_t sm_best[kG16MaxRows];
  __shared__ bool is_last;

  pdl_wait();
  const int n = n_surv[1];
  const int tid = threadIdx.x;
  if (n <= 0) {
    if (blockIdx.x == 0) {
      for (int m = tid; m < R_pad; m += 256) local_win[m] = comm::ArgMax{-CUDART_INF_F, INT_MAX};
    }
    pdl_launch_dependents();
    return;
  }

  const int active_ctas = min(static_cast<int>(gridDim.x), (n + 7) >> 3);
  if (static_cast<int>(blockIdx.x) >= active_ctas) {
    pdl_launch_dependents();
    return;
  }

  if (tid < R) sm_best[tid] = kG16WinSentinel;
  __syncthreads();

  for (int first = static_cast<int>(blockIdx.x) * 8; first < n; first += active_ctas * 8) {
    if (tid < 8) {
      const bool ok = (first + tid < n);
      sm_id[tid] = ok ? ids2[first + tid] : -1;
      sm_mask[tid] = ok ? masks2[first + tid] : 0ull;
    }
    __syncthreads();
    const uint64_t any_mask = sm_mask[0] | sm_mask[1] | sm_mask[2] | sm_mask[3] |
                              sm_mask[4] | sm_mask[5] | sm_mask[6] | sm_mask[7];
    exact_wk8_rows<TILES, HAVE_HI, CODED>(X, R, head, N, sm_id, any_mask, sm_red);
    __syncthreads();
    const int tot = R * 8;
    for (int idx = tid; idx < tot; idx += 256) {
      const int m = idx >> 3, col = idx & 7;
      const int id = sm_id[col];
      if (id >= 0 && ((sm_mask[col] >> m) & 1ull) != 0ull) {
        float val = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) val += sm_red[j * kStrideM + m][col];
        if (isfinite(val)) {
          const int gid = vocab0 + id;
          const RowCfg rc(rows_d, x_norms, m);
          const float sc = rc.exact_score(val, gid);
          if (sc > -CUDART_INF_F) {
            atomicMax(reinterpret_cast<unsigned long long*>(&sm_best[m]),
                      static_cast<unsigned long long>(pack_win_key(sc, gid)));
          }
        }
      }
    }
    __syncthreads();
  }

  if (active_ctas == 1) {
    for (int m = tid; m < R_pad; m += 256) {
      local_win[m] = (m < R) ? unpack_win_key(sm_best[m]) : comm::ArgMax{-CUDART_INF_F, INT_MAX};
    }
    pdl_launch_dependents();
    return;
  }

  if (tid < R) cta_best[static_cast<size_t>(blockIdx.x) * R + tid] = sm_best[tid];
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    is_last = (atomicAdd(n_surv + 2, 1) == active_ctas - 1);
  }
  __syncthreads();
  if (is_last) {
    __threadfence();
    for (int m = tid; m < R_pad; m += 256) {
      if (m < R) {
        uint64_t best = kG16WinSentinel;
        for (int c = 0; c < active_ctas; ++c) {
          const uint64_t k = __ldcg(cta_best + static_cast<size_t>(c) * R + m);
          if (k > best) best = k;
        }
        local_win[m] = unpack_win_key(best);
      } else {
        local_win[m] = comm::ArgMax{-CUDART_INF_F, INT_MAX};
      }
    }
    if (tid == 0) n_surv[2] = 0;
  }
  pdl_launch_dependents();
}

// ---- dispatch helpers ------------------------------------------------------------------------------
using Stage1Fn = void (*)(const uint4*, const uint8_t*, const float*, const LmHeadG16Row*, const float*,
                          int, float*, float*, uint64_t*, int, int);

template <int MT>
Stage1Fn stage1_kernel(int warps) {
  if constexpr (MT > 16) {
    return k_g16_stage1<MT, 16, 2>;
  } else {
    switch (warps) {
      case 24: return k_g16_stage1<MT, 24, 2>;
      case 8:  return k_g16_stage1<MT, 8, 5>;
      default: return k_g16_stage1<MT, 16, 2>;
    }
  }
}

template <int MT>
constexpr int effective_warps(int warps) {
  if constexpr (MT > 16) return 16;
  return (warps == 8 || warps == 24) ? warps : 16;
}

template <int MT>
void launch_stage1_mt(const LmHeadG16& h, const __nv_bfloat16* x, int R, int R_pad,
                      const uint8_t* head, bool head_coded, int vocab0,
                      const LmHeadG16Row* rows_d, comm::ArgMax* cand_out,
                      cudaStream_t st, float bscale, float eps_slack) {
  const int warps = effective_warps<MT>(h.scan_warps);
  launch_pdl(k_g16_xnorm_init, dim3(R), dim3(256), 0, st, true,
             x, h.x_norms, h.n_surv, R, bscale);
  launch_pdl(stage1_kernel<MT>(warps), dim3(h.sms), dim3(warps * 32), kXSmem<MT>, st, true,
             reinterpret_cast<const uint4*>(x), h.coarse, h.bound1, rows_d, h.x_norms, vocab0,
             h.y1, h.ub1, h.cand_warp, R, h.N);
  auto* seed_fn = head_coded ? k_g16_seed<true> : k_g16_seed<false>;
  launch_pdl(seed_fn, dim3(R_pad), dim3(256), 0, st, true,
             x, head, h.N, R, vocab0, rows_d, h.x_norms, h.cand_warp, h.sms * warps, cand_out, eps_slack);
}

template <int MT>
void launch_finish_mt(const LmHeadG16& h, const __nv_bfloat16* x, int R,
                      const uint8_t* head, bool head_coded, int vocab0,
                      const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                      float* logits, uint8_t* mask_out, int cta_rows,
                      cudaStream_t st, float* y2_debug_out) {
  launch_pdl(k_g16_filter1, dim3((h.N + 255) / 256), dim3(256), 0, st, true,
             h.ub1, gcand, rows_d, h.x_norms, R, h.N, vocab0,
             h.ids1, h.masks1, h.n_surv, logits, mask_out, cta_rows);
  launch_pdl(k_g16_stage2<MT>, dim3(h.sms), dim3(512), kXSmem<MT>, st, true,
             reinterpret_cast<const uint4*>(x), h.residual, h.bound2, rows_d, h.x_norms, vocab0,
             h.y1, gcand, h.ids1, h.masks1, h.n_surv, h.ids2, h.masks2,
             mask_out, cta_rows, y2_debug_out, R, h.N);
  if (!mask_out) {
    auto* exact_fn = head_coded ? k_g16_exact<MT, true> : k_g16_exact<MT, false>;
    launch_pdl(exact_fn, dim3(h.sms), dim3(256), 0, st, true,
               x, head, h.N, R, h.ids2, h.masks2, h.n_surv, logits);
  }
}

template <int MT>
void launch_finish_direct_mt(const LmHeadG16& h, const __nv_bfloat16* x, int R, int R_pad,
                             const uint8_t* head, bool head_coded, int vocab0,
                             const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                             comm::ArgMax* local_win, cudaStream_t st) {
  launch_pdl(k_g16_filter1, dim3((h.N + 255) / 256), dim3(256), 0, st, true,
             h.ub1, gcand, rows_d, h.x_norms, R, h.N, vocab0,
             h.ids1, h.masks1, h.n_surv, static_cast<float*>(nullptr), static_cast<uint8_t*>(nullptr), 0);
  launch_pdl(k_g16_stage2<MT>, dim3(h.sms), dim3(512), kXSmem<MT>, st, true,
             reinterpret_cast<const uint4*>(x), h.residual, h.bound2, rows_d, h.x_norms, vocab0,
             h.y1, gcand, h.ids1, h.masks1, h.n_surv, h.ids2, h.masks2,
             static_cast<uint8_t*>(nullptr), 0, static_cast<float*>(nullptr), R, h.N);
  auto* exact_fn = head_coded ? k_g16_exact_direct<MT, true> : k_g16_exact_direct<MT, false>;
  launch_pdl(exact_fn, dim3(h.sms), dim3(256), 0, st, true,
             x, head, h.N, R, R_pad, vocab0, rows_d, h.x_norms,
             h.ids2, h.masks2, h.n_surv, h.cand_warp, local_win);
}

size_t align256(size_t x) { return (x + 255u) & ~size_t(255); }

int parse_env_warps() {
  const char* e = std::getenv("DSGB10_G16_WARPS");
  if (!e || !*e) return 16;
  const int w = std::atoi(e);
  return (w == 8 || w == 24) ? w : 16;
}

}  // namespace

void lmhead_g16_init() {
  static std::once_flag once;
  std::call_once(once, [] {
    auto set_smem = [](auto* kernel, size_t bytes) {
      CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    };
    for (int w : {8, 16, 24}) {
      set_smem(stage1_kernel<8>(w), kXSmem<8>);
      set_smem(stage1_kernel<16>(w), kXSmem<16>);
    }
    set_smem(stage1_kernel<32>(16), kXSmem<32>);
    set_smem(stage1_kernel<48>(16), kXSmem<48>);
    set_smem(stage1_kernel<64>(16), kXSmem<64>);
    set_smem(k_g16_stage2<8>, kXSmem<8>);
    set_smem(k_g16_stage2<16>, kXSmem<16>);
    set_smem(k_g16_stage2<32>, kXSmem<32>);
    set_smem(k_g16_stage2<48>, kXSmem<48>);
    set_smem(k_g16_stage2<64>, kXSmem<64>);
  });
}

void lmhead_g16_build(const uint8_t* head_raw, int N, int K, int max_rows, LmHeadG16* out,
                      cudaStream_t st, bool l2_tiled,
                      cudaError_t (*alloc_fn)(void**, size_t)) {
  if (!out || !head_raw || N <= 0 || (N % kTileRows) != 0 || K != kK || max_rows < 1 || max_rows > kG16MaxRows)
    die("lmhead_g16_build: invalid args N=%d K=%d max_rows=%d", N, K, max_rows);

  lmhead_g16_init();
  *out = LmHeadG16{};
  out->N = N;
  out->K = K;
  out->max_rows = max_rows;
  out->scan_warps = parse_env_warps();

  int dev = 0, sms = 48;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  out->sms = sms > 0 ? sms : 48;

  // Allocate static tables contiguously (coarse, residual, bound1, bound2)
  const size_t coarse_b   = align256(static_cast<size_t>(N / kTileRows) * kTileBytes);
  const size_t residual_b = align256(static_cast<size_t>(N) * kRowBytes);
  const size_t bound_b    = align256(static_cast<size_t>(N) * sizeof(float));
  out->tables_bytes = coarse_b + residual_b + 2 * bound_b;
  CUDA_CHECK(alloc_fn ? alloc_fn(&out->tables_mem, out->tables_bytes)
                      : cudaMalloc(&out->tables_mem, out->tables_bytes));
  uint8_t* tp = static_cast<uint8_t*>(out->tables_mem);
  out->coarse   = tp;
  out->residual = tp + coarse_b;
  out->bound1   = reinterpret_cast<float*>(tp + coarse_b + residual_b);
  out->bound2   = reinterpret_cast<float*>(tp + coarse_b + residual_b + bound_b);

  // Allocate fixed-address workspace contiguously
  const size_t y1_b    = align256(static_cast<size_t>(max_rows) * N * sizeof(float));
  const size_t ub1_b   = align256(static_cast<size_t>(max_rows) * N * sizeof(float));
  const size_t cand_b  = align256(static_cast<size_t>(max_rows) * out->sms * kG16MaxWarps * sizeof(uint64_t));
  const size_t xn_b    = align256(static_cast<size_t>(max_rows) * sizeof(float));
  const size_t ids_b   = align256(static_cast<size_t>(N) * sizeof(int32_t));
  const size_t mask_b  = align256(static_cast<size_t>(N) * sizeof(uint64_t));
  const size_t surv_b  = align256(4 * sizeof(int32_t));
  const size_t rows_b  = align256(static_cast<size_t>(max_rows) * sizeof(LmHeadG16Row));
  out->work_bytes = y1_b + ub1_b + cand_b + xn_b + 2 * ids_b + 2 * mask_b + surv_b + rows_b;
  CUDA_CHECK(alloc_fn ? alloc_fn(&out->work_mem, out->work_bytes)
                      : cudaMalloc(&out->work_mem, out->work_bytes));
  CUDA_CHECK(cudaMemsetAsync(out->work_mem, 0, out->work_bytes, st));
  uint8_t* wp = static_cast<uint8_t*>(out->work_mem);
  size_t off = 0;
  auto take = [&](auto*& ptr, size_t bytes) {
    ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(wp + off);
    off += bytes;
  };
  take(out->y1, y1_b);
  take(out->ub1, ub1_b);
  take(out->cand_warp, cand_b);
  take(out->x_norms, xn_b);
  take(out->ids1, ids_b);
  take(out->ids2, ids_b);
  take(out->masks1, mask_b);
  take(out->masks2, mask_b);
  take(out->n_surv, surv_b);
  take(out->rows_d, rows_b);

  // Encode coarse + residual 4-bit planes and certified bounds on GPU
  if (l2_tiled) {
    k_g16_build<true><<<N, kBlocks, 0, st>>>(head_raw, out->coarse, out->residual, out->bound1, out->bound2);
  } else {
    k_g16_build<false><<<N, kBlocks, 0, st>>>(head_raw, out->coarse, out->residual, out->bound1, out->bound2);
  }
  CUDA_CHECK(cudaGetLastError());
}

void lmhead_g16_free(LmHeadG16* h) {
  if (!h) return;
  if (h->tables_mem) CUDA_CHECK(cudaFree(h->tables_mem));
  if (h->work_mem) CUDA_CHECK(cudaFree(h->work_mem));
  *h = LmHeadG16{};
}

void lmhead_g16_stage1(const LmHeadG16& h, const __nv_bfloat16* x, int R, int R_pad,
                       const uint8_t* head, bool head_coded, int vocab0,
                       const LmHeadG16Row* rows_d, comm::ArgMax* cand_out,
                       cudaStream_t st, float bscale, float eps_slack) {
  if (R < 1 || R > h.max_rows || R_pad < R || !(bscale >= 1.0f))
    die("lmhead_g16_stage1: invalid R=%d R_pad=%d max_rows=%d bscale=%g", R, R_pad, h.max_rows, bscale);
  if (R <= 8)       launch_stage1_mt<8>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, cand_out, st, bscale, eps_slack);
  else if (R <= 16) launch_stage1_mt<16>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, cand_out, st, bscale, eps_slack);
  else if (R <= 32) launch_stage1_mt<32>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, cand_out, st, bscale, eps_slack);
  else if (R <= 48) launch_stage1_mt<48>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, cand_out, st, bscale, eps_slack);
  else              launch_stage1_mt<64>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, cand_out, st, bscale, eps_slack);
}

void lmhead_g16_finish(const LmHeadG16& h, const __nv_bfloat16* x, int R,
                       const uint8_t* head, bool head_coded, int vocab0,
                       const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                       float* logits, cudaStream_t st, float* y2_debug_out) {
  if (R < 1 || R > h.max_rows || !logits)
    die("lmhead_g16_finish: invalid R=%d max_rows=%d", R, h.max_rows);
  if (R <= 8)       launch_finish_mt<8>(h, x, R, head, head_coded, vocab0, rows_d, gcand, logits, nullptr, 0, st, y2_debug_out);
  else if (R <= 16) launch_finish_mt<16>(h, x, R, head, head_coded, vocab0, rows_d, gcand, logits, nullptr, 0, st, y2_debug_out);
  else if (R <= 32) launch_finish_mt<32>(h, x, R, head, head_coded, vocab0, rows_d, gcand, logits, nullptr, 0, st, y2_debug_out);
  else if (R <= 48) launch_finish_mt<48>(h, x, R, head, head_coded, vocab0, rows_d, gcand, logits, nullptr, 0, st, y2_debug_out);
  else              launch_finish_mt<64>(h, x, R, head, head_coded, vocab0, rows_d, gcand, logits, nullptr, 0, st, y2_debug_out);
}

void lmhead_g16_finish_direct(const LmHeadG16& h, const __nv_bfloat16* x, int R, int R_pad,
                              const uint8_t* head, bool head_coded, int vocab0,
                              const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                              comm::ArgMax* local_win, cudaStream_t st) {
  if (R < 1 || R > h.max_rows || R_pad < R || !local_win)
    die("lmhead_g16_finish_direct: invalid R=%d R_pad=%d max_rows=%d", R, R_pad, h.max_rows);
  if (R <= 8)       launch_finish_direct_mt<8>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, gcand, local_win, st);
  else if (R <= 16) launch_finish_direct_mt<16>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, gcand, local_win, st);
  else if (R <= 32) launch_finish_direct_mt<32>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, gcand, local_win, st);
  else if (R <= 48) launch_finish_direct_mt<48>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, gcand, local_win, st);
  else              launch_finish_direct_mt<64>(h, x, R, R_pad, head, head_coded, vocab0, rows_d, gcand, local_win, st);
}

void lmhead_g16_finish_mask(const LmHeadG16& h, const __nv_bfloat16* x, int R,
                            int vocab0, const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                            uint8_t* mask_out, int cta_rows, float* logits, cudaStream_t st) {
  if (R < 1 || R > h.max_rows || !mask_out || cta_rows <= 0 || (h.N % cta_rows) != 0)
    die("lmhead_g16_finish_mask: invalid R=%d max_rows=%d cta_rows=%d N=%d", R, h.max_rows, cta_rows, h.N);
  if (R <= 8)       launch_finish_mt<8>(h, x, R, nullptr, false, vocab0, rows_d, gcand, logits, mask_out, cta_rows, st, nullptr);
  else if (R <= 16) launch_finish_mt<16>(h, x, R, nullptr, false, vocab0, rows_d, gcand, logits, mask_out, cta_rows, st, nullptr);
  else if (R <= 32) launch_finish_mt<32>(h, x, R, nullptr, false, vocab0, rows_d, gcand, logits, mask_out, cta_rows, st, nullptr);
  else if (R <= 48) launch_finish_mt<48>(h, x, R, nullptr, false, vocab0, rows_d, gcand, logits, mask_out, cta_rows, st, nullptr);
  else              launch_finish_mt<64>(h, x, R, nullptr, false, vocab0, rows_d, gcand, logits, mask_out, cta_rows, st, nullptr);
}

}  // namespace dsk
