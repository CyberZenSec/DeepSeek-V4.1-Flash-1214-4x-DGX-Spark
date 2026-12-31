// Prefill GEMMs (M5): chunks of M = 128..8192 rows at per-rank TP=4 shapes, on tensor cores, reading
// the decode weight layouts unchanged (L1 tile_fp8, L2 = bf16 rows through tile_fp8, L3 tile_fp4):
//  - gemm_fp8_p: FP8 x FP8 block-scaled GEMM (mma.sync kind::mxf8f6f4.block_scale m16n8k32), a
//    multistage cp.async pipeline into XOR-swizzled shared memory, ldmatrix fragments; epilogues:
//    bf16 out, or SwiGLU (gate <= 10, up within +-10, silu in fp32) + bf16 + act_quant;
//  - gemm16_p: bf16 activations x bf16 weights (gate, fp32 logits) or x FP8 weights widened exactly
//    to bf16 in registers (wo_a, block-diagonal), m16n8k16 bf16 MMA, fp32 accumulation;
//  - moe_prefill: the routed experts as a grouped GEMM. Rows are bucketed by expert (count, scan,
//    scatter), 64-row tiles of one expert, experts by descending count. Up: gathered e4m3 rows x
//    MXFP4 w1/w3 streamed from global, SwiGLU, routing weight, bf16, act_quant fused. Down: x w2,
//    each expert's output rounded to bf16. A combine sums each row's experts in ascending id order
//    in fp32 and adds the shared expert (dense FP8 GEMMs) last, as the reference does. The routed
//    scales from their 1-bit code when the weights carry it (dsk.h, ScaleCode), as in the decode.
#include <algorithm>
#include <cuda.h>
#include <mutex>
#include <unordered_map>

#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace dsk {

namespace {

constexpr int kDimP = 5120, kInterP = 576;
constexpr int kKB1P = kDimP / 32, kKB2P = kInterP / 32;  // 160, 18 scale blocks per row
constexpr int kP1P = kDimP / 64, kP2P = kInterP / 64;    // 80, 9 steps of 64
constexpr size_t kW13P = (size_t)kInterP * kDimP / 2, kS13P = (size_t)kInterP * kKB1P;
constexpr size_t kW2P = (size_t)kDimP * kInterP / 2, kS2P = (size_t)kDimP * kKB2P;
constexpr int kTileRows = 64;  // rows (token, expert pairs) per grouped-GEMM tile
// the experts' scale code (scale_code): 16-row tiles a matrix, words of a tile's code block
constexpr int kT13P = kInterP / 16, kT2P = kDimP / 16, kB13P = code_block_words(kP1P), kB2P = code_block_words(kP2P);
static_assert(kP1P > kCodePacked && (kP1P + 31) / 32 == 3 && kB13P == kP1P + 4 && kP2P <= kCodePacked);
// where step p's raw group is in ScaleCode::raw. w2: from its tile's flag word; w1 and w3: from the tile's three flag
// words and its first raw group
__device__ __forceinline__ size_t raw_at2(uint32_t fw, int p) {
  return (size_t)((fw >> kP2P) + __popc(fw & ((1u << p) - 1u))) * 32;
}
__device__ __forceinline__ size_t raw_at13(const uint32_t* fl, uint32_t first, int p) {
  const int j = p >> 5;
  return (size_t)(first + (j > 0 ? __popc(fl[0]) : 0) + (j > 1 ? __popc(fl[1]) : 0) +
                  __popc(fl[j] & ((1u << (p & 31)) - 1u))) * 32;
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 / 8 bytes global -> shared, zero-filled when !pred (the source is then not read).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Fetch the 128-byte line holding p into L2 (no registers held).
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// L2 eviction priority per access (MoE): 0 normal (the default), 1 evict_first for weights that
// stream once, 2 evict_last for data that later CTAs of the same launch read again.
__device__ __forceinline__ uint64_t l2_policy(int pri) {
  uint64_t p;
  if (pri == 1)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (pri == 2)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// With H the access carries the policy; without, it is the plain instruction (no cache-hint operand).
template <bool H>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 16 : 0), "l"(pol)
                 : "memory");
  else
    cp_async16(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 8 : 0), "l"(pol)
                 : "memory");
  else
    cp_async8(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 4 : 0), "l"(pol)
                 : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 4 : 0) : "memory");
}
template <bool H>
__device__ __forceinline__ uint4 ldg128(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream128(p);
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream32(p);
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
// ldg32 of a when flags & mask, else of b (common.cuh's ldg_stream32_sel), with the policy.
template <bool H>
__device__ __forceinline__ uint32_t ldg32_sel(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t pol) {
  if constexpr (!H) return ldg_stream32_sel(flags, mask, a, b);
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ void stg128(void* p, uint4 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint4*>(p) = v;
}
template <bool H>
__device__ __forceinline__ void stg64(void* p, uint2 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" ::"l"(p), "r"(v.x), "r"(v.y), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint2*>(p) = v;
}
template <bool H>
__device__ __forceinline__ void stg_f8(float* p, const float (&s)[8], uint64_t pol) {
  stg128<H>(p, make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3])),
            pol);
  stg128<H>(p + 4,
            make_uint4(__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7])), pol);
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

// 8 e4m3 bytes (k = 0..7) times 2^(s-127) -> 4 bf16x2 words (k pairs 01, 23, 45, 67), exact for s <= 134.
__device__ __forceinline__ void widen8(uint2 u, uint32_t s, uint32_t (&o)[4]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t v[2] = {u.x, u.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t lo = __byte_perm(v[j], 0, 0x4140), hi = __byte_perm(v[j], 0, 0x4342);
    lo = ((lo << 8) & 0x80008000u) | ((lo << 4) & 0x07F007F0u);
    hi = ((hi << 8) & 0x80008000u) | ((hi << 4) & 0x07F007F0u);
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// The reference's SwiGLU on bf16 gate/up values: up clamped to +-10, gate to <= 10, silu in fp32.
__device__ __forceinline__ float swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

// act_quant of 8 consecutive values per lane, 4 lanes per 32-block (lanes 4j..4j+3, all 32 lanes of
// the warp present): the e4m3 bytes, and the block's ue8m0 byte in e.
__device__ __forceinline__ uint2 quant8(const float (&v)[8], uint32_t& e) {
  float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                  fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  return make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv), e4m3x4_hw(v[4], v[5], v[6], v[7], inv));
}

__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
}

template <class K>
void set_smem(K kernel, size_t bytes) {
  if (bytes > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

// =============================================================================================
// FP8 x FP8 GEMM. CTA tile BM x BN, K in stages of 64 (one L1 block). Shared memory per stage: A
// [BM][64] and B [BN][64], 16-byte chunk c of row r stored at chunk c ^ ((r >> 1) & 3), which keeps
// both the cp.async writes and the ldmatrix reads free of bank conflicts.
enum { kEpiBf16 = 0, kEpiSwiglu = 1, kEpiActQuant = 2, kEpiActQuantFp4 = 3 };

struct GemmArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][K], ue8m0 [M][K/32]
  int M, K;
  int nseg;
  Fp8Seg seg[kMaxSegs];     // SwiGLU: seg[0] = w1, seg[1] = w3
  int tile0[kMaxSegs + 1];  // first n-tile of each segment
  uint8_t *hq, *hs;         // SwiGLU out: e4m3 [M][n_inter], ue8m0 [M][n_inter / 32]
  int n_inter;
  int ldx = 0;              // row stride of xq (0 -> K); >K for block-diagonal wo_a
  int group_rows = 0;       // block-diagonal output rows per group (0 -> single group)
  bool swap_xy = false;     // true: m-tiles along x, n-tiles along y (keeps W + A in L2 when N > M)
};

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  // Wave 13 L2 swizzle:
  // - When group_rows > 0: sweep (grp outer, m_tile middle, nt_in_g inner) so all N-tiles of a group
  //   share the exact same 1 MB M-slice of xq_grp simultaneously in L2 while keeping W_grp (4 MB) L2-hot!
  // - Otherwise: swap_xy sweeps M-tiles first for large W (N > M).
  int m0, nt;
  if (a.group_rows > 0 && a.group_rows >= BN) {
    const int n_per_g = a.group_rows / BN;
    const int mtiles = (M + BM - 1) / BM;
    const int id = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x;
    const int g_tiles = mtiles * n_per_g;
    const int g_id = id / g_tiles;
    const int rem = id - g_id * g_tiles;
    const int m_t = rem / n_per_g;
    const int n_t = rem - m_t * n_per_g;
    m0 = m_t * BM;
    nt = g_id * n_per_g + n_t;
  } else {
    m0 = (a.swap_xy ? blockIdx.x : blockIdx.y) * BM;
    nt = a.swap_xy ? blockIdx.y : blockIdx.x;
  }
  int si = 0;
  if (EPI == kEpiBf16)
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  // weight row of tile row r (SwiGLU: rows [0, BN/2) of w1, then the same rows of w3)
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    }
    sg = &a.seg[si];
    return n_base + r;
  };

  const int ldx = a.ldx ? a.ldx : K;
  const int grp = (a.group_rows > 0) ? (n_base / a.group_rows) : 0;
  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * ldx + (size_t)grp * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const Fp8Seg* sg;
    const int n = wrow(r, sg);
    bsrc[j] = sg->W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  // scale bytes of both 32-blocks of a stage in one 16-bit load (KB is even), a stage ahead
  const uint16_t* sfa_p[MI];
  const int lds = ldx / 32;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * lds + (size_t)grp * KB);
  }
  // Every 4 consecutive n8 sub-tiles (32 rows) share one B scale row (WN in {16, 32, 64}, BN/2 multiple of 32).
  static_assert(WN % 16 == 0 && (EPI != kEpiSwiglu || (BN / 2) % 32 == 0), "sfb grouping");
  constexpr int NSFB = (NI + 3) / 4;
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int s = 0; s < NSFB; ++s) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + s * 32, sg);
    sfb_p[s] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb_n[s] = __ldg(sfb_p[s] + kt);
  };
  const uint32_t s_base = smem_addr(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  load_sf(0);
  auto gemm_step = [&](int kt) {
    uint32_t sfa[MI], sfb[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[mi] = sfa_n[mi];
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb[s] = sfb_n[s];
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          if (kb == 0)
            mma_e4m3_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                               sfa[mi], sfb[ni >> 2]);
          else
            mma_e4m3_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                               sfa[mi], sfb[ni >> 2]);
        }
    }
  };
  if constexpr (BM <= 64) {
#pragma unroll STAGES
    for (int kt = 0; kt < KT; ++kt) gemm_step(kt);
  } else {
    for (int kt = 0; kt < KT; ++kt) gemm_step(kt);
  }
  cp_async_wait<0>();
  __syncthreads();

  // bf16 C tile through shared memory: coalesced stores, and the SwiGLU pairs gate with up
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else if constexpr (EPI == kEpiActQuant) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  } else if constexpr (EPI == kEpiActQuantFp4) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant_fp4 epilogue passes");
    const int sub = lane & 3;
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * sub;
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                         fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t ex = act_scale_byte_fp4(amax);
      const float inv = __uint_as_float((254u - ex) << 23);
      const uint32_t b0 = e2m1x2_pack(v[0] * inv, v[1] * inv);
      const uint32_t b1 = e2m1x2_pack(v[2] * inv, v[3] * inv);
      const uint32_t b2 = e2m1x2_pack(v[4] * inv, v[5] * inv);
      const uint32_t b3 = e2m1x2_pack(v[6] * inv, v[7] * inv);
      if (row < M) {
        *reinterpret_cast<uint32_t*>(a.hq + (size_t)row * (a.n_inter / 2) + (n_base / 2) + 16 * jb + 4 * sub) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (sub == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)ex;
      }
    }
  } else {
    constexpr int NB = BN / 64;  // 32-wide blocks of h per row; 8 blocks per warp and pass
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
void launch_gemm_fp8(const GemmArgs& a_in, int ntiles, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, smem), attr = true;
  GemmArgs a = a_in;
  const int mtiles = (a.M + BM - 1) / BM;
  // When weight matrix exceeds half of L2 (e.g. DP wq_b 42 MB, wo_b 42 MB) and N > M, sweep M-tiles
  // first so each N-tile's weights are read from DRAM once across all M rows instead of M/BM times.
  const size_t w_bytes = (size_t)ntiles * BN * a.K;
  a.swap_xy = (EPI == kEpiBf16 || EPI == kEpiActQuant || EPI == kEpiActQuantFp4) && (w_bytes > (12ull << 20)) && (ntiles * BN > a.M);
  const dim3 grid = a.swap_xy ? dim3(mtiles, ntiles) : dim3(ntiles, mtiles);
  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, grid, dim3(NTH), smem, st, true, a);
}

// =============================================================================================
// bf16 GEMM: A bf16 [M][lda] (block-diagonal: the CTA's rows' group selects a K-wide slice), B bf16
// (L2 layout) or FP8 widened to bf16 (L1 layout, [N/32][K/32] scales). Stages of 64 k. Each lane
// owns k = 8t..8t+7 of every 32 (lds.128 of A, of bf16 B, lds.64 of FP8 B); the k order inside the
// two MMAs that cover them is permuted alike for A and B.
struct G16Args {
  const __nv_bfloat16* x;
  int lda, M, K;  // K: per group
  const uint8_t *W, *S;
  int N, group_rows;
  float* yf;          // fp32 out [M][N], or
  __nv_bfloat16* yb;  // bf16 out [M][N] and/or
  uint8_t *q, *qs;    // act_quant(bf16 out)
  // gemm_bf16_rows_p: row-major bf16 weights, rows n < N0 of W (row stride ldw elements) into yf [M][N0],
  // the rest from W1 into yf1 [M][N - N0]; rnd rounds the fp32 outputs to bf16 values
  int ldw = 0, N0 = 0;
  const uint8_t* W1 = nullptr;
  float* yf1 = nullptr;
  bool rnd = false;
  bool swap_xy = false;
};

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__device__ __forceinline__ void k_gemm16_body(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int RB = WIDEN ? 64 : 128;  // B bytes per row and stage
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * (RB / 16), "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = (a.swap_xy ? blockIdx.x : blockIdx.y) * BM;
  const int n0 = (a.swap_xy ? blockIdx.y : blockIdx.x) * BN;
  const int xoff = (n0 / a.group_rows) * K;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(aok[j] ? row : 0) * a.lda + xoff + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH;
    if constexpr (WIDEN) {
      const int r = i >> 2, c = i & 3, n = n0 + r;
      bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
      bdst[j] = SA + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
    } else {
      const int r = i >> 3, c = i & 7, n = n0 + r;
      if (a.ldw)  // row-major: the stage's 128 bytes of row n are contiguous
        bsrc[j] = (n0 < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) + 16 * c;
      else
        bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }
  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = WIDEN ? a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32) : nullptr;
  uint32_t sb_n[NI];  // both scale bytes of the next stage (K / 32 is even)
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = WIDEN ? __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni])) : 0;
  const uint32_t s_base = smem_addr(smem);
  const size_t bstep = WIDEN ? 512 : a.ldw ? 128 : 1024;  // B bytes per stage along a row's source
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 128, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  auto g16_step = [&](int kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    uint32_t sb[2][NI];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
      if (kt + 1 < KT)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);
    }
    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    const uint8_t* sb0 = sa0 + SA;
    // fp32 outputs (the gate's logits): a stage's 4 MMAs per output sum into a fresh accumulator
    // that is then added with an fp32 add. One chain of tensor-core accumulations over K = 5120
    // loses ~1e-5 relative (torch: ~2e-7); per-stage partials keep it at fp32 rounding level.
    // bf16 outputs (wo_a) do not need it.
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + g;
        const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        uint32_t w[4];
        if constexpr (WIDEN) {
          const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
          widen8(u, sb[q][ni], w);
        } else {
          const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
          w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          float* d = PART ? part[mi][ni] : acc[mi][ni];
          mma_bf16(d, xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(d, xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
  };
  if constexpr (BM <= 64) {
#pragma unroll STAGES
    for (int kt = 0; kt < KT; ++kt) g16_step(kt);
  } else {
    for (int kt = 0; kt < KT; ++kt) g16_step(kt);
  }
  cp_async_wait<0>();

  if (a.yf) {
    float* yf = a.yf;
    int ldy = a.N, cb = 0;
    if (a.ldw) {
      ldy = n0 < a.N0 ? a.N0 : a.N - a.N0;
      if (n0 >= a.N0) yf = a.yf1, cb = a.N0;
    }
    auto out = [&](float v) { return a.rnd ? __bfloat162float(__float2bfloat16_rn(v)) : v; };
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t - cb;
        if (r < M)
          *reinterpret_cast<float2*>(yf + (size_t)r * ldy + c) = make_float2(out(acc[mi][ni][0]), out(acc[mi][ni][1]));
        if (r + 8 < M)
          *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * ldy + c) =
              make_float2(out(acc[mi][ni][2]), out(acc[mi][ni][3]));
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {  // act_quant per 32 of the bf16 values, 8 values per lane (launch_gemm16:
                                      // none below 32 columns)
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm16(G16Args a) {
  k_gemm16_body<BM, BN, WM, WN, STAGES, WIDEN>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, 1) k_gemm16_1cta(G16Args a) {
  k_gemm16_body<BM, BN, WM, WN, STAGES, WIDEN>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
void launch_gemm16(const G16Args& a_in, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  if (BN < 32 && a_in.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  constexpr bool use_1cta = (BM == 128 && BN == 32 && !WIDEN);
  if constexpr (use_1cta) {
    if (!attr) set_smem(k_gemm16_1cta<BM, BN, WM, WN, STAGES, WIDEN>, smem), attr = true;
  } else {
    if (!attr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, smem), attr = true;
  }
  G16Args a = a_in;
  const int mtiles = (a.M + BM - 1) / BM, ntiles = a.N / BN;
  // For block-diagonal wo_a (group_rows < N) or large W > L2, sweeping M-tiles inner keeps each
  // group's A slice + W slice resident in L2 (21 MB < 24 MB L2) instead of thrashing across groups.
  const size_t w_bytes = (size_t)a.N * a.K * (WIDEN ? 1 : 2);
  a.swap_xy = (w_bytes > (12ull << 20)) && (a.N > a.M);
  const dim3 grid = a.swap_xy ? dim3(mtiles, ntiles) : dim3(ntiles, mtiles);
  if constexpr (use_1cta)
    launch_pdl(k_gemm16_1cta<BM, BN, WM, WN, STAGES, WIDEN>, grid, dim3(NTH), smem, st, true, a);
  else
    launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, grid, dim3(NTH), smem, st, true, a);
}

// Four bf16 partials summed in fp32 in order, rounded once (comm's sum8_bf16 and reduce16).
__global__ void k_sum4_bf16(const uint4* __restrict__ part, size_t slot16, size_t n16, uint4* __restrict__ out) {
  pdl_launch_dependents();
  pdl_wait();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    float s[8], f[8];
    bf16x8(part[i], s);
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      bf16x8(part[k * slot16 + i], f);
#pragma unroll
      for (int j = 0; j < 8; ++j) s[j] += f[j];
    }
    out[i] = make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                        pack_bf16x2(s[6], s[7]));
  }
}

// =============================================================================================
// Routed experts.
struct MoePArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][5120], ue8m0 [M][160]
  const int* idx;          // [M][6] expert ids
  const float* wts;        // [M][6] routing weights
  int M, E;
  MoeWeights w;
  int *cnt, *off, *cursor, *ntiles;
  int4* tiles;     // per 64-row tile: expert, first bucket position, rows, the expert's picks (k_moe_bucket)
  int* perm_tok;   // [P] token of each bucketed pair
  float* perm_w;   // [P] its routing weight
  int* pos_of;     // [M][6] bucket position of each pick
  uint8_t *hq, *hs;           // [P][576], [P][18]: the re-quantised SwiGLU output
  __nv_bfloat16* dout;        // [P][5120]: each pick's expert output, bf16
  const __nv_bfloat16* shout; // [M][5120]: the shared expert's output, bf16
  float* y;                   // [M][5120]
  int* done;                  // [40][ceil(M / 64)] picks finished per (column block, row group): fused combine
  int cb0, ncb;               // down and combine: column blocks [cb0, cb0 + ncb) of 128
  int l2;  // L2 priorities, bits: 1 up's weights evict_first for experts with one tile, 2 down's
           // likewise (and the combine's single-use traffic evict_first), 4 x (up), h and the fused
           // down's outputs evict_last;
           // 8 alone: the hinted instructions with evict_normal everywhere; 0: no hints at all
  int gcb;  // k_moe_down_g: column blocks per CTA
  int upf;  // k_moe_up_p: weights prefetched into L2 this many chunks past the registers' (0: none)
  int ag_slices, ag_q, ag_qs;  // Wave 4A: slice-major yq4/ys4 remapping when ag_slices > 1
};

__device__ __forceinline__ int map_ag_tok(int tok, const MoePArgs& a) {
  if (a.ag_slices <= 1) return tok;
  const int r = tok / a.ag_q;
  const int lr = tok - r * a.ag_q;
  const int sl = lr / a.ag_qs;
  return (sl * 4 + r) * a.ag_qs + (lr - sl * a.ag_qs);
}

constexpr int kColBlocks = kDimP / 128, kGroupRows = 64;

// Where the i-th of nt tiles in descending order runs when k > 0: the order takes one tile from the
// front (the experts with most picks, whose later tiles find the weights in L2 and compute) and then k
// from the back (one-tile experts, which stream their weights), so that DRAM and the tensor cores work
// side by side.
__device__ __forceinline__ int tile_pos(int i, int nt, int k) {
  if (k <= 0) return i;
  const int f = (nt + k) / (k + 1);  // front tiles
  if (i < f) return i * (k + 1);
  const int j = nt - 1 - i;
  return j / k * (k + 1) + 1 + j % k;
}

// One CTA of 1024 threads, E <= 1024: the picks per expert (shared-memory atomics, one per group
// of lanes with the same expert), offsets by expert id, cursors reset, and the tile list: experts by
// descending count, ties by id (the longest-running tiles first), then reordered by tile_pos(ord).
__global__ void __launch_bounds__(1024) k_moe_bucket(const int* __restrict__ idx, int P, int E, int* __restrict__ cnt,
                                                     int* __restrict__ off, int* __restrict__ cursor,
                                                     int* __restrict__ ntiles, int4* __restrict__ tiles,
                                                     int* __restrict__ done, int ndone, int ord, int tile_rows,
                                                     int* __restrict__ ntiles128, int4* __restrict__ tiles128,
                                                     int* __restrict__ ntiles256, int4* __restrict__ tiles256) {
  __shared__ int sc[1024], snt[1024], wsum[32], stot;
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc[e] = 0;
  pdl_launch_dependents();
  pdl_wait();
  for (int i = e; i < ndone; i += 1024) done[i] = 0;
  __syncthreads();
  const int ngroups = ndone / kColBlocks;
  for (int i = e; i < P; i += 1024) {
    const int x = idx[i];
    if ((unsigned)x < (unsigned)E) {
      const unsigned peers = __match_any_sync(__activemask(), x);
      if (lane == __ffs(peers) - 1) atomicAdd(&sc[x], __popc(peers));
    } else if (ngroups > 0) {
      const int grp = (i / kTopK) / kGroupRows;
      for (int cb = 0; cb < kColBlocks; ++cb) atomicAdd(&done[cb * ngroups + grp], 1);
    }
  }
  __syncthreads();
  const int c = sc[e];
  // block-wide exclusive scan of v (the same pattern twice)
  auto scan = [&](int v) {
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int w = wsum[lane], wi = w;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, wi, o);
        if (lane >= o) wi += u;
      }
      wsum[lane] = wi - w;
    }
    __syncthreads();
    const int ex = incl - v + wsum[warp];
    __syncthreads();
    return ex;
  };
  const int ex = scan(c);
  if (e < E) {
    cnt[e] = c, off[e] = ex, cursor[e] = 0;
    if (e == E - 1) off[E] = ex + c;
  }
  int rank = e;
  if (e < E) {
    rank = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = sc[j];
      rank += cj > c || (cj == c && j < e);
    }
  }
  const int nt = (c + tile_rows - 1) / tile_rows;
  snt[rank] = nt;
  __syncthreads();
  const int mine = snt[e];  // tiles of the expert ranked e
  const int start = scan(mine);
  snt[e] = start;
  if (e == 1023) *ntiles = stot = start + mine;
  __syncthreads();
  if (e < E)
    for (int j = 0; j < nt; ++j)
      tiles[tile_pos(snt[rank] + j, stot, ord)] = make_int4(e, ex + j * tile_rows, min(tile_rows, c - j * tile_rows), c);
  if (tiles128) {
    __syncthreads();
    const int nt128 = (c + 127) >> 7;
    snt[rank] = nt128;
    __syncthreads();
    const int m128 = snt[e];
    const int st128 = scan(m128);
    snt[e] = st128;
    if (e == 1023) *ntiles128 = st128 + m128;
    __syncthreads();
    if (e < E)
      for (int j = 0; j < nt128; ++j)
        tiles128[snt[rank] + j] = make_int4(e, ex + j * 128, min(128, c - j * 128), c);
  }
  if (tiles256) {
    __syncthreads();
    const int nt256 = (c + 255) >> 8;
    snt[rank] = nt256;
    __syncthreads();
    const int m256 = snt[e];
    const int st256 = scan(m256);
    snt[e] = st256;
    if (e == 1023) *ntiles256 = st256 + m256;
    __syncthreads();
    if (e < E)
      for (int j = 0; j < nt256; ++j)
        tiles256[snt[rank] + j] = make_int4(e, ex + j * 256, min(256, c - j * 256), c);
  }
}

__global__ void k_moe_scatter(const int* __restrict__ idx, const float* __restrict__ wts, int n, int E,
                              const int* __restrict__ off, int* __restrict__ cursor, int* __restrict__ perm_tok,
                              float* __restrict__ perm_w, int* __restrict__ pos_of) {
  pdl_launch_dependents();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= n) return;
  // one atomic per group of lanes with the same expert; a pick's place inside its bucket does not
  // change any result
  const int e = idx[i];
  if ((unsigned)e >= (unsigned)E) {
    pos_of[i] = -1;
    return;
  }
  const unsigned peers = __match_any_sync(__activemask(), e);
  const int leader = __ffs(peers) - 1;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&cursor[e], __popc(peers));
  pos = off[e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / kTopK;
  perm_w[pos] = wts[i];
  pos_of[i] = pos;
}

// Each row's six bucket positions in ascending expert id (the order the combine sums them in).
__global__ void k_moe_sortpos(const int* __restrict__ idx, const int* __restrict__ pos_of, int M,
                              int* __restrict__ pos_srt) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = idx[m * kTopK + k], pos[k] = pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) pos_srt[m * kTopK + k] = pos[k];
}

// Up: CTA = (64 intermediate rows q, one 64-row tile of an expert), 4 warps; warp w streams w1 and w3
// rows q*64 + 16w .. +15 (L3 layout: each lane loads its own 16 bytes per 64 k) straight from global
// into registers, KU steps ahead, while the tile's gathered activation rows pass through shared
// memory in chunks of 64*KU k (double-buffered cp.async). Activation fragments follow L3's k order.
// CS: w1's and w3's scales from their 1-bit code (a.w.c1, c3): a step's word is its code word or, flagged
// raw, the raw one (the decode's k_moe_up), into the same MMAs in the same order. The tiles' flags are read
// first, in by the time the weights' loads go out (they wait for the tile's token ids).
template <int KU, bool H, bool CS = false, int TR = kTileRows>
__global__ void __launch_bounds__(128) k_moe_up_p(MoePArgs a) {
  constexpr int KC = 64 * KU, NCH = kDimP / KC, MT = TR / 16;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  static_assert(TR % 16 == 0 && TR <= kTileRows && (TR * (KC / 16)) % 128 == 0, "TR tile geometry");
  __shared__ __align__(16) uint8_t sA[2][TR * KC];
  __shared__ __align__(16) uint8_t sS[2][TR * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[TR][64 + 8];
  __shared__ int stok[TR];
  __shared__ float srw[TR];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];  // (read beside the count: entries past it are stale, never used)
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;  // this warp's n16 group of w1 / w3
  const int mt = (rows + 15) / 16;              // m16 tiles with rows
  // CS: the tiles' code blocks (cbo: their word offset) and raw flags: sfl[warp][3 mat + j], steps 32j .. 32j + 31
  // of w1 (mat 0) or w3, and [6 + mat] the tile's first raw group, read beside the token ids (in shared memory: in
  // registers they spill)
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 8)
    fword = __ldg((lane < 3 || lane == 6 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + (lane < 6 ? lane % 3 : 3));
  // weights evict_first unless another tile of the expert reads them again
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= TR), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < TR) {
    stok[tid] = tid < rows ? map_ag_tok(a.perm_tok[base + tid], a) : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 8) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  const int a_iters = mt * (16 * (KC / 16) / 128);  // skip dead m16 cp_async iterations on partial tiles
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < TR * (KC / 16) / 128; ++j) {
      if (j >= a_iters) break;
      const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
      cp_async16<H>(sA0 + buf * TR * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                 a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
    }
    if (tid < mt * 16)
      cp_async8<H>(sS0 + buf * TR * (KC / 32) + tid * (KC / 32),
                   a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = CS ? nullptr : a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = CS ? nullptr : a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  // the L2 prefetch of a chunk: lanes 0-15 the 16 lines of this warp's w1 rows, 16-31 of w3's, lanes 0
  // and 1 the line of s1's and s3's
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = CS ? nullptr : (lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32;
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  // CS: steps p0 .. p0 + KU - 1's raw flags of w1 (mat 0) or w3
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  uint32_t rk[2] = {};  // the raw group the next flagged step takes
  if constexpr (CS) rk[0] = sfl[warp][6], rk[1] = sfl[warp][7];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {  // called in the steps' order
    const uint32_t cf[2] = {CS ? chunk_flags(p0, 0) : 0u, CS ? chunk_flags(p0, 1) : 0u};
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        const uint32_t below = (1u << u) - 1u;
        s[u][0] = ldg32_sel<H>(cf[0], 1u << u, a.w.c1.raw + (size_t)(rk[0] + __popc(cf[0] & below)) * 32 + g * 4,
                               a.w.c1.code + cbo + p0 + u, pol_w);
        s[u][1] = ldg32_sel<H>(cf[1], 1u << u, a.w.c3.raw + (size_t)(rk[1] + __popc(cf[1] & below)) * 32 + g * 4,
                               a.w.c3.code + cbo + p0 + u, pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if constexpr (CS) rk[0] += __popc(cf[0]), rk[1] += __popc(cf[1]);
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if constexpr (!CS)
        if (lane < 2) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[MT][4][4];  // [m16 tile][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        sw[u][mat] = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            sw[u][mat] = ((s[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * u + blk;  // 32-k block within the chunk
        uint32_t af[MT][4], sfa[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
          const int r = mi * 16 + g;
          const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
        }
#pragma unroll
        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][mat].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfbw = sw[u][mat];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

  // SwiGLU (gate and up of the same columns sit in this thread), routing weight, bf16 -> sH
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    if (mi < mt)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  // Vectorized 4-lane-per-32-block epilogue (hardware e4m3x4_hw + 8-byte L2::evict_last stores).
  // Loop to TR * 2 (multiple of 32) so quant8's __shfl_xor_sync stays 100% warp-converged.
  for (int u = tid >> 2; u < mt * 32; u += 32) {
    const int r = u >> 1, jb = u & 1, c = 32 * jb + 8 * (lane & 3);
    const int sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sH[sr][c]), v);
    uint32_t ex;
    const uint2 qv = quant8(v, ex);
    if (r < rows) {
      stg64<H>(a.hq + (size_t)(base + r) * kInterP + q * 64 + c, qv, pol_x);
      if ((lane & 3) == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}

// Quantize BF16 [M][K] into lane-matched MXFP4 [M][K/2] + ue8m0 [M][K/32] (for DSGB10_PF_MOE_FP4=1).
__global__ void __launch_bounds__(128) k_quant_mxf4_perm(const __nv_bfloat16* __restrict__ x, int M, int K,
                                                         uint8_t* __restrict__ xq4, uint8_t* __restrict__ xs4) {
  pdl_launch_dependents();
  pdl_wait();
  const int r = blockIdx.x;
  if (r >= M) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = K / 32;
  const __nv_bfloat16* xr = x + (size_t)r * K;
  uint8_t* qr = xq4 + (size_t)r * (K / 2);
  uint8_t* sr = xs4 + (size_t)r * nblk;
  for (int blk = warp; blk < nblk; blk += 4) {
    const float v = __bfloat162float(__ldg(xr + blk * 32 + lane));
    warp_quant_mxf4_perm(v, reinterpret_cast<uint32_t*>(qr + blk * 16), sr + blk);
  }
}

// Blackwell native 488-TFLOPS MXFP4 x MXFP4 up+SwiGLU kernel (DSGB10_PF_MOE_FP4=1).
// Reads lane-matched MXFP4 activations [M][kDimP/2] + scales [M][kKB1P], writes lane-matched MXFP4 hq [P][kInterP/2].
template <int KU, bool H, bool CS = false>
__global__ void __launch_bounds__(128, KU == 1 ? 4 : 2) k_moe_up_p_fp4(MoePArgs a) {
  constexpr int KC = 64 * KU, KCB = KC / 2, NCH = kDimP / KC, BMASK = (KC / 32) - 1;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  __shared__ __align__(16) uint8_t sA[2][kTileRows * KCB];
  __shared__ __align__(16) uint8_t sS[2][kTileRows * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[kTileRows][64 + 8];
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;
  const int mt = (rows + 15) / 16;
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 8)
    fword = __ldg((lane < 3 || lane == 6 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + (lane < 6 ? lane % 3 : 3));
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows);
  const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < kTileRows) {
    stok[tid] = tid < rows ? map_ag_tok(a.perm_tok[base + tid], a) : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 8) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < kTileRows * (KC / 32) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 32), blk = i % (KC / 32);
      cp_async16<H>(sA0 + buf * kTileRows * KCB + r * KCB + 16 * (blk ^ (r & BMASK)),
                    a.xq + (size_t)stok[r] * (kDimP / 2) + c * KCB + 16 * blk, r < rows, pol_x);
    }
    if constexpr (KU == 4) {
      if (tid < kTileRows)
        cp_async8<H>(sS0 + buf * kTileRows * 8 + tid * 8,
                     a.xs + (size_t)stok[tid] * kKB1P + c * 8, tid < rows, pol_x);
    } else if constexpr (KU == 2) {
      if (tid < kTileRows)
        cp_async4<H>(sS0 + buf * kTileRows * 4 + tid * 4,
                     a.xs + (size_t)stok[tid] * kKB1P + c * 4, tid < rows, pol_x);
    } else {
      if (tid < kTileRows)
        *reinterpret_cast<uint16_t*>(&sS[buf][tid * 2]) =
            tid < rows ? *reinterpret_cast<const uint16_t*>(a.xs + (size_t)stok[tid] * kKB1P + c * 2) : 0x7F7Fu;
    }
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = CS ? nullptr : a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = CS ? nullptr : a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = CS ? nullptr : (lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32;
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  uint32_t rk[2] = {};  // the raw group the next flagged step takes
  if constexpr (CS) rk[0] = sfl[warp][6], rk[1] = sfl[warp][7];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {  // called in the steps' order
    const uint32_t cf[2] = {CS ? chunk_flags(p0, 0) : 0u, CS ? chunk_flags(p0, 1) : 0u};
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        const uint32_t below = (1u << u) - 1u;
        s[u][0] = ldg32_sel<H>(cf[0], 1u << u, a.w.c1.raw + (size_t)(rk[0] + __popc(cf[0] & below)) * 32 + g * 4,
                               a.w.c1.code + cbo + p0 + u, pol_w);
        s[u][1] = ldg32_sel<H>(cf[1], 1u << u, a.w.c3.raw + (size_t)(rk[1] + __popc(cf[1] & below)) * 32 + g * 4,
                               a.w.c3.code + cbo + p0 + u, pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if constexpr (CS) rk[0] += __popc(cf[0]), rk[1] += __popc(cf[1]);
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if constexpr (!CS)
        if (lane < 2) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int b0 = 2 * u, b1 = 2 * u + 1;
      uint32_t af[4][4], sfa[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const int swz0 = 16 * (b0 ^ (r0 & BMASK)) + 4 * t;
        const int swz1 = 16 * (b1 ^ (r0 & BMASK)) + 4 * t;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz0);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz0);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz1);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz1);
        const int ar = r0 + 8 * (lane & 1);
        sfa[mi] = (uint32_t)S[ar * (KC / 32) + b0] | ((uint32_t)S[ar * (KC / 32) + b1] << 8);
      }
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        uint32_t swm = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            swm = ((swm >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
        const uint32_t sfb0 = swm & 0xFFFFu, sfb1 = swm >> 16;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
          if (mi < mt) {
            mma_mxf4_k64(acc[mi][2 * mat + 0], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[u][mat].x, w[u][mat].y, sfa[mi], sfb0);
            mma_mxf4_k64(acc[mi][2 * mat + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[u][mat].z, w[u][mat].w, sfa[mi], sfb1);
          }
      }
    }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  // Wave 1F: 4-lane vectorized MXFP4 epilogue with 16-byte L2::evict_last stores (bit-exact with warp_quant_mxf4_perm)
  const int l4 = lane & 3;
  for (int u = tid >> 2; u < kTileRows * 2; u += 32) {
    const int r = u >> 1, jb = u & 1, sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sH[sr][32 * jb + 8 * l4]), v);
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const uint32_t ex = act_scale_byte_fp4(mx);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t q4 = e2m1x2_pack(v[0] * inv, v[1] * inv)
                      | (e2m1x2_pack(v[2] * inv, v[3] * inv) << 8)
                      | (e2m1x2_pack(v[4] * inv, v[5] * inv) << 16)
                      | (e2m1x2_pack(v[6] * inv, v[7] * inv) << 24);
    const uint32_t w1 = __shfl_xor_sync(0xffffffffu, q4, 1);
    const uint32_t w2 = __shfl_xor_sync(0xffffffffu, q4, 2);
    const uint32_t w3 = __shfl_xor_sync(0xffffffffu, q4, 3);
    if (r < rows && l4 == 0) {
      stg128<H>(a.hq + (size_t)(base + r) * (kInterP / 2) + q * 32 + 16 * jb, make_uint4(q4, w1, w2, w3), pol_x);
      a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}


// Wave 3A: 128-row weight-shared SMEM MXFP4xMXFP4 up+SwiGLU kernel (256 threads = 2 row-halves x 4 n16-groups,
// 2 CTAs/SM = 16 warps/SM, <=128 reg, STACK:0, 0 odd-UR LDGSTS, bit-exact with k_moe_up_p_fp4).
// Reads w1+w3 ONCE per 128 rows into bank-conflict-free SMEM shared across both 64-row halves, eliminating
// multi-tile DRAM re-reads and doubling warp occupancy vs 240-reg k_moe_up_p_fp4.
template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_128r_fp4(MoePArgs a) {
  constexpr int TR = 128, KC = 128, KCB = 64, NCH = kDimP / KC, BMASK = 3;
  union Smem {
    struct {
      uint8_t sA[2][TR * KCB];        // 16,384 B
      uint8_t sS[2][TR * 4];          //  1,024 B
      uint32_t sW[2][2][2][4][4][32]; // 16,384 B ([buf][u][mat][nw][word0..3][lane], 0 bank conflict)
      uint32_t sWS[2][2][2][4][8];    //  1,024 B ([buf][u][mat][nw][g])
    } main;
    __nv_bfloat16 sH[TR][64 + 8];     // 18,432 B (reuses main SMEM in epilogue)
  };
  __shared__ __align__(16) Smem sm;
  __shared__ int stok[TR];
  __shared__ float srw[TR];
  __shared__ uint32_t sfl[CS ? 4 : 1][8];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rh = warp >> 2, nw = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int t_idx = (int)blockIdx.y;
  if (t_idx >= *a.ntiles) return;
  const int4 te = a.tiles[t_idx];
  const int e = te.x, base = te.y, rows = te.z;
  const int q = (int)blockIdx.x, nq = q * 4 + nw;
  const int my_rows = max(0, min(64, rows - rh * 64));
  const int mt = (my_rows + 15) >> 4;

  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  if (CS && rh == 0 && lane < 8)
    sfl[CS ? nw : 0][lane] =
        __ldg((lane < 3 || lane == 6 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + (lane < 6 ? lane % 3 : 3));
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= TR);
  const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < TR) {
    stok[tid] = tid < rows ? map_ag_tok(a.perm_tok[base + tid], a) : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sm.main.sA[0][0]);
  const uint32_t sS0 = smem_addr(&sm.main.sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + 256 * j, r = i >> 2, blk = i & 3;
      cp_async16<false>(sA0 + buf * TR * KCB + r * KCB + 16 * (blk ^ (r & BMASK)),
                        a.xq + (size_t)stok[r] * (kDimP / 2) + c * KCB + 16 * blk, r < rows, 0ULL);
    }
    if (tid < TR)
      cp_async4<false>(sS0 + buf * TR * 4 + tid * 4, a.xs + (size_t)stok[tid] * kKB1P + c * 4, tid < rows, 0ULL);
    cp_async_commit();
  };

  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = CS ? nullptr : a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = CS ? nullptr : a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  auto step_flag = [&](int p, int mat) -> bool {
    return (sfl[CS ? nw : 0][3 * mat + (p >> 5)] >> (p & 31)) & 1u;
  };
  uint4 reg_w1, reg_w3;
  uint32_t reg_s1, reg_s3;
  auto issue_w = [&](int c) {
    const int p = c * 2 + rh;
    reg_w1 = ldg128<H>(w1p + (size_t)p * 512, pol_w);
    reg_w3 = ldg128<H>(w3p + (size_t)p * 512, pol_w);
    if constexpr (CS) {
      const uint32_t* const f13 = sfl[nw];
      reg_s1 = step_flag(p, 0) ? ldg32<H>(a.w.c1.raw + raw_at13(f13, f13[6], p) + g * 4, pol_w)
                               : ldg32<H>(a.w.c1.code + cbo + p, pol_w);
      reg_s3 = step_flag(p, 1) ? ldg32<H>(a.w.c3.raw + raw_at13(f13 + 3, f13[7], p) + g * 4, pol_w)
                               : ldg32<H>(a.w.c3.code + cbo + p, pol_w);
    } else {
      reg_s1 = ldg32<H>(s1p + (size_t)p * 32, pol_w);
      reg_s3 = ldg32<H>(s3p + (size_t)p * 32, pol_w);
    }
  };
  auto store_w = [&](int buf, int c) {
    const int p = c * 2 + rh;
    sm.main.sW[buf][rh][0][nw][0][lane] = reg_w1.x;
    sm.main.sW[buf][rh][0][nw][1][lane] = reg_w1.y;
    sm.main.sW[buf][rh][0][nw][2][lane] = reg_w1.z;
    sm.main.sW[buf][rh][0][nw][3][lane] = reg_w1.w;
    sm.main.sW[buf][rh][1][nw][0][lane] = reg_w3.x;
    sm.main.sW[buf][rh][1][nw][1][lane] = reg_w3.y;
    sm.main.sW[buf][rh][1][nw][2][lane] = reg_w3.z;
    sm.main.sW[buf][rh][1][nw][3][lane] = reg_w3.w;
    if (t == 0) {
      uint32_t sw1 = reg_s1, sw3 = reg_s3;
      if constexpr (CS) {
        if (!step_flag(p, 0)) sw1 = ((sw1 >> g) & 0x01010101u) + a.w.c1.base4;
        if (!step_flag(p, 1)) sw3 = ((sw3 >> g) & 0x01010101u) + a.w.c3.base4;
      }
      sm.main.sWS[buf][rh][0][nw][g] = sw1;
      sm.main.sWS[buf][rh][1][nw][g] = sw3;
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  load_a(0, 0);
  issue_w(0);
  store_w(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  for (int c = 0; c < NCH; ++c) {
    const int buf = c & 1;
    if (c + 1 < NCH) {
      load_a(buf ^ 1, c + 1);
      issue_w(c + 1);
    }
    const uint8_t* A = &sm.main.sA[buf][rh * 64 * KCB];
    const uint8_t* S = &sm.main.sS[buf][rh * 64 * 4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int b0 = 2 * u, b1 = 2 * u + 1;
      const uint32_t w1x = sm.main.sW[buf][u][0][nw][0][lane];
      const uint32_t w1y = sm.main.sW[buf][u][0][nw][1][lane];
      const uint32_t w1z = sm.main.sW[buf][u][0][nw][2][lane];
      const uint32_t w1w = sm.main.sW[buf][u][0][nw][3][lane];
      const uint32_t sw1 = sm.main.sWS[buf][u][0][nw][g];
      const uint32_t w3x = sm.main.sW[buf][u][1][nw][0][lane];
      const uint32_t w3y = sm.main.sW[buf][u][1][nw][1][lane];
      const uint32_t w3z = sm.main.sW[buf][u][1][nw][2][lane];
      const uint32_t w3w = sm.main.sW[buf][u][1][nw][3][lane];
      const uint32_t sw3 = sm.main.sWS[buf][u][1][nw][g];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const int swz0 = 16 * (b0 ^ (r0 & BMASK)) + 4 * t;
        const int swz1 = 16 * (b1 ^ (r0 & BMASK)) + 4 * t;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz0);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz0);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz1);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz1);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = (uint32_t)S[ar * 4 + b0] | ((uint32_t)S[ar * 4 + b1] << 8);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w1x, w1y, sfa, sw1 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w1z, w1w, sfa, sw1 >> 16);
        mma_mxf4_k64(acc[mi][2], af0, af1, af2, af3, w3x, w3y, sfa, sw3 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][3], af0, af1, af2, af3, w3z, w3w, sfa, sw3 >> 16);
      }
    }
    if (c + 1 < NCH) {
      store_w(buf ^ 1, c + 1);
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  // Bit-exact SwiGLU + 4-lane vectorized MXFP4 epilogue (identical to k_moe_up_p_fp4)
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    if (mi < mt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = rh * 64 + mi * 16 + g + 8 * hr, col = 16 * nw + 8 * h + 2 * t;
          const float rw = srw[r];
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sm.sH[r][col]) = pack_bf16x2(v[0], v[1]);
        }
  __syncthreads();
  const int l4 = lane & 3;
  for (int u = tid >> 2; u < TR * 2; u += 64) {
    const int r = u >> 1, jb = u & 1, sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sm.sH[sr][32 * jb + 8 * l4]), v);
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const uint32_t ex = act_scale_byte_fp4(mx);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t q4 = e2m1x2_pack(v[0] * inv, v[1] * inv)
                      | (e2m1x2_pack(v[2] * inv, v[3] * inv) << 8)
                      | (e2m1x2_pack(v[4] * inv, v[5] * inv) << 16)
                      | (e2m1x2_pack(v[6] * inv, v[7] * inv) << 24);
    const uint32_t w1 = __shfl_xor_sync(0xffffffffu, q4, 1);
    const uint32_t w2 = __shfl_xor_sync(0xffffffffu, q4, 2);
    const uint32_t w3 = __shfl_xor_sync(0xffffffffu, q4, 3);
    if (r < rows && l4 == 0) {
      stg128<H>(a.hq + (size_t)(base + r) * (kInterP / 2) + q * 32 + 16 * jb, make_uint4(q4, w1, w2, w3), pol_x);
      a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}

// The fused combine for one (column block, row group) whose picks are all done: per row, the outputs
// summed in ascending expert id in fp32, then the shared expert; 16 threads per row, 8 columns each.
// The dout lines are dead afterwards and leave L2 without a write-back.
template <bool H>
__device__ void combine_group(const MoePArgs& a, int cb, int grp) {
  const int sub = threadIdx.x & 15, c0 = cb * 128 + 8 * sub;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  const int m_end = min(a.M, (grp + 1) * kGroupRows);
  for (int m0 = grp * kGroupRows; m0 < m_end; m0 += 8) {
    const int m = m0 + (threadIdx.x >> 4);
    const bool ok = m < m_end;
    int ex[kTopK], pos[kTopK];
    if (ok) {
#pragma unroll
      for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
      for (int i = 1; i < kTopK; ++i)
#pragma unroll
        for (int j = i; j > 0; --j)
          if (ex[j] < ex[j - 1]) {
            const int te = ex[j], tp = pos[j];
            ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
          }
      float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        if (pos[k] < 0) continue;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + c0));
        const uint32_t* vv = &v.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      }
      const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + c0, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      stg_f8<H>(a.y + (size_t)m * kDimP + c0, s, pol_s);
    }
    __syncwarp();
    if (ok && (sub & 7) == 0)
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        if (pos[k] >= 0)
          asm volatile("discard.global.L2 [%0], 128;" ::"l"(a.dout + (size_t)pos[k] * kDimP + c0) : "memory");
  }
}

// Down: CTA = (128 output columns, one 64-row tile of an expert), 4 warps of 2 n16 groups each; the
// tile's h rows (all of K = 576) sit in shared memory, w2 streams from global into registers.
// FUSED: column-block-major order (one column block of all picks' outputs, P x 256 B, stays in L2),
// and each CTA counts its rows into their (column block, 64-row group); the CTA that completes a
// group runs its combine. Otherwise k_moe_combine runs afterwards over outputs that went to DRAM.
// CS: w2's scales from their 1-bit code (a.w.c2), as in k_moe_up_p; the flags read before the h rows.
template <bool FUSED, bool H, bool CS = false, int TR = kTileRows>
__device__ __forceinline__ void k_moe_down_p_body(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP, MT = TR / 16;  // 9 steps in 3 batches
  static_assert(TR % 16 == 0 && TR <= kTileRows, "TR tile geometry");
  __shared__ __align__(16) uint8_t sA[TR * LDA];  // also the bf16 output staging
  __shared__ uint8_t sS[TR * kKB2P];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int ng = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x);  // output columns ng*128 .. +127
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= TR), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t* cp[2] = {};  // CS: this warp's two tiles' code blocks and raw flags (bit p: step p)
  uint32_t fl[2] = {};
  if constexpr (CS)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      cp[i] = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cp[i] + kP2P);
    }
  const uint32_t sA0 = smem_addr(sA);
  const int r_lim = mt * 16;  // skip dead m16 activation rows on partial tiles (bit-identical)
  for (int i = tid; i < r_lim * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < r_lim * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = CS ? nullptr : a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (CS)
          s[u][i] = ldg32_sel<H>(fl[i] >> p0, 1u << u, a.w.c2.raw + raw_at2(fl[i], p0 + u) + g * 4, cp[i] + p0 + u, pol_w);
        else
          s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[MT][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[u][i] = s[u][i];
        if constexpr (CS)
          if (!(fl[i] >> (p0 + u) & 1u)) sw[u][i] = ((s[u][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        uint32_t af[MT][4], sfa[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            uint32_t b0, b1;
            e2m1x8_expand(word, b0, b1);
            const uint32_t sfbw = sw[u][i];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
  };
  load_w(wa, sa, 0);
  load_w(wb, sb, KU);
  // L2 prefetch final w2/s2 batch (2*KU..3*KU-1) ahead of wait+compute so small-mt tiles don't stall on batch 2
  if (lane < 24) {
    const int pi = lane >> 3, li = lane & 7;  // 3 steps x 8 cache lines (1024B = 2 tiles of 512B)
    prefetch_l2(a.w.w2 + (size_t)e * kW2P + (size_t)(nq0 + (li >> 2)) * kP2P * 512 + (size_t)(2 * KU + pi) * 512 +
                (li & 3) * 128);
  }
  if constexpr (!CS)
    if (lane < 2) prefetch_l2(a.w.s2 + (size_t)e * kS2P + (size_t)(nq0 + lane) * kP2P * 32 + (size_t)(2 * KU) * 32);
  cp_async_wait<0>();
  __syncthreads();
  compute(wa, sa, 0);
  load_w(wa, sa, 2 * KU);
  compute(wb, sb, KU);
  compute(wa, sa, 2 * KU);
  __syncthreads();

  // bf16 outputs through shared memory (over sA), then 16-byte stores of whole 256-byte row pieces
  constexpr int LDO = 128 + 8;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    if (mi < mt)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = mi * 16 + g, c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
    }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
  if constexpr (FUSED) {
    __shared__ int sgrp[TR], nsgrp;
    if (tid == 0) nsgrp = 0;
    __syncthreads();  // every thread's stores precede the releases below
    const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
    if (tid < rows) {
      const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
      const int target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
      __threadfence();
      if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
        __threadfence();
        sgrp[atomicAdd(&nsgrp, 1)] = grp;
      }
    }
    __syncthreads();
    for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
  }
}


template <bool FUSED, bool H, bool CS = false, int TR = kTileRows>
__global__ void __launch_bounds__(128) k_moe_down_p(MoePArgs a) {
  k_moe_down_p_body<FUSED, H, CS, TR>(a);
}

template <bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128, 4) k_moe_down_p16(MoePArgs a) {
  k_moe_down_p_body<FUSED, H, CS, 16>(a);
}

// 4-CTA/SM grouped-column-block down kernel for TR=16 (wide decode R=17..96 & ced_replay M=128):
// loads the 16-row tile's hq/hs ONCE into static SMEM (~13.9 KB) and streams a.gcb consecutive 128-col
// blocks continuously with D=3 lookahead (supporting CS 1-bit scale codes). 0-ULP bit-identical to k_moe_down_p16.
template <int D, bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128, 4) k_moe_down_g16(MoePArgs a) {
  constexpr int TR = 16, LDA = kInterP, LDO = 128 + 8, NS = kP2P;
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  __shared__ __align__(16) uint8_t sA[TR * LDA];
  __shared__ __align__(16) uint8_t sS[TR * kKB2P];
  __shared__ __align__(16) __nv_bfloat16 sO[TR][LDO];
  __shared__ int sgrp[TR], nsgrp;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= TR);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < TR * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < TR * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  const int nq_base = cb1 * 8 + 2 * warp;
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)nq_base * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = CS ? nullptr : a.w.s2 + (size_t)e * kS2P + ((size_t)nq_base * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + nq_base) * kB2P) : nullptr;
  uint32_t fl_cur[2] = {0, 0}, fl_nxt[2] = {0, 0};
  if constexpr (CS) {
#pragma unroll
    for (int i = 0; i < 2; ++i) fl_cur[i] = __ldg(c0 + (size_t)i * kB2P + kP2P);
  }
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p, const uint32_t (&fl)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS)
        s[j][i] = ldg32_sel<H>(fl[i] >> p, 1u, a.w.c2.raw + raw_at2(fl[i], p) + g * 4,
                               c0 + (size_t)(8 * b + i) * kB2P + p, pol_w);
      else
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j, fl_cur);
  cp_async_wait<0>();
  __syncthreads();
  for (int b = 0; b < nb; ++b) {
    if constexpr (CS) {
      if (b + 1 < nb) {
#pragma unroll
        for (int i = 0; i < 2; ++i) fl_nxt[i] = __ldg(c0 + (size_t)(8 * (b + 1) + i) * kB2P + kP2P);
      }
    }
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int j = p % D;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!((fl_cur[i] >> p) & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        const int off = 32 * (unit ^ ((g >> 1) & 1)) + 8 * t;
        const uint2 lo = *reinterpret_cast<const uint2*>(sA + g * LDA + off);
        const uint2 hi = *reinterpret_cast<const uint2*>(sA + (g + 8) * LDA + off);
        const uint32_t sfa = sS[(g + 8 * (lane & 1)) * kKB2P + unit];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            if (h == 0) {
              if (blk == 0) mma_e4m3_e2m1_b<0>(acc[2 * i + h], lo.x, hi.x, lo.y, hi.y, b0, b1, sfa, sw[i]);
              else mma_e4m3_e2m1_b<1>(acc[2 * i + h], lo.x, hi.x, lo.y, hi.y, b0, b1, sfa, sw[i]);
            } else {
              if (blk == 0) mma_e4m3_e2m1_b<2>(acc[2 * i + h], lo.x, hi.x, lo.y, hi.y, b0, b1, sfa, sw[i]);
              else mma_e4m3_e2m1_b<3>(acc[2 * i + h], lo.x, hi.x, lo.y, hi.y, b0, b1, sfa, sw[i]);
            }
          }
      }
      const int next_b = b + (p + D) / NS;
      if (next_b < nb) load(j, next_b, (p + D) % NS, next_b == b ? fl_cur : fl_nxt);
    }
    if constexpr (CS) {
      fl_cur[0] = fl_nxt[0];
      fl_cur[1] = fl_nxt[1];
    }
    const int ng = cb1 + b;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[g][c]) = pack_bf16x2(acc[j][0], acc[j][1]);
      *reinterpret_cast<uint32_t*>(&sO[g + 8][c]) = pack_bf16x2(acc[j][2], acc[j][3]);
    }
    __syncthreads();
    for (int i = tid; i < rows * 16; i += 128) {
      const int r = i >> 4, c8 = i & 15;
      stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
                *reinterpret_cast<const uint4*>(&sO[r][8 * c8]), pol_o);
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __threadfence();
      __syncthreads();
      if (tid < rows) {
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

// Down, a CTA per (tile, a.gcb column blocks of 128): the tile's h rows go to shared memory once, w2
// streams from global into registers D steps of 64 k ahead with no break between column blocks, and
// each block's bf16 outputs leave through shared memory, 32 rows at a time, while the next block's
// first weights are in flight (46.7 KB of shared memory: 2 CTAs per SM, as k_moe_down_p). FUSED as in
// k_moe_down_p: the grid runs column group by column group, and the CTA that completes a (column
// block, 64-row group) runs its combine. Every output is k_moe_down_p's sum, in its order.
constexpr int kDownGSmem = kTileRows * kInterP + kTileRows * kKB2P + 32 * (128 + 8) * 2;

template <int D, bool FUSED, bool H>
__global__ void __launch_bounds__(128) k_moe_down_g(MoePArgs a) {
  constexpr int LDA = kInterP, LDO = 128 + 8, NS = kP2P;  // 9 steps of 64 k per column block
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                                                          // [64][576] h
  uint8_t* sS = dsm + kTileRows * LDA;                                                        // [64][18]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P);  // [32][LDO]
  __shared__ int sgrp[kTileRows], nsgrp;  // FUSED: the row groups a block completed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // FUSED: this thread's row (tid < rows), its 64-row group and the picks that complete the group
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  // this warp's first n16 group of the CTA's first column block; group i of block b is 8 b + i past it
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfbw = s[j][i];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
      // the slot's next step: D past this one, in this block or the next
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int ng = cb1 + b;
    // bf16 outputs through shared memory, 32 rows at a time, then 16-byte stores of whole 256-byte
    // row pieces
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * hf >= rows) break;
      __syncthreads();  // sO is free, and the previous block's combines have read nsgrp
#pragma unroll
      for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      __syncthreads();
      const int n = min(32, rows - 32 * hf);
      for (int i = tid; i < n * 16; i += 128) {
        const int r = i >> 4, c8 = i & 15;
        stg128<H>(a.dout + (size_t)(base + 32 * hf + r) * kDimP + ng * 128 + 8 * c8,
                  *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
      }
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();  // every thread's stores precede the releases below
      if (tid < rows) {
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

template <bool H>
__global__ void __launch_bounds__(128) k_moe_combine(MoePArgs a) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
  for (int c = a.cb0 * 16 + threadIdx.x; c < (a.cb0 + a.ncb) * 16; c += 128) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      if (pos[k] < 0) continue;
      const uint4 v = ldg128<H>(a.dout + (size_t)pos[k] * kDimP + 8 * c, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    }
    const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + 8 * c, pol_s);
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    stg_f8<H>(a.y + (size_t)m * kDimP + 8 * c, s, pol_s);
  }
}

// The combine fused into the reduce-scatter of its output (moe_combine_rs). A quarter (rank k's rows
// [k rq, (k + 1) rq) of the column group) is one stream of rq * cols fp32, posted in pieces of up to
// cap / 4 bytes as comm's bulk reduce-scatter posts them, with its pipeline: piece i + 1 summed into
// its send buffer while i travels, then i reduced and i + 2 summed in. A send buffer's 16 bytes are
// four columns of a row: its six outputs in ascending expert id, then the shared expert, in fp32 from
// 0 as k_moe_combine adds them (zeros past M). This rank's quarter of the four contributions is summed
// in rank order (comm's sum4_f32) and rounded to bf16.
struct CombRsArgs {
  const __nv_bfloat16 *dout, *shout, *sh_sub;
  const int* pos_srt;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

template <bool kBf16Wire>
__global__ void __launch_bounds__(256) k_moe_combine_rs(comm::DevChannel ch, CombRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr size_t kElemB = kBf16Wire ? 2 : 4;
  const size_t qbytes = (size_t)a.rq * a.cols * kElemB, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto sums4 = [&](int m, int col) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint2 v[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint2*>(a.dout + (size_t)pos[k] * kDimP + col));
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
      if (a.shout) {
        const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
        s[0] += bf16_lo(sv.x), s[1] += bf16_hi(sv.x), s[2] += bf16_lo(sv.y), s[3] += bf16_hi(sv.y);
      }
    }
    return make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3]));
  };
  auto sums8_bf16 = [&](int m, int col) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint4 v[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + col));
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
        s[4] += bf16_lo(v[k].z), s[5] += bf16_hi(v[k].z), s[6] += bf16_lo(v[k].w), s[7] += bf16_hi(v[k].w);
      }
      if (a.shout) {
        const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
        s[0] += bf16_lo(sv.x), s[1] += bf16_hi(sv.x), s[2] += bf16_lo(sv.y), s[3] += bf16_hi(sv.y);
        s[4] += bf16_lo(sv.z), s[5] += bf16_hi(sv.z), s[6] += bf16_lo(sv.w), s[7] += bf16_hi(sv.w);
      }
    }
    return make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]),
                      pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7]));
  };
  auto sums8_f32 = [&](int m, int col, uint4& o0, uint4& o1) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint4 v[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) v[k] = __ldcs(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + col));
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
        s[4] += bf16_lo(v[k].z), s[5] += bf16_hi(v[k].z), s[6] += bf16_lo(v[k].w), s[7] += bf16_hi(v[k].w);
      }
      if (a.shout) {
        const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
        s[0] += bf16_lo(sv.x), s[1] += bf16_hi(sv.x), s[2] += bf16_lo(sv.y), s[3] += bf16_hi(sv.y);
        s[4] += bf16_lo(sv.z), s[5] += bf16_hi(sv.z), s[6] += bf16_lo(sv.w), s[7] += bf16_hi(sv.w);
      }
    }
    o0 = make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3]));
    o1 = make_uint4(__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7]));
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    if constexpr (!kBf16Wire) {
      if ((pl & 1u) == 0 && (((i * piece) / 4) & 7u) == 0) {
        const uint32_t pl2 = pl >> 1;
        for (uint32_t j2 = t0; j2 < pl2; j2 += stride) {
          const size_t e = (i * piece + (size_t)j2 * 32) / 4;
          const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
          for (int k = 0; k < 4; k++) {
            uint4 o0, o1;
            sums8_f32(k * a.rq + r, col, o0, o1);
            sb[(size_t)k * pl + 2 * j2] = o0;
            sb[(size_t)k * pl + 2 * j2 + 1] = o1;
          }
        }
        return;
      }
    }
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / kElemB;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
      for (int k = 0; k < 4; k++)
        sb[(size_t)k * pl + j] = kBf16Wire ? sums8_bf16(k * a.rq + r, col) : sums4(k * a.rq + r, col);
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / kElemB;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      if constexpr (!kBf16Wire) {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        if (a.sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(a.sh_sub + (size_t)r * a.ld_out + col);
          v.x += bf16_lo(sv.x), v.y += bf16_hi(sv.x), v.z += bf16_lo(sv.y), v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      } else {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        if (a.sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                       pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

// Fire-and-forget coalesced L2 atomic adds (sm_90+/sm_121a PTX).
__device__ __forceinline__ void red_add_f32x2(float* p, float v0, float v1) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v0), "f"(v1) : "memory");
}
__device__ __forceinline__ void red_add_bf16x2_raw(__nv_bfloat16* p, uint32_t pk) {
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(p), "r"(pk) : "memory");
}
__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat16* p, float v0, float v1) {
  red_add_bf16x2_raw(p, pack_bf16x2(v0, v1));
}

// Direct L2-resident atomic-strip down kernel: accumulates routed expert outputs straight into
// y_strip [M][cols] (fp32 or bf16, zeroed before launch) with zero b.dout DRAM traffic.
constexpr int kDownAtSmem = kTileRows * kInterP + kTileRows * kKB2P + kTileRows * 4;

template <int D, bool H, bool CS, bool kBf16Strip>
__global__ void __launch_bounds__(128) k_moe_down_g_at(MoePArgs a, void* __restrict__ y_strip_v, int strip_cols) {
  constexpr int LDA = kInterP, NS = kP2P;
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < rows) sTok[tid] = a.perm_tok[base + tid];
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // Preload 1-bit scale code flags into SMEM (eliminates STACK:80 local spill!)
  __shared__ uint32_t sfl[CS ? 4 : 1][10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    if (lane < nb) {
      sfl[CS ? warp : 0][lane][0] = __ldg(c0 + (size_t)(8 * lane + 0) * kB2P + kP2P);
      sfl[CS ? warp : 0][lane][1] = __ldg(c0 + (size_t)(8 * lane + 1) * kB2P + kP2P);
    }
    __syncwarp();
  }
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = CS ? nullptr : a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS) {
        const uint32_t fw = sfl[CS ? warp : 0][b][i];
        s[j][i] = ldg32_sel<H>(fw, 1u << p, a.w.c2.raw + raw_at2(fw, p) + g * 4,
                               c0 + (size_t)(8 * b + i) * kB2P + p, pol_w);
      } else {
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
      }
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!(sfl[CS ? warp : 0][b][i] >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfbw = sw[i];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int c_off = (cb1 - a.cb0 + b) * 128 + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      if (r0 < rows) {
        const size_t idx0 = (size_t)sTok[r0] * strip_cols + c_off;
        if constexpr (kBf16Strip) {
          __nv_bfloat16* p0 = static_cast<__nv_bfloat16*>(y_strip_v) + idx0;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_bf16x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        } else {
          float* p0 = static_cast<float*>(y_strip_v) + idx0;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        }
      }
      if (r1 < rows) {
        const size_t idx1 = (size_t)sTok[r1] * strip_cols + c_off;
        if constexpr (kBf16Strip) {
          __nv_bfloat16* p1 = static_cast<__nv_bfloat16*>(y_strip_v) + idx1;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_bf16x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        } else {
          float* p1 = static_cast<float*>(y_strip_v) + idx1;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  }
}

// Blackwell native 488-TFLOPS MXFP4 x MXFP4 atomic-strip down kernel (DSGB10_PF_MOE_FP4=1).
// Stride 304 = 288 + 16 B (76 banks = 12 mod 32) gives 0 shared-memory bank conflicts and halves SMEM (20.9 KB).
constexpr int kInterP4 = kInterP / 2;
constexpr int kDownAtFp4Ld = kInterP4 + 16;  // 304 bytes
constexpr int kDownAtFp4Ldo = 128 + 8;
constexpr int kDownAtFp4Smem = kTileRows * kDownAtFp4Ld + kTileRows * kKB2P + kTileRows * 4 + 32 * kDownAtFp4Ldo * 2;

template <int D, bool H, bool CS, bool kBf16Strip>
__global__ void __launch_bounds__(128) k_moe_down_g_at_fp4(MoePArgs a, void* __restrict__ y_strip_v, int strip_cols) {
  constexpr int LDA = kDownAtFp4Ld, NS = kP2P;
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < rows) sTok[tid] = a.perm_tok[base + tid];
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P, blk = i % kKB2P;
    cp_async16<H>(sA0 + r * LDA + 16 * blk,
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP4 + 16 * blk, r < rows, pol_h);
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + blk] : 127;
  }
  cp_async_commit();
  __shared__ uint32_t sfl[CS ? 4 : 1][10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    if (lane < nb) {
      sfl[CS ? warp : 0][lane][0] = __ldg(c0 + (size_t)(8 * lane + 0) * kB2P + kP2P);
      sfl[CS ? warp : 0][lane][1] = __ldg(c0 + (size_t)(8 * lane + 1) * kB2P + kP2P);
    }
    __syncwarp();
  }
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = CS ? nullptr : a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS) {
        const uint32_t fw = sfl[CS ? warp : 0][b][i];
        s[j][i] = ldg32_sel<H>(fw, 1u << p, a.w.c2.raw + raw_at2(fw, p) + g * 4,
                               c0 + (size_t)(8 * b + i) * kB2P + p, pol_w);
      } else {
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
      }
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  for (int b = 0; b < nb; ++b) {
    [[maybe_unused]] const uint32_t fl0 = CS ? sfl[CS ? warp : 0][b][0] : 0u;
    [[maybe_unused]] const uint32_t fl1 = CS ? sfl[CS ? warp : 0][b][1] : 0u;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!((i ? fl1 : fl0) >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const int b0 = 2 * p, b1 = 2 * p + 1;
      uint32_t af[4][4], sfa[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b0 + 4 * t);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b0 + 4 * t);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b1 + 4 * t);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        sfa[mi] = (uint32_t)sS[ar * kKB2P + b0] | ((uint32_t)sS[ar * kKB2P + b1] << 8);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t sfb0 = sw[i] & 0xFFFFu, sfb1 = sw[i] >> 16;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
          if (mi < mt) {
            mma_mxf4_k64(acc[mi][2 * i + 0], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[j][i].x, w[j][i].y, sfa[mi], sfb0);
            mma_mxf4_k64(acc[mi][2 * i + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[j][i].z, w[j][i].w, sfa[mi], sfb1);
          }
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    if constexpr (kBf16Strip) {
      __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P + kTileRows * 4);
      const int c_base = (cb1 - a.cb0 + b) * 128;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if (32 * hf >= rows) break;
        __syncthreads();
#pragma unroll
        for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
            *reinterpret_cast<uint32_t*>(&sO[r * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<uint32_t*>(&sO[(r + 8) * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
          }
        __syncthreads();
        const int n = min(32, rows - 32 * hf);
        for (int r = warp; r < n; r += 4) {
          __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[32 * hf + r] * strip_cols + c_base;
          const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sO[r * kDownAtFp4Ldo]);
          red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
          red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
        }
      }
    } else {
      const int c_off = (cb1 - a.cb0 + b) * 128 + 32 * warp + 2 * t;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        if (r0 < rows) {
          float* p0 = static_cast<float*>(y_strip_v) + (size_t)sTok[r0] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        }
        if (r1 < rows) {
          float* p1 = static_cast<float*>(y_strip_v) + (size_t)sTok[r1] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  }
}


// Wave 2A: 4-CTA/SM zero-bank-conflict BF16-strip MXFP4 down kernel (24,192 B SMEM, REG<=128, STACK:0).
// LDA=288 with 1-bit XOR swizzle (blk ^ ((r >> 2) & 1)) eliminates bank conflicts at 4 CTAs/SM;
// streaming w2/s2/c2 (evict_first) + adaptive hq L2 policy (normal when nb==1 so hq+2*strip fit in 24MB L2,
// evict_first when nb>=2 so y_strip owns L2) eliminates L2 thrashing.
constexpr int kDownAtFp4Ld4Cta = kInterP4;  // 288 B
constexpr int kDownAtFp4Smem4Cta =
    kTileRows * kDownAtFp4Ld4Cta + kTileRows * kKB2P + kTileRows * 4 + 16 * kDownAtFp4Ldo * 2;  // 24,192 B

template <bool CS, bool H_EV1>
__global__ void __launch_bounds__(128, 4)
k_moe_down_g_at_fp4_bf16(MoePArgs a, __nv_bfloat16* __restrict__ y_strip, int strip_cols) {
  constexpr int D = 2, LDA = kDownAtFp4Ld4Cta, NS = kP2P;
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P + kTileRows * 4);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) >> 4;
  const uint64_t pol_h = H_EV1 ? l2_policy(1) : 0ULL;
  if (tid < rows) sTok[tid] = a.perm_tok[base + tid];
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P, blk = i % kKB2P;
    const int swz_blk = blk ^ ((r >> 2) & 1);
    cp_async16<H_EV1>(sA0 + r * LDA + 16 * swz_blk,
                      a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP4 + 16 * blk, r < rows, pol_h);
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + blk] : 127;
  }
  cp_async_commit();
  __shared__ uint32_t sfl[CS ? 4 : 1][10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    if (lane < nb) {
      sfl[CS ? warp : 0][lane][0] = __ldg(c0 + (size_t)(8 * lane + 0) * kB2P + kP2P);
      sfl[CS ? warp : 0][lane][1] = __ldg(c0 + (size_t)(8 * lane + 1) * kB2P + kP2P);
    }
    __syncwarp();
  }
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = CS ? nullptr : a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg_stream128(w0 + st * 512);
      if constexpr (CS) {
        const uint32_t fw = sfl[CS ? warp : 0][b][i];
        s[j][i] = ldg32_sel<false>(fw, 1u << p, a.w.c2.raw + raw_at2(fw, p) + g * 4,
                                   c0 + (size_t)(8 * b + i) * kB2P + p, 0ULL);
      } else {
        s[j][i] = ldg_stream32(s0 + st * 32);
      }
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  const int swz_bit = (g >> 2) & 1;
  auto do_block = [&]<int ODD>(int b) {
    [[maybe_unused]] const uint32_t fl0 = CS ? sfl[CS ? warp : 0][b][0] : 0u;
    [[maybe_unused]] const uint32_t fl1 = CS ? sfl[CS ? warp : 0][b][1] : 0u;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int j = (p + ODD) & 1;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!((i ? fl1 : fl0) >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const int b0 = 2 * p, b1 = 2 * p + 1;
      const int sb0 = b0 ^ swz_bit, sb1 = b1 ^ swz_bit;
      const uint32_t sfb00 = sw[0] & 0xFFFFu, sfb01 = sw[0] >> 16;
      const uint32_t sfb10 = sw[1] & 0xFFFFu, sfb11 = sw[1] >> 16;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * sb0 + 4 * t);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * sb0 + 4 * t);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * sb1 + 4 * t);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * sb1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = (uint32_t)sS[ar * kKB2P + b0] | ((uint32_t)sS[ar * kKB2P + b1] << 8);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[j][0].x, w[j][0].y, sfa, sfb00);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[j][0].z, w[j][0].w, sfa, sfb01);
        mma_mxf4_k64(acc[mi][2], af0, af1, af2, af3, w[j][1].x, w[j][1].y, sfa, sfb10);
        mma_mxf4_k64(acc[mi][3], af0, af1, af2, af3, w[j][1].z, w[j][1].w, sfa, sfb11);
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int c_base = (cb1 - a.cb0 + b) * 128;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (16 * mi >= rows) break;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = 32 * warp + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(&sO[g * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(&sO[(g + 8) * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
      }
      __syncthreads();
      const int n = min(16, rows - 16 * mi);
      for (int r = warp; r < n; r += 4) {
        __nv_bfloat16* dst = y_strip + (size_t)sTok[16 * mi + r] * strip_cols + c_base;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sO[r * kDownAtFp4Ldo]);
        red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
        red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
      }
    }
  };
  for (int b = 0; b < nb; ++b) {
    if (b & 1) do_block.template operator()<1>(b);
    else do_block.template operator()<0>(b);
  }
}

__device__ __forceinline__ void red_add_bf16x8(__nv_bfloat16* p, uint4 v) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// Wave 3A: Register-stationary w2 + 128-bit v4.bf16x2 L2 atomic down kernel (256 threads = 8 warps, 2 CTAs/SM,
// 24,192 B SMEM, <=114 reg, STACK:0, 0 odd-UR LDGSTS, bit-exact with k_moe_down_g_at_fp4_bf16).
// Pins one 128-col x 576-K block of w2 (36,864 B = 36 regs/thread) in registers ONCE per up to 256 rows with
// L2::evict_first so w2 is read 1.0x from DRAM and hq + y_strip remain L2-resident across all strips.
constexpr int kDownRegSmem = 2 * 32 * kInterP4 + 2 * 32 * kKB2P + 2 * 32 * 4 + 16 * kDownAtFp4Ldo * 2;  // 24,192 B

template <bool CS>
__global__ void __launch_bounds__(256, 2)
k_moe_down_reg_fp4_bf16(MoePArgs a, __nv_bfloat16* __restrict__ y_strip, int strip_cols) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int t_idx = (int)blockIdx.y;
  if (t_idx >= *a.ntiles) return;
  const int4 tk = a.tiles[t_idx];
  const int e = tk.x, base = tk.y, c = tk.z;
  const int b = (int)blockIdx.x;
  const int cb = a.cb0 + b;
  const uint64_t pol_ef = l2_policy(1);

  constexpr int offA1 = 32 * kInterP4;
  constexpr int offS0 = 2 * 32 * kInterP4;
  constexpr int offS1 = offS0 + 32 * kKB2P;
  constexpr int offT0 = offS1 + 32 * kKB2P;
  constexpr int offT1 = offT0 + 32 * 4;
  constexpr int offO  = offT1 + 32 * 4;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sm + offO);

  auto stage_rows = [&](int buf, int rstart) {
    const int nr = min(32, c - rstart);
    const uint32_t dstA = smem_addr(sm + (buf ? offA1 : 0));
    uint8_t* dstS = sm + (buf ? offS1 : offS0);
    int* dstT = reinterpret_cast<int*>(sm + (buf ? offT1 : offT0));
    for (int i = tid; i < 32 * kKB2P; i += 256) {
      const int r = i / kKB2P, blk = i % kKB2P;
      const int swz_blk = blk ^ ((r >> 2) & 1);
      cp_async16<false>(dstA + r * kInterP4 + 16 * swz_blk,
                        a.hq + (size_t)(base + rstart + (r < nr ? r : 0)) * kInterP4 + 16 * blk, r < nr, 0ULL);
      dstS[i] = r < nr ? a.hs[(size_t)(base + rstart + r) * kKB2P + blk] : 127;
    }
    if (tid < nr) dstT[tid] = a.perm_tok[base + rstart + tid];
    cp_async_commit();
  };
  stage_rows(0, 0);

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb * 8 + warp) * kP2P * 32 + lane) * 16;
  const uint8_t* sc0 = CS ? nullptr : a.w.s2 + (size_t)e * kS2P + ((size_t)(cb * 8 + warp) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + cb * 8 + warp) * kB2P) : nullptr;
  const uint32_t fl = CS ? ldg32<true>(c0 + kP2P, pol_ef) : 0u;

  uint4 wreg[kP2P];
  uint32_t sw[kP2P];
#pragma unroll
  for (int p = 0; p < kP2P; ++p) {
    wreg[p] = ldg128<true>(w0 + (size_t)p * 512, pol_ef);
    if constexpr (CS) {
      if ((fl >> p) & 1u)
        sw[p] = ldg32<true>(a.w.c2.raw + raw_at2(fl, p) + g * 4, pol_ef);
      else
        sw[p] = ((ldg32<true>(c0 + p, pol_ef) >> g) & 0x01010101u) + a.w.c2.base4;
    } else {
      sw[p] = ldg32<true>(sc0 + (size_t)p * 32, pol_ef);
    }
  }

  const int swz_bit = (g >> 2) & 1;
  const int c_base = b * 128;
  int buf = 0;
  for (int rstart = 0; rstart < c; rstart += 32) {
    const int nr = min(32, c - rstart);
    const bool has_next = (rstart + 32 < c);
    if (has_next) stage_rows(buf ^ 1, rstart + 32);
    if (has_next) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    const uint8_t* curA = sm + (buf ? offA1 : 0);
    const uint8_t* curS = sm + (buf ? offS1 : offS0);
    const int* curTok = reinterpret_cast<const int*>(sm + (buf ? offT1 : offT0));
    const int mt = (nr + 15) >> 4;

    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 2; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      const int b0 = 2 * p, b1 = 2 * p + 1;
      const int sb0 = b0 ^ swz_bit, sb1 = b1 ^ swz_bit;
      const uint32_t sfb0 = sw[p] & 0xFFFFu, sfb1 = sw[p] >> 16;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * kInterP4 + 16 * sb0 + 4 * t);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * kInterP4 + 16 * sb0 + 4 * t);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * kInterP4 + 16 * sb1 + 4 * t);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * kInterP4 + 16 * sb1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = (uint32_t)curS[ar * kKB2P + b0] | ((uint32_t)curS[ar * kKB2P + b1] << 8);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, wreg[p].x, wreg[p].y, sfa, sfb0);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, wreg[p].z, wreg[p].w, sfa, sfb1);
      }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      if (16 * mi >= nr) break;
      if (mi > 0) __syncthreads();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = 16 * warp + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(&sO[g * kDownAtFp4Ldo + col]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(&sO[(g + 8) * kDownAtFp4Ldo + col]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
      }
      __syncthreads();
      const int n = min(16, nr - 16 * mi);
      const int r = tid >> 4, c8 = (tid & 15) * 8;
      if (r < n) {
        __nv_bfloat16* dst = y_strip + (size_t)curTok[16 * mi + r] * strip_cols + c_base + c8;
        red_add_bf16x8(dst, *reinterpret_cast<const uint4*>(&sO[r * kDownAtFp4Ldo + c8]));
      }
    }
    if (has_next) __syncthreads();
    buf ^= 1;
  }
}

struct StripRsArgs {
  const void* y_strip;
  const __nv_bfloat16 *shout, *sh_sub;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

template <bool kBf16Strip, bool kBf16Wire, bool kZero>
__global__ void __launch_bounds__(256) k_moe_strip_rs(comm::DevChannel ch, StripRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr size_t kElemB = kBf16Wire ? 2 : 4;
  const size_t qbytes = (size_t)a.rq * a.cols * kElemB, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    if constexpr (!kBf16Strip && !kBf16Wire) {
      if (!a.shout) {
        const size_t q_u4 = (size_t)a.rq * (a.cols / 4);
        const size_t p_u4 = i * (piece / 16);
        const size_t max_u4 = (size_t)a.M * (a.cols / 4);
        uint4* ys = reinterpret_cast<uint4*>(const_cast<void*>(a.y_strip));
        const int lane = threadIdx.x & 31;
        const bool aligned128 = ((reinterpret_cast<uintptr_t>(ys) & 127u) == 0);
        for (int k = 0; k < 4; ++k) {
          const size_t base = (size_t)k * q_u4 + p_u4;
          uint4* dst = sb + (size_t)k * pl;
          for (uint32_t j = t0; j < pl; j += stride) {
            const size_t idx = base + j;
            if (idx < max_u4) {
              if constexpr (kZero) {
                dst[j] = ys[idx];
                ys[idx] = make_uint4(0, 0, 0, 0);
              } else {
                dst[j] = __ldcs(ys + idx);
              }
            } else {
              dst[j] = make_uint4(0, 0, 0, 0);
            }
            if constexpr (!kZero) {
              __syncwarp(__activemask());
              if (aligned128 && (lane & 7) == 0 && idx < max_u4)
                asm volatile("discard.global.L2 [%0], 128;" ::"l"(ys + idx) : "memory");
            }
          }
        }
        return;
      }
    }
    if constexpr (kBf16Strip && kBf16Wire) {
      if (!a.shout) {
        // Pure contiguous streaming copy: quarter k of y_strip [M][cols] is contiguous in memory!
        const size_t q_u4 = (size_t)a.rq * (a.cols / 8);
        const size_t p_u4 = i * (piece / 16);
        const size_t max_u4 = (size_t)a.M * (a.cols / 8);
        uint4* ys = reinterpret_cast<uint4*>(const_cast<void*>(a.y_strip));
        const int lane = threadIdx.x & 31;
        const bool aligned128 = ((reinterpret_cast<uintptr_t>(ys) & 127u) == 0);
        for (int k = 0; k < 4; ++k) {
          const size_t base = (size_t)k * q_u4 + p_u4;
          uint4* dst = sb + (size_t)k * pl;
          for (uint32_t j = t0; j < pl; j += stride) {
            const size_t idx = base + j;
            if (idx < max_u4) {
              if constexpr (kZero) {
                dst[j] = ys[idx];
                ys[idx] = make_uint4(0, 0, 0, 0);
              } else {
                dst[j] = __ldcs(ys + idx);
              }
            } else {
              dst[j] = make_uint4(0, 0, 0, 0);
            }
            if constexpr (!kZero) {
              // Drop dead dirty y_strip cache lines from L2 immediately (0 DRAM writeback traffic!).
              // piece is 128B-aligned (multiple of 8 uint4s), cols is 128-bf16 (256B)-aligned, so every
              // 8-lane sub-warp covers one exact 128B line with uniform (j < pl) and (idx < max_u4).
              __syncwarp(__activemask());
              if (aligned128 && (lane & 7) == 0 && idx < max_u4)
                asm volatile("discard.global.L2 [%0], 128;" ::"l"(ys + idx) : "memory");
            }
          }
        }
        return;
      }
    }
    for (int k = 0; k < 4; ++k) {
      uint4* dst = sb + (size_t)k * pl;
      for (uint32_t j = t0; j < pl; j += stride) {
        const size_t e = (i * piece + (size_t)j * 16) / kElemB;
        const int r = (int)(e / a.cols), lc = (int)(e % a.cols), col = a.c0 + lc;
        const int m = k * a.rq + r;
        uint4 outv = make_uint4(0, 0, 0, 0);
        if (m < a.M) {
          if constexpr (kBf16Strip && kBf16Wire) {
            uint4* yp = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(const_cast<void*>(a.y_strip)) +
                                                 (size_t)m * a.cols + lc);
            outv = kZero ? *yp : __ldcs(yp);
            if constexpr (kZero) *yp = make_uint4(0, 0, 0, 0);
            const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
            outv = make_uint4(pack_bf16x2(bf16_lo(outv.x) + bf16_lo(sv.x), bf16_hi(outv.x) + bf16_hi(sv.x)),
                              pack_bf16x2(bf16_lo(outv.y) + bf16_lo(sv.y), bf16_hi(outv.y) + bf16_hi(sv.y)),
                              pack_bf16x2(bf16_lo(outv.z) + bf16_lo(sv.z), bf16_hi(outv.z) + bf16_hi(sv.z)),
                              pack_bf16x2(bf16_lo(outv.w) + bf16_lo(sv.w), bf16_hi(outv.w) + bf16_hi(sv.w)));
          } else if constexpr (kBf16Strip && !kBf16Wire) {
            uint2* yp = reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(const_cast<void*>(a.y_strip)) +
                                                 (size_t)m * a.cols + lc);
            const uint2 v = kZero ? *yp : __ldcs(yp);
            if constexpr (kZero) *yp = make_uint2(0, 0);
            float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x), f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
            if (a.shout) {
              const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
              f0 += bf16_lo(sv.x), f1 += bf16_hi(sv.x), f2 += bf16_lo(sv.y), f3 += bf16_hi(sv.y);
            }
            outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
          } else if constexpr (!kBf16Strip && !kBf16Wire) {
            uint4* yp = reinterpret_cast<uint4*>(static_cast<float*>(const_cast<void*>(a.y_strip)) +
                                                 (size_t)m * a.cols + lc);
            outv = kZero ? *yp : __ldcs(yp);
            if constexpr (kZero) *yp = make_uint4(0, 0, 0, 0);
            if (a.shout) {
              const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
              float f0 = __uint_as_float(outv.x) + bf16_lo(sv.x);
              float f1 = __uint_as_float(outv.y) + bf16_hi(sv.x);
              float f2 = __uint_as_float(outv.z) + bf16_lo(sv.y);
              float f3 = __uint_as_float(outv.w) + bf16_hi(sv.y);
              outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
            }
          } else {
            uint4* yp0 = reinterpret_cast<uint4*>(static_cast<float*>(const_cast<void*>(a.y_strip)) +
                                                  (size_t)m * a.cols + lc);
            const uint4 v0 = kZero ? yp0[0] : __ldcs(yp0);
            const uint4 v1 = kZero ? yp0[1] : __ldcs(yp0 + 1);
            if constexpr (kZero) { yp0[0] = make_uint4(0, 0, 0, 0); yp0[1] = make_uint4(0, 0, 0, 0); }
            float f[8] = {__uint_as_float(v0.x), __uint_as_float(v0.y), __uint_as_float(v0.z), __uint_as_float(v0.w),
                          __uint_as_float(v1.x), __uint_as_float(v1.y), __uint_as_float(v1.z), __uint_as_float(v1.w)};
            if (a.shout) {
              const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
              f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
              f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
            }
            outv = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                              pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
          }
        }
        dst[j] = outv;
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / kElemB;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      if constexpr (!kBf16Wire) {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        if (a.sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(a.sh_sub + (size_t)r * a.ld_out + col);
          v.x += bf16_lo(sv.x), v.y += bf16_hi(sv.x), v.z += bf16_lo(sv.y), v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      } else {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        if (a.sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                       pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

// Workspace carve-up (shared by moe_prefill and its size query).
struct MoePWs {
  int *cnt, *off, *cursor, *ntiles, *ntiles128, *ntiles256, *done;
  int4 *tiles, *tiles128, *tiles256;
  int *perm_tok, *pos_of, *pos_srt;
  float* perm_w;
  uint8_t *hq, *hs, *shq, *shs;
  __nv_bfloat16 *dout, *shout;
  size_t dout_bytes;
  size_t bytes;
};

MoePWs carve(void* base, int M, int E) {
  const size_t P = (size_t)M * kTopK, maxt = E + P / 16 + 1;
  const size_t maxt128 = E + P / 128 + 1, maxt256 = E + P / 256 + 1;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p ? p + o : nullptr;
    o += align256(b);
    return r;
  };
  MoePWs w;
  w.cnt = reinterpret_cast<int*>(take(E * 4));
  w.off = reinterpret_cast<int*>(take((E + 1) * 4));
  w.cursor = reinterpret_cast<int*>(take(E * 4));
  w.ntiles = reinterpret_cast<int*>(take(4));
  w.ntiles128 = reinterpret_cast<int*>(take(4));
  w.ntiles256 = reinterpret_cast<int*>(take(4));
  w.done = reinterpret_cast<int*>(take((size_t)kColBlocks * ((M + kGroupRows - 1) / kGroupRows) * 4));
  w.tiles = reinterpret_cast<int4*>(take(maxt * 16));
  w.tiles128 = reinterpret_cast<int4*>(take(maxt128 * 16));
  w.tiles256 = reinterpret_cast<int4*>(take(maxt256 * 16));
  w.perm_tok = reinterpret_cast<int*>(take(P * 4));
  w.pos_of = reinterpret_cast<int*>(take(P * 4));
  w.pos_srt = reinterpret_cast<int*>(take(P * 4));
  w.perm_w = reinterpret_cast<float*>(take(P * 4));
  w.hq = take(P * kInterP);
  w.hs = take(P * kKB2P);
  w.shq = take((size_t)M * kInterP);
  w.shs = take((size_t)M * kKB2P);
  static const bool no_dout = std::getenv("DSGB10_PF_NO_DOUT") && std::atoi(std::getenv("DSGB10_PF_NO_DOUT")) != 0;
  const size_t dout_m = no_dout ? (size_t)std::min(M, 2560) : (size_t)M;
  w.dout_bytes = dout_m * kTopK * kDimP * 2;
  w.dout = reinterpret_cast<__nv_bfloat16*>(take(w.dout_bytes));
  w.shout = reinterpret_cast<__nv_bfloat16*>(take(dout_m * kDimP * 2));
  w.bytes = o;
  return w;
}

PrefillTuning g_tune;
// k_moe_down_g's column blocks per CTA by default, for the separate and the fused combine (0: k_moe_down_p)
constexpr int kDownGroup = 0, kDownGroupF = 0;
constexpr int kTileOrder = 0;   // tile_pos's k by default (0: descending count)
constexpr int kUpPrefetch = 1;  // Wave 3B: L2 prefetch 1 chunk ahead wins across ALL M=160..4096 (-3.0 to -5.7 ms/step)

// k_moe_down_g by column groups of G blocks, with g_tune.dring (3 or 9) weight steps in flight
void launch_down_g(MoePArgs a, int G, int maxt, bool fused, bool h, cudaStream_t st) {
  need_scales(a.w.s2, "k_moe_down_g");
  using K = void (*)(MoePArgs);
  static const K ks[2][2][2] = {{{k_moe_down_g<3, false, false>, k_moe_down_g<3, false, true>},
                                 {k_moe_down_g<3, true, false>, k_moe_down_g<3, true, true>}},
                                {{k_moe_down_g<9, false, false>, k_moe_down_g<9, false, true>},
                                 {k_moe_down_g<9, true, false>, k_moe_down_g<9, true, true>}}};
  a.gcb = G;
  const int ncg = (a.ncb + G - 1) / G;
  launch_pdl(ks[g_tune.dring == 9][fused][h], fused ? dim3(maxt, ncg) : dim3(ncg, maxt), dim3(128), kDownGSmem, st,
             true, a);
}

inline bool env_wide_gemm_mm() {
  const char* e = std::getenv("DSGB10_WIDE_GEMM_MM");
  return !e || !e[0] || std::atoi(e) != 0;
}

inline bool env_pf_w1w3_pipe() {
  const char* e = std::getenv("DSGB10_PF_W1W3_PIPE");
  return !e || !e[0] || std::atoi(e) != 0;
}

void gemm_fp8_any(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, int epi,
                  uint8_t* hq, uint8_t* hs, int n_inter, cudaStream_t st) {
  if (M < 1 || K % 64 || nseg < 1 || nseg > kMaxSegs) die("gemm_fp8_p: M=%d K=%d nseg=%d", M, K, nseg);
  GemmArgs a{};
  a.xq = xq, a.xs = xs, a.M = M, a.K = K, a.nseg = nseg, a.hq = hq, a.hs = hs, a.n_inter = n_inter;
  bool all128 = true;
  for (int i = 0; i < nseg; ++i) {
    a.seg[i] = segs[i];
    if (segs[i].N % 64) die("gemm_fp8_p: segment %d N=%d not a multiple of 64", i, segs[i].N);
    all128 &= segs[i].N % 128 == 0;
  }
  // Tiles (measured at M = 2048 / 4096, docs in README): 128x128 with 4 warps of 64x64 and 3 stages
  // (48 KB, two CTAs per SM) beats 8-warp and 128x256 / 256x128 tiles by 5-25 %.
  const int v = g_tune.fp8;
  if (epi == kEpiSwiglu) {
    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);
    const int sh_lim = g_tune.sh_m > 0 ? std::max(g_tune.sh_m, 384) : 0;  // Wave 3B: 32x64 beats 128x128 through M=384
    if (g_tune.small || M <= sh_lim) {  // 32 columns of w1 and w3 a tile: one act_quant group
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
      return;
    }
    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);
    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);
    return;
  }
  if (g_tune.small) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged
    const int sb = g_tune.small == 1 ? 64 : 32;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);
      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;
    }
    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  if (env_wide_gemm_mm() && v == 0 && M > 128 && M <= 192) {
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
    if (a.tile0[nseg] >= 80 && a.tile0[nseg] <= 192) {
      launch_gemm_fp8<192, 64, 48, 32, 3, kEpiBf16>(a, a.tile0[nseg], st);
      return;
    }
  }
  int bn = v == 2 || v == 5 ? 256 : 128;
  for (int i = 0; i < nseg; ++i)
    if (segs[i].N % bn) bn = all128 ? 128 : 64;
  a.tile0[0] = 0;
  for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
  const int nt = a.tile0[nseg];
  if (M <= 128 && v == 0 && bn == 128 && nt < 96) {
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
    launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  if (bn == 64) {
    // Wave 3B: narrow N (e.g. wqa+wkv N=448 -> nt=7) starves 48 SMs with BM=128 up to M=768; BM=32 saturates all 48 SMs (bit-identical)
    if (v == 0 && M <= 768 && ((M + 127) / 128) * nt < 48)
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, nt, st);
    else
      launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, nt, st);
  }
  else if (bn == 256 && v == 5) launch_gemm_fp8<128, 256, 64, 64, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256) launch_gemm_fp8<128, 256, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 1) launch_gemm_fp8<128, 128, 64, 32, 3, kEpiBf16>(a, nt, st);
  else if (v == 3) launch_gemm_fp8<256, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiBf16>(a, nt, st);
  else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
}

}  // namespace

void gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st) {
  gemm_fp8_any(xq, xs, M, segs, nseg, K, kEpiBf16, nullptr, nullptr, 0, st);
}

void sum4_bf16_p(const __nv_bfloat16* part, size_t slot, size_t n, __nv_bfloat16* out, cudaStream_t st) {
  if (n % 8 || slot % 8) die("sum4_bf16_p: n=%zu slot=%zu", n, slot);
  if (!n) return;
  const size_t n16 = n / 8;
  const int blocks = (int)std::min<size_t>((n16 + 255) / 256, 48 * 8);
  launch_pdl(k_sum4_bf16, dim3(blocks), dim3(256), 0, st, true, reinterpret_cast<const uint4*>(part), slot / 8, n16,
             reinterpret_cast<uint4*>(out));
}

void gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st) {
  const Fp8Seg segs[2] = {{w1, s1, nullptr, N}, {w3, s3, nullptr, N}};
  gemm_fp8_any(xq, xs, M, segs, 2, K, kEpiSwiglu, hq, hs, N, st);
}

void gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 32) die("gemm_bf16_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};
  // small-M tiles (router gate N=384 / DSpark gate N=128: avoid 3..21 CTA SM starvation on 48-SM GB10; bit-identical K-order)
  if (g_tune.small == 1 && N % 32 == 0) return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
  if (g_tune.small == 2 && N % 16 == 0) return launch_gemm16<16, 16, 16, 16, 4, false>(a, st);
  if (g_tune.gate_m > 0 && (N == 384 || N == 128)) {
    if (M <= std::max(g_tune.gate_m, 384)) return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
    if (M <= 1024 && N % 64 == 0) return launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
  }
  if (N % 128 == 0) launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else if (N % 64 == 0) launch_gemm16<128, 64, 64, 32, 3, false>(a, st);
  else launch_gemm16<128, 32, 32, 32, 3, false>(a, st);
}

void gemm_bf16_rows_p(const __nv_bfloat16* x, int M, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                      float* y0, float* y1, bool round_bf16, cudaStream_t st) {
  if (M < 1 || K % 64 || N0 % 64 || N % 64 || N0 > N || (N > N0 && !W1))
    die("gemm_bf16_rows_p: M=%d N0=%d N=%d K=%d", M, N0, N, K);
  G16Args a{x, K, M, K, reinterpret_cast<const uint8_t*>(W0), nullptr, N, N, y0, nullptr, nullptr, nullptr};
  a.ldw = K, a.N0 = N0, a.W1 = reinterpret_cast<const uint8_t*>(W1), a.yf1 = y1, a.rnd = round_bf16;
  // 128x128 tiles while they make two waves, else 64x64 (both divide every segment)
  if (N0 % 128 == 0 && N % 128 == 0 && N / 128 * ((M + 127) / 128) >= 96)
    launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else
    launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
}

void gemm_woa_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
                    int group_rows, uint8_t* q, uint8_t* qs, cudaStream_t st, bool fp4_out) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_fp8_p: M=%d N=%d K=%d", M, N, K);
  GemmArgs a{};
  a.xq = xq; a.xs = xs; a.M = M; a.K = K; a.nseg = 1;
  a.seg[0] = Fp8Seg{W, S, nullptr, N, N};
  a.tile0[0] = 0; a.tile0[1] = N / 128;
  a.hq = q; a.hs = qs; a.n_inter = N;
  a.ldx = K * (N / group_rows);
  a.group_rows = group_rows;
  if (M <= 256) {
    a.tile0[1] = N / 64;
    if (fp4_out) launch_gemm_fp8<64, 64, 32, 32, 3, kEpiActQuantFp4>(a, N / 64, st);
    else launch_gemm_fp8<64, 64, 32, 32, 3, kEpiActQuant>(a, N / 64, st);
  } else if (fp4_out) {
    launch_gemm_fp8<128, 128, 64, 64, 3, kEpiActQuantFp4>(a, N / 128, st);
  } else {
    launch_gemm_fp8<128, 128, 64, 64, 3, kEpiActQuant>(a, N / 128, st);
  }
}

void gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                __nv_bfloat16* y, uint8_t* q, uint8_t* qs, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, y, q, qs};
  // 128x256 tiles while they make two waves or more; smaller tiles for short chunks
  const int mtiles = (M + 127) / 128;
  const bool t256 = N % 256 == 0 && group_rows % 256 == 0;
  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);
  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  if (g_tune.w16 == 1 && t256) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (g_tune.w16 == 2) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else if (g_tune.w16 == 3) launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
  else if (t256 && N / 256 * mtiles >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}

void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,
                     cudaStream_t st) {
  if (M < 1 || K % 64 || N % 64) die("gemm_fp8w_f32_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};
  if (N == 384 && M <= 256) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);
}

void prefill_tuning(const PrefillTuning& t) { g_tune = t; }

namespace {
std::string g_pf_file, g_pf_text = "\x01";
long g_pf_stamp = -2;
int g_pf_rank = -1;
void pf_apply(const std::string& text) {
  if (text == g_pf_text) return;
  g_pf_text = text;
  int hc = 0, gate = 0, sh = 0, down = 0;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    std::string tok = text.substr(i, j - i);
    i = j + 1;
    while (!tok.empty() && (tok.back() == '\n' || tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
    if (tok.empty()) continue;
    const size_t eq = tok.find('=');
    const std::string name = tok.substr(0, eq);
    const int v = eq == std::string::npos ? -1 : std::atoi(tok.c_str() + eq + 1);
    if (name == "hc") hc = v >= 0 ? v : 344;
    else if (name == "gate") gate = v >= 0 ? v : 256;
    else if (name == "sh") sh = v >= 0 ? v : 256;
    else if (name == "small") gate = sh = v >= 0 ? v : 256;
    else if (name == "down") down = v >= 0 ? v : 4096;
    else die("DSGB10_PF_TUNE: unknown item '%s' (hc, gate, sh, small, down)", tok.c_str());
  }
  if (hc > 512) die("DSGB10_PF_TUNE: hc=%d (at most 512 rows a rank)", hc);
  g_tune.gate_m = gate, g_tune.sh_m = sh, g_tune.down_m = down;
  hc_boundary_split(hc, 0);
  std::fprintf(stderr, "pf: rank %d: prefill tuning hc %d gate %d sh %d down %d\n", g_pf_rank, hc, gate, sh, down);
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ float4 ldg_cg_f4(const float4* p, uint64_t pol) {
  float4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
               : "l"(p), "l"(pol)
               : "memory");
  return r;
}
__device__ __forceinline__ void stg_cg_f4(float4* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w), "l"(pol)
               : "memory");
}

__device__ __forceinline__ void fence_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t tx_bytes) {
  const uint32_t addr = smem_addr(m);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t parity) {
  const uint32_t addr = smem_addr(m);
  asm volatile(
      "{\n .reg .pred P1;\n MBAR_W_%=:\n"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      " @!P1 bra MBAR_W_%=;\n}\n" ::"r"(addr),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t smem_dst, const CUtensorMap* tmap, uint32_t mbar_addr,
                                            int32_t c0, int32_t c1, int32_t c2) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4, %5}], [%2];\n"
      :
      : "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2)
      : "memory");
}
__device__ __forceinline__ void tma_load_3d_hint(uint32_t smem_dst, const CUtensorMap* tmap, uint32_t mbar_addr,
                                                 int32_t c0, int32_t c1, int32_t c2, uint64_t cache_hint) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
      :
      : "r"(smem_dst), "l"(tmap), "r"(mbar_addr), "r"(c0), "r"(c1), "r"(c2), "l"(cache_hint)
      : "memory");
}
__device__ __forceinline__ void pipe_prefetch_el(const void* p) {
  asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p));
}
__device__ __forceinline__ bool pipe_mbar_poll(uint64_t* m, uint32_t parity) {
  const uint32_t addr = smem_addr(m);
  uint32_t ok;
  asm volatile(
      "{\n .reg .pred P1;\n"
      " mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 P1, [%1], %2;\n"
      " selp.u32 %0, 1, 0, P1;\n}\n"
      : "=r"(ok)
      : "r"(addr), "r"(parity)
      : "memory");
  return __all_sync(0xffffffffu, ok);
}

static bool get_l3_tmap(const void* ptr, int E, int T_per_e, int P_steps, uint32_t box_k4, uint32_t box_n16,
                        CUtensorMap& out, int k_units_override = 0) {
  const int k_units = k_units_override > 0 ? k_units_override : (4 * P_steps);
  struct Key {
    const void* p;
    int e, t, ku;
    uint32_t bk, bn;
    bool operator==(const Key& o) const {
      return p == o.p && e == o.e && t == o.t && ku == o.ku && bk == o.bk && bn == o.bn;
    }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return ((uintptr_t)k.p >> 4) ^ ((size_t)k.e * 2654435761u) ^ ((size_t)k.t << 16) ^ ((size_t)k.ku << 8) ^ k.bk;
    }
  };
  static std::mutex mu;
  static std::unordered_map<Key, CUtensorMap, Hash> cache;
  Key key{ptr, E, T_per_e, k_units, box_k4, box_n16};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      out = it->second;
      return true;
    }
  }
  using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
  static EncodeFn encode_fn = []() -> EncodeFn {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult st{};
    int drv = 0;
    const unsigned qver = (cudaDriverGetVersion(&drv) == cudaSuccess && drv > 0 && drv < CUDART_VERSION)
                              ? (unsigned)drv
                              : (unsigned)CUDART_VERSION;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, qver, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess)
      return reinterpret_cast<EncodeFn>(fp);
    if (qver > 12000u &&
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000u, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess)
      return reinterpret_cast<EncodeFn>(fp);
    return nullptr;
  }();
  if (!encode_fn) return false;
  const cuuint64_t gdim[3] = {128u, (cuuint64_t)k_units, (cuuint64_t)E * (cuuint64_t)T_per_e};
  const cuuint64_t gstr[2] = {128u, (cuuint64_t)k_units * 128u};
  const cuuint32_t bdim[3] = {128u, box_k4, box_n16};
  const cuuint32_t estr[3] = {1u, 1u, 1u};
  static const int l2p_mode =
      std::getenv("DSGB10_PF_TMA_L2P") ? std::atoi(std::getenv("DSGB10_PF_TMA_L2P")) : 1;
  const CUtensorMapL2promotion l2p = l2p_mode == 2   ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                     : l2p_mode == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                                     : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, l2p,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;
  {
    std::lock_guard<std::mutex> lk(mu);
    cache.emplace(key, tm);
  }
  out = tm;
  return true;
}

// P3.1: 128x256 512-thread (2x8 warps) persistent 3-stage cp.async Banded Ordered-Ticket W2 + Fused Combine + L2 Discard.
// 0-ULP bit-identical to k_moe_down_g + k_moe_combine: each K64 step is 1 cp.async16/thread for smA and 1 for smB,
// hiding 100% of DRAM latency with ZERO weight-prefetch registers (REG:128, STACK:0).


template <int TR>
__global__ void __launch_bounds__(1024) k_moe_prep_tr(const int* __restrict__ off, int E, int4* __restrict__ tiles_out,
                                                      int* __restrict__ ntiles_out) {
  __shared__ int cnt[1024], ord[1024], base_t[1025], nact_s;
  const int tid = threadIdx.x;
  if (tid < E) cnt[tid] = off[tid + 1] - off[tid];
  if (tid == 0) nact_s = 0;
  __syncthreads();
  // Parallel O(E^2) rank sort (E <= 384): descending count, ascending expert id for ties (bit-exact order).
  if (tid < E && cnt[tid] > 0) {
    const int c = cnt[tid];
    int pos = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = cnt[j];
      if (cj > c || (cj == c && j < tid)) ++pos;
    }
    ord[pos] = tid;
    atomicAdd(&nact_s, 1);
  }
  __syncthreads();
  const int nact = nact_s;
  if (tid == 0) {
    int acc = 0;
    for (int i = 0; i < nact; ++i) {
      base_t[i] = acc;
      acc += (cnt[ord[i]] + TR - 1) / TR;
    }
    base_t[nact] = acc;
    ntiles_out[0] = acc;
  }
  __syncthreads();
  if (tid < nact) {
    const int e = ord[tid], c = cnt[e], o0 = off[e];
    int dst = base_t[tid];
    for (int m0 = 0; m0 < c; m0 += TR) tiles_out[dst++] = make_int4(e, o0 + m0, min(TR, c - m0), c);
  }
}

constexpr int kUp96Smem = 73728 + 2 * 96 * 4 + 2 * 192 * 4 * 2 + 96 * 8 + 12 * 8 * 4 + 64 + 64;  // ~78.8 KiB <= 99 KiB

// P3.3: 96x192x128 512-thread Warp-Specialized (12 Consumer warps @ setmaxnreg 152 + 4 Producer warps @ setmaxnreg 48)
// 2-stage mbarrier pipeline, Native-L3 Rank-3 TMA for W1/W3.
// FP4_A=false: branchless A-held / B-streamed + e2m1x8_expand + mma_e4m3_e2m1_bid (244T, 0-ULP lossless).
// FP4_A=true: 488T native MXFP4 x MXFP4 (mma_mxf4_k64), half-size smA (6 KiB/stage, 0-bank-conflict), 3x fewer a.xq reads.
template <bool H, bool CS, bool TMA, bool DerivePhase, bool FP4_A = false>
__global__ __launch_bounds__(512, 1) void k_moe_up_96x192(MoePArgs a, const int4* __restrict__ tiles96,
                                                          const int* __restrict__ ntiles96,
                                                          const __grid_constant__ CUtensorMap tmW1,
                                                          const __grid_constant__ CUtensorMap tmW3, int hq_perm) {
  constexpr int M_TILE = 96, KC = 128, KCB = 64, NCH = kDimP / KC;  // 40 chunks of 128 K
  extern __shared__ __align__(128) uint8_t dsm_up96[];
  uint8_t* smA = dsm_up96;                                            // [2][12288] (or [2][6144] for FP4_A)
  uint4* smB1 = reinterpret_cast<uint4*>(dsm_up96 + 24576);           // [2][768]
  uint4* smB3 = reinterpret_cast<uint4*>(dsm_up96 + 49152);           // [2][768]
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(dsm_up96);     // [96][200]
  uint8_t* smS = dsm_up96 + 73728;                                    // [2][384]
  uint32_t* smS1 = reinterpret_cast<uint32_t*>(smS + 768);       // [2][192]
  uint32_t* smS3 = smS1 + 384;                                   // [2][192]
  int* stok = reinterpret_cast<int*>(smS3 + 384);                // [96]
  float* srw = reinterpret_cast<float*>(stok + 96);              // [96]
  uint32_t* sfl = reinterpret_cast<uint32_t*>(srw + 96);         // [12][8]: w1's and w3's flags, their first raw groups
  uint64_t* mbar = reinterpret_cast<uint64_t*>(dsm_up96 + 73728 + 768 + 1536 * 2 + 768 + 384 + 16);  // [4]: full[2], empty[2]

  const int tid = threadIdx.x;
  const int tile_idx = blockIdx.y;
  if (tile_idx >= *ntiles96) return;
  const int4 te = tiles96[tile_idx];
  const int e = te.x, base = te.y, rows = te.z, ecnt = te.w;
  const int q = blockIdx.x;

  if (tid == 0) {
    mbar_init(&mbar[0], TMA ? 129u : 128u);  // full[0]
    mbar_init(&mbar[1], TMA ? 129u : 128u);  // full[1]
    mbar_init(&mbar[2], 384u);               // empty[0]
    mbar_init(&mbar[3], 384u);               // empty[1]
    if constexpr (TMA) fence_async_shared();
  }
  if (tid < M_TILE) {
    stok[tid] = tid < rows ? map_ag_tok(a.perm_tok[base + tid], a) : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if constexpr (CS) {
    if (tid < 96) {
      const int ng = tid / 8, f = tid % 8;
      const uint32_t cbo = ((uint32_t)e * kT13P + (q * 12 + ng)) * kB13P;
      sfl[tid] = __ldg((f < 3 || f == 6 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + (f < 6 ? f % 3 : 3));
    }
  }
  __syncthreads();

  if (tid >= 384) {
    // ---- 4 Producer Warps (128 threads) @ 32 regs (32*128 + 160*384 = 65536) ----
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
    const int pt = tid - 384;
    const uint32_t smA0 = smem_addr(smA), smB10 = smem_addr(smB1), smB30 = smem_addr(smB3);
    const uint64_t pol_w = l2_policy((a.l2 & 1) && ecnt <= M_TILE);
    uint32_t empty_ph = 0u;
#pragma unroll 1
    for (int ch = 0; ch < NCH; ++ch) {
      const int st = ch & 1, p0 = ch * 2;
      if (ch >= 2) {
        // Each stage is reused every two chunks. The first empty wait is at ch=2.
        if constexpr (DerivePhase) {
          mbar_wait(&mbar[2 + st], ((ch - 2) >> 1) & 1u);
        } else {
          mbar_wait(&mbar[2 + st], (empty_ph >> st) & 1u);
          empty_ph ^= (1u << st);
        }
      }
      if constexpr (TMA) {
        if (pt == 0) {
          mbar_expect_tx(&mbar[st], 24576u);
          tma_load_3d(smB10 + st * 12288, &tmW1, smem_addr(&mbar[st]), 0, 4 * p0, e * kT13P + q * 12);
          tma_load_3d(smB30 + st * 12288, &tmW3, smem_addr(&mbar[st]), 0, 4 * p0, e * kT13P + q * 12);
        }
      }
      if constexpr (FP4_A) {
        // 3 cp.async16/thread for smA (96 rows x 4 uint4s = 384/128 = 3), 0-bank-conflict swizzle blk ^ ((r >> 1) & 3)
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int u = pt + it * 128, r = u >> 2, blk = u & 3;
          const int sw = r * KCB + 16 * (blk ^ ((r >> 1) & 3));
          cp_async16<false>(smA0 + st * 6144 + sw, a.xq + (size_t)stok[r] * (kDimP / 2) + ch * KCB + 16 * blk,
                            r < rows, 0);
        }
      } else {
        // 6 cp.async16/thread for smA (768/128 = 6)
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          const int u = pt + it * 128, r = u >> 3, c = u & 7;
          const int sw = r * KC + 32 * ((c >> 1) ^ (r & 3)) + 16 * (c & 1);
          cp_async16<false>(smA0 + st * 12288 + sw, a.xq + (size_t)stok[r] * kDimP + ch * KC + 16 * c, r < rows, 0);
        }
      }
      if constexpr (!TMA) {
        // 6 cp.async16/thread for smB1 and smB3 (12 n16 x 2 u x 32 lanes = 768/128 = 6)
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          const int u = pt + it * 128;
          const int l = u & 31, uu = (u >> 5) & 1, ng = u >> 6;
          const int nq = q * 12 + ng;
          const size_t woff = (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + l) * 16 + (size_t)(p0 + uu) * 512;
          cp_async16<false>(smB10 + st * 12288 + u * 16, a.w.w1 + woff, true, 0);
          cp_async16<false>(smB30 + st * 12288 + u * 16, a.w.w3 + woff, true, 0);
        }
      }
      dsk::cp_async_commit();
      if (pt < M_TILE) {
        *reinterpret_cast<uint32_t*>(smS + st * 384 + pt * 4) =
            pt < rows ? *reinterpret_cast<const uint32_t*>(a.xs + (size_t)stok[pt] * kKB1P + ch * 4) : 0x7F7F7F7Fu;
      }
      for (int idx = pt; idx < 192; idx += 128) {
        const int ng = idx >> 4, uu = (idx >> 3) & 1, g8 = idx & 7;
        const int nq = q * 12 + ng, p = p0 + uu;
        uint32_t sw1, sw3;
        if constexpr (CS) {
          const uint32_t cbo = ((uint32_t)e * kT13P + nq) * kB13P;
          const uint32_t* const f13 = sfl + ng * 8;
          const uint32_t fl1 = f13[p >> 5], fl3 = f13[3 + (p >> 5)];
          sw1 = ldg32_sel<H>(fl1, 1u << (p & 31), a.w.c1.raw + raw_at13(f13, f13[6], p) + g8 * 4,
                             a.w.c1.code + cbo + p, pol_w);
          sw3 = ldg32_sel<H>(fl3, 1u << (p & 31), a.w.c3.raw + raw_at13(f13 + 3, f13[7], p) + g8 * 4,
                             a.w.c3.code + cbo + p, pol_w);
          if (!(fl1 >> (p & 31) & 1u)) sw1 = ((sw1 >> g8) & 0x01010101u) + a.w.c1.base4;
          if (!(fl3 >> (p & 31) & 1u)) sw3 = ((sw3 >> g8) & 0x01010101u) + a.w.c3.base4;
        } else {
          sw1 = ldg32<H>(a.w.s1 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
          sw3 = ldg32<H>(a.w.s3 + (size_t)e * kS13P + (((size_t)nq * kP1P + p) * 8 + g8) * 4, pol_w);
        }
        smS1[st * 192 + idx] = sw1;
        smS3[st * 192 + idx] = sw3;
      }
      dsk::cp_async_wait<0>();
      mbar_arrive(&mbar[st]);  // signal full[st]
    }
    return;
  }

  // ---- 12 Consumer Warps (384 threads) @ 160 regs ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n");
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp / 6, nw = warp % 6;
  const int mt = min(3, max(0, (rows - mw * 48 + 15) >> 4));
  const bool warp_active = (mt > 0), warp_full = (mt == 3);

  float acc1[3][4][4], acc3[3][4][4];
  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc1[mi][j][0] = acc1[mi][j][1] = acc1[mi][j][2] = acc1[mi][j][3] = 0.f;
        acc3[mi][j][0] = acc3[mi][j][1] = acc3[mi][j][2] = acc3[mi][j][3] = 0.f;
      }
  }

  uint32_t full_ph = 0u;
#pragma unroll 1
  for (int ch = 0; ch < NCH; ++ch) {
    const int st = ch & 1;
    // Unlike P24A, this pipeline never skips a chunk. Derive the full parity
    // from the visit count so no phase mask lives across the MMA body.
    if constexpr (DerivePhase) {
      mbar_wait(&mbar[st], (ch >> 1) & 1u);
    } else {
      mbar_wait(&mbar[st], (full_ph >> st) & 1u);
      full_ph ^= (1u << st);
    }
    if (warp_active) {
      const uint8_t* S = smS + st * 384;
      const uint4* B1 = smB1 + st * 768;
      const uint4* B3 = smB3 + st * 768;
      const uint32_t* S1 = smS1 + st * 192;
      const uint32_t* S3 = smS3 + st * 192;
      const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 0 + g + 8 * (lane & 1)) * 4);
      const uint32_t sfa1 = (mt > 1) ? *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 16 + g + 8 * (lane & 1)) * 4) : 0x7F7F7F7Fu;
      const uint32_t sfa2 = (mt > 2) ? *reinterpret_cast<const uint32_t*>(S + (mw * 48 + 32 + g + 8 * (lane & 1)) * 4) : 0x7F7F7F7Fu;
      if constexpr (FP4_A) {
        const uint8_t* A4 = smA + st * 6144;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int b0 = 2 * u, b1 = 2 * u + 1;
          const uint4 w1_0 = B1[((2 * nw) * 2 + u) * 32 + lane];
          const uint4 w3_0 = B3[((2 * nw) * 2 + u) * 32 + lane];
          const uint4 w1_1 = B1[((2 * nw + 1) * 2 + u) * 32 + lane];
          const uint4 w3_1 = B3[((2 * nw + 1) * 2 + u) * 32 + lane];
          const uint32_t sw1_0 = S1[((2 * nw) * 2 + u) * 8 + g], sw3_0 = S3[((2 * nw) * 2 + u) * 8 + g];
          const uint32_t sw1_1 = S1[((2 * nw + 1) * 2 + u) * 8 + g], sw3_1 = S3[((2 * nw + 1) * 2 + u) * 8 + g];
          const uint32_t s1_0lo = sw1_0 & 0xFFFFu, s1_0hi = sw1_0 >> 16;
          const uint32_t s3_0lo = sw3_0 & 0xFFFFu, s3_0hi = sw3_0 >> 16;
          const uint32_t s1_1lo = sw1_1 & 0xFFFFu, s1_1hi = sw1_1 >> 16;
          const uint32_t s3_1lo = sw3_1 & 0xFFFFu, s3_1hi = sw3_1 >> 16;
#pragma unroll
          for (int mi = 0; mi < 3; ++mi) {
            if (mi >= mt) break;
            const int r0 = mw * 48 + mi * 16 + g, r1 = r0 + 8;
            const int swz0 = 16 * (b0 ^ ((r0 >> 1) & 3)) + 4 * t;
            const int swz1 = 16 * (b1 ^ ((r0 >> 1) & 3)) + 4 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A4 + r0 * KCB + swz0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A4 + r1 * KCB + swz0);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A4 + r0 * KCB + swz1);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A4 + r1 * KCB + swz1);
            const uint32_t sfa_w = mi == 0 ? sfa0 : (mi == 1 ? sfa1 : sfa2);
            const uint32_t sfa_u = (u == 0) ? (sfa_w & 0xFFFFu) : (sfa_w >> 16);
            mma_mxf4_k64(acc1[mi][0], a0, a1, a2, a3, w1_0.x, w1_0.y, sfa_u, s1_0lo);
            mma_mxf4_k64(acc3[mi][0], a0, a1, a2, a3, w3_0.x, w3_0.y, sfa_u, s3_0lo);
            mma_mxf4_k64(acc1[mi][1], a0, a1, a2, a3, w1_0.z, w1_0.w, sfa_u, s1_0hi);
            mma_mxf4_k64(acc3[mi][1], a0, a1, a2, a3, w3_0.z, w3_0.w, sfa_u, s3_0hi);
            mma_mxf4_k64(acc1[mi][2], a0, a1, a2, a3, w1_1.x, w1_1.y, sfa_u, s1_1lo);
            mma_mxf4_k64(acc3[mi][2], a0, a1, a2, a3, w3_1.x, w3_1.y, sfa_u, s3_1lo);
            mma_mxf4_k64(acc1[mi][3], a0, a1, a2, a3, w1_1.z, w1_1.w, sfa_u, s1_1hi);
            mma_mxf4_k64(acc3[mi][3], a0, a1, a2, a3, w3_1.z, w3_1.w, sfa_u, s3_1hi);
          }
        }
      } else {
        const uint8_t* A = smA + st * 12288;
        auto run_unit = [&](auto u_tag, auto blk_tag) {
          constexpr int u = decltype(u_tag)::value;
          constexpr int blk = decltype(blk_tag)::value;
          constexpr uint16_t UNIT = (uint16_t)(2 * u + blk);
          constexpr uint16_t B_LO = (uint16_t)blk;
          constexpr uint16_t B_HI = (uint16_t)(2 + blk);
          const uint32_t* p1_0 = reinterpret_cast<const uint32_t*>(&B1[((2 * nw) * 2 + u) * 32 + lane]);
          const uint32_t* p3_0 = reinterpret_cast<const uint32_t*>(&B3[((2 * nw) * 2 + u) * 32 + lane]);
          const uint32_t* p1_1 = reinterpret_cast<const uint32_t*>(&B1[((2 * nw + 1) * 2 + u) * 32 + lane]);
          const uint32_t* p3_1 = reinterpret_cast<const uint32_t*>(&B3[((2 * nw + 1) * 2 + u) * 32 + lane]);
          const uint32_t sw1_0 = S1[((2 * nw) * 2 + u) * 8 + g], sw3_0 = S3[((2 * nw) * 2 + u) * 8 + g];
          const uint32_t sw1_1 = S1[((2 * nw + 1) * 2 + u) * 8 + g], sw3_1 = S3[((2 * nw + 1) * 2 + u) * 8 + g];
          if (warp_full) {
            uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
            {
              const int r0 = mw * 48 + 0 + g, off0 = 32 * (UNIT ^ (r0 & 3)) + 8 * t;
              const uint2 lo = *reinterpret_cast<const uint2*>(A + r0 * KC + off0);
              const uint2 hi = *reinterpret_cast<const uint2*>(A + (r0 + 8) * KC + off0);
              a00 = lo.x; a01 = hi.x; a02 = lo.y; a03 = hi.y;
            }
            {
              const int r1 = mw * 48 + 16 + g, off1 = 32 * (UNIT ^ (r1 & 3)) + 8 * t;
              const uint2 lo = *reinterpret_cast<const uint2*>(A + r1 * KC + off1);
              const uint2 hi = *reinterpret_cast<const uint2*>(A + (r1 + 8) * KC + off1);
              a10 = lo.x; a11 = hi.x; a12 = lo.y; a13 = hi.y;
            }
            {
              const int r2 = mw * 48 + 32 + g, off2 = 32 * (UNIT ^ (r2 & 3)) + 8 * t;
              const uint2 lo = *reinterpret_cast<const uint2*>(A + r2 * KC + off2);
              const uint2 hi = *reinterpret_cast<const uint2*>(A + (r2 + 8) * KC + off2);
              a20 = lo.x; a21 = hi.x; a22 = lo.y; a23 = hi.y;
            }
            auto rb = [&](auto bid_b_tag, uint32_t word, uint32_t sfb, float (&acc)[3][4][4], int ni) {
              constexpr uint16_t BID_B = decltype(bid_b_tag)::value;
              uint32_t b0, b1;
              e2m1x8_expand(word, b0, b1);
              mma_e4m3_e2m1_bid<UNIT, BID_B>(acc[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb);
              mma_e4m3_e2m1_bid<UNIT, BID_B>(acc[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb);
              mma_e4m3_e2m1_bid<UNIT, BID_B>(acc[2][ni], a20, a21, a22, a23, b0, b1, sfa2, sfb);
            };
            rb(std::integral_constant<uint16_t, B_LO>{}, p1_0[blk], sw1_0, acc1, 0);
            rb(std::integral_constant<uint16_t, B_LO>{}, p3_0[blk], sw3_0, acc3, 0);
            rb(std::integral_constant<uint16_t, B_HI>{}, p1_0[2 + blk], sw1_0, acc1, 1);
            rb(std::integral_constant<uint16_t, B_HI>{}, p3_0[2 + blk], sw3_0, acc3, 1);
            rb(std::integral_constant<uint16_t, B_LO>{}, p1_1[blk], sw1_1, acc1, 2);
            rb(std::integral_constant<uint16_t, B_LO>{}, p3_1[blk], sw3_1, acc3, 2);
            rb(std::integral_constant<uint16_t, B_HI>{}, p1_1[2 + blk], sw1_1, acc1, 3);
            rb(std::integral_constant<uint16_t, B_HI>{}, p3_1[2 + blk], sw3_1, acc3, 3);
          } else {
#pragma unroll
            for (int mi = 0; mi < 3; ++mi) {
              if (mi >= mt) break;
              const int r = mw * 48 + mi * 16 + g, off = 32 * (UNIT ^ (r & 3)) + 8 * t;
              const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + off);
              const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + off);
              const uint32_t a0 = lo.x, a1 = hi.x, a2 = lo.y, a3 = hi.y;
              const uint32_t sfa = mi == 0 ? sfa0 : (mi == 1 ? sfa1 : sfa2);
              auto rb1 = [&](auto bid_b_tag, uint32_t word, uint32_t sfb, float (&acc)[4]) {
                constexpr uint16_t BID_B = decltype(bid_b_tag)::value;
                uint32_t b0, b1;
                e2m1x8_expand(word, b0, b1);
                mma_e4m3_e2m1_bid<UNIT, BID_B>(acc, a0, a1, a2, a3, b0, b1, sfa, sfb);
              };
              rb1(std::integral_constant<uint16_t, B_LO>{}, p1_0[blk], sw1_0, acc1[mi][0]);
              rb1(std::integral_constant<uint16_t, B_LO>{}, p3_0[blk], sw3_0, acc3[mi][0]);
              rb1(std::integral_constant<uint16_t, B_HI>{}, p1_0[2 + blk], sw1_0, acc1[mi][1]);
              rb1(std::integral_constant<uint16_t, B_HI>{}, p3_0[2 + blk], sw3_0, acc3[mi][1]);
              rb1(std::integral_constant<uint16_t, B_LO>{}, p1_1[blk], sw1_1, acc1[mi][2]);
              rb1(std::integral_constant<uint16_t, B_LO>{}, p3_1[blk], sw3_1, acc3[mi][2]);
              rb1(std::integral_constant<uint16_t, B_HI>{}, p1_1[2 + blk], sw1_1, acc1[mi][3]);
              rb1(std::integral_constant<uint16_t, B_HI>{}, p3_1[2 + blk], sw3_1, acc3[mi][3]);
            }
          }
        };
        run_unit(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        run_unit(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        run_unit(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
        run_unit(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
      }
    }
    if constexpr (TMA) fence_async_shared();
    mbar_arrive(&mbar[2 + st]);  // signal empty[st]
  }

  // Consumer-only barrier before reusing smA/smB as sH (producer has already exited!)
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
  if (warp_active) {
#pragma unroll
    for (int mi = 0; mi < 3; ++mi) {
      if (mi >= mt) break;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = mw * 48 + mi * 16 + g + 8 * hr;
          if (r >= rows) continue;
          const int col = nw * 32 + ni * 8 + 2 * t;
          const float rw = srw[r];
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc1[mi][ni][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc3[mi][ni][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * 200 + col]) = pack_bf16x2(v[0], v[1]);
        }
    }
  }
  asm volatile("barrier.sync 2, 384;\n" ::: "memory");
  if constexpr (FP4_A) {
    const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
    const int l4 = lane & 3;
    for (int u = tid >> 2; u < rows * 6; u += 96) {
      const int r = u / 6, jb = u % 6;
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sH[r * 200 + 32 * jb + 8 * l4]), v);
      float mx = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const uint32_t ex = act_scale_byte_fp4(mx);
      const float inv = __uint_as_float((254u - ex) << 23);
      const uint32_t q4 = e2m1x2_pack(v[0] * inv, v[1] * inv)
                        | (e2m1x2_pack(v[2] * inv, v[3] * inv) << 8)
                        | (e2m1x2_pack(v[4] * inv, v[5] * inv) << 16)
                        | (e2m1x2_pack(v[6] * inv, v[7] * inv) << 24);
      const uint32_t w1 = __shfl_xor_sync(0xffffffffu, q4, 1);
      const uint32_t w2 = __shfl_xor_sync(0xffffffffu, q4, 2);
      const uint32_t w3 = __shfl_xor_sync(0xffffffffu, q4, 3);
      if (l4 == 0) {
        stg128<H>(a.hq + (size_t)(base + r) * kInterP4 + q * 96 + 16 * jb, make_uint4(q4, w1, w2, w3), pol_x);
        a.hs[(size_t)(base + r) * kKB2P + q * 6 + jb] = (uint8_t)ex;
      }
    }
  } else {
    for (int u = warp; u < rows * 6; u += 12) {
      const int r = u / 6, jb = u % 6;
      const float v = __bfloat162float(sH[r * 200 + 32 * jb + lane]);
      const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
      const int dst_lane = hq_perm ? ((((lane >> 3) | ((lane & 4) ? 4 : 0)) << 2) | (lane & 3)) : lane;
      a.hq[(size_t)(base + r) * kInterP + q * 192 + 32 * jb + dst_lane] = (uint8_t)quant_e4m3(v, ex);
      if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 6 + jb] = (uint8_t)ex;
    }
  }
}

// Persistent 48-CTA 4-stage K64 warp-specialized W1/W3 MoE up kernel (adapted from MIT ds41_prefill_w1w3_pipe.cuh).
// 16 warps (512 threads): 12 consumers @ setmaxnreg 152 + 3 loaders + 1 scout @ setmaxnreg 56 (3*152 + 56 = 512/sub-core).
// Native-L3 Rank-3 K64 TMA (box {128, 4, 12}) + 1-bit ScaleCode (CS=true) + register-only shuffle epilogue so
// tile jn+1 loads into the 4-stage ring concurrently with tile jn's epilogue (0-ULP bit-exact with k_moe_up_96x192).
constexpr int kPipeStages = 4;
constexpr int kPipeK = 64;
constexpr int kPipeSteps = kDimP / kPipeK;  // 80
constexpr int kPipeRunSteps = 8;            // 1 scale run = K512
constexpr int kPipeRunRing = 4;
constexpr int kPipeRuns = kPipeSteps / kPipeRunSteps;  // 10
constexpr int kPipeLoaders = 3;
static_assert(kDimP % kPipeK == 0 && kPipeSteps % kPipeRunSteps == 0 && kInterP == 576, "pipe dims");
static_assert(3 * 152 + 56 <= 512, "sub-core register pool");

struct PipeUpJob {
  int e;      // expert id, -1 = queue drained
  int base;   // first bucket position
  int rows;   // valid rows in tile, 1..96
  int ecnt;   // total picks of expert e
  int q;      // N-panel 0..2
  int first;  // 1 if first tile of a multi-tile expert
};

template <bool FP4_A>
struct alignas(128) PipeUpSmem {
  static constexpr int kStageABytes = FP4_A ? (96 * 32) : (96 * 64);  // 3 KiB (FP4) or 6 KiB (FP8)
  struct alignas(128) Stage {
    uint8_t a[kStageABytes];
    uint4 b1[384];  // 6 KiB (12 n16 * 32 lanes * 16 B)
    uint4 b3[384];  // 6 KiB
  } st[kPipeStages];  // 60 KiB (FP4) or 72 KiB (FP8)
  uint64_t full[kPipeStages], empty[kPipeStages];
  uint64_t job_full[2], job_empty[2];
  uint64_t run_full[kPipeRunRing], run_empty[kPipeRunRing];
  uint4 xsc[kPipeRunRing][96];             // 6 KiB: 16 K32 activation scales per row per run
  uint32_t cword[kPipeRunRing][8][24];     // 3 KiB: 8 steps x (12 W1 + 12 W3) 1-bit scale code words
  uint32_t s1[kPipeStages][96];            // 1.5 KiB: 12 n16 * 8 g8 decoded W1 scales
  uint32_t s3[kPipeStages][96];            // 1.5 KiB: 12 n16 * 8 g8 decoded W3 scales
  uint32_t sfl[2][96];                     // 768 B: 12 n16 * 8 flag/raw-offset words per job slot
  int stok[2][96];                         // 768 B
  float srw[2][96];                        // 768 B
  PipeUpJob job[2];
};
static_assert(sizeof(PipeUpSmem<true>) <= 99 * 1024, "PipeUpSmem<true> exceeds GB10 SMEM");
static_assert(sizeof(PipeUpSmem<false>) <= 99 * 1024, "PipeUpSmem<false> exceeds GB10 SMEM");

template <bool H, bool FP4_A>
__global__ __launch_bounds__(512, 1) void k_moe_up_96x192_pipe(
    MoePArgs a, const int4* __restrict__ tiles96, const int* __restrict__ ntiles96, uint32_t* __restrict__ ticket,
    const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW3, int hq_perm) {
  constexpr int M_TILE = 96;
  constexpr uint32_t kTxBytes = 2u * 12u * 4u * 128u;  // 12288 B (W1 + W3 K64 TMA)

  extern __shared__ __align__(128) uint8_t sm_raw[];
  auto& sm = *reinterpret_cast<PipeUpSmem<FP4_A>*>(sm_raw);
  const int tid = threadIdx.x;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kPipeStages; ++s) {
      mbar_init(&sm.full[s], 33u);   // 32 loader lanes + 1 TMA expect_tx arrival
      mbar_init(&sm.empty[s], 384u);
    }
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      mbar_init(&sm.job_full[s], 32u);
      mbar_init(&sm.job_empty[s], 384u + 32u * kPipeLoaders);
    }
#pragma unroll
    for (int s = 0; s < kPipeRunRing; ++s) {
      mbar_init(&sm.run_full[s], 32u);
      mbar_init(&sm.run_empty[s], 384u + 32u * kPipeLoaders);
    }
    fence_async_shared();
  }
  __syncthreads();

  const int lane = tid & 31;
  if (tid >= 384) asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");

  if (tid >= 384 + 32 * kPipeLoaders) {
    // ---- 1 Scout Warp (warp 15, 56 regs): claim jobs, resolve rows/flags, stream K512 scale runs ----
    const uint64_t pol_ef = l2_policy(1);
    uint32_t runs = 0u;
#pragma unroll 1
    for (uint32_t jn = 0;; ++jn) {
      const int s = jn & 1u;
      if (jn >= 2u) mbar_wait(&sm.job_empty[s], ((jn >> 1) - 1u) & 1u);
      PipeUpJob& j = sm.job[s];
      if (lane == 0) {
        const uint32_t wid = atomicAdd(ticket, 1u);
        const uint32_t ntiles = (uint32_t)__ldg(ntiles96);
        int e = -1;
        if (wid < ntiles * 3u) {
          const int tile_idx = (int)(wid / 3u);
          const int q = (int)(wid % 3u);
          const int4 te = __ldg(tiles96 + tile_idx);
          e = te.x;
          j.base = te.y;
          j.rows = te.z;
          j.ecnt = te.w;
          j.q = q;
          j.first = (te.w > M_TILE && a.off && te.y == __ldg(a.off + e)) ? 1 : 0;
        }
        j.e = e;
      }
      __syncwarp();
      const int e = j.e;
      if (e >= 0) {
        const int base = j.base, rows = j.rows, q = j.q;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int r = lane + it * 32;
          const bool in = r < rows;
          sm.stok[s][r] = in ? map_ag_tok(__ldg(a.perm_tok + base + r), a) : 0;
          sm.srw[s][r] = in ? __ldg(a.perm_w + base + r) : 0.f;
        }
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int i = lane + it * 32;
          const int ng = i >> 3, f = i & 7;
          const uint32_t cbo = ((uint32_t)e * kT13P + (q * 12 + ng)) * kB13P;
          sm.sfl[s][i] = __ldg((f < 3 || f == 6 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + (f < 6 ? f % 3 : 3));
        }
      }
      __syncwarp();
      mbar_arrive(&sm.job_full[s]);
      if (e < 0) return;

      const int rows = j.rows, q = j.q, first = j.first;
      const int r_pf = lane * 3 + q;
      const int tok_pf = r_pf < rows ? sm.stok[s][r_pf] : -1;
#pragma unroll 1
      for (int w = 0; w < kPipeRuns; ++w, ++runs) {
        const uint32_t qr = runs & 3u, use = runs >> 2;
        if (use) mbar_wait(&sm.run_empty[qr], (use - 1u) & 1u);
        if (tok_pf >= 0) {
          if constexpr (FP4_A) {
            const uint8_t* xp = a.xq + (size_t)tok_pf * (kDimP / 2) + w * 256;
            pipe_prefetch_el(xp);
            pipe_prefetch_el(xp + 128);
          } else {
            const uint8_t* xp = a.xq + (size_t)tok_pf * kDimP + w * 512;
            pipe_prefetch_el(xp);
            pipe_prefetch_el(xp + 128);
            pipe_prefetch_el(xp + 256);
            pipe_prefetch_el(xp + 384);
          }
        }
        if (first) {
          const size_t woff0 = (size_t)e * kW13P + (size_t)(q * 12) * kP1P * 512 + (size_t)(w * 8) * 512 + lane * 128;
#pragma unroll 1
          for (int ng = 0; ng < 12; ++ng) {
            const size_t o = woff0 + (size_t)ng * kP1P * 512;
            pipe_prefetch_el(a.w.w1 + o);
            pipe_prefetch_el(a.w.w3 + o);
          }
        }
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int r = lane + it * 32;
          if (r < rows) {
            cp_async16<H>(smem_addr(&sm.xsc[qr][r]), a.xs + (size_t)sm.stok[s][r] * kKB1P + w * 16, true, pol_ef);
          } else {
            sm.xsc[qr][r] = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          }
        }
        dsk::cp_async_commit();
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          const int idx = lane + it * 32;
          const int k = idx & 7, mng = idx >> 3;
          const bool is3 = mng >= 12;
          const int ng = is3 ? (mng - 12) : mng;
          const uint32_t cbo = ((uint32_t)e * kT13P + (q * 12 + ng)) * kB13P;
          sm.cword[qr][k][mng] = __ldg((is3 ? a.w.c3.code : a.w.c1.code) + cbo + w * 8 + k);
        }
        dsk::cp_async_wait<0>();
        __syncwarp();
        mbar_arrive(&sm.run_full[qr]);
      }
    }
  }

  if (tid >= 384) {
    // ---- 3 Loader Warps (warps 12..14, 56 regs): round-robin K64 TMA + cp.async A + decode W scales ----
    const uint64_t pol_ef = l2_policy(1), pol_el = l2_policy(2);
    const uint32_t first = (uint32_t)(tid - 384) >> 5;
    uint32_t gi = first, ga = first, jn = 0u;
    int ks = (int)first;
    uint32_t run = ~0u;
    bool fresh = true, drained = false;
#pragma unroll 1
    for (;;) {
      bool issue = false;
      if (!drained && gi - ga < 2u * kPipeLoaders) {
        if (fresh) {
          mbar_wait(&sm.job_full[jn & 1u], (jn >> 1) & 1u);
          fresh = false;
          drained = sm.job[jn & 1u].e < 0;
        }
        if (!drained) {
          const uint32_t use = gi >> 2;
          issue = (use == 0u) || pipe_mbar_poll(&sm.empty[gi & 3u], (use - 1u) & 1u);
          if (!issue && gi == ga) {
            mbar_wait(&sm.empty[gi & 3u], (use - 1u) & 1u);
            issue = true;
          }
        }
      }
      if (issue) {
        const uint32_t st = gi & 3u;
        auto& stage = sm.st[st];
        const int s = jn & 1u;
        const PipeUpJob& j = sm.job[s];
        const int e = j.e, q = j.q, rows = j.rows;
        const uint64_t w_pol = (j.ecnt > M_TILE) ? pol_el : pol_ef;
        if (lane == 0) {
          const uint32_t mbar_a = smem_addr(&sm.full[st]);
          mbar_expect_tx(&sm.full[st], kTxBytes);
          if constexpr (H) {
            tma_load_3d_hint(smem_addr(stage.b1), &tmW1, mbar_a, 0, 4 * ks, e * kT13P + q * 12, w_pol);
            tma_load_3d_hint(smem_addr(stage.b3), &tmW3, mbar_a, 0, 4 * ks, e * kT13P + q * 12, w_pol);
          } else {
            tma_load_3d(smem_addr(stage.b1), &tmW1, mbar_a, 0, 4 * ks, e * kT13P + q * 12);
            tma_load_3d(smem_addr(stage.b3), &tmW3, mbar_a, 0, 4 * ks, e * kT13P + q * 12);
          }
        }
        const uint64_t x_pol = (q < 2) ? pol_el : pol_ef;
        const uint32_t smA_st = smem_addr(stage.a);
        if constexpr (FP4_A) {
#pragma unroll
          for (int it = 0; it < 6; ++it) {
            const int u = lane + it * 32, r = u >> 1, blk = u & 1;
            const int sw = r * 32 + 16 * (blk ^ ((r >> 2) & 1));
            cp_async16<H>(smA_st + sw, a.xq + (size_t)sm.stok[s][r] * (kDimP / 2) + ks * 32 + 16 * blk, r < rows,
                          x_pol);
          }
        } else {
#pragma unroll 4
          for (int it = 0; it < 12; ++it) {
            const int u = lane + it * 32, r = u >> 2, c = u & 3;
            const int sw = r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
            cp_async16<H>(smA_st + sw, a.xq + (size_t)sm.stok[s][r] * kDimP + ks * 64 + 16 * c, r < rows, x_pol);
          }
        }
        dsk::cp_async_commit();
        if ((gi >> 3) != run) {
          if (run != ~0u) mbar_arrive(&sm.run_empty[run & 3u]);
          run = gi >> 3;
          mbar_wait(&sm.run_full[run & 3u], (run >> 2) & 1u);
        }
        const uint32_t* cw = sm.cword[run & 3u][ks & 7];
        const uint32_t bit = 1u << (ks & 31);
#pragma unroll
        for (int it = 0; it < 3; ++it) {
          const int idx = lane + it * 32;
          const int ng = idx >> 3, g8 = idx & 7;
          const uint32_t* f13 = &sm.sfl[s][ng * 8];
          const uint32_t fl1 = f13[ks >> 5], fl3 = f13[3 + (ks >> 5)];
          uint32_t sw1 = ((cw[ng] >> g8) & 0x01010101u) + a.w.c1.base4;
          if (fl1 & bit) sw1 = ldg32<H>(a.w.c1.raw + raw_at13(f13, f13[6], ks) + g8 * 4, w_pol);
          uint32_t sw3 = ((cw[12 + ng] >> g8) & 0x01010101u) + a.w.c3.base4;
          if (fl3 & bit) sw3 = ldg32<H>(a.w.c3.raw + raw_at13(f13 + 3, f13[7], ks) + g8 * 4, w_pol);
          sm.s1[st][idx] = sw1;
          sm.s3[st][idx] = sw3;
        }
        gi += kPipeLoaders;
        ks += kPipeLoaders;
        if (ks >= kPipeSteps) {
          ks -= kPipeSteps;
          ++jn;
          fresh = true;
          mbar_arrive(&sm.job_empty[s]);
        }
      } else {
        if (gi == ga) return;
        if (gi - ga == kPipeLoaders) dsk::cp_async_wait<0>();
        else dsk::cp_async_wait<1>();
        mbar_arrive(&sm.full[ga & 3u]);
        ga += kPipeLoaders;
      }
    }
  }

  // ---- 12 Consumer Warps (384 threads, 152 regs): ascending K64 MMA + register-only shuffle epilogue ----
  asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n");
  const int warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int mw = warp / 6, nw = warp % 6;
  const int wm = mw * 48;
  const int sa0 = wm + g + 8 * (lane & 1);
  const uint64_t pol_x_out = l2_policy(a.l2 & 4 ? 2 : 0);
  uint32_t step = 0u;

#pragma unroll 1
  for (uint32_t jn = 0;; ++jn) {
    const int slot = jn & 1u;
    mbar_wait(&sm.job_full[slot], (jn >> 1) & 1u);
    if (sm.job[slot].e < 0) return;
    const int rows = sm.job[slot].rows, base = sm.job[slot].base, q = sm.job[slot].q;
    const int mt = min(3, max(0, (rows - wm + 15) >> 4));
    const bool warp_active = (mt > 0), warp_full = (mt == 3);

    float acc1[3][4][4], acc3[3][4][4];
    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < 3; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc1[mi][j][0] = acc1[mi][j][1] = acc1[mi][j][2] = acc1[mi][j][3] = 0.f;
          acc3[mi][j][0] = acc3[mi][j][1] = acc3[mi][j][2] = acc3[mi][j][3] = 0.f;
        }
    }

#pragma unroll 1
    for (int ks = 0; ks < kPipeSteps; ++ks, ++step) {
      const uint32_t st = step & 3u, run = step >> 3, qr = run & 3u;
      if ((ks & 7) == 0) mbar_wait(&sm.run_full[qr], (run >> 2) & 1u);
      mbar_wait(&sm.full[st], (step >> 2) & 1u);
      if (warp_active) {
        const uint4* B1 = sm.st[st].b1;
        const uint4* B3 = sm.st[st].b3;
        const uint32_t sfa0 = reinterpret_cast<const uint16_t*>(&sm.xsc[qr][sa0])[ks & 7];
        const uint32_t sfa1 = (mt > 1) ? reinterpret_cast<const uint16_t*>(&sm.xsc[qr][sa0 + 16])[ks & 7] : 0x7F7Fu;
        const uint32_t sfa2 = (mt > 2) ? reinterpret_cast<const uint16_t*>(&sm.xsc[qr][sa0 + 32])[ks & 7] : 0x7F7Fu;
        const uint32_t sw1_0 = sm.s1[st][(2 * nw) * 8 + g], sw3_0 = sm.s3[st][(2 * nw) * 8 + g];
        const uint32_t sw1_1 = sm.s1[st][(2 * nw + 1) * 8 + g], sw3_1 = sm.s3[st][(2 * nw + 1) * 8 + g];
        if constexpr (FP4_A) {
          const uint8_t* A4 = sm.st[st].a;
          const uint4 w1_0 = B1[(2 * nw) * 32 + lane];
          const uint4 w3_0 = B3[(2 * nw) * 32 + lane];
          const uint4 w1_1 = B1[(2 * nw + 1) * 32 + lane];
          const uint4 w3_1 = B3[(2 * nw + 1) * 32 + lane];
          const uint32_t s1_0lo = sw1_0 & 0xFFFFu, s1_0hi = sw1_0 >> 16;
          const uint32_t s3_0lo = sw3_0 & 0xFFFFu, s3_0hi = sw3_0 >> 16;
          const uint32_t s1_1lo = sw1_1 & 0xFFFFu, s1_1hi = sw1_1 >> 16;
          const uint32_t s3_1lo = sw3_1 & 0xFFFFu, s3_1hi = sw3_1 >> 16;
#pragma unroll
          for (int mi = 0; mi < 3; ++mi) {
            if (mi >= mt) break;
            const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
            const int sw = ((r0 >> 2) & 1) * 16;
            const int off0 = sw + 4 * t, off1 = (sw ^ 16) + 4 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A4 + r0 * 32 + off0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A4 + r1 * 32 + off0);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A4 + r0 * 32 + off1);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A4 + r1 * 32 + off1);
            const uint32_t sfa_u = mi == 0 ? sfa0 : (mi == 1 ? sfa1 : sfa2);
            mma_mxf4_k64(acc1[mi][0], a0, a1, a2, a3, w1_0.x, w1_0.y, sfa_u, s1_0lo);
            mma_mxf4_k64(acc3[mi][0], a0, a1, a2, a3, w3_0.x, w3_0.y, sfa_u, s3_0lo);
            mma_mxf4_k64(acc1[mi][1], a0, a1, a2, a3, w1_0.z, w1_0.w, sfa_u, s1_0hi);
            mma_mxf4_k64(acc3[mi][1], a0, a1, a2, a3, w3_0.z, w3_0.w, sfa_u, s3_0hi);
            mma_mxf4_k64(acc1[mi][2], a0, a1, a2, a3, w1_1.x, w1_1.y, sfa_u, s1_1lo);
            mma_mxf4_k64(acc3[mi][2], a0, a1, a2, a3, w3_1.x, w3_1.y, sfa_u, s3_1lo);
            mma_mxf4_k64(acc1[mi][3], a0, a1, a2, a3, w1_1.z, w1_1.w, sfa_u, s1_1hi);
            mma_mxf4_k64(acc3[mi][3], a0, a1, a2, a3, w3_1.z, w3_1.w, sfa_u, s3_1hi);
          }
        } else {
          const uint8_t* A = sm.st[st].a;
          const uint32_t* p1_0 = reinterpret_cast<const uint32_t*>(&B1[(2 * nw) * 32 + lane]);
          const uint32_t* p3_0 = reinterpret_cast<const uint32_t*>(&B3[(2 * nw) * 32 + lane]);
          const uint32_t* p1_1 = reinterpret_cast<const uint32_t*>(&B1[(2 * nw + 1) * 32 + lane]);
          const uint32_t* p3_1 = reinterpret_cast<const uint32_t*>(&B3[(2 * nw + 1) * 32 + lane]);
          auto run_kb = [&](auto kb_tag) {
            constexpr int kb = decltype(kb_tag)::value;
            constexpr uint16_t BID_A = (uint16_t)kb;
            constexpr uint16_t B_LO = (uint16_t)kb;
            constexpr uint16_t B_HI = (uint16_t)(2 + kb);
            if (warp_full) {
              uint32_t a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;
              {
                const int r0 = wm + 0 + g, off0 = 32 * (kb ^ ((r0 >> 1) & 1)) + 8 * t;
                const uint2 lo = *reinterpret_cast<const uint2*>(A + r0 * 64 + off0);
                const uint2 hi = *reinterpret_cast<const uint2*>(A + (r0 + 8) * 64 + off0);
                a00 = lo.x; a01 = hi.x; a02 = lo.y; a03 = hi.y;
              }
              {
                const int r1 = wm + 16 + g, off1 = 32 * (kb ^ ((r1 >> 1) & 1)) + 8 * t;
                const uint2 lo = *reinterpret_cast<const uint2*>(A + r1 * 64 + off1);
                const uint2 hi = *reinterpret_cast<const uint2*>(A + (r1 + 8) * 64 + off1);
                a10 = lo.x; a11 = hi.x; a12 = lo.y; a13 = hi.y;
              }
              {
                const int r2 = wm + 32 + g, off2 = 32 * (kb ^ ((r2 >> 1) & 1)) + 8 * t;
                const uint2 lo = *reinterpret_cast<const uint2*>(A + r2 * 64 + off2);
                const uint2 hi = *reinterpret_cast<const uint2*>(A + (r2 + 8) * 64 + off2);
                a20 = lo.x; a21 = hi.x; a22 = lo.y; a23 = hi.y;
              }
              auto rb = [&](auto bid_b_tag, uint32_t word, uint32_t sfb, float (&acc)[3][4][4], int ni) {
                constexpr uint16_t BID_B = decltype(bid_b_tag)::value;
                uint32_t b0, b1;
                e2m1x8_expand(word, b0, b1);
                mma_e4m3_e2m1_bid<BID_A, BID_B>(acc[0][ni], a00, a01, a02, a03, b0, b1, sfa0, sfb);
                mma_e4m3_e2m1_bid<BID_A, BID_B>(acc[1][ni], a10, a11, a12, a13, b0, b1, sfa1, sfb);
                mma_e4m3_e2m1_bid<BID_A, BID_B>(acc[2][ni], a20, a21, a22, a23, b0, b1, sfa2, sfb);
              };
              rb(std::integral_constant<uint16_t, B_LO>{}, p1_0[kb], sw1_0, acc1, 0);
              rb(std::integral_constant<uint16_t, B_LO>{}, p3_0[kb], sw3_0, acc3, 0);
              rb(std::integral_constant<uint16_t, B_HI>{}, p1_0[2 + kb], sw1_0, acc1, 1);
              rb(std::integral_constant<uint16_t, B_HI>{}, p3_0[2 + kb], sw3_0, acc3, 1);
              rb(std::integral_constant<uint16_t, B_LO>{}, p1_1[kb], sw1_1, acc1, 2);
              rb(std::integral_constant<uint16_t, B_LO>{}, p3_1[kb], sw3_1, acc3, 2);
              rb(std::integral_constant<uint16_t, B_HI>{}, p1_1[2 + kb], sw1_1, acc1, 3);
              rb(std::integral_constant<uint16_t, B_HI>{}, p3_1[2 + kb], sw3_1, acc3, 3);
            } else {
#pragma unroll
              for (int mi = 0; mi < 3; ++mi) {
                if (mi >= mt) break;
                const int r = wm + mi * 16 + g, off = 32 * (kb ^ ((r >> 1) & 1)) + 8 * t;
                const uint2 lo = *reinterpret_cast<const uint2*>(A + r * 64 + off);
                const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * 64 + off);
                const uint32_t a0 = lo.x, a1 = hi.x, a2 = lo.y, a3 = hi.y;
                const uint32_t sfa = mi == 0 ? sfa0 : (mi == 1 ? sfa1 : sfa2);
                auto rb1 = [&](auto bid_b_tag, uint32_t word, uint32_t sfb, float (&acc)[4]) {
                  constexpr uint16_t BID_B = decltype(bid_b_tag)::value;
                  uint32_t b0, b1;
                  e2m1x8_expand(word, b0, b1);
                  mma_e4m3_e2m1_bid<BID_A, BID_B>(acc, a0, a1, a2, a3, b0, b1, sfa, sfb);
                };
                rb1(std::integral_constant<uint16_t, B_LO>{}, p1_0[kb], sw1_0, acc1[mi][0]);
                rb1(std::integral_constant<uint16_t, B_LO>{}, p3_0[kb], sw3_0, acc3[mi][0]);
                rb1(std::integral_constant<uint16_t, B_HI>{}, p1_0[2 + kb], sw1_0, acc1[mi][1]);
                rb1(std::integral_constant<uint16_t, B_HI>{}, p3_0[2 + kb], sw3_0, acc3[mi][1]);
                rb1(std::integral_constant<uint16_t, B_LO>{}, p1_1[kb], sw1_1, acc1[mi][2]);
                rb1(std::integral_constant<uint16_t, B_LO>{}, p3_1[kb], sw3_1, acc3[mi][2]);
                rb1(std::integral_constant<uint16_t, B_HI>{}, p1_1[2 + kb], sw1_1, acc1[mi][3]);
                rb1(std::integral_constant<uint16_t, B_HI>{}, p3_1[2 + kb], sw3_1, acc3[mi][3]);
              }
            }
          };
          run_kb(std::integral_constant<int, 0>{});
          run_kb(std::integral_constant<int, 1>{});
        }
      }
      fence_async_shared();
      mbar_arrive(&sm.empty[st]);
      if ((ks & 7) == 7) mbar_arrive(&sm.run_empty[qr]);
    }

    // Register-only epilogue: SwiGLU + routing weight + bf16 round + UE8M0 amax + FP4/E4M3 pack (0 SMEM!).
    if (warp_active) {
      if constexpr (FP4_A) {
#pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
          if (mi >= mt) break;
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const int r = wm + mi * 16 + g + 8 * hr;
            const float rw = r < rows ? sm.srw[slot][r] : 0.f;
            float v[8], am = 0.f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const float gt = __bfloat162float(__float2bfloat16_rn(acc1[mi][ni][2 * hr + j]));
                const float up = __bfloat162float(__float2bfloat16_rn(acc3[mi][ni][2 * hr + j]));
                const float vv = __bfloat162float(__float2bfloat16_rn(rw * swiglu(gt, up)));
                v[ni * 2 + j] = vv;
                am = fmaxf(am, fabsf(vv));
              }
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const uint32_t ex = act_scale_byte_fp4(am);
            const float inv = __uint_as_float((254u - ex) << 23);
            const uint32_t pk = e2m1x2_pack(v[0] * inv, v[1] * inv)
                              | (e2m1x2_pack(v[2] * inv, v[3] * inv) << 8)
                              | (e2m1x2_pack(v[4] * inv, v[5] * inv) << 16)
                              | (e2m1x2_pack(v[6] * inv, v[7] * inv) << 24);
            const uint32_t p1 = __shfl_xor_sync(0xffffffffu, pk, 1);
            const uint32_t p2 = __shfl_xor_sync(0xffffffffu, pk, 2);
            const uint32_t p3 = __shfl_xor_sync(0xffffffffu, pk, 3);
            if (t == 0 && r < rows) {
              const uint32_t u01_lo = __byte_perm(pk, p1, 0x5140u);
              const uint32_t u23_lo = __byte_perm(p2, p3, 0x5140u);
              const uint32_t u01_hi = __byte_perm(pk, p1, 0x7362u);
              const uint32_t u23_hi = __byte_perm(p2, p3, 0x7362u);
              const uint4 o = make_uint4(__byte_perm(u01_lo, u23_lo, 0x5410u), __byte_perm(u01_lo, u23_lo, 0x7632u),
                                         __byte_perm(u01_hi, u23_hi, 0x5410u), __byte_perm(u01_hi, u23_hi, 0x7632u));
              stg128<H>(a.hq + (size_t)(base + r) * kInterP4 + q * 96 + 16 * nw, o, pol_x_out);
              a.hs[(size_t)(base + r) * kKB2P + q * 6 + nw] = (uint8_t)ex;
            }
          }
        }
      } else {
#pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
          if (mi >= mt) break;
          uint32_t pk[2][2];
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const int r = wm + mi * 16 + g + 8 * hr;
            const float rw = r < rows ? sm.srw[slot][r] : 0.f;
            float v[8], am = 0.f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const float gt = __bfloat162float(__float2bfloat16_rn(acc1[mi][ni][2 * hr + j]));
                const float up = __bfloat162float(__float2bfloat16_rn(acc3[mi][ni][2 * hr + j]));
                const float vv = __bfloat162float(__float2bfloat16_rn(rw * swiglu(gt, up)));
                v[ni * 2 + j] = vv;
                am = fmaxf(am, fabsf(vv));
              }
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const uint32_t ex = act_scale_byte(am);
            const float inv = __uint_as_float((254u - ex) << 23);
            pk[hr][0] = e4m3x4_hw(v[0], v[1], v[2], v[3], inv);
            pk[hr][1] = e4m3x4_hw(v[4], v[5], v[6], v[7], inv);
            if (t == 0 && r < rows) a.hs[(size_t)(base + r) * kKB2P + q * 6 + nw] = (uint8_t)ex;
          }
          const uint32_t own[4] = {pk[0][0], pk[0][1], pk[1][0], pk[1][1]};
          uint32_t col[4];
#pragma unroll
          for (int x = 0; x < 4; ++x) {
            const int want = t ^ x;
            const uint32_t send = (want & 2) ? ((want & 1) ? own[3] : own[2]) : ((want & 1) ? own[1] : own[0]);
            col[x] = x ? __shfl_xor_sync(0xffffffffu, send, x) : send;
          }
          const uint32_t c0 = (t & 2) ? ((t & 1) ? col[3] : col[2]) : ((t & 1) ? col[1] : col[0]);
          const uint32_t c1 = (t & 2) ? ((t & 1) ? col[2] : col[3]) : ((t & 1) ? col[0] : col[1]);
          const uint32_t c2 = (t & 2) ? ((t & 1) ? col[1] : col[0]) : ((t & 1) ? col[3] : col[2]);
          const uint32_t c3 = (t & 2) ? ((t & 1) ? col[0] : col[1]) : ((t & 1) ? col[2] : col[3]);
          const uint32_t w0 = __byte_perm(c0, c1, 0x5410u);
          const uint32_t w1 = __byte_perm(c2, c3, 0x5410u);
          const uint32_t w2 = __byte_perm(c0, c1, 0x7632u);
          const uint32_t w3 = __byte_perm(c2, c3, 0x7632u);
          uint4 o = make_uint4(w0, w1, w2, w3);
          if (hq_perm) {
            const int half = t & 1;
            const uint32_t x0 = __shfl_xor_sync(0xffffffffu, half ? w0 : w1, 1);
            const uint32_t x1 = __shfl_xor_sync(0xffffffffu, half ? w2 : w3, 1);
            o = half ? make_uint4(x0, x1, w1, w3) : make_uint4(w0, w2, x0, x1);
          }
          const int r = wm + mi * 16 + g + (t >> 1) * 8;
          if (r < rows) {
            stg128<H>(a.hq + (size_t)(base + r) * kInterP + q * 192 + nw * 32 + (t & 1) * 16, o, pol_x_out);
          }
        }
      }
    }
    mbar_arrive(&sm.job_empty[slot]);
  }
}



// Build ascending-expert 128-row tiles + per-pick ascending slot (0..5) for k_moe_down_p24a_band.
__global__ void __launch_bounds__(256) k_moe_prep_p24a(const int* __restrict__ off, int E,
                                                        const int* __restrict__ pos_srt, int M,
                                                        int4* __restrict__ tiles128, int* __restrict__ ntiles128,
                                                        uint32_t* __restrict__ work_ctr,
                                                        uint8_t* __restrict__ perm_slot,
                                                        uint32_t* __restrict__ tickets, int n_ctrs) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int nt = 0;
    for (int e = 0; e < E; ++e) {
      const int o0 = off[e], cnt = off[e + 1] - o0;
      for (int m0 = 0; m0 < cnt; m0 += 128) tiles128[nt++] = make_int4(e, o0 + m0, min(128, cnt - m0), cnt);
    }
    for (int i = off[E]; i < M * kTopK; i += 128)
      tiles128[nt++] = make_int4(-1, i, min(128, M * kTopK - i), 0);
    *ntiles128 = nt;
    for (int i = 0; i < n_ctrs; ++i) work_ctr[i] = 0u;
  }
  if (tid < M) {
    tickets[tid] = 0u;
    const int* pos = pos_srt + tid * kTopK;
    bool missing = false;
    if (off[E] != M * kTopK)
      for (int j = 0; j < kTopK; ++j) missing |= pos[j] >= off[E];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      int slot = k;
      if (missing) {
        slot = 0;
        for (int j = 0; j < kTopK; ++j) slot += pos[j] < pos[k];
      }
      perm_slot[pos[k]] = (uint8_t)slot;
    }
  }
}

constexpr int kBandCols256 = 256;
constexpr int kBandCols128 = 128;
constexpr int kMaxNBands = kDimP / kBandCols128;
static_assert(kDimP % kBandCols256 == 0 && kDimP % kBandCols128 == 0 && kMaxNBands == 40);

template <int BandCols>
constexpr int kDownP24aUnion = (BandCols == 256) ? 65536 : 36864;
template <int BandCols>
constexpr int kDownP24aSmemT =
    kDownP24aUnion<BandCols> + 128 * kKB2P + (BandCols / 16) * kP2P * 8 * 4 + 128 * 4 + 128 + 16;
static_assert(kDownP24aSmemT<256> == 73104 && kDownP24aSmemT<128> == 42128);

template <int BandCols = kBandCols256>
__host__ __device__ constexpr size_t dmr_band_bytes(int rq, bool bf16_wire = false) {
  return (size_t)comm::kRanks * rq * BandCols * (bf16_wire ? sizeof(__nv_bfloat16) : sizeof(float));
}
// ch.cap is uint32_t. Check before narrowing either the row count or the post.
template <int BandCols = kBandCols256>
constexpr bool dmr_fits(int M, int rq, uint32_t cap, bool bf16_wire = false) {
  return rq > 0 && (int64_t)comm::kRanks * rq >= M && dmr_band_bytes<BandCols>(rq, bf16_wire) <= cap;
}
static_assert(dmr_band_bytes<256>(12288 / comm::kRanks) == (12u << 20));
static_assert(dmr_band_bytes<256>(8192 / comm::kRanks, true) == (4u << 20));
static_assert(dmr_band_bytes<128>(16384 / comm::kRanks, true) == (4u << 20));
static_assert(dmr_band_bytes<128>(8192 / comm::kRanks, true) == (2u << 20));
static_assert(dmr_fits<256>(16384, 16384 / comm::kRanks, 16u << 20));
static_assert(dmr_fits<256>(8192, 8192 / comm::kRanks, 4u << 20, true));
static_assert(dmr_fits<128>(16384, 16384 / comm::kRanks, 4u << 20, true));
static_assert(!dmr_fits<256>(16384, 16384 / comm::kRanks, 4u << 20, true));
static_assert(!dmr_fits<256>(12288, 12288 / comm::kRanks, (12u << 20) - 1));
static_assert(!dmr_fits<256>(12289, 12288 / comm::kRanks, 16u << 20));
static_assert(!dmr_fits<256>(12288, INT32_MAX, UINT32_MAX));

inline bool env_pf_fp4_bf16_band() {
  static const bool v =
      !std::getenv("DSGB10_PF_FP4_BF16_BAND") || std::atoi(std::getenv("DSGB10_PF_FP4_BF16_BAND")) != 0;
  return v;
}

inline int env_pf_dmr_band128() {
  const char* e = std::getenv("DSGB10_PF_DMR_BAND128");
  return (e && e[0]) ? std::atoi(e) : -1;
}

inline bool dmr_use_band128(int M_band, int rq, uint32_t cap, bool bf16_wire, bool bf16_band) {
  (void)M_band;
  (void)bf16_band;
  const int mode = env_pf_dmr_band128();
  if (mode == 0) return false;
  if (mode > 0) return true;
  // Auto (-1 / unset): keep fast 256-col bands whenever they fit in ch.cap (silicon-verified 1.5x faster
  // than 128-col at both 16K and 32K paired due to half the activation re-reads); fall back to 128-col
  // only when a 256-col wire band exceeds ch.cap while a 128-col wire band fits.
  if (rq > 0 && dmr_band_bytes<256>(rq, bf16_wire) > cap && dmr_band_bytes<128>(rq, bf16_wire) <= cap) return true;
  return false;
}

template <bool H, bool CS, bool DMR = false, bool TMA = false, bool PERM_A = false,
          bool FP4_A = false, bool BF16_WIRE = false, bool BF16_BAND = false, bool PAIRED_BOTH = false,
          int BandCols = kBandCols256>
__global__ __maxnreg__(128) void k_moe_down_p24a(
    MoePArgs a, const int4* __restrict__ tiles128, const int* __restrict__ ntiles128,
    uint32_t* __restrict__ work_ctr, const uint8_t* __restrict__ perm_slot, float* __restrict__ band,
    uint32_t* __restrict__ tickets, int cb_0, int ncb, int B,
    const __grid_constant__ CUtensorMap tmW2,
    const __grid_constant__ CUtensorMap tmW2_tail,
    comm::DevChannel ch = {}, uint32_t* __restrict__ band_done = nullptr,
    const uint32_t* __restrict__ rs_consumed = nullptr, int rq = 0, int ab_remap = 0, int dmr_flags = 0,
    int tok_base = 0, int M0_split = 0, int rq1 = 0) {
  static_assert(BandCols == 128 || BandCols == 256);
  constexpr int M_TILE = 128, N_TILE = BandCols, NS = kP2P, ST = 3;
  constexpr int kN16 = N_TILE / 16;                // 16 (256-col) or 8 (128-col)
  constexpr int kNWarps = kN16 / 2;                // 8 (256-col) or 4 (128-col); each warp owns 32 cols (2 n16 grps)
  constexpr int kMWarps = 16 / kNWarps;            // 2 (256-col) or 4 (128-col)
  constexpr int kRowsPerMWarp = M_TILE / kMWarps;  // 64 (256-col) or 32 (128-col)
  constexpr int kMT = kRowsPerMWarp / 16;          // 4 (256-col) or 2 (128-col)
  constexpr int kSmBStageBytes = kN16 * 512;       // 8192 (256-col) or 4096 (128-col)
  constexpr int kSmBStageU4 = kSmBStageBytes / 16; // 512 (256-col) or 256 (128-col)
  constexpr int kUnionBytes = kDownP24aUnion<BandCols>;
  constexpr int kSwMask = (N_TILE == 128) ? 7 : 3;
  uint64_t s0_dmr = 0;
  __shared__ bool sm_last_tile;
  __shared__ __align__(8) uint64_t tma_mbar[ST];
  extern __shared__ __align__(128) uint8_t dsm_dmr[];
  // Union (65,536 B for 256-col, 36,864 B for 128-col):
  //   3-stage smA[3][128*64] (24 KiB, or 12 KiB for FP4_A) + smB[3][kN16*512] (24 KiB or 12 KiB),
  //   reused as sO[128][N_TILE] bf16 (64 KiB or 32 KiB).
  uint8_t* smA = dsm_dmr;                                           // [ST][128][64] (or [ST][128][32] when FP4_A)
  uint4* smB = reinterpret_cast<uint4*>(dsm_dmr + ST * 8192);       // [ST][kN16][32]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm_dmr);
  uint8_t* sS = dsm_dmr + kUnionBytes;                              // [128][18]
  uint32_t* sSW = reinterpret_cast<uint32_t*>(sS + M_TILE * kKB2P); // [kN16][9][8] decoded w2 scale words
  int* sm_tok = reinterpret_cast<int*>(sSW + kN16 * NS * 8);        // [128]
  uint8_t* sm_slot = reinterpret_cast<uint8_t*>(sm_tok + M_TILE);   // [128]
  __shared__ int sm_tile_id;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int mw = warp / kNWarps, nw = warp % kNWarps;
  const int nt = *ntiles128;
  const bool skip_epi = (B < 0);
  if (skip_epi) B = -B;
  const int n_groups = (ncb + B - 1) / B;
  const int total_work = n_groups * nt * B;

  const uint32_t smA0 = smem_addr(smA), smB0 = smem_addr(smB);
  const int band_stride = B * N_TILE;
  // Thread mapping for 1 cp.async16 per thread:
  //   smA (FP8): 128 rows x 4 uint4s (64 B) = 512 -> rA = tid >> 2, c16A = tid & 3
  //   smA (FP4): 128 rows x 2 uint4s (32 B) = 256 -> rA4 = tid >> 1, c16A4 = tid & 1 (tid < 256), 1-bit XOR swizzle
  //   smB: kN16 n16_grps x 32 lanes (512 B) = kN16*32 -> gB = warp (< kN16), lB = lane
  const int rA = tid >> 2, c16A = tid & 3;
  const int swA_off = PERM_A ? (rA * 64 + 16 * (c16A ^ ((rA >> 1) & 3)))
                             : (rA * 64 + 32 * ((c16A >> 1) ^ ((rA >> 1) & 1)) + 16 * (c16A & 1));
  const int rA4 = tid >> 1, c16A4 = tid & 1;
  const int swA4_off = rA4 * 32 + 16 * (c16A4 ^ ((rA4 >> 2) & 1));
  uint32_t tma_ph = 0u;
  if constexpr (TMA) {
    if (tid == 0) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(&tma_mbar[s], 1u);
      fence_async_shared();  // Publish initialized barriers to the TMA proxy.
    }
    __syncthreads();
  }

  while (true) {
    if (tid == 0) sm_tile_id = (int)atomicAdd(work_ctr, 1u);
    __syncthreads();
    const int tile_id = sm_tile_id;
    if (tile_id >= total_work) break;

    // Only a CTA holding real work may sample ch.seq. Its band cannot be
    // posted yet, so RS cannot advance the sequence during this load. A late
    // CTA finding no work never races finish_grid on the other stream.
    if constexpr (DMR) {
      if (!s0_dmr) s0_dmr = comm::next_seq(ch);
    }

    const int grp_span = nt * B;
    const int g_idx = (n_groups == 1) ? 0 : tile_id / grp_span;
    const int rem = tile_id - g_idx * grp_span;
    const int nb_base = g_idx * B;
    const int cur_B = min(B, ncb - nb_base);
    const int wt = (cur_B == 1) ? rem : rem / cur_B;
    const int loc = (cur_B == 1) ? 0 : rem - wt * cur_B;
    if (wt >= nt) continue;

    const int4 te = tiles128[wt];
    const int e = te.x, base = te.y, rows = te.z, ecnt = te.w;
    const int cb = cb_0 + nb_base + loc;
    const int col_global = cb * N_TILE;
    const int mt = min(kMT, max(0, (rows - mw * kRowsPerMWarp + 15) >> 4));
    const bool warp_active = (mt > 0);

    const uint64_t pol_w = l2_policy(ecnt <= M_TILE ? 1 : 0);
    const uint64_t pol_h = l2_policy(loc + 1 < cur_B ? 0 : 1);

    const uint8_t* hq_row = FP4_A
        ? (a.hq + (size_t)(base + (rA4 < rows ? rA4 : 0)) * kInterP4 + 16 * c16A4)
        : (a.hq + (size_t)(base + (rA < rows ? rA : 0)) * kInterP + 16 * c16A);
    const uint8_t* w2_base =
        (e < 0 || warp >= kN16) ? nullptr
                                : (a.w.w2 + (size_t)e * kW2P + ((size_t)(cb * kN16 + warp) * kP2P * 32 + lane) * 16);

    auto issue_stage = [&](int st, int p) {
      if constexpr (FP4_A) {
        if (tid < 256)
          cp_async16<false>(smA0 + st * 4096 + swA4_off, hq_row + p * 32, rA4 < rows, 0);
      } else {
        cp_async16<false>(smA0 + st * 8192 + swA_off, hq_row + p * 64, rA < rows, 0);
      }
      if constexpr (TMA) {
        if (tid == 0) {
          mbar_expect_tx(&tma_mbar[st], (uint32_t)kSmBStageBytes);
          tma_load_3d(smB0 + st * kSmBStageBytes, &tmW2, smem_addr(&tma_mbar[st]), 0, 4 * p, e * 320 + cb * kN16);
        }
      } else {
        if constexpr (kN16 == 16) {
          cp_async16<false>(smB0 + st * kSmBStageBytes + tid * 16, w2_base + (size_t)p * 512, true, 0);
        } else {
          if (tid < kN16 * 32)
            cp_async16<false>(smB0 + st * kSmBStageBytes + tid * 16, w2_base + (size_t)p * 512, true, 0);
        }
      }
      dsk::cp_async_commit();
    };

    float acc[kMT][4][4];
    if (e < 0) {  // missing picks: no weight loads, MMA or TMA barrier advances
      if (tid < rows) {
        sm_tok[tid] = __ldg(a.perm_tok + base + tid) - tok_base;
        sm_slot[tid] = __ldg(perm_slot + base + tid);
      }
      for (int i = tid; i < rows * N_TILE; i += 512) sO[i] = __float2bfloat16_rn(NAN);
      goto combine;
    }
    // Prime first 2 stages into 3-stage ring while loading scales + metadata
    issue_stage(0, 0);
    issue_stage(1, 1);

    for (int i = tid; i < M_TILE * kKB2P; i += 512) {
      const int r = i / kKB2P;
      sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
    }
    if (!skip_epi && tid < rows) {
      sm_tok[tid] = __ldg(a.perm_tok + base + tid) - tok_base;
      sm_slot[tid] = __ldg(perm_slot + base + tid);
    }
    // Load & decode all kN16 x 9 x 8 w2 scale words into sSW (1-3 loads per thread, completely overlapped!)
    {
      const uint8_t* s2_e = CS ? nullptr : a.w.s2 + (size_t)e * kS2P;
      const uint32_t* c2_e = CS ? a.w.c2.code + (size_t)e * kT2P * kB2P : nullptr;
      for (int idx = tid; idx < kN16 * NS * 8; idx += 512) {
        const int g8 = idx & 7, p = (idx >> 3) % NS, ng16 = idx / (NS * 8);
        const int n16 = cb * kN16 + ng16;
        uint32_t sw;
        if constexpr (CS) {
          const uint32_t fl = __ldg(c2_e + (size_t)n16 * kB2P + kP2P);
          sw = ldg32_sel<H>(fl, 1u << p, a.w.c2.raw + raw_at2(fl, p) + g8 * 4,
                            c2_e + (size_t)n16 * kB2P + p, pol_w);
          if (!(fl >> p & 1u)) sw = ((sw >> g8) & 0x01010101u) + a.w.c2.base4;
        } else {
          sw = ldg32<H>(s2_e + (((size_t)n16 * kP2P + p) * 8 + g8) * 4, pol_w);
        }
        sSW[idx] = sw;
      }
    }

    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < kMT; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
    }

    // Wait for stage 0 (1 stage still in flight), then compute p = 0..8 while issuing p + 2
    dsk::cp_async_wait<1>();
    if constexpr (TMA) {
      if (tid == 0) mbar_wait(&tma_mbar[0], tma_ph & 1u);
      tma_ph ^= 1u;
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      if (p + 2 < NS) issue_stage((p + 2) % ST, p + 2);
      if (warp_active) {
        const uint8_t* A_cur = smA + (p % ST) * 8192;
        const uint4* B_cur = smB + (p % ST) * kSmBStageU4;
        const uint4 w0 = B_cur[(2 * nw) * 32 + lane];
        const uint4 w1 = B_cur[(2 * nw + 1) * 32 + lane];
        const uint32_t sw0 = sSW[((2 * nw) * NS + p) * 8 + g];
        const uint32_t sw1 = sSW[((2 * nw + 1) * NS + p) * 8 + g];
        if constexpr (FP4_A) {
          const uint8_t* A4_cur = smA + (p % ST) * 4096;
          const uint32_t sfb0 = sw0 & 0xFFFFu, sfb1 = sw0 >> 16;
          const uint32_t sfb2 = sw1 & 0xFFFFu, sfb3 = sw1 >> 16;
#pragma unroll
          for (int mi = 0; mi < kMT; ++mi) {
            if (mi >= mt) break;
            const int r0 = mw * kRowsPerMWarp + mi * 16 + g, r1 = r0 + 8;
            const int swz0 = 16 * (0 ^ ((r0 >> 2) & 1)) + 4 * t;
            const int swz1 = 16 * (1 ^ ((r0 >> 2) & 1)) + 4 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A4_cur + r0 * 32 + swz0);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A4_cur + r1 * 32 + swz0);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A4_cur + r0 * 32 + swz1);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A4_cur + r1 * 32 + swz1);
            const int ar = r0 + 8 * (lane & 1);
            const uint32_t sfa = (uint32_t)sS[ar * kKB2P + 2 * p] | ((uint32_t)sS[ar * kKB2P + 2 * p + 1] << 8);
            mma_mxf4_k64(acc[mi][0], a0, a1, a2, a3, w0.x, w0.y, sfa, sfb0);
            mma_mxf4_k64(acc[mi][1], a0, a1, a2, a3, w0.z, w0.w, sfa, sfb1);
            mma_mxf4_k64(acc[mi][2], a0, a1, a2, a3, w1.x, w1.y, sfa, sfb2);
            mma_mxf4_k64(acc[mi][3], a0, a1, a2, a3, w1.z, w1.w, sfa, sfb3);
          }
        } else {
#pragma unroll
          for (int blk = 0; blk < 2; ++blk) {
            const int unit = 2 * p + blk;
            uint32_t b0[4], b1[4];
            e2m1x8_expand((&w0.x)[blk], b0[0], b1[0]);
            e2m1x8_expand((&w0.x)[2 + blk], b0[1], b1[1]);
            e2m1x8_expand((&w1.x)[blk], b0[2], b1[2]);
            e2m1x8_expand((&w1.x)[2 + blk], b0[3], b1[3]);
#pragma unroll
            for (int mi = 0; mi < kMT; ++mi) {
              if (mi >= mt) break;
              const int r = mw * kRowsPerMWarp + mi * 16 + g;
              uint32_t a0, a1, a2, a3;
              if constexpr (PERM_A) {
                const int rl = mw * kRowsPerMWarp + mi * 16 + (lane & 15), cl = 2 * blk + (lane >> 4);
                ldsm4(smA0 + (p % ST) * 8192 + rl * 64 + 16 * (cl ^ ((rl >> 1) & 3)), a0, a1, a2, a3);
              } else {
                const int off = 32 * (blk ^ ((r >> 1) & 1)) + 8 * t;
                const uint2 lo = *reinterpret_cast<const uint2*>(A_cur + r * 64 + off);
                const uint2 hi = *reinterpret_cast<const uint2*>(A_cur + (r + 8) * 64 + off);
                a0 = lo.x; a1 = hi.x; a2 = lo.y; a3 = hi.y;
              }
              const uint32_t sfa = sS[(r + 8 * (lane & 1)) * kKB2P + unit];
              if (blk == 0) {
                mma_e4m3_e2m1_bid<0, 0>(acc[mi][0], a0, a1, a2, a3, b0[0], b1[0], sfa, sw0);
                mma_e4m3_e2m1_bid<0, 2>(acc[mi][1], a0, a1, a2, a3, b0[1], b1[1], sfa, sw0);
                mma_e4m3_e2m1_bid<0, 0>(acc[mi][2], a0, a1, a2, a3, b0[2], b1[2], sfa, sw1);
                mma_e4m3_e2m1_bid<0, 2>(acc[mi][3], a0, a1, a2, a3, b0[3], b1[3], sfa, sw1);
              } else {
                mma_e4m3_e2m1_bid<0, 1>(acc[mi][0], a0, a1, a2, a3, b0[0], b1[0], sfa, sw0);
                mma_e4m3_e2m1_bid<0, 3>(acc[mi][1], a0, a1, a2, a3, b0[1], b1[1], sfa, sw0);
                mma_e4m3_e2m1_bid<0, 1>(acc[mi][2], a0, a1, a2, a3, b0[2], b1[2], sfa, sw1);
                mma_e4m3_e2m1_bid<0, 3>(acc[mi][3], a0, a1, a2, a3, b0[3], b1[3], sfa, sw1);
              }
            }
          }
        }
      }
      if (p + 2 < NS) {
        dsk::cp_async_wait<1>();
      } else if (p + 1 < NS) {
        dsk::cp_async_wait<0>();
      }
      if constexpr (TMA) {
        if (p + 1 < NS) {
          const int nxt = (p + 1) % ST;
          if (tid == 0) mbar_wait(&tma_mbar[nxt], (tma_ph >> nxt) & 1u);
          tma_ph ^= (1u << nxt);
        }
        // Every reader must order its smB loads before thread 0 refills this stage.
        if (p + ST < NS) fence_async_shared();
      }
      __syncthreads();
    }

    if (warp_active) {
#pragma unroll
      for (int mi = 0; mi < kMT; ++mi) {
        if (mi >= mt) break;
        const int r0 = mw * kRowsPerMWarp + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = 32 * nw + 8 * j + 2 * t;
          // XOR-swizzle 16-byte (8-bf16) chunks by row to eliminate bank conflicts on both write and read
          const int c8 = (c >> 3) ^ (r0 & kSwMask), sub = c & 7;
          const int c8_1 = (c >> 3) ^ (r1 & kSwMask);
          if (r0 < rows) *reinterpret_cast<uint32_t*>(&sO[r0 * N_TILE + (c8 << 3) + sub]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          if (r1 < rows) *reinterpret_cast<uint32_t*>(&sO[r1 * N_TILE + (c8_1 << 3) + sub]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  combine:
    __syncthreads();
    if (skip_epi) {
      // WRITE_DOUT probe: write 128 x N_TILE bf16 to a.dout[base+r][col_global..] with evict_first!
      constexpr int kC8 = N_TILE / 8;
      const uint64_t pol_ef = l2_policy(1);
      for (int i = tid; i < rows * kC8; i += 512) {
        const int r = i / kC8, c8 = i & (kC8 - 1);
        const int sw = c8 ^ (r & kSwMask);
        stg128<H>(a.dout + (size_t)(base + r) * kDimP + col_global + (c8 << 3),
                  *reinterpret_cast<const uint4*>(&sO[r * N_TILE + (sw << 3)]), pol_ef);
      }
      if constexpr (TMA) fence_async_shared();
      __syncthreads();
      continue;
    }
    const uint64_t pol_ef = l2_policy(1), pol_el = l2_policy(2);
    const uint32_t tk_base = (uint32_t)g_idx * 6u;
    const bool is_last_grp = (g_idx == n_groups - 1);
    const int band_col = loc * N_TILE;
    uint64_t s_dmr = 0, s_dmr1 = 0;
    float *sb_dmr = nullptr, *sb_dmr1 = nullptr;
    if constexpr (DMR) {
      if constexpr (PAIRED_BOTH) {
        s_dmr = s0_dmr + (uint64_t)(2 * g_idx);
        s_dmr1 = s_dmr + 1u;
        sb_dmr = reinterpret_cast<float*>(comm::send_buf(ch, s_dmr));
        sb_dmr1 = reinterpret_cast<float*>(comm::send_buf(ch, s_dmr1));
        constexpr int P2 = comm::kDmrDepth;
        static_assert(comm::kSlots >= 2 * P2, "Direct-MR needs two full windows");
        if (2 * g_idx + 1 > P2) {
          if (tid == 0) {
            const uint32_t need = (uint32_t)(2 * g_idx + 1 - P2);
            while (ld_acq_gpu_u32(rs_consumed) < need) __nanosleep(32u);
          }
          __syncthreads();
        }
      } else {
        s_dmr = s0_dmr + (uint64_t)g_idx;
        sb_dmr = reinterpret_cast<float*>(comm::send_buf(ch, s_dmr));
        // B=1. Wait after GEMM, before any epilogue store (including padding).
        // rs_consumed counts completed bands. The prior kernel drained locally,
        // so for g_idx < P it already covers s-P. Thereafter every peer posted
        // s-P and consumed through s-2P. Earlier tiles are already assigned.
        constexpr int P = comm::kDmrDepth;
        static_assert(comm::kSlots >= 2 * P, "Direct-MR needs two full windows");
        if (g_idx >= P) {
          if (tid == 0) {
            while (ld_acq_gpu_u32(rs_consumed) < (uint32_t)(g_idx - (P - 1))) __nanosleep(32u);
          }
          __syncthreads();
        }
      }
    }
    for (int half = 0; half < 2; ++half) {
      const int r_base = half * 64;
      const int h_valid = min(64, max(0, rows - r_base));
      if (h_valid <= 0) break;

      uint32_t rem_mask = 0u;
#pragma unroll
      for (int rs = 0; rs < 4; ++rs)
        if (warp + rs * 16 < h_valid) rem_mask |= (1u << rs);

      int my_tok = 0;
      uint32_t my_slot = 0u;
      uint32_t* my_tptr = nullptr;
      if (lane < 4 && ((rem_mask >> lane) & 1u)) {
        const int lr = r_base + warp + lane * 16;
        my_tok = sm_tok[lr];
        my_slot = (uint32_t)sm_slot[lr];
        my_tptr = tickets + (size_t)my_tok * B + loc;
      }

      int empty_sweeps = 0;
      while (rem_mask != 0u) {
        bool lane_ready = false;
        if (lane < 4 && ((rem_mask >> lane) & 1u)) {
          const uint32_t expected = tk_base + my_slot;
          lane_ready = (expected == 0u) ? true : (ld_acq_gpu_u32(my_tptr) == expected);
        }
        const uint32_t ready_mask = __ballot_sync(0xFFFFFFFFu, lane_ready) & 0xFu;
        if (ready_mask == 0u) {
          ++empty_sweeps;
          if (empty_sweeps > 8) __nanosleep(64u);
          else if (empty_sweeps > 2) __nanosleep(32u);
          continue;
        }
        // The ballot shares readiness. Order every lane's band loads after the ticket acquires.
        __syncwarp();
        empty_sweeps = 0;
        rem_mask &= ~ready_mask;
        uint32_t rel_mask = 0u;

#pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
          if ((ready_mask & (1u << rs)) == 0u) continue;
          const int lr = r_base + warp + rs * 16;
          const int tok = sm_tok[lr];
          const uint32_t slot = (uint32_t)sm_slot[lr];
          float4* acc_f4 = BF16_BAND ? nullptr : reinterpret_cast<float4*>(band + (size_t)tok * band_stride + band_col);
          uint2* acc_u2 = BF16_BAND ? reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(band) +
                                                               (size_t)tok * band_stride + band_col)
                                    : nullptr;

          // Load 4 bf16 for cols [4*lane..+3] (and [128+4*lane..+3] when N_TILE == 256) so band/out accesses are 100% coalesced!
          const int c4_0 = lane;
          const uint2 bv0 = *reinterpret_cast<const uint2*>(
              &sO[lr * N_TILE + (((c4_0 >> 1) ^ (lr & kSwMask)) << 3) + ((c4_0 & 1) << 2)]);
          float4 v0 = make_float4(bf16_lo(bv0.x), bf16_hi(bv0.x), bf16_lo(bv0.y), bf16_hi(bv0.y));
          [[maybe_unused]] float4 v1{};
          if constexpr (N_TILE == 256) {
            const int c4_1 = lane + 32;
            const uint2 bv1 = *reinterpret_cast<const uint2*>(
                &sO[lr * N_TILE + (((c4_1 >> 1) ^ (lr & kSwMask)) << 3) + ((c4_1 & 1) << 2)]);
            v1 = make_float4(bf16_lo(bv1.x), bf16_hi(bv1.x), bf16_lo(bv1.y), bf16_hi(bv1.y));
          }

          float4 a0;
          [[maybe_unused]] float4 a1{};
          if (slot == 0u) {
            if constexpr (comm::kRanks == 8) {
              // A first pick of -0 must also pass through the reference +0 add.
              a0 = make_float4(__fadd_rn(+0.f, v0.x), __fadd_rn(+0.f, v0.y),
                               __fadd_rn(+0.f, v0.z), __fadd_rn(+0.f, v0.w));
              if constexpr (N_TILE == 256) {
                a1 = make_float4(__fadd_rn(+0.f, v1.x), __fadd_rn(+0.f, v1.y),
                                 __fadd_rn(+0.f, v1.z), __fadd_rn(+0.f, v1.w));
              }
            } else {
              a0 = v0;
              if constexpr (N_TILE == 256) a1 = v1;
            }
          } else {
            const bool ef5 = DMR && (comm::kRanks == 8) && (B == 1) && ((dmr_flags & 2) != 0);
            const uint64_t rpol = (slot == 5u && (is_last_grp || ef5)) ? pol_ef : pol_el;
            if constexpr (BF16_BAND) {
              uint2 ab0;
              asm volatile("ld.global.cg.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                           : "=r"(ab0.x), "=r"(ab0.y) : "l"(acc_u2 + lane), "l"(rpol) : "memory");
              a0 = make_float4(__fadd_rn(bf16_lo(ab0.x), v0.x), __fadd_rn(bf16_hi(ab0.x), v0.y),
                               __fadd_rn(bf16_lo(ab0.y), v0.z), __fadd_rn(bf16_hi(ab0.y), v0.w));
              if constexpr (N_TILE == 256) {
                uint2 ab1;
                asm volatile("ld.global.cg.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                             : "=r"(ab1.x), "=r"(ab1.y) : "l"(acc_u2 + lane + 32), "l"(rpol) : "memory");
                a1 = make_float4(__fadd_rn(bf16_lo(ab1.x), v1.x), __fadd_rn(bf16_hi(ab1.x), v1.y),
                                 __fadd_rn(bf16_lo(ab1.y), v1.z), __fadd_rn(bf16_hi(ab1.y), v1.w));
              }
            } else {
              a0 = ldg_cg_f4(acc_f4 + lane, rpol);
              a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
              a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
              if constexpr (N_TILE == 256) {
                a1 = ldg_cg_f4(acc_f4 + lane + 32, rpol);
                a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
              }
            }
          }

          if (slot < 5u) {
            rel_mask |= (1u << rs);
            if constexpr (BF16_BAND) {
              const uint32_t b0x = pack_bf16x2(a0.x, a0.y), b0y = pack_bf16x2(a0.z, a0.w);
              asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                           ::"l"(acc_u2 + lane), "r"(b0x), "r"(b0y), "l"(pol_el) : "memory");
              if constexpr (N_TILE == 256) {
                const uint32_t b1x = pack_bf16x2(a1.x, a1.y), b1y = pack_bf16x2(a1.z, a1.w);
                asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                             ::"l"(acc_u2 + lane + 32), "r"(b1x), "r"(b1y), "l"(pol_el) : "memory");
              }
            } else {
              stg_cg_f4(acc_f4 + lane, a0, pol_el);
              if constexpr (N_TILE == 256) stg_cg_f4(acc_f4 + lane + 32, a1, pol_el);
            }
          } else {
            if (a.shout) {
              uint2 sv0;
              asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                           : "=r"(sv0.x), "=r"(sv0.y)
                           : "l"(a.shout + (size_t)tok * kDimP + col_global + 4 * lane), "l"(pol_ef));
              a0.x = __fadd_rn(a0.x, bf16_lo(sv0.x)); a0.y = __fadd_rn(a0.y, bf16_hi(sv0.x));
              a0.z = __fadd_rn(a0.z, bf16_lo(sv0.y)); a0.w = __fadd_rn(a0.w, bf16_hi(sv0.y));
              if constexpr (N_TILE == 256) {
                uint2 sv1;
                asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                             : "=r"(sv1.x), "=r"(sv1.y)
                             : "l"(a.shout + (size_t)tok * kDimP + col_global + 128 + 4 * lane), "l"(pol_ef));
                a1.x = __fadd_rn(a1.x, bf16_lo(sv1.x)); a1.y = __fadd_rn(a1.y, bf16_hi(sv1.x));
                a1.z = __fadd_rn(a1.z, bf16_lo(sv1.y)); a1.w = __fadd_rn(a1.w, bf16_hi(sv1.y));
              }
            }
            int dst_tok = tok;
            if constexpr (DMR && !PAIRED_BOTH) {
              if (ab_remap) {
                const int qh = rq >> 1, mh = comm::kRanks * qh;
                const int half_id = tok >= mh;
                const int t_in = tok - half_id * mh;
                const int rr = t_in / qh;
                dst_tok = rr * rq + half_id * qh + (t_in - rr * qh);
              }
            }
            if constexpr (DMR && BF16_WIRE) {
              __nv_bfloat16* sb_bf = nullptr;
              if constexpr (PAIRED_BOTH) {
                const bool is_c1 = (tok >= M0_split);
                dst_tok = is_c1 ? (tok - M0_split) : tok;
                sb_bf = reinterpret_cast<__nv_bfloat16*>(is_c1 ? sb_dmr1 : sb_dmr);
              } else {
                sb_bf = reinterpret_cast<__nv_bfloat16*>(sb_dmr);
              }
              const uint32_t p0x = pack_bf16x2(a0.x, a0.y), p0y = pack_bf16x2(a0.z, a0.w);
              asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                           ::"l"(sb_bf + (size_t)dst_tok * N_TILE + 4 * lane), "r"(p0x), "r"(p0y), "l"(pol_ef)
                           : "memory");
              if constexpr (N_TILE == 256) {
                const uint32_t p1x = pack_bf16x2(a1.x, a1.y), p1y = pack_bf16x2(a1.z, a1.w);
                asm volatile("st.global.cg.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                             ::"l"(sb_bf + (size_t)dst_tok * N_TILE + 128 + 4 * lane), "r"(p1x), "r"(p1y), "l"(pol_ef)
                             : "memory");
              }
            } else {
              float4* out_f4 = DMR ? reinterpret_cast<float4*>(sb_dmr + (size_t)dst_tok * N_TILE)
                                   : reinterpret_cast<float4*>(a.y + (size_t)tok * kDimP + col_global);
              stg_cg_f4(out_f4 + lane, a0, pol_ef);
              if constexpr (N_TILE == 256) stg_cg_f4(out_f4 + lane + 32, a1, pol_ef);
            }
            const bool discard_all = DMR && (B == 1) && ((dmr_flags & 1) != 0);
            if (is_last_grp || discard_all) {
              __syncwarp();
              if constexpr (BF16_BAND) {
                constexpr int kLines = (N_TILE * 2) / 128;  // 4 (256-col) or 2 (128-col)
                if (lane < kLines) asm volatile("discard.global.L2 [%0], 128;" ::"l"(acc_u2 + lane * 16) : "memory");
              } else {
                constexpr int kLines = (N_TILE * 4) / 128;  // 8 (256-col) or 4 (128-col)
                if (lane < kLines) asm volatile("discard.global.L2 [%0], 128;" ::"l"(acc_f4 + lane * 8) : "memory");
              }
            }
            if (is_last_grp) {
              if (lane == 0) tickets[(size_t)tok * B + loc] = 0u;
            } else {
              rel_mask |= (1u << rs);
            }
          }
        }
        if (rel_mask != 0u) {
          fence_acq_rel_gpu();
          __syncwarp();
          if (lane < 4 && ((rel_mask >> lane) & 1u)) st_rel_gpu_u32(my_tptr, tk_base + my_slot + 1u);
        }
      }
    }
    // sO aliases smB. Finish all generic accesses before the next tile's TMA writes.
    if constexpr (TMA) fence_async_shared();
    __syncthreads();
    if constexpr (DMR) {
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        sm_last_tile = (atomicAdd(band_done + g_idx, 1u) == (uint32_t)(nt - 1));
      }
      __syncthreads();
      if (sm_last_tile) {
        if constexpr (PAIRED_BOTH) {
          const int M1_val = a.M - M0_split;
          if (comm::kRanks * rq > M0_split) {
            const int pad0 = comm::kRanks * rq - M0_split;
            uint4* dst0 = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(sb_dmr) + (size_t)M0_split * N_TILE);
            const int n_u4 = pad0 * (N_TILE / 8);
            for (int i = tid; i < n_u4; i += 512) dst0[i] = make_uint4(0u, 0u, 0u, 0u);
          }
          if (comm::kRanks * rq1 > M1_val) {
            const int pad1 = comm::kRanks * rq1 - M1_val;
            uint4* dst1 = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(sb_dmr1) + (size_t)M1_val * N_TILE);
            const int n_u4 = pad1 * (N_TILE / 8);
            for (int i = tid; i < n_u4; i += 512) dst1[i] = make_uint4(0u, 0u, 0u, 0u);
          }
          if (comm::kRanks * rq > M0_split || comm::kRanks * rq1 > M1_val) __syncthreads();
          if (tid == 0) {
            asm volatile("fence.acq_rel.sys;" ::: "memory");
            comm::publish(ch.post[comm::slot(s_dmr)], s_dmr, (uint32_t)dmr_band_bytes<BandCols>(rq, true),
                          comm::kOpReduceScatter);
            comm::publish(ch.post[comm::slot(s_dmr1)], s_dmr1, (uint32_t)dmr_band_bytes<BandCols>(rq1, true),
                          comm::kOpReduceScatter);
          }
        } else {
          if (comm::kRanks * rq > a.M) {
            const int pad_rows = comm::kRanks * rq - a.M;
            if constexpr (BF16_WIRE) {
              uint4* dst_pad = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(sb_dmr) + (size_t)a.M * N_TILE);
              const int n_u4 = pad_rows * (N_TILE / 8);
              for (int i = tid; i < n_u4; i += 512) dst_pad[i] = make_uint4(0u, 0u, 0u, 0u);
            } else {
              for (int i = tid; i < pad_rows * (N_TILE / 4); i += 512) {
                const int r = i / (N_TILE / 4), c4 = i % (N_TILE / 4);
                reinterpret_cast<float4*>(sb_dmr + (size_t)(a.M + r) * N_TILE)[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
              }
            }
            __syncthreads();
          }
          if (tid == 0) {
            asm volatile("fence.acq_rel.sys;" ::: "memory");
            comm::publish(ch.post[comm::slot(s_dmr)], s_dmr, (uint32_t)dmr_band_bytes<BandCols>(rq, BF16_WIRE),
                          comm::kOpReduceScatter);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ float4 fold_f32_ranks(const uint4 (&values)[comm::kRanks]) {
  const uint4 first = values[0];
  float4 a = make_float4(__uint_as_float(first.x), __uint_as_float(first.y), __uint_as_float(first.z), __uint_as_float(first.w));
#pragma unroll
  for (int k = 1; k < comm::kRanks; ++k) {
    const uint4 v = values[k];
    a.x += __uint_as_float(v.x);
    a.y += __uint_as_float(v.y);
    a.z += __uint_as_float(v.z);
    a.w += __uint_as_float(v.w);
  }
  return a;
}

template <bool BF16_WIRE = false, int BandCols = kBandCols256>
__global__ void __launch_bounds__(1024) k_rs_finish_bf16_all(comm::DevChannel ch, int n_bands, int rq,
                                                             __nv_bfloat16* __restrict__ out, size_t ld_out,
                                                             const __nv_bfloat16* __restrict__ sh_sub,
                                                             uint32_t* __restrict__ rs_arr,
                                                             uint32_t* __restrict__ rs_consumed) {
  static_assert(BandCols == 128 || BandCols == 256);
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr int vecs = BF16_WIRE ? (BandCols / 8) : (BandCols / 4);
  const uint32_t pl = (uint32_t)((size_t)rq * vecs);
  const size_t qoff = (size_t)ch.rank * rq * BandCols * (BF16_WIRE ? sizeof(__nv_bfloat16) : sizeof(float));
  for (int bi = 0; bi < n_bands; ++bi) {
    const uint64_t s = s0 + (uint64_t)bi;
    comm::wait_all(ch, s);
    const int col0 = bi * BandCols;
    uint32_t j = t0;
    if constexpr (BF16_WIRE) {
      for (; j + 3u * stride < pl; j += 4u * stride) {
        const uint32_t js[4] = {j, j + stride, j + 2u * stride, j + 3u * stride};
        uint4 v[4][comm::kRanks];
#pragma unroll
        for (int u = 0; u < 4; ++u) comm::load_ranks(ch, s, qoff + (size_t)js[u] * sizeof(uint4), v[u]);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          float acc[8];
          comm::bf16x8_to_f32(v[u][0], acc);
#pragma unroll
          for (int k = 1; k < comm::kRanks; ++k) {
            float fk[8];
            comm::bf16x8_to_f32(v[u][k], fk);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += fk[i];
          }
          const int r = (int)(js[u] / vecs), col = col0 + (int)(js[u] % vecs) * 8;
          if (sh_sub) {
            float sf[8];
            comm::bf16x8_to_f32(*reinterpret_cast<const uint4*>(sh_sub + (size_t)r * ld_out + col), sf);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += sf[i];
          }
          *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) = make_uint4(
              pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
              pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
        }
      }
      for (; j < pl; j += stride) {
        float acc[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * sizeof(uint4), acc);
        const int r = (int)(j / vecs), col = col0 + (int)(j % vecs) * 8;
        if (sh_sub) {
          float sf[8];
          comm::bf16x8_to_f32(*reinterpret_cast<const uint4*>(sh_sub + (size_t)r * ld_out + col), sf);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += sf[i];
        }
        *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) = make_uint4(
            pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
            pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
      }
    } else {
      for (; j + 3u * stride < pl; j += 4u * stride) {
        uint4 v0[comm::kRanks], v1[comm::kRanks], v2[comm::kRanks], v3[comm::kRanks];
        comm::load_ranks(ch, s, qoff + (size_t)j * sizeof(float4), v0);
        comm::load_ranks(ch, s, qoff + (size_t)(j + stride) * sizeof(float4), v1);
        comm::load_ranks(ch, s, qoff + (size_t)(j + 2u * stride) * sizeof(float4), v2);
        comm::load_ranks(ch, s, qoff + (size_t)(j + 3u * stride) * sizeof(float4), v3);
        const float4 f0 = fold_f32_ranks(v0);
        const float4 f1 = fold_f32_ranks(v1);
        const float4 f2 = fold_f32_ranks(v2);
        const float4 f3 = fold_f32_ranks(v3);
        const uint32_t js[4] = {j, j + stride, j + 2u * stride, j + 3u * stride};
        const float4 fs[4] = {f0, f1, f2, f3};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int r = (int)(js[u] / vecs), col = col0 + (int)(js[u] % vecs) * 4;
          float4 fu = fs[u];
          if (sh_sub) {
            const uint2 sv = *reinterpret_cast<const uint2*>(sh_sub + (size_t)r * ld_out + col);
            fu.x += bf16_lo(sv.x); fu.y += bf16_hi(sv.x); fu.z += bf16_lo(sv.y); fu.w += bf16_hi(sv.y);
          }
          *reinterpret_cast<uint2*>(out + (size_t)r * ld_out + col) =
              make_uint2(pack_bf16x2(fu.x, fu.y), pack_bf16x2(fu.z, fu.w));
        }
      }
      for (; j < pl; j += stride) {
        // sum4_f32 folds four columns from ranks 0..kRanks-1 in FP32, then we round once.
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * sizeof(float4));
        const int r = (int)(j / vecs), col = col0 + (int)(j % vecs) * 4;
        if (sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(sh_sub + (size_t)r * ld_out + col);
          v.x += bf16_lo(sv.x); v.y += bf16_hi(sv.x); v.z += bf16_lo(sv.y); v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(out + (size_t)r * ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      if (atomicAdd(rs_arr + bi, 1u) == gridDim.x - 1) {
        // Acquire every CTA's reads before releasing the band to W2. This CTA
        // must also arrive at bi+1, so the count can never go backwards.
        fence_acq_rel_gpu();
        st_rel_gpu_u32(rs_consumed, (uint32_t)(bi + 1));
      }
    }
  }
  comm::finish_grid(ch, s0 + (uint64_t)(n_bands - 1));
}

template <int BandCols = kBandCols256>
__global__ void __launch_bounds__(1024) k_rs_finish_bf16_paired_both(
    comm::DevChannel ch, int n_bands, int rq0, int rq1, __nv_bfloat16* __restrict__ out0,
    __nv_bfloat16* __restrict__ out1, size_t ld_out, const __nv_bfloat16* __restrict__ sh_sub0,
    const __nv_bfloat16* __restrict__ sh_sub1, uint32_t* __restrict__ rs_arr, uint32_t* __restrict__ rs_consumed) {
  static_assert(BandCols == 128 || BandCols == 256);
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr int vecs = BandCols / 8;
  const int total_sub = 2 * n_bands;
  for (int bi = 0; bi < total_sub; ++bi) {
    const uint64_t s = s0 + (uint64_t)bi;
    comm::wait_all(ch, s);
    const int b = bi >> 1, part = bi & 1;
    const int rq = part ? rq1 : rq0;
    __nv_bfloat16* out = part ? out1 : out0;
    const __nv_bfloat16* sh_sub = part ? sh_sub1 : sh_sub0;
    const uint32_t pl = (uint32_t)((size_t)rq * vecs);
    const size_t qoff = (size_t)ch.rank * rq * BandCols * sizeof(__nv_bfloat16);
    const int col0 = b * BandCols;
    uint32_t j = t0;
    for (; j + 3u * stride < pl; j += 4u * stride) {
      const uint32_t js[4] = {j, j + stride, j + 2u * stride, j + 3u * stride};
      uint4 v[4][comm::kRanks];
#pragma unroll
      for (int u = 0; u < 4; ++u) comm::load_ranks(ch, s, qoff + (size_t)js[u] * sizeof(uint4), v[u]);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float acc[8];
        comm::bf16x8_to_f32(v[u][0], acc);
#pragma unroll
        for (int k = 1; k < comm::kRanks; ++k) {
          float fk[8];
          comm::bf16x8_to_f32(v[u][k], fk);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += fk[i];
        }
        const int r = (int)(js[u] / vecs), col = col0 + (int)(js[u] % vecs) * 8;
        if (sh_sub) {
          float sf[8];
          comm::bf16x8_to_f32(*reinterpret_cast<const uint4*>(sh_sub + (size_t)r * ld_out + col), sf);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += sf[i];
        }
        *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) = make_uint4(
            pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
            pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
      }
    }
    for (; j < pl; j += stride) {
      float acc[8];
      comm::sum8_bf16(ch, s, qoff + (size_t)j * sizeof(uint4), acc);
      const int r = (int)(j / vecs), col = col0 + (int)(j % vecs) * 8;
      if (sh_sub) {
        float sf[8];
        comm::bf16x8_to_f32(*reinterpret_cast<const uint4*>(sh_sub + (size_t)r * ld_out + col), sf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += sf[i];
      }
      *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) = make_uint4(
          pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
          pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      if (atomicAdd(rs_arr + bi, 1u) == gridDim.x - 1) {
        fence_acq_rel_gpu();
        st_rel_gpu_u32(rs_consumed, (uint32_t)(bi + 1));
      }
    }
  }
  comm::finish_grid(ch, s0 + (uint64_t)(total_sub - 1));
}



__global__ void __launch_bounds__(1024) k_moe_bucket_paired(const int* __restrict__ idx, int P0, int P1, int E,
                                                            int* __restrict__ cnt0, int* __restrict__ cnt1,
                                                            int* __restrict__ off_tot, int* __restrict__ off0,
                                                            int* __restrict__ off1, int* __restrict__ cursor0,
                                                            int* __restrict__ cursor1, int* __restrict__ ntiles) {
  __shared__ int sc0[1024], sc1[1024], wsum[32];
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc0[e] = 0;
  sc1[e] = 0;
  if (e == 0) ntiles[1] = 0;
  __syncthreads();
  for (int i = e; i < P0; i += 1024) {
    const int x = idx[i];
    if (unsigned(x) >= unsigned(E)) continue;
    const unsigned peers = __match_any_sync(__activemask(), x);
    if (lane == __ffs(peers) - 1) atomicAdd(&sc0[x], __popc(peers));
  }
  const int Ptot = P0 + P1;
  for (int i = P0 + e; i < Ptot; i += 1024) {
    const int x = idx[i];
    if (unsigned(x) >= unsigned(E)) continue;
    const unsigned peers = __match_any_sync(__activemask(), x);
    if (lane == __ffs(peers) - 1) atomicAdd(&sc1[x], __popc(peers));
  }
  __syncthreads();
  const int c0 = sc0[e], c1 = sc1[e], c = c0 + c1;
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += u;
  }
  if (lane == 31) wsum[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int w = wsum[lane], wi = w;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, wi, o);
      if (lane >= o) wi += u;
    }
    wsum[lane] = wi - w;
  }
  __syncthreads();
  const int ex = incl - c + wsum[warp];
  if (e < E) {
    cnt0[e] = c0;
    cnt1[e] = c1;
    off_tot[e] = ex;
    off0[e] = ex;
    off1[e] = ex + c0;
    cursor0[e] = 0;
    cursor1[e] = 0;
    if (e == E - 1) off_tot[E] = ex + c;
  }
}

__global__ void __launch_bounds__(256) k_moe_scatter_paired(const int* __restrict__ idx, const float* __restrict__ wts,
                                                            int P0, int Ptot, int E, const int* __restrict__ off_tot,
                                                            const int* __restrict__ off0, const int* __restrict__ off1,
                                                            int* __restrict__ cursor0, int* __restrict__ cursor1,
                                                            int* __restrict__ ntiles, int* __restrict__ perm_tok,
                                                            float* __restrict__ perm_w, int* __restrict__ pos_of) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= Ptot) return;
  const int e = idx[i];
  if (unsigned(e) >= unsigned(E)) {
    const int pos = off_tot[E] + atomicAdd(ntiles + 1, 1);
    pos_of[i] = pos;
    perm_tok[pos] = i / kTopK;
    perm_w[pos] = 0.f;
    return;
  }
  const int is_c1 = i >= P0 ? 1 : 0;
  const int key = (e << 1) | is_c1;
  const unsigned peers = __match_any_sync(__activemask(), key);
  const int leader = __ffs(peers) - 1;
  int* cur = is_c1 ? cursor1 : cursor0;
  const int* off = is_c1 ? off1 : off0;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&cur[e], __popc(peers));
  pos = off[e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / kTopK;
  perm_w[pos] = wts[i];
  pos_of[i] = pos;
}

__global__ void __launch_bounds__(256) k_moe_prep_p24a_sub(const int* __restrict__ off_sub,
                                                           const int* __restrict__ cnt_sub, int E,
                                                           const int* __restrict__ pos_srt_sub, int M,
                                                           int4* __restrict__ tiles128, int* __restrict__ ntiles128,
                                                           uint32_t* __restrict__ work_ctr,
                                                           uint8_t* __restrict__ perm_slot, int n_ctrs) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int nt = 0;
    for (int e = 0; e < E; ++e) {
      const int o0 = off_sub[e], cnt = cnt_sub[e];
      for (int m0 = 0; m0 < cnt; m0 += 128) tiles128[nt++] = make_int4(e, o0 + m0, min(128, cnt - m0), cnt);
    }
    *ntiles128 = nt;
    for (int i = 0; i < n_ctrs; ++i) work_ctr[i] = 0u;
  }
  if (tid < M) {
    const int* pos = pos_srt_sub + tid * kTopK;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) perm_slot[pos[k]] = (uint8_t)k;
  }
}


}  // namespace

void prefill_tune_env(int rank) {
  g_pf_rank = rank;
  const char* e = std::getenv("DSGB10_PF_TUNE");
  if (!e || !*e) return;
  if (*e == '@') {
    g_pf_file = e + 1;
    if (g_pf_file.rfind("~/", 0) == 0 && std::getenv("HOME")) g_pf_file = std::string(std::getenv("HOME")) + g_pf_file.substr(1);
    hc_boundary_split(344, 0), hc_boundary_split(0, 0);  // the split kernel's scratch, once, before the session store is sized
    prefill_tune_poll();
  } else {
    pf_apply(e);
  }
}

void prefill_tune_poll() {
  if (g_pf_file.empty()) return;
  struct stat sb;
  long stamp = -1;
  if (stat(g_pf_file.c_str(), &sb) == 0) stamp = (long)sb.st_mtim.tv_sec * 1000000L + sb.st_mtim.tv_nsec / 1000 + sb.st_size;
  if (stamp == g_pf_stamp) return;
  g_pf_stamp = stamp;
  std::string text;
  if (stamp >= 0)
    if (FILE* f = std::fopen(g_pf_file.c_str(), "r")) {
      char buf[256];
      const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
      std::fclose(f);
      text.assign(buf, n);
      const size_t nl = text.find('\n');
      if (nl != std::string::npos) text.resize(nl);
    }
  pf_apply(text);
}

size_t moe_prefill_workspace_bytes(int M, int E) { return carve(nullptr, M, E).bytes; }
__nv_bfloat16* moe_prefill_shout(void* ws, int M, int E) { return carve(ws, M, E).shout; }

bool moe_prefill_fuses(int M) {
  const size_t P = (size_t)M * kTopK;
  return g_tune.down == 0 ? P * (256 + kInterP) <= (12u << 20) : g_tune.down == 2;
}

void moe_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                    __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks, const __nv_bfloat16* sh_sub,
                    bool bf16_wire) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_combine_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  if (M > 2560 && std::getenv("DSGB10_PF_NO_DOUT") && std::atoi(std::getenv("DSGB10_PF_NO_DOUT")) != 0)
    die("moe_combine_rs: DSGB10_PF_NO_DOUT=1 incompatible with moe_combine_rs (M=%d)", M);
  CombRsArgs a{b.dout, sh_sub ? nullptr : b.shout, sh_sub, b.pos_srt, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~63u;
  if (bf16_wire)
    k_moe_combine_rs<true><<<blocks, 256, 0, st>>>(ch, a, piece);
  else
    k_moe_combine_rs<false><<<blocks, 256, 0, st>>>(ch, a, piece);
  CUDA_CHECK(cudaGetLastError());
}

void quant_mxf4_perm_p(const __nv_bfloat16* x, int M, int K, uint8_t* xq4, uint8_t* xs4, cudaStream_t st) {
  if (M < 1 || K % 32) die("quant_mxf4_perm_p: M=%d K=%d", M, K);
  launch_pdl(k_quant_mxf4_perm, dim3(M), dim3(128), 0, st, true, x, M, K, xq4, xs4);
}

void moe_prefill_down_at(void* ws, int M, int E, const MoeWeights& w, void* y_strip, bool bf16_strip, int col0,
                         int cols, cudaStream_t st, bool fp4_act) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || cols > 1280)
    die("moe_prefill_down_at: columns %d +%d", col0, cols);
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const int cb0 = col0 / 128, ncb = cols / 128;
  MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok,
             b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, cb0, ncb, l2, ncb, 0};
  const bool h = l2 != 0, cs2 = w.c2.code != nullptr;
  if (!cs2) need_scales(w.s2, "the prefill's moe_down_at");
  using K = void (*)(MoePArgs, void*, int);
  if (fp4_act) {
    if (bf16_strip) {
      static const bool use_reg = !std::getenv("DSGB10_PF_DOWN_REG") || std::atoi(std::getenv("DSGB10_PF_DOWN_REG")) != 0;
      if (use_reg && M >= 1024) {
        const int maxt256 = E + P / 256 + 1;
        a.ntiles = b.ntiles256;
        a.tiles = b.tiles256;
        launch_pdl(cs2 ? k_moe_down_reg_fp4_bf16<true> : k_moe_down_reg_fp4_bf16<false>, dim3(ncb, maxt256), dim3(256),
                   kDownRegSmem, st, true, a, static_cast<__nv_bfloat16*>(y_strip), cols);
        return;
      }
      using KB = void (*)(MoePArgs, __nv_bfloat16*, int);
      static const KB ks4b[2][2] = {
          {k_moe_down_g_at_fp4_bf16<false, false>, k_moe_down_g_at_fp4_bf16<false, true>},
          {k_moe_down_g_at_fp4_bf16<true, false>, k_moe_down_g_at_fp4_bf16<true, true>},
      };
      // When ncb == 1 (128 cols = 2.1 MB/strip, PF_MOE_AT=40), hq (14.2 MB) + 2*y_strip (4.2 MB) fit in 24 MB L2 -> H_EV1=false.
      // When ncb >= 2 (>= 256 cols), streaming hq (H_EV1=true) dedicates L2 to y_strip.
      const bool h_ev1 = (ncb >= 2);
      launch_pdl(ks4b[cs2][h_ev1], dim3(1, maxt), dim3(128), kDownAtFp4Smem4Cta, st, true, a,
                 static_cast<__nv_bfloat16*>(y_strip), cols);
      return;
    }
    static const K ks4[2][2][2] = {
        {{k_moe_down_g_at_fp4<3, false, false, false>, k_moe_down_g_at_fp4<3, false, true, false>},
         {k_moe_down_g_at_fp4<3, true, false, false>, k_moe_down_g_at_fp4<3, true, true, false>}},
        {{k_moe_down_g_at_fp4<9, false, false, false>, k_moe_down_g_at_fp4<9, false, true, false>},
         {k_moe_down_g_at_fp4<9, true, false, false>, k_moe_down_g_at_fp4<9, true, true, false>}},
    };
    launch_pdl(ks4[g_tune.dring == 9][h][cs2], dim3(1, maxt), dim3(128), kDownAtFp4Smem, st, true, a, y_strip, cols);
    return;
  }
  static const K ks[2][2][2][2] = {
      {{{k_moe_down_g_at<3, false, false, false>, k_moe_down_g_at<3, false, false, true>},
        {k_moe_down_g_at<3, false, true, false>, k_moe_down_g_at<3, false, true, true>}},
       {{k_moe_down_g_at<3, true, false, false>, k_moe_down_g_at<3, true, false, true>},
        {k_moe_down_g_at<3, true, true, false>, k_moe_down_g_at<3, true, true, true>}}},
      {{{k_moe_down_g_at<9, false, false, false>, k_moe_down_g_at<9, false, false, true>},
        {k_moe_down_g_at<9, false, true, false>, k_moe_down_g_at<9, false, true, true>}},
       {{k_moe_down_g_at<9, true, false, false>, k_moe_down_g_at<9, true, false, true>},
        {k_moe_down_g_at<9, true, true, false>, k_moe_down_g_at<9, true, true, true>}}},
  };
  launch_pdl(ks[g_tune.dring == 9][h][cs2][bf16_strip], dim3(1, maxt), dim3(128), kDownAtSmem, st, true, a, y_strip,
             cols);
}

void moe_strip_rs(const comm::DevChannel& ch, void* ws, const void* y_strip, bool bf16_strip, bool add_ws_shout,
                  const __nv_bfloat16* sh_sub, int M, int E, int rq, int col0, int cols, __nv_bfloat16* out,
                  size_t ld_out, bool bf16_wire, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_strip_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  StripRsArgs a{y_strip, add_ws_shout ? b.shout : nullptr, sh_sub, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~127u;
  static const bool zero_on_consume = [] {
    const char* e = std::getenv("DSGB10_PF_ZERO_ON_CONSUME");
    return e && std::atoi(e) != 0;
  }();
  if (zero_on_consume) {
    if (bf16_strip) {
      if (bf16_wire) k_moe_strip_rs<true, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<true, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
    } else {
      if (bf16_wire) k_moe_strip_rs<false, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<false, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
    }
  } else {
    if (bf16_strip) {
      if (bf16_wire) k_moe_strip_rs<true, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<true, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
    } else {
      if (bf16_wire) k_moe_strip_rs<false, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<false, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}


static void launch_up_96x192(MoePArgs a, const MoePWs& b, int M, int E, bool h, bool cs, bool hq_perm, cudaStream_t st,
                             bool fp4_act = false) {
  static int4* s_tiles96 = nullptr;
  static int* s_ntiles96 = nullptr;
  static uint32_t* s_ticket96 = nullptr;
  static size_t s_cap96 = 0;
  const size_t P = (size_t)M * kTopK, maxt96 = (size_t)E + P / 96 + 1;
  if (maxt96 > s_cap96) {
    if (s_tiles96) cudaFree(s_tiles96);
    if (s_ntiles96) cudaFree(s_ntiles96);
    CUDA_CHECK(cudaMalloc(&s_tiles96, maxt96 * 16));
    CUDA_CHECK(cudaMalloc(&s_ntiles96, 4));
    if (!s_ticket96) CUDA_CHECK(cudaMalloc(&s_ticket96, sizeof(uint32_t)));
    s_cap96 = maxt96;
  }
  k_moe_prep_tr<96><<<1, 1024, 0, st>>>(b.off, E, s_tiles96, s_ntiles96);
  CUDA_CHECK(cudaGetLastError());
  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  if (env_pf_w1w3_pipe() && M >= 4096 && cs && pf_tma) {
    CUtensorMap tmW1_k64{}, tmW3_k64{};
    if (get_l3_tmap(a.w.w1, E, kT13P, kP1P, 4u, 12u, tmW1_k64) &&
        get_l3_tmap(a.w.w3, E, kT13P, kP1P, 4u, 12u, tmW3_k64)) {
      static std::once_flag s_pipe_attr_once;
      std::call_once(s_pipe_attr_once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_up_96x192_pipe<false, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(PipeUpSmem<false>)));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_up_96x192_pipe<true, false>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(PipeUpSmem<false>)));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_up_96x192_pipe<false, true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(PipeUpSmem<true>)));
        CUDA_CHECK(cudaFuncSetAttribute(k_moe_up_96x192_pipe<true, true>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(PipeUpSmem<true>)));
      });
      static const int num_sms = [] {
        int n = 48;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess || n <= 0) n = 48;
        return n;
      }();
      CUDA_CHECK(cudaMemsetAsync(s_ticket96, 0, sizeof(uint32_t), st));
      using KP = void (*)(MoePArgs, const int4*, const int*, uint32_t*, CUtensorMap, CUtensorMap, int);
      static const KP kps[2][2] = {
          {k_moe_up_96x192_pipe<false, false>, k_moe_up_96x192_pipe<true, false>},
          {k_moe_up_96x192_pipe<false, true>, k_moe_up_96x192_pipe<true, true>},
      };
      const size_t smem = fp4_act ? sizeof(PipeUpSmem<true>) : sizeof(PipeUpSmem<false>);
      kps[fp4_act][h]<<<num_sms, 512, smem, st>>>(a, s_tiles96, s_ntiles96, s_ticket96, tmW1_k64, tmW3_k64,
                                                  (!fp4_act && hq_perm) ? 1 : 0);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  CUtensorMap tmW1{}, tmW3{};
  const bool use_tma = pf_tma && get_l3_tmap(a.w.w1, E, kT13P, kP1P, 8u, 12u, tmW1) &&
                       get_l3_tmap(a.w.w3, E, kT13P, kP1P, 8u, 12u, tmW3);
  using K = void (*)(MoePArgs, const int4*, const int*, CUtensorMap, CUtensorMap, int);
  static const K ks[2][2][2][2] = {
      {{{k_moe_up_96x192<false, false, false, true, false>, k_moe_up_96x192<false, true, false, true, false>},
        {k_moe_up_96x192<true, false, false, true, false>, k_moe_up_96x192<true, true, false, true, false>}},
       {{k_moe_up_96x192<false, false, true, true, false>, k_moe_up_96x192<false, true, true, true, false>},
        {k_moe_up_96x192<true, false, true, true, false>, k_moe_up_96x192<true, true, true, true, false>}}},
      {{{k_moe_up_96x192<false, false, false, true, true>, k_moe_up_96x192<false, true, false, true, true>},
        {k_moe_up_96x192<true, false, false, true, true>, k_moe_up_96x192<true, true, false, true, true>}},
       {{k_moe_up_96x192<false, false, true, true, true>, k_moe_up_96x192<false, true, true, true, true>},
        {k_moe_up_96x192<true, false, true, true, true>, k_moe_up_96x192<true, true, true, true, true>}}},
  };
  K fn = ks[fp4_act][use_tma][h][cs];
  static bool smem_set[2][2][2][2] = {};
  if (!smem_set[fp4_act][use_tma][h][cs]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kUp96Smem));
    smem_set[fp4_act][use_tma][h][cs] = true;
  }
  fn<<<dim3(kInterP / 192, (unsigned)maxt96), 512, kUp96Smem, st>>>(a, s_tiles96, s_ntiles96, tmW1, tmW3,
                                                                    (!fp4_act && hq_perm) ? 1 : 0);
  CUDA_CHECK(cudaGetLastError());
}

void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q) {
  if (M < 1 || E < kTopK || E > 1024) die("moe_prefill: M=%d E=%d", M, E);
  const MoePWs b = carve(ws, M, E);
  // Fused combine while one column block of all picks' outputs plus the h rows it re-reads per column
  // block (P x (256 + 576) B) fit L2 comfortably: up to M ~ 2.5k (saves ~0.7 ms at M = 2048); beyond,
  // the re-read h rows thrash L2 and a separate combine over outputs in DRAM is faster.
  const bool fused = moe_prefill_fuses(M);
  const int G = g_tune.dgrp >= 0 ? g_tune.dgrp : fused ? kDownGroupF : g_tune.down_m > 0 && M >= g_tune.down_m ? 10 : kDownGroup;
  const int tr = (cfg.tile_rows == 16 || cfg.tile_rows == 32) && !cfg.fp4_act && G == 0 ? cfg.tile_rows : kTileRows;
  const int P = M * kTopK, maxt = E + P / tr + 1;
  // L2 priorities (MoePArgs::l2): 7 = weights evict_first unless the expert has several tiles, the
  // combine's single-use traffic evict_first, re-read activations evict_last. At M = 8192 that is
  // 19.2 ms against 21.5 without hints (weights of multi-tile experts stay for their next tile).
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (cfg.col0 % 128 || cfg.cols % 128 || cfg.col0 + cfg.cols > kDimP) die("moe_prefill: columns %d +%d", cfg.col0, cfg.cols);
  const int cb0 = cfg.col0 / 128, ncb = cfg.cols ? cfg.cols / 128 : kColBlocks - cb0;
  const int ag_s = (ag_slices > 1 && ag_q > 0 && (ag_q % ag_slices == 0)) ? ag_slices : 1;
  const int ag_qs = ag_s > 1 ? (ag_q / ag_s) : 0;
  MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, y, b.done, cb0, ncb, l2, 0,
             g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch, ag_s, ag_q, ag_qs};
  const int ndone = kColBlocks * ((M + kGroupRows - 1) / kGroupRows);
  // The shared expert (compute-bound) can run on a side stream while the routed experts stream
  // their weights; the combine joins both.
  static thread_local cudaEvent_t ev[2] = {nullptr, nullptr};
  const bool fork = cfg.side && (cfg.phases & 2);
  if (fork && !ev[0])
    for (auto& e : ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (fork) {
    CUDA_CHECK(cudaEventRecord(ev[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(cfg.side, ev[0], 0));
  }
  if (cfg.phases & 2) {
    const cudaStream_t s2 = fork ? cfg.side : st;
    if (cfg.sh_xq4 && w.sh_w1_4 && w.sh_w3_4 && w.sh_w2_4) {
      gemm_mxf4_swiglu_p(cfg.sh_xq4, cfg.sh_xs4, M, w.sh_w1_4, w.sh_s1_4, w.sh_w3_4, w.sh_s3_4, kInterP, kDimP, b.shq,
                         b.shs, s2);
      gemm_mxf4_k64_p(b.shq, b.shs, M, w.sh_w2_4, w.sh_s2_4, kDimP, kInterP, b.shout, s2);
    } else {
      gemm_fp8_swiglu_p(xq, xs, M, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, s2);
      const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout, kDimP};
      gemm_fp8_p(b.shq, b.shs, M, &sh2, 1, kInterP, s2);
    }
    if (fork) CUDA_CHECK(cudaEventRecord(ev[1], cfg.side));
  }
  if (cfg.phases & 1) {
    const bool build_w3_tiles = cfg.fp4_act && M >= 1024;
    launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
               b.done, ndone, g_tune.tord >= 0 ? g_tune.tord : g_tune.down_m > 0 && M >= g_tune.down_m ? 1 : kTileOrder, tr,
               build_w3_tiles ? b.ntiles128 : nullptr, build_w3_tiles ? b.tiles128 : nullptr,
               build_w3_tiles ? b.ntiles256 : nullptr, build_w3_tiles ? b.tiles256 : nullptr);
    launch_pdl(k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, E, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
    if (!fused || cfg.fp4_act)
      launch_pdl(k_moe_sortpos, dim3((M + 255) / 256), dim3(256), 0, st, true, idx, (const int*)b.pos_of, M, b.pos_srt);
  }
  const bool h = l2 != 0;
  // the routed scales from their code when the weights carry it (k_moe_down_g, a tuning, reads them raw)
  const bool cs13 = w.c1.code && w.c3.code, cs2 = w.c2.code != nullptr;
  if ((cfg.phases & 4) && !cs13) {
    need_scales(w.s1, "the prefill's moe_up");
    need_scales(w.s3, "the prefill's moe_up");
  }
  if ((cfg.phases & 8) && !cs2) need_scales(w.s2, "the prefill's moe_down");
  static const int pf_up_ku = std::getenv("DSGB10_PF_UP_KU") ? std::atoi(std::getenv("DSGB10_PF_UP_KU")) : 4;
  if (cfg.phases & 4) {
    if (cfg.fp4_act) {
      static const bool use_up96_fp4 =
          !std::getenv("DSGB10_PF_UP96_FP4") || std::atoi(std::getenv("DSGB10_PF_UP96_FP4")) != 0;
      static const bool use_up128 = !std::getenv("DSGB10_PF_UP_128R") || std::atoi(std::getenv("DSGB10_PF_UP_128R")) != 0;
      if (use_up96_fp4 && M >= 2048) {
        launch_up_96x192(a, b, M, E, h, cs13, false, st, true);
      } else if (use_up128 && pf_up_ku != 2 && M >= 1024) {
        const int maxt128 = E + P / 128 + 1;
        MoePArgs a128 = a;
        a128.ntiles = b.ntiles128;
        a128.tiles = b.tiles128;
        launch_pdl(cs13 ? (h ? k_moe_up_128r_fp4<true, true> : k_moe_up_128r_fp4<false, true>)
                        : (h ? k_moe_up_128r_fp4<true, false> : k_moe_up_128r_fp4<false, false>),
                   dim3(kInterP / 64, maxt128), dim3(256), 0, st, true, a128);
      } else if (pf_up_ku == 2)
        launch_pdl(cs13 ? (h ? k_moe_up_p_fp4<2, true, true> : k_moe_up_p_fp4<2, false, true>)
                        : (h ? k_moe_up_p_fp4<2, true> : k_moe_up_p_fp4<2, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs13 ? (h ? k_moe_up_p_fp4<4, true, true> : k_moe_up_p_fp4<4, false, true>)
                        : (h ? k_moe_up_p_fp4<4, true> : k_moe_up_p_fp4<4, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else if (tr == 16) {
      launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true, 16> : k_moe_up_p<4, false, true, 16>)
                      : (h ? k_moe_up_p<4, true, false, 16> : k_moe_up_p<4, false, false, 16>),
                 dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else if (tr == 32) {
      launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true, 32> : k_moe_up_p<4, false, true, 32>)
                      : (h ? k_moe_up_p<4, true, false, 32> : k_moe_up_p<4, false, false, 32>),
                 dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else {
      const bool pf_up96 = std::getenv("DSGB10_PF_UP96") && std::atoi(std::getenv("DSGB10_PF_UP96")) != 0;
      if ((pf_up96 && M >= 2048) || (env_pf_w1w3_pipe() && M >= 4096 && cs13)) {
        launch_up_96x192(a, b, M, E, h, cs13, cfg.hq_perm, st);
      } else
      launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true> : k_moe_up_p<4, false, true>)
                      : (h ? k_moe_up_p<4, true> : k_moe_up_p<4, false>),
                 dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    }
  }
  if (fork) CUDA_CHECK(cudaStreamWaitEvent(st, ev[1], 0));
  if (cfg.phases & 8) {  // with the combine fused, after the shared expert (above)
    if (!fused && M > 2560 && std::getenv("DSGB10_PF_NO_DOUT") && std::atoi(std::getenv("DSGB10_PF_NO_DOUT")) != 0)
      die("moe_prefill: DSGB10_PF_NO_DOUT=1 incompatible with unfused moe_down (M=%d)", M);
    if (G > 0)
      launch_down_g(a, G, maxt, fused, h, st);
    else if (fused) {
      static const int down16_gcb = std::getenv("DSGB10_PF_DOWN16_GCB") ? std::atoi(std::getenv("DSGB10_PF_DOWN16_GCB")) : 0;
      if (tr == 16 && down16_gcb >= 2) {
        MoePArgs ag = a;
        ag.gcb = down16_gcb;
        const int ngb = (ncb + down16_gcb - 1) / down16_gcb;
        launch_pdl(cs2 ? (h ? k_moe_down_g16<3, true, true, true> : k_moe_down_g16<3, true, false, true>)
                       : (h ? k_moe_down_g16<3, true, true, false> : k_moe_down_g16<3, true, false, false>),
                   dim3(maxt, ngb), dim3(128), 0, st, true, ag);
      } else if (tr == 16)
        launch_pdl(cs2 ? (h ? k_moe_down_p16<true, true, true> : k_moe_down_p16<true, false, true>)
                       : (h ? k_moe_down_p16<true, true, false> : k_moe_down_p16<true, false, false>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
      else if (tr == 32)
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true, 32> : k_moe_down_p<true, false, true, 32>)
                       : (h ? k_moe_down_p<true, true, false, 32> : k_moe_down_p<true, false, false, 32>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true> : k_moe_down_p<true, false, true>)
                       : (h ? k_moe_down_p<true, true> : k_moe_down_p<true, false>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
    } else {
      if (tr == 16)
        launch_pdl(cs2 ? (h ? k_moe_down_p16<false, true, true> : k_moe_down_p16<false, false, true>)
                       : (h ? k_moe_down_p16<false, true, false> : k_moe_down_p16<false, false, false>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
      else if (tr == 32)
        launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true, 32> : k_moe_down_p<false, false, true, 32>)
                       : (h ? k_moe_down_p<false, true, false, 32> : k_moe_down_p<false, false, false, 32>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true> : k_moe_down_p<false, false, true>)
                       : (h ? k_moe_down_p<false, true> : k_moe_down_p<false, false>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
    }
  }
  if (!fused && (cfg.phases & 16))
    launch_pdl(h ? k_moe_combine<true> : k_moe_combine<false>, dim3(M), dim3(128), 0, st, true, a);
}


void moe_prefill(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                 const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg) {
  moe_prefill_sliced(xq, xs, M, idx, wts, E, w, ws, y, st, cfg, 1, 0);
}


static size_t dmr_max_persist_bytes() {
  static size_t max_persist = [] {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxPersistingL2CacheSize, 0) != cudaSuccess || v <= 0) return (size_t)0;
    const size_t req_mib = std::getenv("DSGB10_PF_L2_PERSIST_MIB")
                               ? (size_t)std::max(0, std::atoi(std::getenv("DSGB10_PF_L2_PERSIST_MIB")))
                               : (size_t)13;
    size_t cap = std::min((size_t)v, req_mib << 20);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap) != cudaSuccess) return (size_t)0;
    size_t got = 0;
    if (cudaDeviceGetLimit(&got, cudaLimitPersistingL2CacheSize) == cudaSuccess) cap = std::min(cap, got);
    return cap;
  }();
  return max_persist;
}

static void dmr_sync_events(cudaEvent_t& ev_prep_out, cudaEvent_t& ev_done_out) {
  static thread_local cudaEvent_t ev_prep = nullptr, ev_done = nullptr;
  if (!ev_prep) {
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_prep, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming));
  }
  ev_prep_out = ev_prep;
  ev_done_out = ev_done;
}

template <int BandCols>
static void launch_p24a_dmr_core(const comm::DevChannel& ch, const MoePArgs& a, const int4* tiles128,
                                 const int* ntiles128, uint32_t* work_ctr, const uint8_t* perm_slot, float* band,
                                 size_t band_bytes, uint32_t* tickets, uint32_t* band_done, uint32_t* rs_arr,
                                 uint32_t* rs_consumed, int E, int rq, __nv_bfloat16* out, size_t ld_out,
                                 const __nv_bfloat16* sh_sub, cudaStream_t st, cudaStream_t cs, bool hq_perm,
                                 bool fp4_act, bool bf16_wire, int tok_base,
                                 bool bf16_band = false, bool paired_both = false, int M0_split = 0, int rq1 = 0,
                                 __nv_bfloat16* out1 = nullptr, const __nv_bfloat16* sh_sub1 = nullptr) {
  static_assert(BandCols == 128 || BandCols == 256);
  constexpr int kNBands = kDimP / BandCols;
  constexpr int kN16 = BandCols / 16;
  constexpr int kSmem = kDownP24aSmemT<BandCols>;
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const bool h = (l2 & 1) != 0, cs_flag = a.w.c2.code != nullptr;
  if (!cs_flag) need_scales(a.w.s2, "the prefill's moe_down_p24a");

  static const bool pf_tma = !std::getenv("DSGB10_PF_TMA") || std::atoi(std::getenv("DSGB10_PF_TMA")) != 0;
  CUtensorMap tmW2{}, tmW2_tail{};
  const bool use_tma = pf_tma && get_l3_tmap(a.w.w2, E, 320, kP2P, 4u, (uint32_t)kN16, tmW2);
  using K = void (*)(MoePArgs, const int4*, const int*, uint32_t*, const uint8_t*, float*, uint32_t*, int, int, int,
                     CUtensorMap, CUtensorMap, comm::DevChannel, uint32_t*, const uint32_t*, int, int, int, int, int,
                     int);
  // mode: 0=FP8+FP32w, 1=FP8_perm+FP32w, 2=FP4+FP32w, 3=FP4+BF16w+FP32b, 4=FP4+BF16w+BF16b, 5=FP4+BF16w+BF16b+PAIRED_BOTH
  const int mode = paired_both ? 5
                   : fp4_act   ? (bf16_wire ? (bf16_band ? 4 : 3) : 2)
                               : (hq_perm ? 1 : 0);
  static const K ks[6][2][2][2] = {
      {{{k_moe_down_p24a<false, false, true, false, false, false, false, false, false, BandCols>, k_moe_down_p24a<false, true, true, false, false, false, false, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, false, false, false, false, false, false, BandCols>, k_moe_down_p24a<true, true, true, false, false, false, false, false, false, BandCols>}},
       {{k_moe_down_p24a<false, false, true, true, false, false, false, false, false, BandCols>, k_moe_down_p24a<false, true, true, true, false, false, false, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, true, false, false, false, false, false, BandCols>, k_moe_down_p24a<true, true, true, true, false, false, false, false, false, BandCols>}}},
      {{{k_moe_down_p24a<false, false, true, false, true, false, false, false, false, BandCols>, k_moe_down_p24a<false, true, true, false, true, false, false, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, false, true, false, false, false, false, BandCols>, k_moe_down_p24a<true, true, true, false, true, false, false, false, false, BandCols>}},
       {{k_moe_down_p24a<false, false, true, true, true, false, false, false, false, BandCols>, k_moe_down_p24a<false, true, true, true, true, false, false, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, true, true, false, false, false, false, BandCols>, k_moe_down_p24a<true, true, true, true, true, false, false, false, false, BandCols>}}},
      {{{k_moe_down_p24a<false, false, true, false, false, true, false, false, false, BandCols>, k_moe_down_p24a<false, true, true, false, false, true, false, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, false, false, true, false, false, false, BandCols>, k_moe_down_p24a<true, true, true, false, false, true, false, false, false, BandCols>}},
       {{k_moe_down_p24a<false, false, true, true, false, true, false, false, false, BandCols>, k_moe_down_p24a<false, true, true, true, false, true, false, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, true, false, true, false, false, false, BandCols>, k_moe_down_p24a<true, true, true, true, false, true, false, false, false, BandCols>}}},
      {{{k_moe_down_p24a<false, false, true, false, false, true, true, false, false, BandCols>, k_moe_down_p24a<false, true, true, false, false, true, true, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, false, false, true, true, false, false, BandCols>, k_moe_down_p24a<true, true, true, false, false, true, true, false, false, BandCols>}},
       {{k_moe_down_p24a<false, false, true, true, false, true, true, false, false, BandCols>, k_moe_down_p24a<false, true, true, true, false, true, true, false, false, BandCols>},
        {k_moe_down_p24a<true, false, true, true, false, true, true, false, false, BandCols>, k_moe_down_p24a<true, true, true, true, false, true, true, false, false, BandCols>}}},
      {{{k_moe_down_p24a<false, false, true, false, false, true, true, true, false, BandCols>, k_moe_down_p24a<false, true, true, false, false, true, true, true, false, BandCols>},
        {k_moe_down_p24a<true, false, true, false, false, true, true, true, false, BandCols>, k_moe_down_p24a<true, true, true, false, false, true, true, true, false, BandCols>}},
       {{k_moe_down_p24a<false, false, true, true, false, true, true, true, false, BandCols>, k_moe_down_p24a<false, true, true, true, false, true, true, true, false, BandCols>},
        {k_moe_down_p24a<true, false, true, true, false, true, true, true, false, BandCols>, k_moe_down_p24a<true, true, true, true, false, true, true, true, false, BandCols>}}},
      {{{k_moe_down_p24a<false, false, true, false, false, true, true, true, true, BandCols>, k_moe_down_p24a<false, true, true, false, false, true, true, true, true, BandCols>},
        {k_moe_down_p24a<true, false, true, false, false, true, true, true, true, BandCols>, k_moe_down_p24a<true, true, true, false, false, true, true, true, true, BandCols>}},
       {{k_moe_down_p24a<false, false, true, true, false, true, true, true, true, BandCols>, k_moe_down_p24a<false, true, true, true, false, true, true, true, true, BandCols>},
        {k_moe_down_p24a<true, false, true, true, false, true, true, true, true, BandCols>, k_moe_down_p24a<true, true, true, true, false, true, true, true, true, BandCols>}}},
  };
  K fn = ks[mode][use_tma][h][cs_flag];
  static bool smem_set[6][2][2][2] = {};
  if (!smem_set[mode][use_tma][h][cs_flag]) {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    smem_set[mode][use_tma][h][cs_flag] = true;
  }

  const size_t max_persist = dmr_max_persist_bytes();
  cudaStreamAttrValue attr{};
  if (max_persist > 0) {
    static const int miss_norm = std::getenv("DSGB10_PF_L2_MISS_NORM") ? std::atoi(std::getenv("DSGB10_PF_L2_MISS_NORM")) : 2;
    attr.accessPolicyWindow.base_ptr = band;
    attr.accessPolicyWindow.num_bytes = band_bytes;
    attr.accessPolicyWindow.hitRatio =
        (miss_norm == 2 || band_bytes <= max_persist) ? 1.0f : (float)max_persist / (float)band_bytes;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = miss_norm ? cudaAccessPropertyNormal : cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }

  cudaEvent_t ev_prep = nullptr, ev_done = nullptr;
  dmr_sync_events(ev_prep, ev_done);
  const int rsb = std::getenv("DSGB10_PF_DMR_RSB") ? std::atoi(std::getenv("DSGB10_PF_DMR_RSB")) : 1;
  const int rsb_use = rsb < 1 ? 1 : rsb > 16 ? 16 : rsb;
  const int w2_ctas = std::max(16, 48 - rsb_use);

  CUDA_CHECK(cudaEventRecord(ev_prep, st));
  CUDA_CHECK(cudaStreamWaitEvent(cs, ev_prep, 0));
  if (paired_both)
    k_rs_finish_bf16_paired_both<BandCols><<<rsb_use, 1024, 0, cs>>>(ch, kNBands, rq, rq1, out, out1, ld_out, sh_sub,
                                                                     sh_sub1, rs_arr, rs_consumed);
  else if (bf16_wire)
    k_rs_finish_bf16_all<true, BandCols><<<rsb_use, 1024, 0, cs>>>(ch, kNBands, rq, out, ld_out, sh_sub, rs_arr,
                                                                   rs_consumed);
  else
    k_rs_finish_bf16_all<false, BandCols><<<rsb_use, 1024, 0, cs>>>(ch, kNBands, rq, out, ld_out, sh_sub, rs_arr,
                                                                    rs_consumed);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(ev_done, cs));

  fn<<<w2_ctas, 512, kSmem, st>>>(a, tiles128, ntiles128, work_ctr, perm_slot, band, tickets, 0, kNBands, 1,
                                  tmW2, tmW2_tail, ch, band_done, rs_consumed, rq, 0, 1 /*discard_all*/,
                                  tok_base, M0_split, rq1);
  CUDA_CHECK(cudaGetLastError());

  if (max_persist > 0) {
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
  }
  CUDA_CHECK(cudaStreamWaitEvent(st, ev_done, 0));
}

bool moe_down_p24a_dmr_can(const comm::DevChannel& ch, int M, int rq, bool* hq_perm,
                           bool fp4_act, bool bf16_wire) {
  static const int pf_dmr = [] {
    const char* lb = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (lb && std::atoi(lb) != 0) return 0;
    const char* mc = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    if (mc && std::atoi(mc) == 1) return 0;
    return std::getenv("DSGB10_PF_W2_DMR") ? std::atoi(std::getenv("DSGB10_PF_W2_DMR")) : 0;
  }();
  static const int fp4_dmr_minm =
      std::getenv("DSGB10_PF_FP4_DMR_MINM") ? std::atoi(std::getenv("DSGB10_PF_FP4_DMR_MINM")) : 1024;
  const bool min_ok = fp4_act ? (M >= fp4_dmr_minm) : (M >= 2048 && !moe_prefill_fuses(M));
  const bool bf16_band = fp4_act && bf16_wire && env_pf_fp4_bf16_band();
  const bool use128 = dmr_use_band128(M, rq, ch.cap, bf16_wire, bf16_band);
  const bool fits = use128 ? dmr_fits<128>(M, rq, ch.cap, bf16_wire) : dmr_fits<256>(M, rq, ch.cap, bf16_wire);
  const bool eligible = pf_dmr && min_ok && fits;
  if (hq_perm) {
    static const bool ldsm = std::getenv("DSGB10_PF_LDSM_A") && std::atoi(std::getenv("DSGB10_PF_LDSM_A")) != 0;
    static const bool up96 = std::getenv("DSGB10_PF_UP96") && std::atoi(std::getenv("DSGB10_PF_UP96")) != 0;
    *hq_perm = !fp4_act && eligible && ldsm && up96;
  }
  return eligible;
}

bool moe_down_p24a_dmr(const comm::DevChannel& ch, void* ws, int M, int E, int rq, const MoeWeights& w,
                       __nv_bfloat16* out, size_t ld_out, const __nv_bfloat16* sh_sub, cudaStream_t st,
                       cudaStream_t cs, int rs_blocks, bool hq_perm, bool fp4_act, bool bf16_wire) {
  (void)rs_blocks;
  if (!moe_down_p24a_dmr_can(ch, M, rq, nullptr, fp4_act, bf16_wire) || !ws || E < kTopK || E > 1024 || !out ||
      ld_out < kDimP || ld_out % 4)
    return false;
  const MoePWs b = carve(ws, M, E);
  const size_t P = (size_t)M * kTopK, maxt128 = (size_t)E + P / 128 + 1;
  const bool bf16_band = fp4_act && bf16_wire && env_pf_fp4_bf16_band();
  const bool use128 = dmr_use_band128(M, rq, ch.cap, bf16_wire, bf16_band);
  const int band_cols = use128 ? kBandCols128 : kBandCols256;
  const int n_bands = kDimP / band_cols;
  uint8_t* ptr = reinterpret_cast<uint8_t*>(b.dout);
  size_t off = 0;
  auto take = [&](size_t sz) {
    uint8_t* r = ptr + off;
    off += align256(sz);
    return r;
  };
  const size_t band_bytes = (size_t)M * band_cols * (bf16_band ? sizeof(__nv_bfloat16) : sizeof(float));
  float* band = reinterpret_cast<float*>(take(band_bytes));
  uint32_t* tickets = reinterpret_cast<uint32_t*>(take((size_t)M * 4));
  int4* tiles128 = reinterpret_cast<int4*>(take(maxt128 * 16));
  int* ntiles128 = reinterpret_cast<int*>(take(4));
  const int n_ctrs = 2 + 2 * n_bands;
  uint32_t* ctrl = reinterpret_cast<uint32_t*>(take((size_t)n_ctrs * 4));
  uint32_t* work_ctr = ctrl;
  uint32_t* band_done = ctrl + 1;
  uint32_t* rs_arr = ctrl + 1 + n_bands;
  uint32_t* rs_consumed = ctrl + 1 + 2 * n_bands;
  uint8_t* perm_slot = take(P);
  if (off > b.dout_bytes) return false;

  CUDA_CHECK(cudaMemsetAsync(tickets, 0, (size_t)M * 4, st));
  k_moe_prep_p24a<<<(M + 255) / 256, 256, 0, st>>>(b.off, E, b.pos_srt, M, tiles128, ntiles128, ctrl, perm_slot,
                                                   tickets, n_ctrs);
  CUDA_CHECK(cudaGetLastError());

  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok,
             b.perm_w, b.pos_of, b.hq, b.hs, b.dout, sh_sub ? nullptr : b.shout, nullptr, b.done, 0, kColBlocks, l2, 0,
             kUpPrefetch, 1, 0, 0};
  if (use128)
    launch_p24a_dmr_core<128>(ch, a, tiles128, ntiles128, work_ctr, perm_slot, band, band_bytes, tickets, band_done,
                              rs_arr, rs_consumed, E, rq, out, ld_out, sh_sub, st, cs, hq_perm, fp4_act, bf16_wire, 0,
                              bf16_band);
  else
    launch_p24a_dmr_core<256>(ch, a, tiles128, ntiles128, work_ctr, perm_slot, band, band_bytes, tickets, band_done,
                              rs_arr, rs_consumed, E, rq, out, ld_out, sh_sub, st, cs, hq_perm, fp4_act, bf16_wire, 0,
                              bf16_band);
  return true;
}



struct MoePairedWs {
  int *cnt0, *cnt1, *off_tot, *off0, *off1, *cursor0, *cursor1, *ntiles;
  int *perm_tok, *pos_of, *pos_srt;
  float* perm_w;
  uint8_t *hq, *hs;
  uint8_t* dmr_scratch;
  size_t dmr_scratch_bytes;
  size_t bytes;
};

static MoePairedWs carve_paired(void* base, int M0, int M1, int E) {
  const int Mtot = M0 + M1, Mmax = std::max(M0, M1);
  const size_t Ptot = (size_t)Mtot * kTopK;
  const size_t maxt128_tot = (size_t)E + Ptot / 128 + 1;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p ? p + o : nullptr;
    o += align256(b);
    return r;
  };
  MoePairedWs w{};
  w.cnt0 = reinterpret_cast<int*>(take((size_t)E * 4));
  w.cnt1 = reinterpret_cast<int*>(take((size_t)E * 4));
  w.off_tot = reinterpret_cast<int*>(take((size_t)(E + 1) * 4));
  w.off0 = reinterpret_cast<int*>(take((size_t)E * 4));
  w.off1 = reinterpret_cast<int*>(take((size_t)E * 4));
  w.cursor0 = reinterpret_cast<int*>(take((size_t)E * 4));
  w.cursor1 = reinterpret_cast<int*>(take((size_t)E * 4));
  w.ntiles = reinterpret_cast<int*>(take(8));
  w.perm_tok = reinterpret_cast<int*>(take(Ptot * 4));
  w.pos_of = reinterpret_cast<int*>(take(Ptot * 4));
  w.pos_srt = reinterpret_cast<int*>(take(Ptot * 4));
  w.perm_w = reinterpret_cast<float*>(take(Ptot * 4));
  w.hq = take(Ptot * kInterP);
  w.hs = take(Ptot * kKB2P);
  const size_t band_sz = std::max((size_t)Mmax * kBandCols256 * sizeof(float),
                                  (size_t)Mtot * kBandCols256 * sizeof(__nv_bfloat16));
  w.dmr_scratch_bytes = align256(band_sz) + align256((size_t)Mtot * 4) +
                        align256(maxt128_tot * 16) + align256(4) + align256((size_t)(2 + 3 * kMaxNBands) * 4) +
                        align256(Ptot);
  w.dmr_scratch = take(w.dmr_scratch_bytes);
  w.bytes = o;
  return w;
}

bool moe_prefill_paired_fits(int cap, int M0, int M1, int E) {
  if (M0 < 2048 || M1 < 2048 || M0 > cap || M1 > cap || E < kTopK || E > 1024) return false;
  return carve_paired(nullptr, M0, M1, E).bytes <= moe_prefill_workspace_bytes(cap, E);
}

void moe_prefill_paired_up(const uint8_t* xq, const uint8_t* xs, int M0, int M1, const int* idx, const float* wts,
                           int E, const MoeWeights& w, void* ws, cudaStream_t st, bool hq_perm, bool fp4_act) {
  const int Mtot = M0 + M1;
  const int P0 = M0 * kTopK, P1 = M1 * kTopK, Ptot = Mtot * kTopK;
  const MoePairedWs pw = carve_paired(ws, M0, M1, E);
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const bool h = (l2 & 1) != 0, cs13 = w.c1.code && w.c3.code;
  if (!cs13) {
    need_scales(w.s1, "the prefill's moe_paired_up");
    need_scales(w.s3, "the prefill's moe_paired_up");
  }

  k_moe_bucket_paired<<<1, 1024, 0, st>>>(idx, P0, P1, E, pw.cnt0, pw.cnt1, pw.off_tot, pw.off0, pw.off1,
                                          pw.cursor0, pw.cursor1, pw.ntiles);
  CUDA_CHECK(cudaGetLastError());
  k_moe_scatter_paired<<<(Ptot + 255) / 256, 256, 0, st>>>(idx, wts, P0, Ptot, E, pw.off_tot, pw.off0, pw.off1,
                                                           pw.cursor0, pw.cursor1, pw.ntiles, pw.perm_tok, pw.perm_w,
                                                           pw.pos_of);
  CUDA_CHECK(cudaGetLastError());
  k_moe_sortpos<<<(Mtot + 255) / 256, 256, 0, st>>>(idx, pw.pos_of, Mtot, pw.pos_srt);
  CUDA_CHECK(cudaGetLastError());

  MoePArgs a{xq, xs, idx, wts, Mtot, E, w, pw.cnt0, pw.off_tot, pw.cursor0, pw.ntiles, nullptr, pw.perm_tok,
             pw.perm_w, pw.pos_of, pw.hq, pw.hs, nullptr, nullptr, nullptr, nullptr, 0, kColBlocks, l2, 0,
             g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch, 1, 0, 0};
  if (fp4_act) {
    static const bool use_up96_fp4 =
        !std::getenv("DSGB10_PF_UP96_FP4") || std::atoi(std::getenv("DSGB10_PF_UP96_FP4")) != 0;
    if (use_up96_fp4) {
      MoePWs b{};
      b.off = pw.off_tot;
      launch_up_96x192(a, b, Mtot, E, h, cs13, false, st, true);
      return;
    }
    const size_t maxt128 = (size_t)E + (size_t)Ptot / 128 + 1;
    int4* tiles128 = reinterpret_cast<int4*>(pw.dmr_scratch);
    int* ntiles128 = reinterpret_cast<int*>(pw.dmr_scratch + align256(maxt128 * 16));
    k_moe_prep_tr<128><<<1, 1024, 0, st>>>(pw.off_tot, E, tiles128, ntiles128);
    CUDA_CHECK(cudaGetLastError());
    a.tiles = tiles128;
    a.ntiles = ntiles128;
    launch_pdl(cs13 ? (h ? k_moe_up_128r_fp4<true, true> : k_moe_up_128r_fp4<false, true>)
                    : (h ? k_moe_up_128r_fp4<true, false> : k_moe_up_128r_fp4<false, false>),
               dim3(kInterP / 64, (unsigned)maxt128), dim3(256), 0, st, true, a);
    return;
  }
  MoePWs b{};
  b.off = pw.off_tot;
  launch_up_96x192(a, b, Mtot, E, h, cs13, hq_perm, st, false);
}

bool moe_down_p24a_dmr_paired_both(const comm::DevChannel& ch, void* ws, int M0, int M1, int E, int rq0, int rq1,
                                   const MoeWeights& w, __nv_bfloat16* out0, __nv_bfloat16* out1, size_t ld_out,
                                   const __nv_bfloat16* sh_sub0, const __nv_bfloat16* sh_sub1,
                                   cudaStream_t st, cudaStream_t cs, int rs_blocks) {
  (void)rs_blocks;
  if (!moe_down_p24a_dmr_can(ch, M0, rq0, nullptr, true, true) ||
      !moe_down_p24a_dmr_can(ch, M1, rq1, nullptr, true, true) ||
      !ws || E < kTopK || E > 1024 || !out0 || !out1 || ld_out < kDimP || ld_out % 8)
    return false;
  const int Mtot = M0 + M1;
  const bool use128 = dmr_use_band128(Mtot, std::max(rq0, rq1), ch.cap, true, true);
  const bool fits = use128 ? (dmr_fits<128>(M0, rq0, ch.cap, true) && dmr_fits<128>(M1, rq1, ch.cap, true))
                           : (dmr_fits<256>(M0, rq0, ch.cap, true) && dmr_fits<256>(M1, rq1, ch.cap, true));
  if (!fits) return false;
  const MoePairedWs pw = carve_paired(ws, M0, M1, E);
  const size_t Ptot = (size_t)Mtot * kTopK;
  const size_t maxt128 = (size_t)E + Ptot / 128 + 1;
  const int band_cols = use128 ? kBandCols128 : kBandCols256;
  const int n_bands = kDimP / band_cols;
  uint8_t* ptr = pw.dmr_scratch;
  size_t off = 0;
  auto take = [&](size_t sz) {
    uint8_t* r = ptr + off;
    off += align256(sz);
    return r;
  };
  const size_t band_bytes = (size_t)Mtot * band_cols * sizeof(__nv_bfloat16);
  float* band = reinterpret_cast<float*>(take(band_bytes));
  uint32_t* tickets = reinterpret_cast<uint32_t*>(take((size_t)Mtot * 4));
  int4* tiles128 = reinterpret_cast<int4*>(take(maxt128 * 16));
  int* ntiles128 = reinterpret_cast<int*>(take(4));
  const int n_ctrs = 2 + 3 * n_bands;
  uint32_t* ctrl = reinterpret_cast<uint32_t*>(take((size_t)n_ctrs * 4));
  uint32_t* work_ctr = ctrl;
  uint32_t* band_done = ctrl + 1;
  uint32_t* rs_arr = ctrl + 1 + n_bands;
  uint32_t* rs_consumed = ctrl + 1 + 3 * n_bands;
  uint8_t* perm_slot = take(Ptot);
  if (off > pw.dmr_scratch_bytes) return false;

  k_moe_prep_p24a<<<(Mtot + 255) / 256, 256, 0, st>>>(pw.off_tot, E, pw.pos_srt, Mtot, tiles128, ntiles128, ctrl,
                                                      perm_slot, tickets, n_ctrs);
  CUDA_CHECK(cudaGetLastError());

  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  MoePArgs a{nullptr, nullptr, nullptr, nullptr, Mtot, E, w, nullptr, nullptr, nullptr, nullptr, nullptr, pw.perm_tok,
             pw.perm_w, pw.pos_of, pw.hq, pw.hs, nullptr, nullptr, nullptr, nullptr, 0, kColBlocks, l2, 0,
             kUpPrefetch, 1, 0, 0};
  if (use128)
    launch_p24a_dmr_core<128>(ch, a, tiles128, ntiles128, work_ctr, perm_slot, band, band_bytes, tickets, band_done,
                              rs_arr, rs_consumed, E, rq0, out0, ld_out, sh_sub0, st, cs, false, true, true, 0,
                              /*bf16_band=*/true, /*paired_both=*/true, M0, rq1, out1, sh_sub1);
  else
    launch_p24a_dmr_core<256>(ch, a, tiles128, ntiles128, work_ctr, perm_slot, band, band_bytes, tickets, band_done,
                              rs_arr, rs_consumed, E, rq0, out0, ld_out, sh_sub0, st, cs, false, true, true, 0,
                              /*bf16_band=*/true, /*paired_both=*/true, M0, rq1, out1, sh_sub1);
  return true;
}

bool moe_down_p24a_dmr_paired(const comm::DevChannel& ch, void* ws, int M0, int M1, int part, int E, int rq,
                              const MoeWeights& w, __nv_bfloat16* out, size_t ld_out, const __nv_bfloat16* sh_sub,
                              cudaStream_t st, cudaStream_t cs, int rs_blocks, bool hq_perm,
                              bool fp4_act, bool bf16_wire) {
  (void)rs_blocks;
  const int M = (part == 0) ? M0 : M1;
  const int tok_base = (part == 0) ? 0 : M0;
  if (!moe_down_p24a_dmr_can(ch, M, rq, nullptr, fp4_act, bf16_wire) || !ws || E < kTopK || E > 1024 || !out ||
      ld_out < kDimP || ld_out % 4)
    return false;
  const bool use128 = dmr_use_band128(M, rq, ch.cap, bf16_wire, /*bf16_band=*/false);
  const bool fits = use128 ? dmr_fits<128>(M, rq, ch.cap, bf16_wire) : dmr_fits<256>(M, rq, ch.cap, bf16_wire);
  if (!fits) return false;

  const MoePairedWs pw = carve_paired(ws, M0, M1, E);
  const size_t P = (size_t)M * kTopK, Ptot = (size_t)(M0 + M1) * kTopK;
  const size_t maxt128 = (size_t)E + P / 128 + 1;
  const int band_cols = use128 ? kBandCols128 : kBandCols256;
  const int n_bands = kDimP / band_cols;
  uint8_t* ptr = pw.dmr_scratch;
  size_t off = 0;
  auto take = [&](size_t sz) {
    uint8_t* r = ptr + off;
    off += align256(sz);
    return r;
  };
  const size_t band_bytes = (size_t)M * band_cols * sizeof(float);
  float* band = reinterpret_cast<float*>(take(band_bytes));
  uint32_t* tickets = reinterpret_cast<uint32_t*>(take((size_t)M * 4));
  int4* tiles128 = reinterpret_cast<int4*>(take(maxt128 * 16));
  int* ntiles128 = reinterpret_cast<int*>(take(4));
  const int n_ctrs = 2 + 2 * n_bands;
  uint32_t* ctrl = reinterpret_cast<uint32_t*>(take((size_t)n_ctrs * 4));
  uint32_t* work_ctr = ctrl;
  uint32_t* band_done = ctrl + 1;
  uint32_t* rs_arr = ctrl + 1 + n_bands;
  uint32_t* rs_consumed = ctrl + 1 + 2 * n_bands;
  uint8_t* perm_slot = take(Ptot);
  if (off > pw.dmr_scratch_bytes) return false;

  CUDA_CHECK(cudaMemsetAsync(tickets, 0, (size_t)M * 4, st));
  const int* off_sub = (part == 0) ? pw.off0 : pw.off1;
  const int* cnt_sub = (part == 0) ? pw.cnt0 : pw.cnt1;
  const int* pos_srt_sub = (part == 0) ? pw.pos_srt : (pw.pos_srt + (size_t)M0 * kTopK);
  k_moe_prep_p24a_sub<<<(M + 255) / 256, 256, 0, st>>>(off_sub, cnt_sub, E, pos_srt_sub, M, tiles128, ntiles128, ctrl,
                                                       perm_slot, n_ctrs);
  CUDA_CHECK(cudaGetLastError());

  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, nullptr, nullptr, nullptr, nullptr, nullptr, pw.perm_tok,
             pw.perm_w, pw.pos_of, pw.hq, pw.hs, nullptr, nullptr, nullptr, nullptr, 0, kColBlocks, l2, 0,
             kUpPrefetch, 1, 0, 0};
  if (use128)
    launch_p24a_dmr_core<128>(ch, a, tiles128, ntiles128, work_ctr, perm_slot, band, band_bytes, tickets, band_done,
                              rs_arr, rs_consumed, E, rq, out, ld_out, sh_sub, st, cs, hq_perm, fp4_act, bf16_wire,
                              tok_base);
  else
    launch_p24a_dmr_core<256>(ch, a, tiles128, ntiles128, work_ctr, perm_slot, band, band_bytes, tickets, band_done,
                              rs_arr, rs_consumed, E, rq, out, ld_out, sh_sub, st, cs, hq_perm, fp4_act, bf16_wire,
                              tok_base);
  return true;
}

}  // namespace dsk
