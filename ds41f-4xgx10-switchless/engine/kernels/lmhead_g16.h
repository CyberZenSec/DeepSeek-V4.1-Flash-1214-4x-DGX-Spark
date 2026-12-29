// Two-plane 4-bit group-16 certified LM head (lmhead_g16) for GB10 (sm_121a).
// Adapted from knapcio/ds41-fast (MIT License).
//
//   w = A1 + A2 + r2        A1: coarse 4-bit plane, A2: residual 4-bit plane of w - A1
//
//   stage 1   |y - x.A1|        <= B1 * ||x||_2     every row, 2,880 B/row (93.08 MB @ N=32320)
//   seeds     exact BF16 dot products of top-8 stage-1 rows -> tight lower bound per row
//   [caller runs comm::argmax_rows(ch, cand_out, gcand, R_pad, st)]
//   filter 1  ub1 >= gcand[m].v                     compacts survivors, clears logits to -inf
//   stage 2   |y - x.A1 - x.A2| <= B2 * ||x||_2     survivors only, 2,880 B/row (~0.5% residual)
//   stage 3   exact BF16 dot product (or CTA mask)  final survivors (~1-5 rows), 0-ULP exact
//
// Compatible with model::ops::mix64 + model::ops::gumbel_noise, comm::ArgMax, cjk_mask::is_banned,
// both kBF16X-coded and raw L2-tiled BF16 heads, and CUDA graph capture (fixed addresses/grids,
// zero host syncs inside stage1 / finish).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "comm/collectives.h"

namespace dsk {

inline constexpr int kG16Hidden    = 5120;
inline constexpr int kG16Group     = 16;
inline constexpr int kG16Groups    = kG16Hidden / kG16Group;  // 320
inline constexpr int kG16TileRows  = 8;
inline constexpr int kG16Supers    = kG16Hidden / 256;        // 20
inline constexpr int kG16SuperBytes = 8 * 16 + 2 * 512;       // 1,152 B
inline constexpr int kG16TileBytes = kG16Supers * kG16SuperBytes;  // 23,040 B
inline constexpr int kG16RowBytes  = kG16Groups + kG16Hidden / 2;  // 2,880 B
inline constexpr int kG16MaxRows   = 64;
inline constexpr int kG16Seeds     = 8;
inline constexpr int kG16MaxWarps  = 24;
static_assert(kG16TileBytes == kG16TileRows * kG16RowBytes);

// Per-row flags in LmHeadG16Row::flags.
enum : uint32_t {
  kG16FlagGumbel      = 1u << 0,  // score = y * invT + gumbel_noise(mix64(gumbel_base + gid * 0xD1B54A32D192ED03ull))
  kG16FlagFallbackAll = 1u << 1,  // force all unbanned vocab rows to survive (e.g. top-p/top-k, n_top > 0, forced check)
  kG16FlagNoCjk       = 1u << 2,  // ban CJK/Han tokens via cjk_mask::is_banned(vocab0 + v)
};

// Per-row sampling parameters in device memory (fixed address, CUDA-graph safe).
struct alignas(16) LmHeadG16Row {
  uint64_t gumbel_base;    // mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull)
  float invT;              // 1.0f / temperature (used when kG16FlagGumbel is set)
  uint32_t flags;          // bitmask of kG16Flag*
  int32_t force_vocab_id;  // optional local vocab id [0, N) guaranteed to survive (-1 = none)
  int32_t pad;
};

struct LmHeadG16 {
  // Static encoded planes & certified bounds (owned by tables_mem)
  void* tables_mem    = nullptr;
  size_t tables_bytes = 0;
  uint8_t* coarse     = nullptr;  // [N/8][23,040 B] (93.08 MB for N=32320)
  uint8_t* residual   = nullptr;  // [N][2,880 B]    (93.08 MB for N=32320)
  float* bound1       = nullptr;  // [N]
  float* bound2       = nullptr;  // [N]

  // Dynamic workspace (owned by work_mem, fixed addresses for CUDA graph capture)
  void* work_mem       = nullptr;
  size_t work_bytes    = 0;
  float* y1            = nullptr;  // [max_rows][N]
  float* ub1           = nullptr;  // [max_rows][N]
  uint64_t* cand_warp  = nullptr;  // [max_rows][sms * kG16MaxWarps]
  float* x_norms       = nullptr;  // [max_rows]
  int32_t* ids1        = nullptr;  // [N]
  int32_t* ids2        = nullptr;  // [N]
  uint64_t* masks1     = nullptr;  // [N]
  uint64_t* masks2     = nullptr;  // [N]
  int32_t* n_surv      = nullptr;  // [4]: [0]=stage1 survivors, [1]=stage2 survivors
  LmHeadG16Row* rows_d = nullptr;  // [max_rows] convenience buffer for caller

  int N          = 0;
  int K          = 0;
  int max_rows   = 0;
  int sms        = 48;
  int scan_warps = 16;
};

// Configure dynamic shared memory attributes for all lmhead_g16 kernels (idempotent, safe before graph capture).
void lmhead_g16_init();

// Build coarse + residual 4-bit planes and certified Cauchy-Schwarz bounds on GPU directly from
// head_raw: L2-tiled BF16 [N/8][K/32][8][64 B] when l2_tiled=true (matching dspark::head_fp8 / head_raw),
// or plain row-major BF16 [N][K] when l2_tiled=false. Allocates tables_mem and work_mem in `out`.
// N must be a positive multiple of 8; K must be kG16Hidden (5120); max_rows in [1, kG16MaxRows].
void lmhead_g16_build(const uint8_t* head_raw, int N, int K, int max_rows, LmHeadG16* out,
                      cudaStream_t st, bool l2_tiled = true,
                      cudaError_t (*alloc_fn)(void**, size_t) = nullptr);

// Free all GPU allocations owned by `h` and reset fields.
void lmhead_g16_free(LmHeadG16* h);

// Stage 1 (pre-collective, CUDA-graph safe, zero host sync):
//   1. Computes upper bounds h.x_norms[0..R-1] >= ||x[m]||_2 * bscale and zeroes h.n_surv.
//   2. Scans coarse 4-bit plane -> h.y1, h.ub1, per-warp best candidates.
//   3. Evaluates exact BF16 dot products of top-8 candidates per row from `head` (kBF16X if head_coded,
//      else L2-tiled BF16) -> writes local threshold lower bounds into `cand_out[0..R_pad-1]`
//      (ready for comm::argmax_rows(ch, cand_out, gcand, R_pad, st)).
//   rows_d: device array [R] of per-row sampling config (nullptr = pure greedy, no CJK ban).
//   R_pad:  padded row count for cand_out (>= R; rows [R, R_pad) receive {-INFINITY, INT_MAX}).
//   bscale: safety multiplier >= 1.0f on ||x||_2 (default 1.0f).
//   eps_slack: extra lower-bound slack subtracted from seed threshold (0.0f for direct exact;
//              e.g. 1e-3f if pairing with an external masked kernel whose RMSNorm threads differ).
void lmhead_g16_stage1(const LmHeadG16& h, const __nv_bfloat16* x, int R, int R_pad,
                       const uint8_t* head, bool head_coded, int vocab0,
                       const LmHeadG16Row* rows_d, comm::ArgMax* cand_out,
                       cudaStream_t st, float bscale = 1.0f, float eps_slack = 0.0f);

// Stage 2 + 3 (post-collective, direct exact mode, CUDA-graph safe, zero host sync):
//   1. Filters h.ub1 >= gcand[m].v -> (h.ids1, h.masks1, h.n_surv[0]) while clearing `logits[R, N]` to -INFINITY.
//   2. Scans residual 4-bit plane on Stage-1 survivors -> tighter bounds with h.bound2 -> (h.ids2, h.masks2, h.n_surv[1]).
//   3. Evaluates exact BF16 dot products (wk=8 split-K mma_bf16 matching gemv_bf16x_norm bit-for-bit!) on
//      Stage-2 survivors from `head` (kBF16X if head_coded, else L2-tiled BF16) -> writes exact logits[R, N].
//   y2_debug_out: optional [R, N] float buffer capturing Stage-2 (y1 + x.A2) values for tests (nullptr in prod).
void lmhead_g16_finish(const LmHeadG16& h, const __nv_bfloat16* x, int R,
                       const uint8_t* head, bool head_coded, int vocab0,
                       const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                       float* logits, cudaStream_t st, float* y2_debug_out = nullptr);

// Stage 2 + 3 direct certified winner mode (post-collective, CUDA-graph safe, zero host sync):
//   Skips clearing/writing logits[R, N] completely! Runs Filter 1 (without logits fill), Stage 2
//   residual pruning, and Stage 3 exact BF16 dot products on surviving rows, reducing each row's
//   exact winner (score, global_id) directly into `local_win[0..R_pad-1]` of type comm::ArgMax
//   (rows with 0 local survivors and padding rows [R, R_pad) receive {-INFINITY, INT_MAX}; exact
//   tie-break: higher score wins, ties -> lower global_id). Score matches model::ops::sample
//   bit-for-bit (raw exact logit y when greedy, or y * invT + gumbel_noise when kG16FlagGumbel).
//   Safe even if local_win aliases gcand.
void lmhead_g16_finish_direct(const LmHeadG16& h, const __nv_bfloat16* x, int R, int R_pad,
                              const uint8_t* head, bool head_coded, int vocab0,
                              const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                              comm::ArgMax* local_win, cudaStream_t st);

// Stage 2 -> CTA mask mode (post-collective, CUDA-graph safe, for pairing with gemv_bf16x_norm_masked):
//   Same Filter 1 + Stage 2 residual pruning as lmhead_g16_finish, but clears `mask_out[0..N/cta_rows-1]`
//   and sets `mask_out[v / cta_rows] = 1` for every Stage-2 survivor `v` (and clears `logits[R, N]` to
//   -INFINITY when logits != nullptr).
void lmhead_g16_finish_mask(const LmHeadG16& h, const __nv_bfloat16* x, int R,
                            int vocab0, const LmHeadG16Row* rows_d, const comm::ArgMax* gcand,
                            uint8_t* mask_out, int cta_rows, float* logits, cudaStream_t st);

}  // namespace dsk
