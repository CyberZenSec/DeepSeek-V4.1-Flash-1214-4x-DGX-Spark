// Unified calibrated per-(active S, body bucket) step-latency tables for batch speculative decoding (v7 Bet 1).
// Indexed by b = model::ops::spec_body(R) + 1:
//   b = 0      : invalid
//   b = 1..16  : exact bodies R = 1..16
//   b = 17..24 : wide64 buckets {20, 24, 28, 32, 40, 48, 56, 64}
// Deterministic integer microseconds used identically on all 4 TP ranks.
// Calibrated for S = 1..kBatchCostMaxSess (16) and R = 1..kBatchCostMaxRows (64); larger batches (S = 17..126,
// WIDE_ROWS = 256..640) bypass the v7 table and keep the parallel wide-cost trimmer.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "model/spec_batch.h"

namespace model {

constexpr int kBatchCostMaxSess = 16;
constexpr int kBatchCostMaxRows = 64;
constexpr int kBatchCostBuckets = 25;

// Representative full-step GPU microseconds C[S][b] for active session count S = 0..16, bucket b = 0..24.
// Calibrated to live 4x GB10 (sm_121a, CUDA 13.5) strict 0-ULP lossless (OEA=off, BATCH_EXACT=1,
// WIDE=128, WIDE_EXACT=95, WIDE_AR=2, AR_FUSE_RS=171, accept_wide R>=2, batch direct lmhead_g16 R=1..64,
// batch L2PF, DRAFT_VOCAB=1, DRAFT_FP4=79, DRAFT_WIDE_ND=6:3, DOWN_GEOM=1,1,1, GATE_SEP=1) telemetry.
inline constexpr uint32_t kBatchCostUsV7[kBatchCostMaxSess + 1][kBatchCostBuckets] = {
    {0},
    // S = 1 (live warm: R=1: 17.1, R=2: 20.0, R=3: 23.1, R=4: 25.4, R=5: 27.8, R=6: 30.2, R=7: 32.7)
    {0, 17100, 20000, 23100, 25400, 27800, 30200, 32700, 35200, 37600, 40000, 42400, 44700, 47000, 49200, 51400, 53500,
     58500, 64500, 69500, 74500, 84500, 93000, 99000, 110000},
    // S = 2 (smooth live fit: R=2: 21.6, R=3: 24.3, R=4: 26.9, R=5: 29.4, R=6: 31.7, R=7: 33.9, R=8: 36.0, R=9: 38.0, R=10: 40.2)
    {0, 17300, 21600, 24300, 26900, 29400, 31700, 33900, 36000, 38000, 40200, 42400, 44600, 46800, 48900, 51000, 53000,
     59000, 64800, 69800, 75000, 85000, 93500, 99500, 110500},
    // S = 3
    {0, 17600, 21700, 24500, 27700, 30100, 32400, 34600, 36700, 38700, 40800, 42800, 44800, 46600, 48400, 50200, 51900,
     59500, 65000, 70000, 75500, 85500, 94000, 100000, 111000},
    // S = 4 (smooth live fit: R=4: 28.4, R=5: 30.8, R=6: 33.1, R=7: 35.3, R=8: 37.4, R=9: 39.4, R=10: 41.3, R=13: 46.2, R=16: 50.7)
    {0, 17900, 21800, 24700, 28400, 30800, 33100, 35300, 37400, 39400, 41300, 43000, 44600, 46200, 47800, 49300, 50700,
     59800, 65200, 70200, 75800, 86000, 94500, 100500, 111500},
    // S = 5
    {0, 18200, 22000, 25000, 28700, 31100, 33400, 35600, 37800, 39800, 41800, 43600, 45300, 47000, 48600, 50200, 51600,
     60200, 65400, 70400, 76000, 86500, 95000, 100800, 111800},
    // S = 6 (ND=3 starts here)
    {0, 18500, 22200, 25200, 28900, 31300, 33600, 35800, 38100, 40100, 42100, 43900, 45700, 47500, 49100, 50700, 52100,
     60400, 65000, 68800, 74500, 86800, 95500, 101000, 112000},
    // S = 7
    {0, 18800, 22400, 25400, 29100, 31500, 33800, 36000, 38400, 40400, 42300, 44100, 46000, 47900, 49400, 51000, 52500,
     60600, 64800, 68000, 74000, 87200, 96000, 101200, 112200},
    // S = 8 (live fit: R=10: 42.5, R=12: 46.2, R=14: 49.6, R=15: 51.3, R=16: 52.8, Rb=20: 60.5, Rb=24: 64.5, Rb=28: 67.2, Rb=32: 73.5)
    {0, 19100, 22600, 25600, 29300, 31700, 34000, 36200, 38700, 40700, 42500, 44300, 46200, 48200, 49600, 51300, 52800,
     60500, 64500, 67200, 73500, 87500, 96500, 101500, 112500},
    // S = 9
    {0, 19300, 22800, 25800, 29500, 31900, 34200, 36400, 38900, 40900, 42700, 44600, 46500, 48400, 50000, 51600, 53000,
     60700, 64800, 68000, 74000, 87800, 96800, 101500, 112500},
    // S = 10
    {0, 19500, 23000, 26000, 29700, 32100, 34400, 36600, 39100, 41100, 42900, 44800, 46700, 48600, 50300, 51800, 53100,
     60900, 65100, 68800, 74500, 88000, 97000, 101500, 112500},
    // S = 11
    {0, 19700, 23200, 26200, 29900, 32300, 34600, 36800, 39300, 41300, 43100, 45000, 46900, 48800, 50600, 52000, 53200,
     61100, 65400, 69600, 75000, 88200, 97200, 101500, 112500},
    // S = 12
    {0, 19900, 23400, 26400, 30100, 32500, 34800, 37000, 39500, 41500, 43300, 45200, 47100, 49000, 50900, 52200, 53400,
     61200, 65700, 70400, 75400, 88400, 97400, 101500, 112500},
    // S = 13
    {0, 20100, 23600, 26600, 30300, 32700, 35000, 37200, 39700, 41700, 43500, 45400, 47300, 49200, 51100, 52400, 53500,
     61300, 66000, 71100, 75800, 88500, 97600, 101500, 112500},
    // S = 14
    {0, 20300, 23800, 26800, 30500, 32900, 35200, 37400, 39900, 41900, 43700, 45600, 47500, 49400, 51400, 52600, 53600,
     61400, 66300, 71800, 76200, 88700, 97800, 101500, 112500},
    // S = 15
    {0, 20500, 24000, 27000, 30700, 33100, 35400, 37600, 40100, 42100, 43900, 45800, 47700, 49600, 51600, 52800, 53700,
     61500, 66600, 72400, 76600, 88800, 98000, 101500, 112500},
    // S = 16 (live fit: R=16: 53.8, Rb=20: 61.6, Rb=24: 67.0, Rb=28: 73.0, Rb=32: 77.0, Rb=40: 89.0, Rb=48: 98.5, Rb=56: 101.5, Rb=64: 112.5)
    {0, 20700, 24200, 27200, 30900, 33300, 35600, 37800, 40300, 42300, 44100, 46000, 47900, 49800, 51800, 53000, 53800,
     61600, 67000, 73000, 77000, 89000, 98500, 101500, 112500},
};

inline uint32_t batch_tail_us(int S, int b) {
  if (S < 1 || S > kBatchCostMaxSess || b < 1 || b >= kBatchCostBuckets) return 0;
  const uint32_t base = kBatchCostUsV7[S][b];
  // Upper-tail guard: +6% for exact R<=16, +8% for wide64 buckets.
  return b <= kDecodeRows ? (base * 106u) / 100u : (base * 108u) / 100u;
}

// Per-S ITL latency cap in microseconds (DSGB10_BATCH_MAX_STEP_US: "auto", "0", or explicit us).
inline uint32_t batch_max_step_us(int S) {
  static const int mode = [] {
    const char* v = std::getenv("DSGB10_BATCH_MAX_STEP_US");
    if (!v || !*v || std::strcmp(v, "auto") == 0) return -1;  // auto
    return std::atoi(v);
  }();
  if (mode >= 0) return (uint32_t)mode;
  // Auto per-S ITL tail caps (compared against batch_tail_us = 1.06x..1.08x representative):
  //   S <= 5  : uncapped (R<=16 already <= 62ms)
  //   S = 6..8: 72ms tail cap (keeps C=6..8 in exact R<=16 <= 64.3ms, eliminating 85-112ms wide spikes)
  //   S = 9..12: 95ms tail cap (allows up to Rb=24 <= 86ms)
  //   S = 13..16: 104ms tail cap (allows up to Rb=28 <= 95ms, eliminating 102-126ms Rb>=32 spikes)
  //   S > 16  : uncapped (outside v7 table; handled by wide parallel trimmer)
  if (S <= 5 || S > kBatchCostMaxSess) return 0;
  if (S <= 8) return 72000u;
  if (S <= 12) return 95000u;
  return 104000u;
}

inline uint32_t batch_allowed_mask(int S, int rows_cap, uint32_t max_step_us) {
  if (S < 1 || S > kBatchCostMaxSess) return 0;
  uint32_t mask = 0;
  const int lim = rows_cap < kBatchCostMaxRows ? rows_cap : kBatchCostMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if (b >= 1 && b < kBatchCostBuckets && kBatchCostUsV7[S][b] > 0) {
      if (max_step_us == 0 || batch_tail_us(S, b) <= max_step_us) mask |= (1u << b);
    }
  }
  // Always allow mandatory R = S (0 drafts) so every live session makes progress.
  const int b0 = ops::spec_body(S) + 1;
  if (b0 >= 1 && b0 < kBatchCostBuckets) mask |= (1u << b0);
  return mask;
}

inline int batch_resume_row_cap(int S, int rows_cap, uint32_t max_step_us) {
  if (max_step_us == 0 || S < 1 || S > kBatchCostMaxSess) return rows_cap;
  const uint32_t mask = batch_allowed_mask(S, rows_cap, max_step_us);
  int best = S;
  const int lim = rows_cap < kBatchCostMaxRows ? rows_cap : kBatchCostMaxRows;
  for (int R = S; R <= lim; ++R) {
    const int b = ops::spec_body(R) + 1;
    if (b >= 1 && b < kBatchCostBuckets && ((mask >> b) & 1u)) best = R;
  }
  return best;
}

}  // namespace model
