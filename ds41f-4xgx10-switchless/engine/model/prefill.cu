// Prefill in chunks of many rows (model.h prefill): every layer, every row, with the prefill GEMMs
// (engine/kernels prefill.cu) and the attention kernels' multi-row forms. The arithmetic follows the
// decode step (model.cu): the same weights, sums in rank order, bf16 roundings at the same points, so
// a position's state does not depend on which path computed it beyond summation order.
//
// Sequence parallel around the residual stream (prefill.h): rank r owns rows [r q, r q + n) of the
// chunk. Its stream, the mixes and each sublayer boundary (dsk::hc_boundary_p: hc_post, the next
// sublayer's mixes, hc_pre, its norm and act_quant) cover those rows only, and a sublayer's partial
// sums arrive by a reduce-scatter by rows instead of an all-reduce. Per layer:
// - attention: wq_a, wkv (and the compressor's wkv / wgate) for this rank's rows with every rank's
//   weights (PLayer), one all-gather of the results; then on every row, as the decode step splits it:
//   the window through a linear buffer (the 127 positions before the chunk, from the ring, then the
//   chunk; the last 256 back into the ring), q_norm, wq_b (this rank's heads), the index layers' top-k
//   (the indexer for this rank's rows, all-gathered), sparse attention, wo_a; an all-to-all of wo_a's
//   outputs, so that wo_b runs on this rank's rows with every rank's slice of it (PLayer), the four
//   partial sums added in rank order as a reduce-scatter adds them; the boundary into the FFN;
// - FFN: the router for this rank's rows; one all-gather of the FFN input's act_quant and the routes;
//   the MoE over every row (this rank's 576 columns of every expert); a reduce-scatter in fp32
//   (model.py's), with the experts' combine inside it unless the MoE fuses it into its down kernel;
//   the boundary into the next layer;
// - Engram (layers 1 and 14): this rank's rows with every rank's wkv (PLayer).
//
// CED (docs/ced.md "What the engine has to do"): an encoder chunk runs layers 0-19, then layer 20's
// compressor for its rows (the decoder's global KV and index keys, the exact path's), and keeps its
// last 128 positions' layer-20 input (ced_keep). The chunk that samples then replays layers 20-39 over
// [P - 128, P) as a chunk of 128 rows whose window starts at P - 128 (ced_replay), and the head reads it.
#include "model/prefill.h"

namespace dsk {
void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q);
void index_topk_p_cached(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n,
                         int batch, uint16_t* keys, int keys_stride, int kmax, int* out_pos, uint16_t* out_key,
                         uint16_t* bkeys, int pool_k, int* pool_pos, uint16_t* pool_key, cudaStream_t s,
                         uint32_t* gh, uint16_t* bmax_scratch, uint64_t cache_tag, int prev_valid_entries,
                         int cur_rank_entries);
}
#include "model/spec_batch.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "kernels/prefill_attn.h"
#include "dspark/dspark.h"
#include "model/nvtx.h"
#include "model/scratch_arena.h"
#include "model/spec.h"
#include "model/state.h"

namespace model {

using namespace detail;

void Model::Impl::use_gathered(int g, int n) {
  if (!graphs.empty()) die("model: the steps' weights cannot move after a step graph is captured");
  for (int L = 0; L < n; ++L) {
    LayerW& w = lw[L];
    const PLayer& G = pf->pl[L];
    if (g == 2) {
      w.wqa = G.wqa + (size_t)rank * kQaPart * kDim, w.sqa = G.sqa + (size_t)rank * (kQaPart / 32) * (kDim / 32);
      w.wkv = G.wkv + (size_t)rank * kKvPart * kDim, w.skv = G.skv + (size_t)rank * (kKvPart / 32) * (kDim / 32);
    } else {
      w.wqb = G.wqb + (size_t)rank * kQ * kQLora, w.sqb = G.sqb + (size_t)rank * (kQ / 32) * (kQLora / 32);
      w.woa = G.woa + (size_t)rank * kOPart * kWoaK, w.soa = G.soa + (size_t)rank * (kOPart / 32) * (kWoaK / 32);
    }
  }
  if (file) {
    if (const uint64_t b = file->drop(g))
      std::printf("rank %d: %.2f GiB of attention weights (group %d) freed: the steps read the prefill's gathered copy\n",
                  rank, b / 1073741824.0, g);
  }
}

void Model::Impl::prefill_alloc(comm::Ring* ring) {
  if (pf) return;
  dsk::prefill_tune_env(rank);  // DSGB10_PF_TUNE
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  pf = std::make_unique<Prefill>();
  Prefill& p = *pf;
  const int M = std::max(opt.prefill_rows, kReplay), Q = q_rows(M), M4 = 4 * Q;  // CED replays 128 rows
  p.cap = M, p.Q = Q;
  {
    const char* dp_e = std::getenv("DSGB10_PF_DP");
    p.dp_attn = dp_e && std::atoi(dp_e) != 0;
    const char* a32_e = std::getenv("DSGB10_PF_ATTN32");
    p.dp_attn32 = a32_e && std::atoi(a32_e) != 0;
    const char* a64_e = std::getenv("DSGB10_PF_ATTN64");
    const bool dp_attn64 = a64_e && std::atoi(a64_e) != 0;
    const char* wfp8_e = std::getenv("DSGB10_PF_WOA_FP8");
    p.woa_fp8 = (p.dp_attn32 || dp_attn64) && wfp8_e && std::atoi(wfp8_e) != 0;
    const char* sh_e = std::getenv("DSGB10_PF_SH");
    p.dp_sh = sh_e && std::atoi(sh_e) != 0;
    const char* at_e = std::getenv("DSGB10_PF_MOE_AT");
    p.moe_at = at_e ? std::atoi(at_e) : 0;
    if (p.moe_at && p.moe_at != 4 && p.moe_at != 5 && p.moe_at != 8 && p.moe_at != 10 && p.moe_at != 20 &&
        p.moe_at != 40)
      die("DSGB10_PF_MOE_AT=%d: must be 0, 4, 5, 8, 10, 20, or 40", p.moe_at);
    const char* atb_e = std::getenv("DSGB10_PF_MOE_AT_BF16");
    p.moe_at_bf16 = atb_e && std::atoi(atb_e) != 0;
    const char* bf_e = std::getenv("DSGB10_PF_MOE_BF16RS");
    p.moe_bf16rs = bf_e && std::atoi(bf_e) != 0;
    const char* fp4_e = std::getenv("DSGB10_PF_MOE_FP4");
    p.moe_fp4 = fp4_e && std::atoi(fp4_e) != 0;
    const char* dfp4_e = std::getenv("DSGB10_PF_DENSE_FP4");
    p.dense_fp4 = dfp4_e ? std::atoi(dfp4_e) : 0;
    if (rank == 0 && (p.dp_attn || p.dp_sh || p.moe_at || p.moe_bf16rs || p.moe_fp4 || p.dense_fp4))
      std::printf("pf: rank 0: dp_attn=%d dp_sh=%d moe_at=%d at_bf16=%d bf16rs=%d moe_fp4=%d dense_fp4=%d\n",
                  (int)p.dp_attn, (int)p.dp_sh, p.moe_at, (int)p.moe_at_bf16, (int)p.moe_bf16rs, (int)p.moe_fp4,
                  p.dense_fp4);
    const char* pr_e = std::getenv("DSGB10_PF_PROF");
    p.prof = rank == 0 && pr_e && std::atoi(pr_e) != 0;
    if (p.prof) {
      for (auto& e : p.ev_pr) CUDA_CHECK(cudaEventCreate(&e));
      std::printf("pf: rank 0: DSGB10_PF_PROF=1 enabled\n");
    }
  }
  int mf = M;  // the largest chunk whose MoE fuses its combine: only those use ymoe and ysum
  while (mf > 1 && !dsk::moe_prefill_fuses(mf)) --mf;
  p.x = dalloc<bf16>((size_t)Q * kHcDim);
  p.mid = dalloc<bf16>((size_t)Q * kHcDim);
  p.y = dalloc<bf16>((size_t)Q * kDim);
  p.yraw = dalloc<bf16>((size_t)Q * kDim);
  p.sub = dalloc<bf16>((size_t)Q * kDim);
  p.kvx_bnd = dalloc<bf16>((size_t)kRanks * 256 * kHead);
  p.carry_ag = dalloc<float>((size_t)kRanks * 32 * kHead);
  p.a_pre = dalloc<float>((size_t)Q * kHc);
  p.a_post = dalloc<float>((size_t)Q * kHc);
  p.a_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.pm = dalloc<float>((size_t)Q * kHc);
  p.f_post = dalloc<float>((size_t)Q * kHc);
  p.f_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.ysum = dalloc<float>((size_t)q_rows(mf) * kDim);
  p.gl = dalloc<float>((size_t)Q * kExperts);
  static const bool want_paired =
      std::getenv("DSGB10_PF_PAIRED") && std::atoi(std::getenv("DSGB10_PF_PAIRED")) != 0;
  const bool alloc_paired = want_paired && M >= 8192 && p.dp_attn && p.dp_sh;
  const size_t pair_mult = alloc_paired ? 2u : 1u;
  p.rwts = dalloc<float>(pair_mult * (size_t)M4 * kTopK);
  p.ymoe = dalloc<float>((size_t)4 * q_rows(mf) * kDim);
  p.yq = dalloc<uint8_t>(pair_mult * (size_t)M4 * kDim);
  p.ys = dalloc<uint8_t>(pair_mult * (size_t)M4 * kDim / 32);
  if (p.moe_fp4) {
    p.yq4 = dalloc<uint8_t>(pair_mult * (size_t)M4 * (kDim / 2));
    p.ys4 = dalloc<uint8_t>(pair_mult * (size_t)M4 * (kDim / 32));
  }
  p.gath = dalloc<uint8_t>((size_t)kRanks * kDim * 2);
  const size_t lin_cap = (size_t)M + (size_t)ops::kMaxSess * (attn::kWindow - 1);
  p.tok = dalloc<int>(M);
  p.pos = dalloc<int>(M);
  p.seg_base = dalloc<int>(M4);
  p.seg_len = dalloc<int>(M4);
  p.slot_d = dalloc<int>(M4);
  p.acc_pos_d = dalloc<int>(M4);
  p.acc_slot_d = dalloc<int>(M4);
  p.pb_last_d = dalloc<int>(ops::kMaxSess);
  p.pb_owner_d = dalloc<int>(ops::kMaxSess);
  p.pb_pre_d = dalloc<int>(4 * ops::kMaxSess);
  p.pb_win_lo_d = dalloc<int>(M4);
  p.pb_meta_h = halloc<int>(11 * M4 + 6 * ops::kMaxSess);
  p.ridx = dalloc<int>(pair_mult * (size_t)M4 * kTopK);
  p.counters = dalloc<int>(Q);
  p.pool = dalloc<int>((size_t)Q * kPoolBlocks);
  // Keep p.keys dedicated: Wave 12 prefill_batch stores main_hidden across L=37..39 until accept_wide.
  p.keys = dalloc<uint16_t>(std::max({(size_t)kIdxBatch * kstride, (size_t)Q * kPoolBlocks * 8, (size_t)Q * dspark::kMainK}));
  // Keep p.idx_gh dedicated (2 MiB): zero-initialized once and self-zeroed on select by index_topk_from_hist.
  p.idx_gh = dalloc<uint32_t>((size_t)kIdxMaxBatch * 2048);

  // Opt-in prefill scratch arena reuse (DSGB10_PF_SCRATCH=1, adapted from MiaAI-Lab PR #46 @aleka07).
  // Wave probes overlap two layers' attention and FFN concurrently, so keep buffers separate when probing.
  const bool scratch_reuse = pf_scratch() != 0 && opt.wave_probe == 0;
  const size_t topk_elems = (size_t)M4 * kIdxTopk;
  const size_t moe_bytes = dsk::moe_prefill_workspace_bytes(M, kExperts);
  const auto bind_scratch = [&](ScratchArena& arena) {
    auto bind = [&]<class T>(T*& ptr, size_t count) { arena.bind(ptr, count, dalloc<T>); };
    // Phase 1 (attention prep & window): live until WO completes on st and ring_copy joins.
    bind(p.q, (size_t)M4 * kQ);
    bind(p.qa, (size_t)M4 * kQLora);
    bind(p.kvx, (size_t)M4 * kHead);
    bind(p.qr, (size_t)M4 * kQLora);
    bind(p.qq, (size_t)M4 * kQLora);
    bind(p.qs, (size_t)M4 * kQLora / 32);
    bind(p.ckvf, (size_t)M4 * kHead);
    bind(p.cscf, (size_t)M4 * kHead);
    bind(p.lin_kv, lin_cap * kHead);
    bind(p.lin_sc, lin_cap * kHead / 32);

    // Phase 2a (indexer): completes and joins st before attention writes O.
    const size_t idx_mark = arena.mark();
    bind(p.wpf, (size_t)Q * kIdxHeads);
    bind(p.iq, (size_t)Q * kIdxQ);
    bind(p.iqf, (size_t)Q * kIdxHeads * 64);
    bind(p.iqsc, (size_t)Q * kIdxHeads);
    bind(p.iqw, (size_t)Q * kIdxHeads);
    bind(p.bkeys, (size_t)kIdxBatch * kstride / 8);
    bind(p.topk_mine, (size_t)Q * kIdxTopk);
    bind(p.topkey, (size_t)Q * kIdxTopk);
    bind(p.poolkey, (size_t)Q * kPoolBlocks);

    // Phase 2b (attention output & WO projection): disjoint from indexer, joins before MoE.
    arena.reset(idx_mark);
    bind(p.o, (size_t)M4 * kQ);
    bind(p.part, (size_t)M4 * kDim);
    bind(p.oq, (size_t)M4 * kOPart);
    bind(p.os, (size_t)M4 * kOPart / 32);
    bind(p.oqa, (size_t)M4 * kOPart);
    bind(p.osa, (size_t)M4 * kOPart / 32);

    // Phase 3 (Engram): runs on st after prior MoE joins and before attention prep.
    arena.reset(0);
    bind(p.e_xq, (size_t)Q * kEngramK);
    bind(p.e_xs, (size_t)Q * kEngramK / 32);
    bind(p.e_kv, (size_t)kRanks * Q * kEngramN);
    bind(p.e_part, (size_t)kRanks * Q * kEngramPartBytes);

    // Phase 4 (MoE workspace): dominates peak and aliases offset 0 once attention joins.
    arena.reset(0);
    bind(p.moe_ws, moe_bytes);
  };
  ScratchArena arena;
  uint8_t* backing = nullptr;
  if (scratch_reuse) {
    // index_source(L) is monotonically non-decreasing across layers, so 1 live top-k slot suffices.
    int* topk_live = dalloc<int>(topk_elems);
    for (auto& t : p.topk) t = topk_live;
    bind_scratch(arena);
    backing = dalloc<uint8_t>(arena.peak);
  } else {
    for (auto& t : p.topk) t = dalloc<int>(topk_elems);
  }
  arena.begin_bind(backing);
  bind_scratch(arena);
  if (backing && rank == 0) {
    const size_t topk_slot_bytes = ScratchArena::align(topk_elems * sizeof(int));
    const size_t baseline_bytes = arena.separate + (size_t)kIdxSlots * topk_slot_bytes;
    const size_t reused_bytes = arena.peak + topk_slot_bytes;
    std::printf("rank %d: prefill scratch %.2f MiB, saved %.2f MiB for %d rows (DSGB10_PF_SCRATCH=1)\n", rank,
                arena.peak / 1048576.0,
                baseline_bytes > reused_bytes ? (baseline_bytes - reused_bytes) / 1048576.0 : 0.0, M);
  }
  if (p.moe_at > 0) {
    const int scols = kDim / p.moe_at;
    const size_t elem_b = p.moe_at_bf16 ? 2 : 4;
    for (int k = 0; k < 2; ++k) p.ymoe_strip[k] = dalloc<uint8_t>((size_t)M4 * scols * elem_b);
  }
  if (p.dp_sh) {
    p.shq_dp = dalloc<uint8_t>((size_t)Q * kRanks * kInterPart);
    p.shs_dp = dalloc<uint8_t>((size_t)Q * (kRanks * kInterPart / 32));
    p.sh_sub = dalloc<bf16>((size_t)Q * kDim);
  }
  {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
    for (auto& e : p.ev_grp) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : p.ev_rs_done) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cs, cudaEventDisableTiming));
  }
  p.tok_h = halloc<int32_t>(M);
  if (alloc_paired) {
    p.p2_x = dalloc<bf16>((size_t)Q * kHcDim);
    p.p2_mid = dalloc<bf16>((size_t)Q * kHcDim);
    p.p2_y = dalloc<bf16>((size_t)Q * kDim);
    p.p2_sh_sub = dalloc<bf16>((size_t)Q * kDim);
    p.p2_topk = dalloc<int>((size_t)Q * kIdxTopk);
    p.p2_tok_h = halloc<int32_t>(M);
    p.p2_a_pre = dalloc<float>((size_t)Q * kHc);
    p.p2_a_post = dalloc<float>((size_t)Q * kHc);
    p.p2_a_comb = dalloc<float>((size_t)Q * kHc * kHc);
    p.p2_pm = dalloc<float>((size_t)Q * kHc);
    p.p2_f_post = dalloc<float>((size_t)Q * kHc);
    p.p2_f_comb = dalloc<float>((size_t)Q * kHc * kHc);
    p.paired = true;
    if (rank == 0)
      std::printf("rank 0: prefill paired 2-chunk W1/W3 (DSGB10_PF_PAIRED=1): max %d rows\n", 2 * M);
  }
  p.ced_rows = dalloc<uint8_t>((size_t)kReplay * kCedRow);
  p.ced_gath = dalloc<uint8_t>((size_t)kRanks * kReplay * kCedRow);
  std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  // One rank may own every cell (a prompt of one token over and over), and then a segment is this large; as a rule
  // it is a quarter. prefill_engram*() backs what each chunk's lookups actually need via VMM.
  const size_t seg = (size_t)M * kEngramCols * kEngramRow;
  const int n_esets = alloc_paired ? Prefill::kEngramSets : 2;
  for (int set = 0; set < n_esets; ++set)
    for (int e = 0; e < 2; ++e) {
      p.e_send[set][e] = p.e_send_mem[set][e].reserve(seg, true);
      p.e_off[set][e] = halloc<uint32_t>((size_t)M * kEngramCols);
    }
  p.e_done = halloc<uint64_t>((size_t)n_esets * 2);
  p.e_wait = halloc<uint64_t>((size_t)n_esets * 2);
  p.e_gath = p.e_gath_mem.reserve(kRanks * seg, false);
  // bf16 weights the prefill GEMMs read in the GEMV's tiled layout (tile_fp8 with 2 bytes per element),
  // and every rank's slices of the weights this rank's rows need whole (PLayer)
  uint8_t* tmp = dalloc<uint8_t>((size_t)kHead * kDim * 2);  // a gathered compressor matrix before tiling
  uint8_t* tmp_wob = (p.dp_attn || p.dp_sh) ? dalloc<uint8_t>((size_t)kRanks * kDim * kOPart) : nullptr;
  uint8_t* tmp_sob = (p.dp_attn || p.dp_sh) ? dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32)) : nullptr;
  const size_t ewb = (size_t)kEngramN * kEngramK, esb = (size_t)kEngramN / 32 * (kEngramK / 32);
  for (int L = 0; L < kLayers; ++L) {
    LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    if (w.ix_wproj) {
      w.p_wproj = dalloc<uint8_t>((size_t)kIdxHeads * kDim * 2);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(w.ix_wproj), w.p_wproj, kIdxHeads, kDim * 2, st);
    }
    for (int h = 0; h < 2; ++h) {
      w.p_hcfn[h] = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
      dsk::hc_fn_parts(w.hc_fn[h], w.p_hcfn[h], st);
    }
    g.wqa = dalloc<uint8_t>((size_t)kQLora * kDim);
    g.sqa = dalloc<uint8_t>((size_t)kQLora / 32 * (kDim / 32));
    g.wkv = dalloc<uint8_t>((size_t)kHead * kDim);
    g.skv = dalloc<uint8_t>((size_t)kHead / 32 * (kDim / 32));
    if (p.dp_attn && L < 20) {
      g.wqb = dalloc<uint8_t>((size_t)kRanks * kQ * kQLora);
      g.sqb = dalloc<uint8_t>((size_t)kRanks * (kQ / 32) * (kQLora / 32));
      g.woa = dalloc<uint8_t>((size_t)kRanks * kOPart * kWoaK);
      g.soa = dalloc<uint8_t>((size_t)kRanks * (kOPart / 32) * (kWoaK / 32));
      g.wob_all = dalloc<uint8_t>((size_t)kDim * kRanks * kOPart);
      g.sob_all = dalloc<uint8_t>((size_t)(kDim / 32) * (kRanks * kOPart / 32));
      g.sink = dalloc<float>((size_t)kRanks * kHeads);
    } else {
      g.wob = dalloc<uint8_t>((size_t)kRanks * kDim * kOPart);
      g.sob = dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32));
    }
    if (kv_src(L)) {
      g.ckv = dalloc<uint8_t>((size_t)kHead * kDim * 2);
      if (w.c_wgate) g.cgate = dalloc<uint8_t>((size_t)kHead * kDim * 2);
    }
    if (p.dp_sh && L < 20) {
      const size_t sw13 = (size_t)kRanks * kInterPart * kDim, ss13 = (size_t)(kRanks * kInterPart / 32) * (kDim / 32);
      g.sh_w1 = dalloc<uint8_t>(sw13), g.sh_s1 = dalloc<uint8_t>(ss13);
      g.sh_w3 = dalloc<uint8_t>(sw13), g.sh_s3 = dalloc<uint8_t>(ss13);
      g.sh_w2 = dalloc<uint8_t>(sw13), g.sh_s2 = dalloc<uint8_t>(ss13);
    }
    if (engram_layer(L) && store) g.ewkv = dalloc<uint8_t>(kRanks * ewb), g.eskv = dalloc<uint8_t>(kRanks * esb);
  }
  if (ring) ring->barrier();
  for (int L = 0; L < kLayers; ++L) {
    const LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    const bool dp = p.dp_attn && L < 20;
    // L1 tiles of 8 rows and scale rows of 32 concatenate, so the gathered slices are the whole matrices
    const comm::AgSeg ga[6] = {{w.wqa, g.wqa, (size_t)kQaPart * kDim},
                               {w.sqa, g.sqa, (size_t)kQaPart / 32 * (kDim / 32)},
                               {w.wkv, g.wkv, (size_t)kKvPart * kDim},
                               {w.skv, g.skv, (size_t)kKvPart / 32 * (kDim / 32)},
                               {w.wob, dp ? tmp_wob : g.wob, (size_t)kDim * kOPart},
                               {w.sob, dp ? tmp_sob : g.sob, (size_t)(kDim / 32) * (kOPart / 32)}};
    comm::allgather_multi(ch, ga, 6, st);
    if (dp) {
      const comm::AgSeg gd[5] = {{w.wqb, g.wqb, (size_t)kQ * kQLora},
                                 {w.sqb, g.sqb, (size_t)(kQ / 32) * (kQLora / 32)},
                                 {w.woa, g.woa, (size_t)kOPart * kWoaK},
                                 {w.soa, g.soa, (size_t)(kOPart / 32) * (kWoaK / 32)},
                                 {w.sink, g.sink, (size_t)kHeads * sizeof(float)}};
      comm::allgather_multi(ch, gd, 5, st);
      // Interleave 4 ranks' [5120][2048] L1 K-slices into one [5120][8192] L1 matrix wob_all (+ scales)
      const size_t krow_p = (size_t)(kOPart / 64) * 512, krow_f = kRanks * krow_p;
      const size_t wslice = (size_t)(kDim / 8) * krow_p;
      const size_t srow_p = kOPart / 32, srow_f = kRanks * srow_p;
      const size_t sslice = (size_t)(kDim / 32) * srow_p;
      for (int r = 0; r < kRanks; ++r) {
        CUDA_CHECK(cudaMemcpy2DAsync(g.wob_all + r * krow_p, krow_f, tmp_wob + r * wslice, krow_p, krow_p, kDim / 8,
                                     cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpy2DAsync(g.sob_all + r * srow_p, srow_f, tmp_sob + r * sslice, srow_p, srow_p, kDim / 32,
                                     cudaMemcpyDeviceToDevice, st));
      }
      if (p.dense_fp4 && L >= 2) {
        static const int wqb_minl = std::getenv("DSGB10_PF_WQB_MINL") ? std::atoi(std::getenv("DSGB10_PF_WQB_MINL")) : 2;
        auto mk4 = [&](uint8_t*& W8, uint8_t*& S8, int N, int K, uint8_t*& W4, uint8_t*& S4) {
          W4 = dalloc<uint8_t>((size_t)N * K / 2);
          S4 = dalloc<uint8_t>((size_t)N * K / 32);
          dsk::quant_fp8_to_mxf4_l3(W8, S8, W4, S4, N, K, st);
          CUDA_CHECK(cudaStreamSynchronize(st));
          cudaFree(W8); cudaFree(S8);
          W8 = nullptr; S8 = nullptr;
        };
        if ((p.dense_fp4 & 1) && L >= wqb_minl) mk4(g.wqb, g.sqb, kRanks * kQ, kQLora, g.wqb_4, g.sqb_4);
        if ((p.dense_fp4 & 2) && p.woa_fp8 && (p.dense_fp4 & 4))
          mk4(g.woa, g.soa, kRanks * kOPart, kWoaK, g.woa_4, g.soa_4);
        if ((p.dense_fp4 & 4) && p.woa_fp8) mk4(g.wob_all, g.sob_all, kDim, kRanks * kOPart, g.wob_4, g.sob_4);
      }
    }
    if (kv_src(L)) {  // this rank's 128 rows of each compressor matrix, gathered, then tiled
      comm::allgather(ch, w.c_wkv, tmp, (size_t)kCompPart * kDim * 2, st);
      dsk::tile_fp8(tmp, g.ckv, kHead, kDim * 2, st);
      if (w.c_wgate) {
        comm::allgather(ch, w.c_wgate, tmp, (size_t)kCompPart * kDim * 2, st);
        dsk::tile_fp8(tmp, g.cgate, kHead, kDim * 2, st);
      }
    }
    if (p.dp_sh && L < 20) {
      const size_t w13p = (size_t)kInterPart * kDim, s13p = (size_t)(kInterPart / 32) * (kDim / 32);
      const comm::AgSeg gs[6] = {{w.moe.sh_w1, g.sh_w1, w13p}, {w.moe.sh_s1, g.sh_s1, s13p},
                                 {w.moe.sh_w3, g.sh_w3, w13p}, {w.moe.sh_s3, g.sh_s3, s13p},
                                 {w.moe.sh_w2, tmp_wob, w13p}, {w.moe.sh_s2, tmp_sob, s13p}};
      comm::allgather_multi(ch, gs, 6, st);
      const size_t krow_p = (size_t)(kInterPart / 64) * 512, krow_f = kRanks * krow_p;
      const size_t wslice = (size_t)(kDim / 8) * krow_p;
      const size_t srow_p = kInterPart / 32, srow_f = kRanks * srow_p;
      const size_t sslice = (size_t)(kDim / 32) * srow_p;
      for (int r = 0; r < kRanks; ++r) {
        CUDA_CHECK(cudaMemcpy2DAsync(g.sh_w2 + r * krow_p, krow_f, tmp_wob + r * wslice, krow_p, krow_p, kDim / 8,
                                     cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpy2DAsync(g.sh_s2 + r * srow_p, srow_f, tmp_sob + r * sslice, srow_p, srow_p, kDim / 32,
                                     cudaMemcpyDeviceToDevice, st));
      }
      if ((p.dense_fp4 & 8) && p.moe_fp4 && L >= 2) {
        auto mk4 = [&](uint8_t*& W8, uint8_t*& S8, int N, int K, uint8_t*& W4, uint8_t*& S4) {
          W4 = dalloc<uint8_t>((size_t)N * K / 2);
          S4 = dalloc<uint8_t>((size_t)N * K / 32);
          dsk::quant_fp8_to_mxf4_l3(W8, S8, W4, S4, N, K, st);
          CUDA_CHECK(cudaStreamSynchronize(st));
          cudaFree(W8); cudaFree(S8);
          W8 = nullptr; S8 = nullptr;
        };
        mk4(g.sh_w1, g.sh_s1, kRanks * kInterPart, kDim, g.sh_w1_4, g.sh_s1_4);
        mk4(g.sh_w3, g.sh_s3, kRanks * kInterPart, kDim, g.sh_w3_4, g.sh_s3_4);
        mk4(g.sh_w2, g.sh_s2, kDim, kRanks * kInterPart, g.sh_w2_4, g.sh_s2_4);
      }
    }
    if (engram_layer(L) && store) {
      const comm::AgSeg ge[2] = {{w.e_wkv, g.ewkv, ewb}, {w.e_skv, g.eskv, esb}};
      comm::allgather_multi(ch, ge, 2, st);
    }
  }
  sync();
  CUDA_CHECK(cudaFree(tmp));
  if (tmp_wob) CUDA_CHECK(cudaFree(tmp_wob));
  if (tmp_sob) CUDA_CHECK(cudaFree(tmp_sob));
  if (ring) {
    use_gathered(2, kLayers);
    if (p.dp_attn && !(p.dense_fp4 & 3)) use_gathered(3, 20);
  }
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  std::printf("rank %d: prefill buffers and gathered weights for %d-row chunks: %.2f GiB (%.2f GiB free)\n", rank,
              M, (double)(free0 - free1) / 1073741824.0, free1 / 1073741824.0);
}

void Model::Impl::prefill_refresh_wob() {
  if (!pf || ablit_layers.empty()) return;
  detail::Prefill& p = *pf;
  const size_t wslice = (size_t)kDim * kOPart;
  const size_t sslice = (size_t)(kDim / 32) * (kOPart / 32);
  bool need_dp = false;
  for (const AblitLayer& al : ablit_layers)
    if (p.dp_attn && al.layer < 20) { need_dp = true; break; }
  uint8_t* tmp_wob = need_dp ? dalloc<uint8_t>((size_t)kRanks * wslice) : nullptr;
  uint8_t* tmp_sob = need_dp ? dalloc<uint8_t>((size_t)kRanks * sslice) : nullptr;
  uint8_t* inter_wob = need_dp ? dalloc<uint8_t>((size_t)kRanks * wslice) : nullptr;
  uint8_t* inter_sob = need_dp ? dalloc<uint8_t>((size_t)kRanks * sslice) : nullptr;
  const size_t krow_p = (size_t)(kOPart / 64) * 512, krow_f = kRanks * krow_p;
  const size_t srow_p = kOPart / 32, srow_f = kRanks * srow_p;
  for (const AblitLayer& al : ablit_layers) {
    const int L = al.layer;
    const LayerW& w = lw[L];
    detail::PLayer& g = p.pl[L];
    const bool dp = p.dp_attn && L < 20;
    const comm::AgSeg ga[2] = {{w.wob, dp ? tmp_wob : g.wob, wslice},
                               {w.sob, dp ? tmp_sob : g.sob, sslice}};
    comm::allgather_multi(ch, ga, 2, st);
    if (dp) {
      uint8_t* dst_w = g.wob_all ? g.wob_all : inter_wob;
      uint8_t* dst_s = g.sob_all ? g.sob_all : inter_sob;
      for (int r = 0; r < kRanks; ++r) {
        CUDA_CHECK(cudaMemcpy2DAsync(dst_w + r * krow_p, krow_f, tmp_wob + r * wslice, krow_p, krow_p, kDim / 8,
                                     cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpy2DAsync(dst_s + r * srow_p, srow_f, tmp_sob + r * sslice, srow_p, srow_p, kDim / 32,
                                     cudaMemcpyDeviceToDevice, st));
      }
      if (g.wob_4 && g.sob_4) {
        dsk::quant_fp8_to_mxf4_l3(dst_w, dst_s, g.wob_4, g.sob_4, kDim, kRanks * kOPart, st);
      }
    }
  }
  sync();
  if (tmp_wob) CUDA_CHECK(cudaFree(tmp_wob));
  if (tmp_sob) CUDA_CHECK(cudaFree(tmp_sob));
  if (inter_wob) CUDA_CHECK(cudaFree(inter_wob));
  if (inter_sob) CUDA_CHECK(cudaFree(inter_sob));
}

#ifdef DSGB10_NVTX
// Profiling builds: DSGB10_ROUTE_DUMP=<dir> has rank 0 write each pass's routes (every row, after the
// FFN's all-gather) to <dir>/a<pos>.m<M>.L<LL>.i32, int32 [M][6] (bench_kernels moereal's layout). It
// synchronizes the stream once a layer: for counting the experts a turn touches, never for timing.
static const char* route_dump_dir() {
  static const char* d = std::getenv("DSGB10_ROUTE_DUMP");
  return d && *d ? d : nullptr;
}
static int g_dump_a = -1;  // the pass's first position (the replay's: P - 128)
static void dump_routes(const Prefill& p, int L, int M, cudaStream_t st) {
  std::vector<int> h((size_t)kRanks * p.rq * kTopK), rows;
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.ridx, h.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    rows.insert(rows.end(), h.begin() + (size_t)r * p.rq * kTopK, h.begin() + ((size_t)r * p.rq + n) * kTopK);
  }
  char path[512];
  std::snprintf(path, sizeof path, "%s/a%d.m%d.L%02d.i32", route_dump_dir(), g_dump_a, M, L);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("route dump: cannot write %s", path);
  std::fwrite(rows.data(), 4, rows.size(), f);
  std::fclose(f);
}
#endif


// ---- drafter2: feature dump for drafter self-distillation (DSGB10_FEAT_DUMP=<dir>; data collection only) ----
static const std::string& feat_dir() {
  static const std::string d = [] {
    const char* e = std::getenv("DSGB10_FEAT_DUMP");
    std::string v = e ? e : "";
    if (v.rfind("~/", 0) == 0 && std::getenv("HOME")) v = std::string(std::getenv("HOME")) + v.substr(1);
    return v;
  }();
  return d;
}
static int feat_rank() {
  static const int r = std::getenv("DSGB10_FEAT_RANK") ? std::atoi(std::getenv("DSGB10_FEAT_RANK")) : 3;
  return r;
}
constexpr int kFeatRow = dspark::kMainK + kDim;  // bf16 values per row: main_hidden, then the final collapse
static uint16_t *g_feat = nullptr, *g_feat_all = nullptr;
static int g_feat_rows = 0;
static long g_feat_ctr = 0;
static void feat_hidden(const Prefill& p, int L, cudaStream_t st) {
  if (g_feat_rows < p.Q) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (g_feat) CUDA_CHECK(cudaFree(g_feat));
    if (g_feat_all) CUDA_CHECK(cudaFree(g_feat_all));
    g_feat = dalloc<uint16_t>((size_t)p.Q * kFeatRow);
    g_feat_all = dalloc<uint16_t>((size_t)kRanks * p.Q * kFeatRow);
    g_feat_rows = p.Q;
  }
  for (int r = 0; r < p.n; r += dspark::kMaxHidden) {
    const int m = std::min(dspark::kMaxHidden, p.n - r);
    // main_hidden writes columns [5120 * slot, +5120) of rows of stride kMainK; here rows of stride kFeatRow
    dspark::main_hidden(U(p.x) + (size_t)r * kHcDim, m, L - 37, g_feat_all + (size_t)r * dspark::kMainK, false, st);
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + (size_t)r * kFeatRow + (L - 37) * kDim, (size_t)kFeatRow * 2,
                                 g_feat_all + (size_t)r * dspark::kMainK + (L - 37) * kDim, (size_t)dspark::kMainK * 2,
                                 (size_t)kDim * 2, m, cudaMemcpyDeviceToDevice, st));
  }
}
static void feat_write(const Prefill& p, const comm::DevChannel& ch, int a, int M, int rank, const int32_t* toks,
                       cudaStream_t st) {
  if (p.n > 0)
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + dspark::kMainK, (size_t)kFeatRow * 2, p.yraw, (size_t)kDim * 2,
                                 (size_t)kDim * 2, p.n, cudaMemcpyDeviceToDevice, st));
  comm::allgather(ch, g_feat, g_feat_all, (size_t)p.Q * kFeatRow * 2, st);  // every rank, the same order
  const long c = g_feat_ctr++;
  if (rank != feat_rank()) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  char path[1024];
  std::snprintf(path, sizeof path, "%s/c%07ld.a%d.bin", feat_dir().c_str(), c, a);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("feat dump: cannot write %s", path);
  const int32_t hdr[8] = {0x44465432, a, M, p.rq, 0, 0, 0, 0};
  std::fwrite(hdr, 4, 8, f);
  std::fwrite(toks, 4, M, f);
  std::vector<uint16_t> h((size_t)p.rq * kFeatRow);
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    if (n == 0) continue;
    CUDA_CHECK(cudaMemcpy(h.data(), g_feat_all + (size_t)r * p.Q * kFeatRow, (size_t)n * kFeatRow * 2,
                          cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 2, (size_t)n * kFeatRow, f);
  }
  std::fclose(f);
}

// ---- Engram ---------------------------------------------------------------------------------------

static inline int next_engram_bank(const Prefill& p) {
  return p.paired ? (p.e_last < 2 ? 2 : 0) : (1 - p.e_last);
}

void Model::Impl::prefill_engram(int a, int M, int set) {
  Prefill& p = *pf;
  p.e_pos0[set] = a, p.e_n[set] = M;
  if (!store) return;
  // a lookup no chunk used (a cancelled request's) may still be writing the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  if ((int)hist.size() < a + M) die("prefill: Engram lookups for [%d, %d) with %zu tokens", a, a + M, hist.size());
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  engram::hash_positions(*emap, hist.data(), nullptr, a, M, p.ids[set].data());
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    p.e_send_mem[set][e].ensure(p.e_seg[set][e]);
    p.e_gath_mem.ensure(kRanks * p.e_seg[set][e]);
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

void Model::Impl::prefill_engram_pair(int a0, int M0, int set0, int a1, int M1, int set1) {
  Prefill& p = *pf;
  p.e_pos0[set0] = a0, p.e_n[set0] = M0;
  p.e_pos0[set1] = a1, p.e_n[set1] = M1;
  if (!store) return;
  const int sets[2] = {set0, set1}, as[2] = {a0, a1}, Ms[2] = {M0, M1};
  for (int h = 0; h < 2; ++h) {
    const int s = sets[h];
    for (int i = 2 * s; i < 2 * s + 2; ++i)
      while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
      }
    if ((int)hist.size() < as[h] + Ms[h])
      die("prefill_pair: Engram lookups for [%d, %d) with %zu tokens", as[h], as[h] + Ms[h], hist.size());
    p.ids[s].resize((size_t)Ms[h] * 2 * kEngramCols);
    engram::hash_positions(*emap, hist.data(), nullptr, as[h], Ms[h], p.ids[s].data());
  }
  // Submit Layer 1 (e=0) for BOTH halves before Layer 14 (e=1) so L=1 never waits behind L=14(C0).
  for (int e = 0; e < 2; ++e) {
    for (int h = 0; h < 2; ++h) {
      const int s = sets[h];
      engram::CellMap cm;
      cm.build(store->split(), e, p.ids[s].data(), Ms[h]);
      cm.offsets(p.e_off[s][e]);
      p.e_seg[s][e] = cm.seg_bytes();
      p.e_send_mem[s][e].ensure(p.e_seg[s][e]);
      p.e_gath_mem.ensure(kRanks * p.e_seg[s][e]);
      engram::Request rq;
      rq.layer = e;
      rq.ids = p.ids[s].data();
      rq.n_pos = Ms[h];
      rq.out = p.e_send[s][e];
      rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * s + e]);
      rq.seq = p.e_wait[2 * s + e] = ++e_seq;
      store->submit(rq);
    }
  }
}

// This rank's rows: the lookups (every rank's cells, all-gathered), then every rank's quarter of the
// keys and the value with every rank's weights (one GEMM of four segments), the partial dots in the
// decode step's per-rank pieces, and the combine summing them in rank order.
static comm::DevChannel pf_ag_ch(const comm::DevChannel& ch);

void Model::Impl::engram_apply_p(int L, int M, int set) {
  NVTX_RANGE("engram L%02d", L);
  Prefill& p = *pf;
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  ops::wait_seq(&p.e_done[2 * set + e], &p.e_wait[2 * set + e], st);
  comm::allgather(pf_ag_ch(ch), p.e_send[set][e], p.e_gath, p.e_seg[set][e], st);
  const int n = p.n;
  if (n == 0) return;
  ops::engram_pack(p.e_gath, p.e_off[set][e] + (size_t)p.r0 * kEngramCols, n, p.e_xq, p.e_xs, st);
  const size_t wb = (size_t)kEngramN * kEngramK, sb = (size_t)kEngramN / 32 * (kEngramK / 32);
  dsk::Fp8Seg seg[kRanks];
  for (int r = 0; r < kRanks; ++r) seg[r] = {g.ewkv + r * wb, g.eskv + r * sb, p.e_kv + (size_t)r * p.Q * kEngramN, kEngramN};
  dsk::gemm_fp8_p(p.e_xq, p.e_xs, n, seg, kRanks, kEngramK, st);
  for (int r = 0; r < kRanks; ++r)
    ops::engram_partial(p.x, p.e_kv + (size_t)r * p.Q * kEngramN, w.e_w, r, n, p.e_part + (size_t)r * n * kEngramPartBytes,
                        st);
  if (!img_span.empty())  // vision: image rows pass through (gate * 0), as model.py's token_mask
    img_runs(p.a_cur + p.r0, n, [&](size_t, int i0, int i1) {
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemset2DAsync(p.e_part + ((size_t)r * n + i0) * kEngramPartBytes + 32, kEngramPartBytes, 0,
                                     (size_t)kEngramSeg * 2, i1 - i0, st));
    });
  ops::engram_combine(p.x, p.e_part, n, p.x, st);
  (void)M;
}

// ---- mHC -------------------------------------------------------------------------------------------

// A sublayer boundary on this rank's M rows (model.py's single-pass mHC; every pointer at the rank's
// first row): the stream out = hc_post(sub, res, post, comb) (no sub: res itself, not copied), then for
// the next sublayer (nL, nh) its input y = norm(hc_pre(out, pre)) with yq / ys (at the rank's rows of the
// all-row arrays), and its mixes from out (pre_out: the pre of the sublayer after it). nL < 0: nothing to
// prepare (the stream changes before the next sublayer: an Engram layer; or the head's collapse, which
// takes yraw = hc_pre(out, pre) without a norm).
// Wave 1F: Cap per-chunk allgather payload to <= 1 MiB (<= 512 KiB/domain on to_opp), matching
// dnRS's 0-drop burst envelope on switchless hairpin transit NICs (DSGB10_RING_DIRECT=3).
// Eliminates ConnectX-7 rx_out_of_buffer drops and 67.1 ms roce_adp_retrans_to spikes in agF and q/kv.
// Set DSGB10_PF_AG_CHUNK=0 to use the full channel capacity.
static const int* pf_rsb();
static comm::DevChannel pf_ag_ch(const comm::DevChannel& ch) {
  static const uint32_t lim = [] {
    const char* e = std::getenv("DSGB10_PF_AG_CHUNK");
    const long v = e ? std::atol(e) : (1L << 20);
    return v > 0 ? (uint32_t)(v & ~63L) : 0u;
  }();
  comm::DevChannel c = ch;
  if (lim >= 4096 && lim < c.cap) c.cap = lim;
  return c;
}

// Wave 4A: Slice-pipelined bndA -> agF(yq4, ys4) overlap (default S=2, tunable via DSGB10_PF_AG_SLICES=1|2|4).
// Splits bndA into S row slices of qs = Q/S rows writing slice-major [s][4][qs] into the same yq4/ys4 buffer,
// launching agF slice s on idle p.cs immediately after bndA slice s completes (hiding agF behind bndA + router + dp_sh).
static int pf_ag_slices(int Q) {
  static const int req = [] {
    const char* e = std::getenv("DSGB10_PF_AG_SLICES");
    int v = e ? std::atoi(e) : 2;
    return (v == 1 || v == 2 || v == 4) ? v : 2;
  }();
  if (req == 4 && Q >= 128 && (Q % 32) == 0) return 4;
  if (req >= 2 && Q >= 64 && (Q % 16) == 0) return 2;
  return 1;
}

void Model::Impl::boundary_p(int M, const bf16* sub, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* out, int nL, int nh, float* pre_out, float* post_out,
                             float* comb_out, bool fp4_ffn) {
  Prefill& p = *pf;
  dsk::HcBoundary b;
  b.sub = U(sub), b.res = U(res), b.post = post, b.comb = comb, b.pre = pre, b.y = U(out);
  // Only the final layer (nL < 0 && out == nullptr) feeds the LM head via p.yraw; skip dead p.yraw before Engram.
  b.x_out = (out == nullptr) ? U(p.yraw) : nullptr;
  // Discard dead sub and res lines from L2 after reading to eliminate dirty L2 writebacks to LPDDR5X.
  b.discard_sub = (sub != nullptr);
  b.discard_res = (sub != nullptr && opt.wave_probe == 0);
  if (nL >= 0) {
    const LayerW& w = lw[nL];
    b.fn_parts = w.p_hcfn[nh], b.scale = w.hc_scale[nh], b.base = w.hc_base[nh];
    b.norm_w = U(nh ? w.ffn_norm : w.attn_norm);
    b.x_out = U(p.y);
    if (fp4_ffn) {
      b.xq4 = p.yq4 + (size_t)p.r0 * (kDim / 2);
      b.xs4 = p.ys4 + (size_t)p.r0 * (kDim / 32);
      // Dual FP8+FP4 quant in one register pass when dp_sh uses FP8 shared expert weights.
      if (nh == 1 && p.dp_sh && p.pl[nL].sh_w1_4 == nullptr) {
        b.xq = p.yq + (size_t)p.r0 * kDim;
        b.xs = p.ys + (size_t)p.r0 * (kDim / 32);
      }
    } else {
      b.xq = p.yq + (size_t)p.r0 * kDim;
      b.xs = p.ys + (size_t)p.r0 * (kDim / 32);
    }
    b.pre_out = pre_out, b.post_out = post_out, b.comb_out = comb_out;
    b.skip_x_out = (nh == 0 && !kv_src(nL) && !idx_src(nL) && !active_loop_lora(nL));
  }
  dsk::hc_boundary_p(b, M, st);
}

// ---- row-split pieces ------------------------------------------------------------------------------

// An index layer's top-k (layer 20: also the candidate pool) for this rank's rows, all-gathered into
// the layer's slot. On entry qq/qs hold every row's queries' act_quant and y this rank's normed input.
void Model::Impl::index_p(int L, int a, int M) {
  NVTX_RANGE("index L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int ratio = ratio_of(L), slot = idx_slot(L);
  const bool dp = p.dp_attn && L < 20;
  if (n > 0) {
    const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
    const size_t qoff = dp ? 0 : (size_t)r0 * kQLora;
    dsk::gemm_fp8_p(p.qq + qoff, p.qs + qoff / 32, n, &qs, 1, kQLora, st);
    dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
    ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);  // a bf16 F.linear, as the decode step's
    const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
    int* top_dst = dp ? p.topk[slot] : p.topk_mine;
    if (reindex(L)) {  // layer 20's pool: a CTA per (2048 positions, row)
      attn::IndexScan sc;
      sc.blocks = p.pool;
      sc.nblocks = kPoolBlocks;
      const attn::IndexSel top{kIdxTopk, top_dst, p.topkey, kIdxTopk};
      attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, sc, kPoolBlocks * 8, p.keys,
                        kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
    } else {  // every position so far: the prefill scan, a CTA per 256 positions and rows, in batches of rows
      const int max_scan =
          std::min(kstride, ((a + M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
      const int ks = std::max(attn::kScoreAlign, max_scan);
      static const int idx_bcap = std::getenv("DSGB10_PF_IDX_BATCH") ? std::atoi(std::getenv("DSGB10_PF_IDX_BATCH")) : kIdxMaxBatch;
      static const bool idx_hist = !std::getenv("DSGB10_PF_IDX_HIST") || std::atoi(std::getenv("DSGB10_PF_IDX_HIST")) != 0;
      const int batch = std::max(1, std::min({n, idx_bcap, (int)((size_t)kIdxBatch * kstride / ks)}));
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      attn::index_q_prep(U(p.iq), p.wpf, p.pos + r0, rope_yarn, q, nullptr, n, st);
      uint64_t sb_tag = 0;
      int sb_prev_valid = 0;
      int sb_cur_rank = 0;
      if (L != 20) {
        const int kslot = kv_slot(kv_source(L));
        auto& tr = p.idx_sb_track[kslot];
        auto hist_sig_of = [&](int len) -> uint64_t {
          uint64_t h = 0xcbf29ce484222325ull;
          auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001b3ull; };
          mix((uint64_t)cur_slot);
          mix((uint64_t)cur_unit);
          mix((uint64_t)loop_pass);
          mix((uint64_t)img_span.size());
          for (const auto& spn : img_span) {
            mix((uint64_t)spn.first);
            mix((uint64_t)spn.second);
          }
          if (len > 0 && (int)hist.size() >= len) {
            const int step = std::max(1, len / 16);
            for (int i = 0; i < len; i += step) mix((uint64_t)(uint32_t)hist[i]);
            mix((uint64_t)(uint32_t)hist[len - 1]);
          }
          return h;
        };
        const bool cont = (a > 0 && a == tr.end_pos && ik.k == tr.ik_k && ik.sc == tr.ik_sc &&
                           tr.tag != 0 && hist_sig_of(a) == tr.hist_sig);
        if (!cont) {
          tr.ik_k = ik.k;
          tr.ik_sc = ik.sc;
          tr.tag = p.idx_sb_next_tag++;
        }
        sb_tag = tr.tag;
        sb_prev_valid = cont ? (a / ratio) : 0;
        sb_cur_rank = (a + r0 + n) / ratio;
        tr.end_pos = a + M;
        tr.hist_sig = hist_sig_of(a + M);
      }
      dsk::index_topk_p_cached(q, p.pos + r0, n, ratio, ik, max_scan, batch, p.keys, ks, kIdxTopk, top_dst,
                               p.topkey, L == 20 ? p.bkeys : nullptr, kPoolBlocks, p.pool, p.poolkey, st,
                               idx_hist ? p.idx_gh : nullptr, idx_hist ? p.bkeys : nullptr,
                               sb_tag, sb_prev_valid, sb_cur_rank);
    }
  }
  if (!dp) comm::allgather(pf_ag_ch(ch), p.topk_mine, p.topk[slot], (size_t)Q * kIdxTopk * 4, st);
}

// ---- the window ------------------------------------------------------------------------------------

void Model::Impl::ring_copy(int L, int p0, int p1, int base, bool to_lin) {
  Prefill& p = *pf;
  constexpr size_t kv = kHead, sc = kHead / 32;
  for (int q = p0; q < p1;) {
    const int slot = q & (attn::kRing - 1), n = std::min(p1 - q, attn::kRing - slot);
    const bool lp1 = loop_pass >= 1 && L >= loop::kCoreStart && L < loop::kCoreEnd && loop_ring_kv[L - loop::kCoreStart];
    uint8_t* rk = (lp1 ? loop_ring_kv[L - loop::kCoreStart] : ring_kv[L]) + slot * kv;
    uint8_t* rs = (lp1 ? loop_ring_sc[L - loop::kCoreStart] : ring_sc[L]) + slot * sc;
    uint8_t* lk = p.lin_kv + (size_t)(q - base) * kv;
    uint8_t* ls = p.lin_sc + (size_t)(q - base) * sc;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? lk : rk, to_lin ? rk : lk, n * kv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? ls : rs, to_lin ? rs : ls, n * sc, cudaMemcpyDeviceToDevice, st));
    q += n;
  }
}

// ---- column groups -----------------------------------------------------------------------------------

// The comm stream continues after the main stream's work so far (column group c is complete): the
// collective issued next on it overlaps what the main stream does next. The comm stream runs the
// collectives in order and the main stream issues none until rs_join, so every rank still sees one
// sequence of collectives.
static void cs_after(Prefill& p, cudaStream_t st, int c) {
  CUDA_CHECK(cudaEventRecord(p.ev_grp[c], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[c], 0));
}

// The main stream waits for the column groups' reduce-scatters.
static void rs_join(Prefill& p, cudaStream_t st) {
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
}

// ---- attention ---------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and a_pre / a_post / a_comb their mixes.
static void prof_rec(Prefill& p, int slot, cudaStream_t st) {
  if (p.prof) CUDA_CHECK(cudaEventRecord(p.ev_pr[slot], st));
}
static void prof_acc(Prefill& p, int from, int to, cudaStream_t st) {
  if (!p.prof) return;
  CUDA_CHECK(cudaEventSynchronize(p.ev_pr[to]));
  for (int i = from; i < to; ++i) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, p.ev_pr[i], p.ev_pr[i + 1]));
    p.prof_ms[i] += ms;
  }
}

void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  NVTX_RANGE("attn L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const bool pr = p.prof && win_lo < 0;
  if (pr) prof_rec(p, Prefill::kPrWqa, st);
  // this rank's rows of wq_a, wkv and the compressor (all of each), then every row by one all-gather
  const int ncomp = kv_src(L) && win_lo < 0 ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  const loop::LayerLoRA* ll = active_loop_lora(L);
  if (n > 0) {
    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    if (ll) {
      loop::lora_add_bf16(p.qa + (size_t)r0 * kQLora, p.y, ll->wq_a, loop_st.lora_mid, n, st);
      loop::lora_add_bf16(p.kvx + (size_t)r0 * kHead, p.y, ll->wkv, loop_st.lora_mid, n, st);
    }
    if (ncomp) {
      dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
      else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);  // ratio 1: model.py projects in bf16
    }
  }
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win{p.lin_kv, p.lin_sc, -1, base};
  if (pr) prof_rec(p, Prefill::kPrAgAttn, st);
  if (p.dp_attn && L < 20) {
    static const bool swa_bnd_en = !std::getenv("DSGB10_PF_SWA_BND") || std::atoi(std::getenv("DSGB10_PF_SWA_BND")) != 0;
    static const bool loc_comp_en = !std::getenv("DSGB10_PF_LOC_COMP") || std::atoi(std::getenv("DSGB10_PF_LOC_COMP")) != 0;
    const bool swa_bnd = swa_bnd_en && snaps.empty() && Q >= 256 && M >= 3 * Q + 256;
    const int ratio = ncomp ? ratio_of(L) : 1;
    const bool loc_comp = loc_comp_en && ncomp > 0 && ratio > 1 && (a % (4 * ratio) == 0) && (M % ratio == 0) &&
                          (Q % ratio == 0) && M >= 3 * Q + 16 &&
                          (a / ratio + 4 * (Q / ratio) <= kvs[kv_slot(L)].cap);

    if (swa_bnd) {
      CUDA_CHECK(cudaMemcpyAsync(p.kvx_bnd + (size_t)rank * 256 * kHead,
                                 p.kvx + (size_t)(r0 + n - 256) * kHead, (size_t)256 * kHead * 2,
                                 cudaMemcpyDeviceToDevice, st));
    }
    if (loc_comp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio, nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      attn::compressor_emit(p.ckvf + (size_t)r0 * kHead, p.cscf + (size_t)r0 * kHead, p.pos + r0, n, cw,
                            attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn, k.compressed(), k.keys(),
                            nullptr, 0, st);
      // Pack carry_kv + carry_sc (16*512*4 each = 64 KiB) for rank 3 -> all ranks in 1 AG segment
      float* dst = p.carry_ag + (size_t)rank * 32 * kHead;
      CUDA_CHECK(cudaMemcpyAsync(dst, k.carry_kv, (size_t)16 * kHead * 4, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(dst + (size_t)16 * kHead, k.carry_sc, (size_t)16 * kHead * 4,
                                 cudaMemcpyDeviceToDevice, st));
    }
    cs_after(p, st, 0);
    comm::AgSeg ag[6];
    int nag = 0;
    if (swa_bnd)
      ag[nag++] = {p.kvx_bnd + (size_t)rank * 256 * kHead, p.kvx_bnd, (size_t)256 * kHead * 2};
    else
      ag[nag++] = {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2};
    if (loc_comp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const int e0 = a / ratio, Qe = Q / ratio;
      ag[nag++] = {k.ckv + (size_t)(e0 + r0 / ratio) * 256, k.ckv + (size_t)e0 * 256, (size_t)Qe * 256};
      ag[nag++] = {k.csc + (size_t)(e0 + r0 / ratio) * 32, k.csc + (size_t)e0 * 32, (size_t)Qe * 32};
      ag[nag++] = {k.ik + (size_t)(e0 + r0 / ratio) * 64, k.ik + (size_t)e0 * 64, (size_t)Qe * 64};
      ag[nag++] = {k.iksc + (size_t)(e0 + r0 / ratio) * 4, k.iksc + (size_t)e0 * 4, (size_t)Qe * 4};
      ag[nag++] = {p.carry_ag + (size_t)rank * 32 * kHead, p.carry_ag, (size_t)32 * kHead * 4};
    } else if (ncomp > 0) {
      ag[nag++] = {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
      if (ncomp > 1) ag[nag++] = {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4};
    }
    comm::allgather_multi(pf_ag_ch(ch), ag, nag, p.cs, kRsBlocks);
    if (pr) prof_rec(p, Prefill::kPrQproj, st);
    if (n > 0) {
      if (g.wqb_4) {
        // Wave 11D: fused 1-read RMSNorm(1280) + MXFP4 (in p.qr scratch) + simultaneous FP8 p.qq/p.qs on idx_src layers!
        uint8_t* q4 = reinterpret_cast<uint8_t*>(p.qr);
        uint8_t* s4 = q4 + (((size_t)n * (kQLora / 2) + 255) & ~(size_t)255);
        dsk::rmsnorm_1280_mxf4(p.qa + (size_t)r0 * kQLora, w.q_norm, n, kNormEps, q4, s4,
                               idx_src(L) ? p.qq : nullptr, idx_src(L) ? p.qs : nullptr, st);
        dsk::gemm_mxf4_k64_p(q4, s4, n, g.wqb_4, g.sqb_4, kRanks * kQ, kQLora, p.q, st);
      } else {
        attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
        dsk::act_quant(p.qr, n, kQLora, p.qq, p.qs, st);
        const dsk::Fp8Seg qseg{g.wqb, g.sqb, p.q, kRanks * kQ};
        dsk::gemm_fp8_p(p.qq, p.qs, n, &qseg, 1, kQLora, st);
      }
    }
    rs_join(p, st);
    if (pr) prof_rec(p, Prefill::kPrKv, st);
    ring_copy(L, base, a, base, true);
    if (swa_bnd) {
      if (rank > 0)
        attn::kv_write(U(p.kvx_bnd + ((size_t)(rank - 1) * 256 + 128) * kHead), U(w.kv_norm), p.pos + r0 - 128, tab,
                       win, nullptr, 128, st);
      attn::kv_write(U(p.kvx + (size_t)r0 * kHead), U(w.kv_norm), p.pos + r0, tab, win, nullptr, n, st);
      if (rank < 3)
        attn::kv_write(U(p.kvx_bnd + (size_t)3 * 256 * kHead), U(w.kv_norm), p.pos + M - 256, tab, win, nullptr, 256,
                       st);
    } else {
      attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, st);
    }
    if (loc_comp) {
      if (rank < 3) {
        const KvSrc& k = kvs[kv_slot(L)];
        const float* src = p.carry_ag + (size_t)3 * 32 * kHead;
        CUDA_CHECK(cudaMemcpyAsync(k.carry_kv, src, (size_t)16 * kHead * 4, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(k.carry_sc, src + (size_t)16 * kHead, (size_t)16 * kHead * 4,
                                   cudaMemcpyDeviceToDevice, st));
      }
    } else if (ncomp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                            k.compressed(), k.keys(), nullptr, 0, st);
    }
    if (pr) prof_rec(p, Prefill::kPrIdx, st);
    if (idx_src(L)) index_p(L, a, M);
    if (pr) prof_rec(p, Prefill::kPrAttn, st);
    const int kmax = L < 2 ? 0 : kIdxTopk;
    const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
    const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
    if (n > 0) {
      static const bool pf_attn64 = std::getenv("DSGB10_PF_ATTN64") && std::atoi(std::getenv("DSGB10_PF_ATTN64")) != 0;
      if (pf_attn64 && !g.woa_4) {
        uint8_t* oq = p.woa_fp8 ? reinterpret_cast<uint8_t*>(p.o) : nullptr;
        uint8_t* os = p.woa_fp8 ? (oq + (size_t)n * (kRanks * kQ)) : nullptr;
        dsk::sparse_attn_p64(U(p.q), (size_t)attn::kHeads * kHead, (size_t)kRanks * kQ, p.pos + r0, n, tab, win, ckv, tk,
                             kmax, g.sink, p.woa_fp8 ? nullptr : U(p.o), st, std::max(win_lo, 0), oq, os);
      } else if (p.dp_attn32) {
        const int out_fmt = g.woa_4 ? 2 : (p.woa_fp8 ? 1 : 0);
        dsk::sparse_attn_dp32_p(U(p.q), p.pos + r0, n, tab, win, ckv, tk, kmax, g.sink, U(p.o), st, std::max(win_lo, 0),
                                out_fmt);
      } else {
        dsk::sparse_attn_dp_p(U(p.q), p.pos + r0, n, tab, win, ckv, tk, kmax, g.sink, U(p.o), st, std::max(win_lo, 0));
      }
    }
    ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
    for (const auto& sn : snaps) {
      const size_t off = (size_t)(sn.first - kSnapRows - base);
      CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
    }
    if (pr) prof_rec(p, Prefill::kPrWoa, st);
    if (n > 0) {
      if (g.woa_4) {
        const uint8_t* oq4 = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os4 = oq4 + (size_t)n * (kRanks * (kQ / 2));
        dsk::gemm_mxf4_woa_p(oq4, os4, n, g.woa_4, g.soa_4, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
      } else if (p.woa_fp8) {
        const uint8_t* oq = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os = oq + (size_t)n * (kRanks * kQ);
        dsk::gemm_woa_fp8_p(oq, os, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st,
                            g.wob_4 != nullptr);
      } else {
        dsk::gemm_woa_p(p.o, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
      }
      if (pr) prof_rec(p, Prefill::kPrWob, st);
      if (g.wob_4) {
        dsk::gemm_mxf4_k64_p(p.oq, p.os, n, g.wob_4, g.sob_4, kDim, kRanks * kOPart, p.sub, st);
      } else {
        const dsk::Fp8Seg wob_seg{g.wob_all, g.sob_all, p.sub, kDim};
        dsk::gemm_fp8_p(p.oq, p.os, n, &wob_seg, 1, kRanks * kOPart, st);
      }
      if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
      static const int pf_fp4_min_m = std::getenv("DSGB10_PF_FP4_MINM") ? std::atoi(std::getenv("DSGB10_PF_FP4_MINM")) : 1024;
      const bool fp4_down_ok =
          p.moe_at > 0 || dsk::moe_down_p24a_dmr_can(ch, M, Q, nullptr, true, p.moe_bf16rs);
      const bool fp4_ffn = p.moe_fp4 && fp4_down_ok && L < 20 && (!dsk::moe_prefill_fuses(M) || M >= pf_fp4_min_m);
      const bool fp8_ffn = !fp4_ffn && !dsk::moe_prefill_fuses(M) && L < 20;
      static const bool ag_split_a = [] {
        const char* e = std::getenv("DSGB10_PF_AG_SPLIT");
        return !e || std::atoi(e) != 0;
      }();
      const bool can_slice = !p.in_paired && ((fp4_ffn && g.sh_w1_4 && g.sh_w3_4 && g.sh_w2_4) || fp8_ffn) &&
                             p.dp_sh && ag_split_a && !ll && !(opt.wave_probe >> L & 1);
      const int ag_s = can_slice ? pf_ag_slices(Q) : 1;
      p.ag_slices = ag_s;
      if (ag_s > 1) {
        const int qs = Q / ag_s;
        for (int s = 0; s < ag_s; ++s) {
          const int off = s * qs;
          const int ns = std::max(0, std::min(qs, n - off));
          const size_t qoff = ((size_t)s * kRanks + rank) * qs;
          if (ns > 0) {
            dsk::HcBoundary b;
            b.sub = U(p.sub + (size_t)off * kDim);
            b.res = U(p.x + (size_t)off * kHcDim);
            b.post = p.a_post + (size_t)off * kHc;
            b.comb = p.a_comb + (size_t)off * kHc * kHc;
            b.pre = p.a_pre + (size_t)off * kHc;
            b.y = U(p.mid + (size_t)off * kHcDim);
            b.discard_sub = true;
            b.discard_res = (opt.wave_probe == 0);
            b.fn_parts = w.p_hcfn[1], b.scale = w.hc_scale[1], b.base = w.hc_base[1];
            b.norm_w = U(w.ffn_norm);
            b.x_out = U(p.y + (size_t)off * kDim);
            if (fp4_ffn) {
              b.xq4 = p.yq4 + qoff * (kDim / 2);
              b.xs4 = p.ys4 + qoff * (kDim / 32);
            } else {
              b.xq = p.yq + qoff * kDim;
              b.xs = p.ys + qoff * (kDim / 32);
            }
            b.pre_out = p.pm + (size_t)off * kHc;
            b.post_out = p.f_post + (size_t)off * kHc;
            b.comb_out = p.f_comb + (size_t)off * kHc * kHc;
            b.skip_x_out = false;
            dsk::hc_boundary_p(b, ns, st);
          }
          cs_after(p, st, s);
          const size_t dst_off = (size_t)s * kRanks * qs;
          const comm::AgSeg ag_sl[2] = {
              fp4_ffn ? comm::AgSeg{p.yq4 + qoff * (kDim / 2), p.yq4 + dst_off * (kDim / 2), (size_t)qs * (kDim / 2)}
                      : comm::AgSeg{p.yq + qoff * kDim, p.yq + dst_off * kDim, (size_t)qs * kDim},
              fp4_ffn ? comm::AgSeg{p.ys4 + qoff * (kDim / 32), p.ys4 + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}
                      : comm::AgSeg{p.ys + qoff * (kDim / 32), p.ys + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}};
          comm::allgather_multi(pf_ag_ch(ch), ag_sl, 2, p.cs, pf_rsb()[3]);
        }
      } else {
        boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb, fp4_ffn);
      }
    } else {
      static const int pf_fp4_min_m = std::getenv("DSGB10_PF_FP4_MINM") ? std::atoi(std::getenv("DSGB10_PF_FP4_MINM")) : 1024;
      const bool fp4_down_ok =
          p.moe_at > 0 || dsk::moe_down_p24a_dmr_can(ch, M, Q, nullptr, true, p.moe_bf16rs);
      const bool fp4_ffn = p.moe_fp4 && fp4_down_ok && L < 20 && (!dsk::moe_prefill_fuses(M) || M >= pf_fp4_min_m);
      const bool fp8_ffn = !fp4_ffn && !dsk::moe_prefill_fuses(M) && L < 20;
      static const bool ag_split_a = [] {
        const char* e = std::getenv("DSGB10_PF_AG_SPLIT");
        return !e || std::atoi(e) != 0;
      }();
      const bool can_slice = !p.in_paired && ((fp4_ffn && g.sh_w1_4 && g.sh_w3_4 && g.sh_w2_4) || fp8_ffn) &&
                             p.dp_sh && ag_split_a && !ll && !(opt.wave_probe >> L & 1);
      const int ag_s = can_slice ? pf_ag_slices(Q) : 1;
      p.ag_slices = ag_s;
      if (ag_s > 1) {
        const int qs = Q / ag_s;
        for (int s = 0; s < ag_s; ++s) {
          const size_t qoff = ((size_t)s * kRanks + rank) * qs;
          const size_t dst_off = (size_t)s * kRanks * qs;
          cs_after(p, st, s);
          const comm::AgSeg ag_sl[2] = {
              fp4_ffn ? comm::AgSeg{p.yq4 + qoff * (kDim / 2), p.yq4 + dst_off * (kDim / 2), (size_t)qs * (kDim / 2)}
                      : comm::AgSeg{p.yq + qoff * kDim, p.yq + dst_off * kDim, (size_t)qs * kDim},
              fp4_ffn ? comm::AgSeg{p.ys4 + qoff * (kDim / 32), p.ys4 + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}
                      : comm::AgSeg{p.ys + qoff * (kDim / 32), p.ys + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}};
          comm::allgather_multi(pf_ag_ch(ch), ag_sl, 2, p.cs, pf_rsb()[3]);
        }
      }
      if (pr) {
        prof_rec(p, Prefill::kPrWob, st);
        prof_rec(p, Prefill::kPrAttnBnd, st);
      }
    }
    if (pr) {
      prof_rec(p, Prefill::kPrRouter, st);
      prof_acc(p, Prefill::kPrWqa, Prefill::kPrRouter, st);
    }
    return;
  }
  const comm::AgSeg ag[4] = {{p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2},
                             {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
                             {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4},
                             {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4}};
  comm::allgather_multi(pf_ag_ch(ch), ag, 2 + ncomp, st);
  if (pr) prof_rec(p, Prefill::kPrQproj, st);
  // queries + kv
  ring_copy(L, base, a, base, true);
  attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, st);
  if (ncomp) {
    const KvSrc& k = kvs[kv_slot(L)];
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                          k.compressed(), k.keys(), nullptr, 0, st);
  }
  if (pr) prof_rec(p, Prefill::kPrKv, st);
  // queries: q_norm, act_quant, wq_b; the index layers' top-k
  static const bool rep_fp4 = getenv("DSGB10_PF_REPLAY_FP4") && atoi(getenv("DSGB10_PF_REPLAY_FP4")) != 0;
  const bool use_rep_fp4 = !ll && rep_fp4 && p.dense_fp4 && L >= 20 && L < kLayers - 1 && w.wqb_4 && w.wob_4;
  if (use_rep_fp4) {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    if (idx_src(L)) {
      dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
      if (pr) prof_rec(p, Prefill::kPrIdx, st);
      index_p(L, a, M);
    } else if (pr) {
      prof_rec(p, Prefill::kPrIdx, st);
    }
    dsk::quant_mxf4_perm_p(p.qr, M, kQLora, p.qq, p.qs, st);
    dsk::gemm_mxf4_k64_p(p.qq, p.qs, M, w.wqb_4, w.sqb_4, kQ, kQLora, p.q, st);
  } else {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
    if (ll) loop::lora_add_bf16(p.q, p.qr, ll->wq_b, loop_st.lora_mid, M, st);
    if (pr) prof_rec(p, Prefill::kPrIdx, st);
    if (idx_src(L)) index_p(L, a, M);
  }
  if (pr) prof_rec(p, Prefill::kPrAttn, st);
  // attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
  dsk::sparse_attn_p(U(p.q), p.pos, M, tab, win, ckv, tk, kmax, w.sink, U(p.o), st, std::max(win_lo, 0));
  // the window's last 256 positions back into the ring; snapshots of it inside the chunk
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
  }
  if (pr) prof_rec(p, Prefill::kPrWoa, st);
  if (ll) {
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, loop_st.z_woa, nullptr, nullptr, st);
    loop::grouped_woa_lora_add(loop_st.z_woa, p.o, ll->wo_a, loop_st.lora_mid, M, st);
    dsk::act_quant(loop_st.z_woa, M, kOPart, p.oq, p.os, st);
    const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
    dsk::gemm_fp8_p(p.oq, p.os, M, &wob_seg, 1, kOPart, st);
    loop::lora_add_bf16(p.part, loop_st.z_woa, ll->wo_b, loop_st.lora_mid, M, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (n > 0) boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  } else if (use_rep_fp4) {
    // Wave 8B: fused FP8 wo_a (FP4 epilogue) + 1x MXFP4 wo_b (already in VRAM) + BF16 reduce-scatter.
    // Reuses p.part as temporary o8q/o8s scratch (M*8448 <= 4*Q*10240 bytes, 0 extra VRAM).
    uint8_t* o8q = reinterpret_cast<uint8_t*>(p.part);
    uint8_t* o8s = o8q + (size_t)M * kQ;
    dsk::act_quant(p.o, M, kQ, o8q, o8s, st);
    dsk::gemm_woa_fp8_p(o8q, o8s, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st, true);
    if (pr) prof_rec(p, Prefill::kPrWob, st);
    dsk::gemm_mxf4_k64_p(p.oq, p.os, M, w.wob_4, w.sob_4, kDim, kOPart, p.part, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
    if (n > 0) boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  } else if (([&]{ static const bool on = !std::getenv("DSGB10_PF_WOB_RS") || std::atoi(std::getenv("DSGB10_PF_WOB_RS")) != 0; return on; })() && M <= 512) {
    // Wave 3A + v22: for small M <= 512 (CED replay, short turns & packed batches), run 1x local wo_b(M) (10.5 MB)
    // + rank-order BF16 reduce-scatter instead of 4x gathered wo_b(n) (41.9 MB) + sum4_bf16_p. Bit-identical!
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    if (pr) prof_rec(p, Prefill::kPrWob, st);
    const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
    dsk::gemm_fp8_p(p.oq, p.os, M, &wob_seg, 1, kOPart, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
    if (n > 0) boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  } else {
    // output projections: wo_a on every row (this rank's heads); then wo_b on this rank's rows with every
    // rank's slice of it, whose inputs (every rank's wo_a outputs for these rows) an all-to-all brings on
    // the comm stream while this rank's own slice computes.
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    if (pr) prof_rec(p, Prefill::kPrWob, st);
    cs_after(p, st, 0);
    const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                                {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
    comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
    auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
      const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                            p.part + (size_t)k * Q * kDim, kDim};
      dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
    };
    if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
    rs_join(p, st);
    if (n > 0) {
      for (int k = 0; k < kRanks; ++k)
        if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
      dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
      if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    } else if (pr) {
      prof_rec(p, Prefill::kPrAttnBnd, st);
    }
  }
  if (pr) {
    prof_rec(p, Prefill::kPrRouter, st);
    prof_acc(p, Prefill::kPrWqa, Prefill::kPrRouter, st);
  }
}

// ---- FFN ---------------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and f_post / f_comb their mixes.
// DSGB10_PF_RSB=CB[,RB[,AB]] (unset: kCombRsBlocks, kRsBlocks, kRsBlocks)
static const int* pf_rsb() {
  static int b[4] = {0, kCombRsBlocks, kRsBlocks, kRsBlocks};
  if (!b[0]) {
    if (const char* e = std::getenv("DSGB10_PF_RSB")) {
      std::sscanf(e, "%d,%d,%d", &b[1], &b[2], &b[3]);
      for (int i = 1; i < 4; ++i) b[i] = b[i] < 1 ? 1 : b[i] > 48 ? 48 : b[i];
      std::fprintf(stderr, "pf: combine-rs blocks %d, reduce-scatter blocks %d, all-to-all blocks %d\n", b[1], b[2], b[3]);
    }
    b[0] = 1;
  }
  return b;
}


// Paired 2-chunk FFN front: router + early allgather(yq/yq4, ys/ys4) + allgather(ridx, rwts) overlapped with dp_sh -> p.sh_sub.
void Model::Impl::ffn_front_paired_p(int L, int M, bool defer_join) {
  NVTX_RANGE("ffn_front L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const comm::AgSeg ag[4] = {
      p.moe_fp4 ? comm::AgSeg{p.yq4 + (size_t)r0 * (kDim / 2), p.yq4, (size_t)Q * (kDim / 2)}
                : comm::AgSeg{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
      p.moe_fp4 ? comm::AgSeg{p.ys4 + (size_t)r0 * (kDim / 32), p.ys4, (size_t)Q * (kDim / 32)}
                : comm::AgSeg{p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)},
      {p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
      {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4},
  };
  cs_after(p, st, 2);
  comm::allgather_multi(pf_ag_ch(ch), ag, 2, p.cs, pf_rsb()[3]);
  if (n > 0) {
    dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
    const float* gb = w.gate_bias_non_bos ? w.gate_bias_non_bos : w.gate_bias;
    dsk::router_topk(p.gl, gb, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                     kRouteScale, st);
    if (w.gate_bias_non_bos && p.a_cur + r0 == 0)
      dsk::router_topk(p.gl, w.gate_bias, 1, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                       kRouteScale, st);
    const float* gb_vl = w.gate_bias_vl_non_bos ? w.gate_bias_vl_non_bos : w.gate_bias_vl;
    if (!img_span.empty() && gb_vl)  // vision: image-span rows route with the VL bias (model.py Gate)
      img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
        dsk::router_topk(p.gl + (size_t)i0 * kExperts, gb_vl, i1 - i0, kExperts,
                         p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
      });
  }
  cs_after(p, st, 3);
  comm::allgather_multi(pf_ag_ch(ch), ag + 2, 2, p.cs, pf_rsb()[3]);
  if (n > 0) {
    if (p.moe_fp4 && g.sh_w1_4 && g.sh_w3_4 && g.sh_w2_4) {
      dsk::gemm_mxf4_swiglu_p(p.yq4 + (size_t)r0 * (kDim / 2), p.ys4 + (size_t)r0 * (kDim / 32), n,
                              g.sh_w1_4, g.sh_s1_4, g.sh_w3_4, g.sh_s3_4, kRanks * kInterPart, kDim,
                              p.shq_dp, p.shs_dp, st);
      dsk::gemm_mxf4_k64_p(p.shq_dp, p.shs_dp, n, g.sh_w2_4, g.sh_s2_4, kDim, kRanks * kInterPart, p.sh_sub, st);
    } else {
      dsk::gemm_fp8_swiglu_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, g.sh_w1, g.sh_s1, g.sh_w3,
                             g.sh_s3, kRanks * kInterPart, kDim, p.shq_dp, p.shs_dp, st);
      const dsk::Fp8Seg sh2{g.sh_w2, g.sh_s2, p.sh_sub, kDim};
      dsk::gemm_fp8_p(p.shq_dp, p.shs_dp, n, &sh2, 1, kRanks * kInterPart, st);
    }
  }
  if (!defer_join) rs_join(p, st);
}

void Model::Impl::ffn_p(int L, int M, const int* bos_rows, int n_bos) {
  NVTX_RANGE("ffn L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const bool pr = p.prof && L < 20;
  static const int pf_fp4_min_m = std::getenv("DSGB10_PF_FP4_MINM") ? std::atoi(std::getenv("DSGB10_PF_FP4_MINM")) : 1024;
  const bool fp4_down_ok =
      p.moe_at > 0 || dsk::moe_down_p24a_dmr_can(ch, M, Q, nullptr, true, p.moe_bf16rs);
  const bool moe_fp4 = p.moe_fp4 && fp4_down_ok && L < 20 && (!dsk::moe_prefill_fuses(M) || M >= pf_fp4_min_m);
  const bool fuses = dsk::moe_prefill_fuses(M) && !moe_fp4;
  const bool dp_sh = p.dp_sh && L < 20 && !fuses;
  const PLayer& g = p.pl[L];
  const bool had_fp4 = moe_fp4 && p.dp_attn && L < 20;
  static const bool ag_split = [] {
    const char* e = std::getenv("DSGB10_PF_AG_SPLIT");
    return !e || std::atoi(e) != 0;
  }();
  // Wave 2A: When had_fp4 && dp_sh, p.yq4 + p.ys4 (97.6% of agF = 5.57 MiB) are ALREADY computed by bndA!
  // Start their all-gather on p.cs immediately BEFORE router GEMM + router_topk so agF overlaps with BOTH
  // router (~0.50 ms) AND dp_sh (~1.10 ms), then append the 96 KiB {ridx, rwts} all-gather after router.
  static const bool rep_moe_env = !std::getenv("DSGB10_PF_REP_MOE_OPT") || std::atoi(std::getenv("DSGB10_PF_REP_MOE_OPT")) != 0;
  const bool rep_moe_opt = rep_moe_env && fuses && !moe_fp4 && M <= 256;
  const int ag_s = p.ag_slices;
  p.ag_slices = 1;
  const bool early_ag = (ag_s == 1) && (((dp_sh && (had_fp4 || (!moe_fp4 && p.dp_attn && L < 20))) || (!dp_sh && rep_moe_opt)) && ag_split);
  const comm::AgSeg ag[4] = {
      moe_fp4 ? comm::AgSeg{p.yq4 + (size_t)r0 * (kDim / 2), p.yq4, (size_t)Q * (kDim / 2)}
              : comm::AgSeg{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
      moe_fp4 ? comm::AgSeg{p.ys4 + (size_t)r0 * (kDim / 32), p.ys4, (size_t)Q * (kDim / 32)}
              : comm::AgSeg{p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)},
      {p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
      {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
  if (pr) prof_rec(p, Prefill::kPrRouter, st);
  if (early_ag) {
    cs_after(p, st, 0);
    comm::allgather_multi(pf_ag_ch(ch), ag, 2, p.cs, pf_rsb()[3]);
  }
  if (n > 0) {
    dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
    const float* gb = w.gate_bias_non_bos ? w.gate_bias_non_bos : w.gate_bias;
    const float* gb_vl = w.gate_bias_vl_non_bos ? w.gate_bias_vl_non_bos : w.gate_bias_vl;
    dsk::router_topk(p.gl, gb, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                     kRouteScale, st);
    if (w.gate_bias_non_bos) {
      if (n_bos >= 0) {
        for (int b = 0; b < n_bos; ++b) {
          const int br = bos_rows[b];
          if (br >= r0 && br < r0 + n) {
            const int i = br - r0;
            dsk::router_topk(p.gl + (size_t)i * kExperts, w.gate_bias, 1, kExperts,
                             p.ridx + (size_t)br * kTopK, p.rwts + (size_t)br * kTopK, kRouteScale, st);
          }
        }
      } else if (p.a_cur + r0 == 0) {
        dsk::router_topk(p.gl, w.gate_bias, 1, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                         kRouteScale, st);
      }
    }
    if (!img_span.empty() && gb_vl)  // vision: image-span rows route with the VL bias (model.py Gate)
      img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
        dsk::router_topk(p.gl + (size_t)i0 * kExperts, gb_vl, i1 - i0, kExperts,
                         p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
      });
  }
  if (pr) prof_rec(p, Prefill::kPrAgFfn, st);
  if (moe_fp4 && !had_fp4 && n > 0)
    dsk::quant_mxf4_perm_p(p.y, n, kDim, p.yq4 + (size_t)r0 * (kDim / 2), p.ys4 + (size_t)r0 * (kDim / 32), st);
  if (dp_sh) {
    // Overlap replicated shared expert on own n rows with the FFN input all-gather on comm stream
    if (ag_s > 1) {
      cs_after(p, st, ag_s);
      comm::allgather_multi(pf_ag_ch(ch), ag + 2, 2, p.cs, pf_rsb()[3]);
    } else if (early_ag) {
      cs_after(p, st, 1);
      comm::allgather_multi(pf_ag_ch(ch), ag + 2, 2, p.cs, pf_rsb()[3]);
    } else {
      cs_after(p, st, 0);
      comm::allgather_multi(pf_ag_ch(ch), ag, 4, p.cs, pf_rsb()[3]);
    }
    if (n > 0) {
      if (g.sh_w1_4 && g.sh_w3_4 && g.sh_w2_4 && moe_fp4) {
        if (ag_s > 1) {
          const int qs = Q / ag_s;
          for (int s = 0; s < ag_s; ++s) {
            const int off = s * qs;
            const int ns = std::max(0, std::min(qs, n - off));
            if (ns <= 0) continue;
            const size_t qoff = ((size_t)s * kRanks + rank) * qs;
            dsk::gemm_mxf4_swiglu_p(p.yq4 + qoff * (kDim / 2), p.ys4 + qoff * (kDim / 32), ns,
                                    g.sh_w1_4, g.sh_s1_4, g.sh_w3_4, g.sh_s3_4, kRanks * kInterPart, kDim,
                                    p.shq_dp + (size_t)off * (kRanks * kInterPart / 2),
                                    p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), st);
            dsk::gemm_mxf4_k64_p(p.shq_dp + (size_t)off * (kRanks * kInterPart / 2),
                                 p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), ns,
                                 g.sh_w2_4, g.sh_s2_4, kDim, kRanks * kInterPart,
                                 p.sh_sub + (size_t)off * kDim, st);
          }
        } else {
          dsk::gemm_mxf4_swiglu_p(p.yq4 + (size_t)r0 * (kDim / 2), p.ys4 + (size_t)r0 * (kDim / 32), n,
                                  g.sh_w1_4, g.sh_s1_4, g.sh_w3_4, g.sh_s3_4, kRanks * kInterPart, kDim,
                                  p.shq_dp, p.shs_dp, st);
          dsk::gemm_mxf4_k64_p(p.shq_dp, p.shs_dp, n, g.sh_w2_4, g.sh_s2_4, kDim, kRanks * kInterPart, p.sh_sub, st);
        }
      } else if (ag_s > 1) {
        const int qs = Q / ag_s;
        for (int s = 0; s < ag_s; ++s) {
          const int off = s * qs;
          const int ns = std::max(0, std::min(qs, n - off));
          if (ns <= 0) continue;
          const size_t qoff = ((size_t)s * kRanks + rank) * qs;
          dsk::gemm_fp8_swiglu_p(p.yq + qoff * kDim, p.ys + qoff * (kDim / 32), ns, g.sh_w1, g.sh_s1, g.sh_w3,
                                 g.sh_s3, kRanks * kInterPart, kDim,
                                 p.shq_dp + (size_t)off * (kRanks * kInterPart),
                                 p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), st);
          const dsk::Fp8Seg sh2{g.sh_w2, g.sh_s2, p.sh_sub + (size_t)off * kDim, kDim};
          dsk::gemm_fp8_p(p.shq_dp + (size_t)off * (kRanks * kInterPart),
                          p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), ns, &sh2, 1, kRanks * kInterPart, st);
        }
      } else {
        dsk::gemm_fp8_swiglu_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, g.sh_w1, g.sh_s1, g.sh_w3,
                               g.sh_s3, kRanks * kInterPart, kDim, p.shq_dp, p.shs_dp, st);
        const dsk::Fp8Seg sh2{g.sh_w2, g.sh_s2, p.sh_sub, kDim};
        dsk::gemm_fp8_p(p.shq_dp, p.shs_dp, n, &sh2, 1, kRanks * kInterPart, st);
      }
    }
    rs_join(p, st);
  } else if (early_ag) {
    cs_after(p, st, 1);
    comm::allgather_multi(pf_ag_ch(ch), ag + 2, 2, p.cs, pf_rsb()[3]);
    rs_join(p, st);
  } else {
    comm::allgather_multi(pf_ag_ch(ch), ag, 4, st);
  }
#ifdef DSGB10_NVTX
  if (route_dump_dir() && rank == 0) dump_routes(p, L, M, st);
#endif
  if (pr) prof_rec(p, Prefill::kPrMoeUp, st);
  const loop::LayerLoRA* ll = active_loop_lora(L);
  if (ll) {
    bf16* shout = dsk::moe_prefill_shout(p.moe_ws, M, kExperts);
    loop_shared_expert(L, M, p.y, p.yq, p.ys, shout, *ll, true, Q, r0, n);
  }
  dsk::MoePCfg mc;
  mc.phases = (dp_sh || ll) ? (1 | 4) : (1 | 2 | 4);
  mc.fp4_act = moe_fp4;
  const bool dmr_bf16 = moe_fp4 && p.moe_bf16rs;
  const bool use_dmr = !fuses && p.moe_at == 0 &&
                       dsk::moe_down_p24a_dmr_can(ch, M, Q, &mc.hq_perm, moe_fp4, dmr_bf16);
  if (rep_moe_opt) {
    mc.tile_rows = M <= 160 ? 16 : 32;
    if (!dp_sh && !ll) mc.side = p.cs;  // overlap shared expert with k_moe_bucket + up wave-tail on idle p.cs
  }
  dsk::moe_prefill_sliced(moe_fp4 ? p.yq4 : p.yq, moe_fp4 ? p.ys4 : p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws,
                          p.ymoe, st, mc, ag_s, Q);
  mc.side = nullptr;
  if (pr) prof_rec(p, Prefill::kPrMoeDownRs, st);
  static const int fstrips = [] {
    const char* e = getenv("DSGB10_PF_FUSE_STRIPS");
    int v = e ? atoi(e) : 0;
    return (v == 1 || v == 2 || v == 4) ? v : 0;
  }();
  const bool use_fuse_bf16rs = fuses && p.moe_bf16rs && fstrips > 0;
  if (!fuses && p.moe_at > 0) {
    static const bool at_auto = !std::getenv("DSGB10_PF_MOE_AT_AUTO") || std::atoi(std::getenv("DSGB10_PF_MOE_AT_AUTO")) != 0;
    const int ng = (at_auto && moe_fp4 && p.moe_at == 10 && p.moe_at_bf16 && M > 4096) ? 20 : p.moe_at;
    const int scols = kDim / ng;
    const size_t strip_bytes = (size_t)4 * Q * scols * (p.moe_at_bf16 ? 2 : 4);
    for (int c = 0; c < ng; ++c) {
      if (c >= 2) CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_rs_done[c & 1], 0));
      void* sbuf = p.ymoe_strip[c & 1];
      static const bool zero_on_consume = [] {
        const char* e = std::getenv("DSGB10_PF_ZERO_ON_CONSUME");
        return e && std::atoi(e) != 0;
      }();
      if (!zero_on_consume) CUDA_CHECK(cudaMemsetAsync(sbuf, 0, strip_bytes, st));
      dsk::moe_prefill_down_at(p.moe_ws, M, kExperts, w.moe, sbuf, p.moe_at_bf16, c * scols, scols, st, moe_fp4);
      cs_after(p, st, c);
      dsk::moe_strip_rs(ch, p.moe_ws, sbuf, p.moe_at_bf16, !dp_sh, dp_sh ? p.sh_sub : nullptr, M, kExperts, Q,
                        c * scols, scols, p.sub, kDim, p.moe_bf16rs, p.cs, pf_rsb()[1]);
      CUDA_CHECK(cudaEventRecord(p.ev_rs_done[c & 1], p.cs));
    }
  } else if (use_dmr) {
    if (!dsk::moe_down_p24a_dmr(ch, p.moe_ws, M, kExperts, Q, w.moe, p.sub, kDim,
                                dp_sh ? p.sh_sub : nullptr, st, p.cs, pf_rsb()[1], mc.hq_perm,
                                moe_fp4, dmr_bf16))
      die("ffn_p: moe_down_p24a_dmr unexpectedly declined");
  } else if (use_fuse_bf16rs) {
    // Wave 8B: small-M fused MoE (incremental turns + CED replay) in fstrips + BF16-wire RS straight to p.sub
    const int scols = kDim / fstrips;
    for (int c = 0; c < fstrips; ++c) {
      mc.phases = 8 | 16, mc.col0 = c * scols, mc.cols = scols;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
      cs_after(p, st, c);
      comm::reduce_scatter_rows_f32_bf16(ch, p.ymoe + mc.col0, kDim, p.sub + mc.col0, kDim, Q, scols, p.cs, pf_rsb()[2]);
    }
  } else {
    const int ng = (rep_moe_opt && fuses) ? 2 : kColGroups;
    const int scols = kDim / ng;
    for (int c = 0; c < ng; ++c) {
      mc.phases = fuses ? 8 | 16 : 8, mc.col0 = c * scols, mc.cols = scols;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
      cs_after(p, st, c);
      if (fuses)
        comm::reduce_scatter_rows_f32(ch, p.ymoe + mc.col0, kDim, p.ysum + mc.col0, kDim, Q, scols, p.cs,
                                      pf_rsb()[2]);
      else
        dsk::moe_combine_rs(ch, p.moe_ws, M, kExperts, Q, mc.col0, scols, p.sub, kDim, p.cs, pf_rsb()[1],
                            dp_sh ? p.sh_sub : nullptr, p.moe_bf16rs);
    }
  }
  rs_join(p, st);
  if (pr) prof_rec(p, Prefill::kPrFfnBnd, st);
  if (n > 0) {
    if (fuses && !use_fuse_bf16rs) ops::f32_to_bf16(p.ysum, p.sub, n * kDim, st);
    // the boundary: x and the next layer's attention input, unless Engram changes x first; after the last
    // layer only the head's collapse
    const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;
    boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,
               p.a_comb);
  }
  if (pr) {
    prof_rec(p, Prefill::kPrCount, st);
    prof_acc(p, Prefill::kPrRouter, Prefill::kPrCount, st);
  }
}

// Wave 3A: Layer 39 (final layer) M=1 last-row fast path (0-bit exact!).
// All M rows update Layer 39 KV ring & snapshots via wkv + kv_write (exact future decode KV state),
// while attention, wo_a/wo_b, bndA, router, MoE (6 experts via dsk::moe instead of 150-330!), and bndF
// execute ONLY on row M - 1, writing the exact final collapsed row into p.yraw[local_i] on owner.
void Model::Impl::last_layer_m1_p(int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  constexpr int L = kLayers - 1;
  static_assert(!kv_src(L) && !idx_src(L), "last layer has no compressor or indexer");
  NVTX_RANGE("last_layer_m1 L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int last_r = M - 1, owner = last_r / Q, local_i = last_r - owner * Q;

  // 1) All M rows of wkv + 1 row (last_r) of wqa -> 1 fused all-gather
  if (n > 0) {
    const dsk::Fp8Seg kv_seg{g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, &kv_seg, 1, kDim, st);
  }
  if (rank == owner) {
    const dsk::Fp8Seg qa_seg{g.wqa, g.sqa, p.qa + (size_t)rank * kQLora, kQLora};
    dsk::gemm_fp8_p(p.yq + (size_t)last_r * kDim, p.ys + (size_t)last_r * (kDim / 32), 1, &qa_seg, 1, kDim, st);
  }
  const comm::AgSeg ag_kv[2] = {
      {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
      {p.qa + (size_t)rank * kQLora, p.qa, (size_t)kQLora * 2}};
  comm::allgather_multi(pf_ag_ch(ch), ag_kv, 2, st);

  // 2) Full-M Layer 39 KV ring & snapshot update (bit-identical to attention_p)
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = rope_yarn;
  const attn::Window win{p.lin_kv, p.lin_sc, -1, base};
  ring_copy(L, base, a, base, true);
  attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, st);
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
  }

  // 3) 1-row attention + wo_a + wo_b (TP=4) + rank-order BF16 all-reduce
  const bf16* qa_last = p.qa + (size_t)owner * kQLora;
  attn::q_norm(U(qa_last), U(w.q_norm), U(p.qr), 1, st);
  dsk::act_quant(p.qr, 1, kQLora, p.qq, p.qs, st);
  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
  dsk::gemm_fp8_p(p.qq, p.qs, 1, &qseg, 1, kQLora, st);
  const int* tk_last = p.topk[idx_slot(index_source(L))] + (size_t)last_r * kIdxTopk;
  const attn::Compressed ckv = kvs[kv_slot(kv_source(L))].compressed();
  dsk::sparse_attn_p(U(p.q), p.pos + last_r, 1, tab, win, ckv, tk_last, kIdxTopk, w.sink, U(p.o), st,
                     std::max(win_lo, 0));
  dsk::gemm_woa_p(p.o, 1, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
  const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
  dsk::gemm_fp8_p(p.oq, p.os, 1, &wob_seg, 1, kOPart, st);
  comm::allreduce_bf16(ch, p.part, p.sub, kDim, st);

  // 4) 1-row bndA + router on owner -> all-gather (5.4 KB) to all 4 ranks
  if (rank == owner) {
    dsk::HcBoundary b;
    b.sub = U(p.sub);
    b.res = U(p.x + (size_t)local_i * kHcDim);
    b.post = p.a_post + (size_t)local_i * kHc;
    b.comb = p.a_comb + (size_t)local_i * kHc * kHc;
    b.pre = p.a_pre + (size_t)local_i * kHc;
    b.y = U(p.mid);
    b.fn_parts = w.p_hcfn[1], b.scale = w.hc_scale[1], b.base = w.hc_base[1];
    b.norm_w = U(w.ffn_norm);
    b.x_out = U(p.y);
    b.xq = p.yq + (size_t)rank * kDim;
    b.xs = p.ys + (size_t)rank * (kDim / 32);
    b.pre_out = p.pm, b.post_out = p.f_post, b.comb_out = p.f_comb;
    dsk::hc_boundary_p(b, 1, st);

    dsk::gemm_bf16_p(p.y, 1, w.gate, kExperts, kDim, p.gl, st);
    const int pos_last = a + last_r;
    const float* gb = (w.gate_bias_non_bos && pos_last > 0) ? w.gate_bias_non_bos : w.gate_bias;
    const float* gb_vl = w.gate_bias_vl_non_bos ? w.gate_bias_vl_non_bos : w.gate_bias_vl;
    const float* gbias = gb;
    if (!img_span.empty() && gb_vl) {
      for (const auto& spn : img_span)
        if (pos_last >= spn.first && pos_last < spn.second) { gbias = gb_vl; break; }
    }
    dsk::router_topk(p.gl, gbias, 1, kExperts, p.ridx + (size_t)rank * (2 * kTopK),
                     p.rwts + (size_t)rank * (2 * kTopK), kRouteScale, st);
  }
  const comm::AgSeg ag_ffn[4] = {
      {p.yq + (size_t)rank * kDim, p.yq, (size_t)kDim},
      {p.ys + (size_t)rank * (kDim / 32), p.ys, (size_t)(kDim / 32)},
      {p.ridx + (size_t)rank * (2 * kTopK), p.ridx, (size_t)(2 * kTopK) * 4},
      {p.rwts + (size_t)rank * (2 * kTopK), p.rwts, (size_t)(2 * kTopK) * 4}};
  comm::allgather_multi(pf_ag_ch(ch), ag_ffn, 4, st);

  // 5) 1-row exact MoE (6 experts + FP8 shared expert via dsk::moe: 0.15 ms, 0-bit diff!) + FP32 all-reduce + final bndF
  dsk::MoeWeights mw = w.moe;
  mw.sh_w1_4 = mw.sh_w3_4 = mw.sh_w2_4 = nullptr;
  dsk::MoeCfg dcfg{};
  dcfg.down = 2;
  dsk::moe(p.yq + (size_t)owner * kDim, p.ys + (size_t)owner * (kDim / 32), 1,
           p.ridx + (size_t)owner * (2 * kTopK), p.rwts + (size_t)owner * (2 * kTopK),
           mw, moe_ws, p.ymoe, dcfg, st);
  comm::allreduce_f32(ch, p.ymoe, p.ysum, kDim, st);
  if (rank == owner) {
    ops::f32_to_bf16(p.ysum, p.sub, kDim, st);
    dsk::HcBoundary bf;
    bf.sub = U(p.sub);
    bf.res = U(p.mid);
    bf.post = p.f_post;
    bf.comb = p.f_comb;
    bf.pre = p.pm;
    bf.y = nullptr;
    bf.x_out = U(p.yraw + (size_t)local_i * kDim);
    dsk::hc_boundary_p(bf, 1, st);
  }
}

// ---- CED -------------------------------------------------------------------------------------------

// Rows [i, i + cnt) of this rank's rows to (or from) consecutive records starting at rec.
static void ced_copy(Prefill& p, uint8_t* rec, int i, int cnt, bool to_rec, cudaStream_t st) {
  const struct {
    uint8_t* buf;
    size_t off, row;
  } f[7] = {{reinterpret_cast<uint8_t*>(p.x + (size_t)i * kHcDim), kCedX, (size_t)kHcDim * 2},
            {reinterpret_cast<uint8_t*>(p.y + (size_t)i * kDim), kCedY, (size_t)kDim * 2},
            {p.yq + (size_t)(p.r0 + i) * kDim, kCedYq, (size_t)kDim},
            {p.ys + (size_t)(p.r0 + i) * (kDim / 32), kCedYs, (size_t)kDim / 32},
            {reinterpret_cast<uint8_t*>(p.a_pre + (size_t)i * kHc), kCedPre, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_post + (size_t)i * kHc), kCedPost, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_comb + (size_t)i * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
  for (const auto& e : f) {
    if (to_rec)
      CUDA_CHECK(cudaMemcpy2DAsync(rec + e.off, kCedRow, e.buf, e.row, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    else
      CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
  }
}

// Layer 20's compressor for every row of an encoder chunk: on entry y holds this rank's rows' layer-20
// input (the boundary after layer 19), as the exact path's layer 20 has it.
void Model::Impl::ced_project(int M) {
  NVTX_RANGE("ced_project");
  Prefill& p = *pf;
  constexpr int L = 20;
  const LayerW& w = lw[L];
  if (p.n > 0) {
    dsk::gemm_bf16_p(p.y, p.n, p.pl[L].ckv, kHead, kDim, p.ckvf + (size_t)p.r0 * kHead, st);
    ops::round_bf16(p.ckvf + (size_t)p.r0 * kHead, (size_t)p.n * kHead, st);  // ratio 1: model.py projects in bf16
  }
  const comm::AgSeg ag{p.ckvf + (size_t)p.r0 * kHead, p.ckvf, (size_t)p.rq * kHead * 4};
  comm::allgather_multi(pf_ag_ch(ch), &ag, 1, st);
  const KvSrc& k = kvs[kv_slot(L)];
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                        k.compressed(), k.keys(), nullptr, 0, st);
}

// After an encoder chunk [a, a + M): the layer-20 input of its last kReplay positions (this rank's rows
// of them) into their slots.
void Model::Impl::ced_keep(int a, int M) {
  NVTX_RANGE("ced_keep");
  Prefill& p = *pf;
  const int lo = std::max(a, a + M - kReplay);
  for (int q = lo; q < a + M; ++q) p.ced_pos[q % kReplay] = q, p.ced_src[q % kReplay] = (q - a) / p.rq;
  for (int i = std::max(0, lo - a - p.r0); i < p.n;) {
    const int slot = (a + p.r0 + i) % kReplay, cnt = std::min(p.n - i, kReplay - slot);
    ced_copy(p, p.ced_rows + (size_t)slot * kCedRow, i, cnt, true, st);
    i += cnt;
  }
}

// The decoder replay: layers 20-39 over [P - 128, P) as a chunk of 128 rows (this rank's 32 from the
// records of the ranks that ran them), the window truncated at P - 128, the decoder rings rewritten.
void Model::Impl::ced_replay(int P, const std::vector<std::pair<int, uint8_t*>>& snaps) {
  NVTX_RANGE("replay P=%d", P);
  Prefill& p = *pf;
  const int s = P - kReplay, M = kReplay;
#ifdef DSGB10_NVTX
  g_dump_a = s;
#endif
  for (int q = s; q < P; ++q)
    if (p.ced_pos[q % kReplay] != q) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
  p.rq = q_rows_small(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  p.a_cur = s;
  static const bool ced_a2a = !std::getenv("DSGB10_PF_CED_A2A") || std::atoi(std::getenv("DSGB10_PF_CED_A2A")) != 0;
  if (ced_a2a) {
    // Wave 3A: compact 32-row/rank all-to-all (3x less RoCE ring traffic than 128-row all-gather; bit-identical!)
    constexpr int kQRep = kReplay / kRanks;
    uint8_t* send_buf = p.ced_gath;
    uint8_t* recv_buf = p.ced_gath + (size_t)kReplay * kCedRow;
    for (int d = 0; d < kRanks; ++d) {
      for (int j = 0; j < kQRep;) {
        const int slot = (s + d * kQRep + j) % kReplay;
        if (p.ced_src[slot] != rank) { ++j; continue; }
        int cnt = 1;
        while (j + cnt < kQRep && slot + cnt < kReplay && p.ced_src[slot + cnt] == rank) ++cnt;
        CUDA_CHECK(cudaMemcpyAsync(send_buf + ((size_t)d * kQRep + j) * kCedRow,
                                   p.ced_rows + (size_t)slot * kCedRow,
                                   (size_t)cnt * kCedRow, cudaMemcpyDeviceToDevice, st));
        j += cnt;
      }
    }
    const comm::A2aSeg seg{send_buf, kCedRow, recv_buf, kCedRow, kCedRow};
    comm::alltoall_rows(ch, &seg, 1, kQRep, st, kRsBlocks);
    for (int j = 0; j < p.n;) {
      const int slot = (s + p.r0 + j) % kReplay, src = p.ced_src[slot];
      int cnt = 1;
      while (j + cnt < p.n && p.ced_src[(s + p.r0 + j + cnt) % kReplay] == src) ++cnt;
      ced_copy(p, recv_buf + ((size_t)src * kQRep + j) * kCedRow, j, cnt, false, st);
      j += cnt;
    }
  } else {
    comm::allgather(pf_ag_ch(ch), p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
    for (int i = 0; i < p.n;) {  // runs of consecutive slots from one rank
      const int slot = (s + p.r0 + i) % kReplay, src = p.ced_src[slot];
      int cnt = 1;
      while (i + cnt < p.n && slot + cnt < kReplay && p.ced_src[slot + cnt] == src) ++cnt;
      ced_copy(p, p.ced_gath + ((size_t)src * kReplay + slot) * kCedRow, i, cnt, false, st);
      i += cnt;
    }
  }
  ops::iota(p.pos, s, M, st);
  if (loop_depth >= 2 && loop_st.loaded) {
    const std::vector<std::pair<int, uint8_t*>> no_snaps;
    loop_pass = 0;
    for (int L = 20; L < loop_st.core_start; ++L) {
      attention_p(L, s, M, snaps, s);
      ffn_p(L, M);
    }
    if (p.n > 0) {
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_x, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_pm, p.pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
    }
    for (int pass = 0; pass < loop_depth; ++pass) {
      loop_pass = pass;
      if (pass > 0 && p.n > 0) {
        if (pass == loop_depth - 1 && loop_st.cd_omega != 0.f)
          CUDA_CHECK(cudaMemcpyAsync(loop_st.s_prev, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
        loop::entry_apply(p.x, loop_st.anchor_x, p.x, loop_st.entry_for_pass(pass), loop_st, p.n, st);
        CUDA_CHECK(cudaMemcpyAsync(p.pm, loop_st.anchor_pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_start, 0, p.a_pre, p.a_post, p.a_comb);
      }
      for (int L = loop_st.core_start; L < loop_st.core_end; ++L) {
        attention_p(L, s, M, pass == 0 ? snaps : no_snaps, s);
        ffn_p(L, M);
      }
    }
    loop_pass = 0;
    if (loop_st.cd_omega != 0.f && p.n > 0) {
      loop::loop_cd(p.x, p.x, loop_st.s_prev, loop_st.cd_omega, p.n, st);
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_end, 0, p.a_pre, p.a_post, p.a_comb);
    }
    for (int L = loop_st.core_end; L < kLayers; ++L) {
      if (spec) spec_prefill_hidden(L, s, M, {});
      attention_p(L, s, M, snaps, s);
      ffn_p(L, M);
    }
  } else {
    static const bool l39_m1 = !std::getenv("DSGB10_PF_L39_M1") || std::atoi(std::getenv("DSGB10_PF_L39_M1")) != 0;
    loop_pass = 0;
    for (int L = 20; L < kLayers; ++L) {
      NVTX_RANGE("rep L%02d", L);
      if (spec) spec_prefill_hidden(L, s, M, {});
      if (l39_m1 && L == kLayers - 1 && !active_loop_lora(L) && !(opt.wave_probe >> L & 1)) {
        last_layer_m1_p(s, M, snaps, s);
      } else {
        attention_p(L, s, M, snaps, s);
        ffn_p(L, M);
      }
    }
  }
}

// ---- a chunk ---------------------------------------------------------------------------------------


static int paired_split_m0(int M, int cap) {
  if (M == 2 * cap) return cap;
  int m0 = ((M / 2) / 64) * 64;
  if (m0 > cap) m0 = (cap / 64) * 64;
  if (m0 < 4096) m0 = 4096;
  if (M - m0 > cap) m0 = ((M - cap + 63) / 64) * 64;
  return m0;
}

uint64_t Model::Impl::prefill_paired(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos) {
  NVTX_RANGE("chunk_paired a=%d M=%d%s", a, M, sp ? " sample" : "");
  Prefill& p = *pf;
  const int M0 = paired_split_m0(M, p.cap), M1 = M - M0;
  const int a0 = a, a1 = a + M0;
  const int Q0 = q_rows(M0), Q1 = q_rows(M1);
  const int r0_0 = rank * Q0, n0 = std::max(0, std::min(Q0, M0 - r0_0));
  const int r0_1 = rank * Q1, n1 = std::max(0, std::min(Q1, M1 - r0_1));
  bool hq_perm0 = false, hq_perm1 = false;
  const bool pair_fp4 = p.moe_fp4;
  const bool pair_bf16 = pair_fp4 && p.moe_bf16rs;
  const bool dmr0 = dsk::moe_down_p24a_dmr_can(ch, M0, Q0, &hq_perm0, pair_fp4, pair_bf16);
  const bool dmr1 = dsk::moe_down_p24a_dmr_can(ch, M1, Q1, &hq_perm1, pair_fp4, pair_bf16);
  const bool can_pair =
      p.paired && p.dp_attn && p.dp_sh && p.moe_at == 0 && opt.wave_probe == 0 &&
      !(loop_depth >= 2 && loop_st.loaded) && M0 >= 4096 && M1 >= 4096 && M0 <= p.cap && M1 <= p.cap &&
      (M0 % 64 == 0) && dmr0 && dmr1 && (hq_perm0 == hq_perm1) &&
      dsk::moe_prefill_paired_fits(p.cap, M0, M1, kExperts);
  if (!can_pair) {
    std::vector<int> s0, s1;
    for (int s : snap_pos) (s <= a1 ? s0 : s1).push_back(s);
    prefill(a0, M0, nullptr, handle, s0, true);
    return prefill(a1, M1, sp, handle, s1, true);
  }
  if (M < 1 || M > 2 * p.cap || a < 0 || a + M > slot_ctx_[cur_slot])
    die("model: bad paired prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if ((int)hist.size() < a + M) die("model: paired prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (sp && a + M < kReplay) die("model: paired CED prefill ending at %d", a + M);
  drain();
  dsk::prefill_tune_poll();

  const int n_esets = p.paired ? Prefill::kEngramSets : 2;
  int set0 = -1, set1 = -1;
  for (int k = 0; k < n_esets; ++k) {
    if (p.e_pos0[k] == a0 && p.e_n[k] == M0) set0 = k;
    if (p.e_pos0[k] == a1 && p.e_n[k] == M1) set1 = k;
  }
  if (set0 < 0 && set1 < 0) {
    set0 = next_engram_bank(p);
    set1 = set0 ^ 1;
    prefill_engram_pair(a0, M0, set0, a1, M1, set1);
  } else if (set0 < 0) {
    set0 = set1 ^ 1;
    prefill_engram(a0, M0, set0);
  } else if (set1 < 0) {
    set1 = set0 ^ 1;
    prefill_engram(a1, M1, set1);
  }
  p.e_last = set0;

  std::vector<std::pair<int, uint8_t*>> snaps0, snaps1;
  for (int s : snap_pos) {
    if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
    uint8_t* b = state_snap_buf(handle, s);
    if (b) (s <= a1 ? snaps0 : snaps1).emplace_back(s, b);
  }

  const int slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));

  bf16 *const x0 = p.x, *const mid0 = p.mid, *const y0 = p.y, *const sh0 = p.sh_sub;
  float *const ap0 = p.a_pre, *const apo0 = p.a_post, *const ac0 = p.a_comb;
  float *const pm0 = p.pm, *const fp0 = p.f_post, *const fc0 = p.f_comb;
  uint8_t *const yq0 = p.yq, *const ys0 = p.ys;
  uint8_t *const yq4_0 = p.yq4, *const ys4_0 = p.ys4;
  int* const ridx0 = p.ridx;
  float* const rwts0 = p.rwts;
  int* tk0[kIdxSlots];
  for (int i = 0; i < kIdxSlots; ++i) tk0[i] = p.topk[i];

  auto use_half = [&](int c) {
    if (c == 0) {
      p.x = x0; p.mid = mid0; p.y = y0; p.sh_sub = sh0;
      p.a_pre = ap0; p.a_post = apo0; p.a_comb = ac0;
      p.pm = pm0; p.f_post = fp0; p.f_comb = fc0;
      p.yq = yq0; p.ys = ys0; p.yq4 = yq4_0; p.ys4 = ys4_0; p.ridx = ridx0; p.rwts = rwts0;
      for (int i = 0; i < kIdxSlots; ++i) p.topk[i] = tk0[i];
      p.rq = Q0; p.r0 = r0_0; p.n = n0; p.a_cur = a0;
    } else {
      p.x = p.p2_x; p.mid = p.p2_mid; p.y = p.p2_y; p.sh_sub = p.p2_sh_sub;
      p.a_pre = p.p2_a_pre; p.a_post = p.p2_a_post; p.a_comb = p.p2_a_comb;
      p.pm = p.p2_pm; p.f_post = p.p2_f_post; p.f_comb = p.p2_f_comb;
      p.yq = yq0 + (size_t)M0 * kDim;
      p.ys = ys0 + (size_t)M0 * (kDim / 32);
      if (pair_fp4) {
        p.yq4 = yq4_0 + (size_t)M0 * (kDim / 2);
        p.ys4 = ys4_0 + (size_t)M0 * (kDim / 32);
      }
      p.ridx = ridx0 + (size_t)M0 * kTopK;
      p.rwts = rwts0 + (size_t)M0 * kTopK;
      for (int i = 0; i < kIdxSlots; ++i) p.topk[i] = p.p2_topk;
      p.rq = Q1; p.r0 = r0_1; p.n = n1; p.a_cur = a1;
    }
  };

  p.in_paired = true;

  use_half(0);
  for (int i = 0; i < M0; ++i) p.tok_h[i] = hist[a0 + i] < 0 ? 129264 : hist[a0 + i];
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M0 * 4, cudaMemcpyHostToDevice, st));
  if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
  if (!img_span.empty() && p.n > 0)
    img_runs(a0 + p.r0, p.n, [&](size_t k, int i0, int i1) {
      const size_t row = img_row0[k] + (size_t)(a0 + p.r0 + i0 - img_span[k].first);
      ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
    });

  use_half(1);
  for (int i = 0; i < M1; ++i) p.p2_tok_h[i] = hist[a1 + i] < 0 ? 129264 : hist[a1 + i];
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.p2_tok_h, (size_t)M1 * 4, cudaMemcpyHostToDevice, st));
  if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
  if (!img_span.empty() && p.n > 0)
    img_runs(a1 + p.r0, p.n, [&](size_t k, int i0, int i1) {
      const size_t row = img_row0[k] + (size_t)(a1 + p.r0 + i0 - img_span[k].first);
      ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
    });

  if (a != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  p.ced_end = a + M;
  loop_pass = 0;

  for (int L = 0; L < 20; ++L) {
    NVTX_RANGE("enc_pair L%02d", L);
    const bool is_eng = engram_layer(L) && store;
    const bool fresh = (L == 0) || is_eng;

    use_half(0);
    ops::iota(p.pos, a0, M0, st);
    if (is_eng) engram_apply_p(L, M0, set0);
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    attention_p(L, a0, M0, snaps0);
    ffn_front_paired_p(L, M0, !is_eng);

    use_half(1);
    ops::iota(p.pos, a1, M1, st);
    if (is_eng) engram_apply_p(L, M1, set1);
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    attention_p(L, a1, M1, snaps1);
    ffn_front_paired_p(L, M1);

    const LayerW& w = lw[L];
    dsk::moe_prefill_paired_up(pair_fp4 ? yq4_0 : yq0, pair_fp4 ? ys4_0 : ys0, M0, M1, ridx0, rwts0, kExperts,
                               w.moe, p.moe_ws, st, hq_perm0, pair_fp4);

    const bool next_is_eng = (L + 1 < kLayers) && engram_layer(L + 1) && store;
    const int nL = (L + 1 < kLayers && !next_is_eng) ? L + 1 : -1;
    static const bool paired_w2 =
        !std::getenv("DSGB10_PF_PAIRED_W2") || std::atoi(std::getenv("DSGB10_PF_PAIRED_W2")) != 0;
    if (pair_fp4 && pair_bf16 && paired_w2) {
      if (!dsk::moe_down_p24a_dmr_paired_both(ch, p.moe_ws, M0, M1, kExperts, Q0, Q1, w.moe, p.sub, p.yraw, kDim,
                                              sh0, p.p2_sh_sub, st, p.cs, pf_rsb()[1]))
        die("prefill_paired: dmr_both declined");
      use_half(0);
      if (p.n > 0) boundary_p(p.n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);
      use_half(1);
      if (p.n > 0) boundary_p(p.n, p.yraw, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);
    } else {
      use_half(0);
      if (!dsk::moe_down_p24a_dmr_paired(ch, p.moe_ws, M0, M1, 0, kExperts, Q0, w.moe, p.sub, kDim, p.sh_sub, st,
                                         p.cs, pf_rsb()[1], hq_perm0, pair_fp4, pair_bf16))
        die("prefill_paired: dmr(C0) declined");
      if (p.n > 0) boundary_p(p.n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);

      use_half(1);
      if (!dsk::moe_down_p24a_dmr_paired(ch, p.moe_ws, M0, M1, 1, kExperts, Q1, w.moe, p.sub, kDim, p.sh_sub, st,
                                         p.cs, pf_rsb()[1], hq_perm1, pair_fp4, pair_bf16))
        die("prefill_paired: dmr(C1) declined");
      if (p.n > 0) boundary_p(p.n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);
    }
  }

  p.e_pos0[set0] = p.e_pos0[set1] = -1;
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));

  use_half(0);
  ops::iota(p.pos, a0, M0, st);
  ced_project(M0);
  ced_keep(a0, M0);

  use_half(1);
  ops::iota(p.pos, a1, M1, st);
  ced_project(M1);
  ced_keep(a1, M1);

  use_half(0);
  p.in_paired = false;

  if (sp) {
    std::vector<std::pair<int, uint8_t*>> at_end;
    for (const auto& sn : snaps1)
      if (sn.first == a + M) at_end.push_back(sn);
    ced_replay(a + M, at_end);
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));

  const int Mh = kReplay;
  uint64_t n = ~0ull;
  if (sp) {
    NVTX_RANGE("head");
    comm::allgather(ch, p.yraw + (size_t)std::max(p.n - 1, 0) * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)((Mh - 1) / p.rq) * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[a + M - 1] < 0 ? 129264 : hist[a + M - 1];
    next_in(n, 1, a + M - 1, &t, *sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, kDecodeRows, dsml_state);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, true, sp);
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}

uint64_t Model::Impl::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos,
                              bool ced) {
  NVTX_RANGE("chunk a=%d M=%d%s%s", a, M, ced ? " ced" : "", sp ? " sample" : "");
  if (!bound) die("model: prefill before bind");
  dsk::l2pf_tune_poll();  // DSGB10_L2PF=@FILE
  prefill_alloc();
  Prefill& p = *pf;
  if (M > p.cap && M <= 2 * p.cap && p.paired && ced)
    return prefill_paired(a, M, sp, handle, snap_pos);
  if (M < 1 || M > p.cap || a < 0 || a + M > slot_ctx_[cur_slot]) die("model: bad prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if ((int)hist.size() < a + M) die("model: prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  if (ced && sp && a + M < kReplay) die("model: CED prefill ending at %d (the replay needs %d positions)", a + M, kReplay);
  drain();  // the decode buffers and the Engram sets are free; earlier steps' state is in place
  dsk::prefill_tune_poll();  // DSGB10_PF_TUNE=@FILE
  // this chunk's Engram lookups, unless prefill_lookup() started them
  const int n_esets = p.paired ? Prefill::kEngramSets : 2;
  int set = -1;
  for (int k = 0; k < n_esets; ++k)
    if (p.e_pos0[k] == a && p.e_n[k] == M) set = k;
  if (set < 0) {  // after the drain the next bank is free on the device
    set = next_engram_bank(p);
    prefill_engram(a, M, set);
  }
  p.e_last = set;
  std::vector<std::pair<int, uint8_t*>> snaps;
  for (int s : snap_pos) {
    if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
    if (uint8_t* b = state_snap_buf(handle, s)) snaps.emplace_back(s, b);  // none: the store had no room
  }
  p.rq = q_rows_small(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  const int slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  std::memcpy(p.tok_h, hist.data() + a, (size_t)M * 4);
  p.a_cur = a;
  if (!img_span.empty())  // vision: the spans' ids are -1 in the history (Engram); embed a real id, then the rows
    for (int i = 0; i < M; ++i)
      if (p.tok_h[i] < 0) p.tok_h[i] = 129264;
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  ops::iota(p.pos, a, M, st);
  if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
  if (!img_span.empty() && p.n > 0)
    img_runs(a + p.r0, p.n, [&](size_t k, int i0, int i1) {
      const size_t row = img_row0[k] + (size_t)(a + p.r0 + i0 - img_span[k].first);
      ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
    });
  if (ced && a != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);  // a new run of positions
  p.ced_end = ced ? a + M : -1;
#ifdef DSGB10_NVTX
  g_dump_a = a;
#endif
  if (p.prof) std::fill(p.prof_ms, p.prof_ms + Prefill::kPrCount, 0.0);
  if (!ced && loop_depth >= 2 && loop_st.loaded) {
    const std::vector<std::pair<int, uint8_t*>> no_snaps;
    loop_pass = 0;
    for (int L = 0; L < loop_st.core_start; ++L) {
      bool fresh = L == 0;
      if (engram_layer(L) && store) { engram_apply_p(L, M, set); fresh = true; }
      if (fresh && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      attention_p(L, a, M, snaps);
      ffn_p(L, M);
    }
    if (p.n > 0) {
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_x, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_pm, p.pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
    }
    for (int pass = 0; pass < loop_depth; ++pass) {
      loop_pass = pass;
      if (pass > 0 && p.n > 0) {
        if (pass == loop_depth - 1 && loop_st.cd_omega != 0.f)
          CUDA_CHECK(cudaMemcpyAsync(loop_st.s_prev, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
        loop::entry_apply(p.x, loop_st.anchor_x, p.x, loop_st.entry_for_pass(pass), loop_st, p.n, st);
        CUDA_CHECK(cudaMemcpyAsync(p.pm, loop_st.anchor_pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_start, 0, p.a_pre, p.a_post, p.a_comb);
      }
      for (int L = loop_st.core_start; L < loop_st.core_end; ++L) {
        attention_p(L, a, M, pass == 0 ? snaps : no_snaps);
        ffn_p(L, M);
      }
    }
    loop_pass = 0;
    if (loop_st.cd_omega != 0.f && p.n > 0) {
      loop::loop_cd(p.x, p.x, loop_st.s_prev, loop_st.cd_omega, p.n, st);
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_end, 0, p.a_pre, p.a_post, p.a_comb);
    }
    for (int L = loop_st.core_end; L < kLayers; ++L) {
      if (spec) spec_prefill_hidden(L, a, M, snap_pos);
      attention_p(L, a, M, snaps);
      ffn_p(L, M);
    }
  } else {
    loop_pass = 0;
    for (int L = 0; L < (ced ? 20 : kLayers); ++L) {
      NVTX_RANGE("%s L%02d", ced ? "enc" : "ex", L);
      bool fresh = L == 0;
      if (engram_layer(L) && store) {
        engram_apply_p(L, M, set);
        fresh = true;
      }
      if (fresh && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      if (spec) spec_prefill_hidden(L, a, M, snap_pos);
      if (!ced && L >= 37 && !feat_dir().empty()) feat_hidden(p, L, st);
      static const bool l39_m1_pf = !std::getenv("DSGB10_PF_L39_M1") || std::atoi(std::getenv("DSGB10_PF_L39_M1")) != 0;
      if (l39_m1_pf && !ced && L == kLayers - 1 && sp != nullptr && M > 1 && feat_dir().empty() &&
          !active_loop_lora(L) && !(opt.wave_probe >> L & 1)) {
        last_layer_m1_p(a, M, snaps);
      } else {
        attention_p(L, a, M, snaps);
        if ((opt.wave_probe >> L & 1) && a == opt.wave_probe_at) wave_probe(L, a, M);
        ffn_p(L, M);
      }
    }
  }
  p.e_pos0[set] = -1;  // used
  if (p.prof && M >= 1024) {
    const double* m = p.prof_ms;
    std::printf("pf-prof M=%d a=%d dp=%d | wqa=%.1f agA=%.1f q/kv=%.1f kv/q=%.1f idx=%.1f attn=%.1f woa=%.1f wob=%.1f bndA=%.1f | rtr=%.1f agF=%.1f up=%.1f dnRS=%.1f bndF=%.1f\n",
                M, a, (int)p.dp_attn, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13]);
    std::fflush(stdout);
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!ced && !feat_dir().empty()) feat_write(p, ch, a, M, rank, hist.data() + a, st);  // drafter2: feature dump
  if (ced) {
    ced_project(M);
    ced_keep(a, M);
    if (sp) {  // the replay; of the snapshots only one at its end covers the decoder layers
      std::vector<std::pair<int, uint8_t*>> at_end;
      for (const auto& sn : snaps)
        if (sn.first == a + M) at_end.push_back(sn);
      ced_replay(a + M, at_end);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  const int Mh = ced ? kReplay : M;  // the rows of the pass the head reads
  uint64_t n = ~0ull;
  if (sp) {  // the last row through the head and the sampling, as a step of one row
    NVTX_RANGE("head");
    // the last row's collapsed stream, from the rank that owns it
    comm::allgather(ch, p.yraw + (size_t)std::max(p.n - 1, 0) * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)((Mh - 1) / p.rq) * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[a + M - 1] < 0 ? 129264 : hist[a + M - 1];  // vision: -1 marks an image position
    next_in(n, 1, a + M - 1, &t, *sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, kDecodeRows, dsml_state);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, ced, sp);  // into the draft module's windows
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}


// ---- Wave 7B-1: packed multi-session prefill -------------------------------------------------------
namespace {
__global__ void k_gather_last_rows(const __nv_bfloat16* yraw, int r0, int n, const int* last_row, int N,
                                   __nv_bfloat16* dst) {
  const int k = blockIdx.x;
  if (k >= N) return;
  const int gr = last_row[k];
  if (gr < r0 || gr >= r0 + n) return;
  const uint4* src = reinterpret_cast<const uint4*>(yraw + (size_t)(gr - r0) * kDim);
  uint4* out = reinterpret_cast<uint4*>(dst + (size_t)k * kDim);
  constexpr int n4 = kDim * 2 / 16;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) out[i] = src[i];
}

__global__ void k_pick_owner_rows(const __nv_bfloat16* gath, const int* owner, int N, __nv_bfloat16* dst) {
  const int k = blockIdx.x;
  if (k >= N) return;
  const int own = owner[k];
  const uint4* src = reinterpret_cast<const uint4*>(gath + ((size_t)own * N + k) * kDim);
  uint4* out = reinterpret_cast<uint4*>(dst + (size_t)k * kDim);
  constexpr int n4 = kDim * 2 / 16;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) out[i] = src[i];
}
}  // namespace

void Model::Impl::prefill_engram_batch(int N, const int* slots, const int* off, const int* lens, const int32_t* tokens,
                                       int M, int set, const int* pos0) {
  Prefill& p = *pf;
  p.e_pos0[set] = -1, p.e_n[set] = 0;
  if (!store) return;
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  for (int k = 0; k < N; ++k) {
    const int p0 = pos0 ? pos0[k] : 0;
    uint32_t* dst = p.ids[set].data() + (size_t)off[k] * 2 * kEngramCols;
    if (p0 > 0) {
      const std::vector<int32_t>& hh = hist_of(unit_of[slots[k]]);
      if ((int)hh.size() < p0 + lens[k])
        die("prefill_engram_batch: slot %d hist %zu < %d", slots[k], hh.size(), p0 + lens[k]);
      engram::hash_positions(*emap, hh.data(), nullptr, p0, lens[k], dst);
    } else {
      engram::hash_positions(*emap, tokens + off[k], nullptr, 0, lens[k], dst);
    }
  }
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    p.e_send_mem[set][e].ensure(p.e_seg[set][e]);
    p.e_gath_mem.ensure(kRanks * p.e_seg[set][e]);
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

// Wave 9B: Fill exact compressed-KV top-k table for packed prompts <= 1024 tokens
// (every entry [0, (pos[r]+1)/ratio) fits in kIdxTopk=512, so no indexer pruning occurs).
static __global__ void k_fill_batch_topk(int* __restrict__ tk, const int* __restrict__ pos, int rows, int ratio,
                                         int kmax) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)rows * kmax;
  if (i >= tot) return;
  const int r = (int)(i / kmax), j = (int)(i - (size_t)r * kmax);
  tk[i] = j < (pos[r] + 1) / ratio ? j : -1;
}

void Model::Impl::attention_p_batch(int L, int M, int N, const int* off, const int* lens, const int* slots,
                                    const int* pos0, bool any_warm, const int* win_lo_d) {
  NVTX_RANGE("attn_pb L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const bool ced_rep = (win_lo_d != nullptr);
  const int ncomp = (!ced_rep && kv_src(L)) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  int max_end = 0;
  for (int k = 0; k < N; ++k) max_end = std::max(max_end, (pos0 ? pos0[k] : 0) + lens[k]);
  const int ratio = L >= 2 ? ratio_of(L) : 0;
  const int max_nc = ratio > 0 ? max_end / ratio : 0;
  const int kmax = max_nc > 0 ? std::min(kIdxTopk, (max_nc + 63) & ~63) : 0;
  const bool need_idx = max_nc > kIdxTopk && idx_src(L);
  if (n > 0) {
    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    if (ncomp) {
      dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
      else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);
    }
  }
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window lin_win{p.lin_kv, p.lin_sc, -1, 0};
  attn::Window ring_win{ring_kv0[L], ring_sc0[L]};
  if (nunits > 1) ring_win.slot = p.slot_d, ring_win.kv_stride = kRingKvBytes, ring_win.sc_stride = kRingScBytes;
  auto emit_comp = [&] {
    if (!ncomp) return;
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    const int kslot = kv_slot(L);
    for (int k = 0; k < N; ++k) {
      const KvSrc kk = kvs0[kslot].at(unit_of[slots[k]]);
      attn::compressor_emit(p.ckvf + (size_t)off[k] * kHead, p.cscf + (size_t)off[k] * kHead, p.pos + off[k],
                            lens[k], cw, attn::CompressorCarry{kk.carry_kv, kk.carry_sc}, rope_yarn,
                            kk.compressed(), kk.keys(), nullptr, 0, st);
    }
  };
  if (p.dp_attn && L < 20) {
    cs_after(p, st, 0);
    const comm::AgSeg ag[3] = {{p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
                               {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4},
                               {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4}};
    comm::allgather_multi(pf_ag_ch(ch), ag, 1 + ncomp, p.cs, kRsBlocks);
    if (n > 0) {
      attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
      if (need_idx) {
        dsk::act_quant(p.qr, n, kQLora, p.qq, p.qs, st);
        const dsk::Fp8Seg iqs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
        dsk::gemm_fp8_p(p.qq, p.qs, n, &iqs, 1, kQLora, st);
        dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
        ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
      }
      if (g.wqb_4) {
        dsk::quant_mxf4_perm_p(p.qr, n, kQLora, p.qq, p.qs, st);
        dsk::gemm_mxf4_k64_p(p.qq, p.qs, n, g.wqb_4, g.sqb_4, kRanks * kQ, kQLora, p.q, st);
      } else {
        if (!need_idx) dsk::act_quant(p.qr, n, kQLora, p.qq, p.qs, st);
        const dsk::Fp8Seg qseg{g.wqb, g.sqb, p.q, kRanks * kQ};
        dsk::gemm_fp8_p(p.qq, p.qs, n, &qseg, 1, kQLora, st);
      }
    }
    rs_join(p, st);
    if (any_warm)
      attn::kv_copy_ring_prefix(ring_win, p.pb_pre_d, p.pb_pre_d + N, p.pb_pre_d + 2 * N, p.pb_pre_d + 3 * N, N,
                                p.lin_kv, p.lin_sc, st);
    attn::kv_write_packed(U(p.kvx), U(w.kv_norm), p.pos, tab, p.lin_kv, p.lin_sc, ring_win, M, st, p.seg_len,
                          any_warm ? p.seg_base : nullptr);
    emit_comp();
    if (n > 0) {
      attn::Compressed ckv{};
      const int* tk = nullptr;
      if (kmax > 0) {
        const int kslot = kv_slot(kv_source(L));
        ckv = kvs0[kslot].compressed();
        ckv.slot = p.slot_d + r0;
        ckv.kv_stride = kvs0[kslot].ckv_stride();
        ckv.sc_stride = kvs0[kslot].csc_stride();
        if (need_idx) {
          static_assert(kSpecLayer0 > 36, "p.keys shared between batch indexer (L<=36) and main_hidden (L>=37)");
          attn::IndexKeys ik = kvs0[kslot].keys();
          ik.k_stride = kvs0[kslot].ik_stride();
          ik.sc_stride = kvs0[kslot].iksc_stride();
          const int kstr = (max_nc + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;
          const size_t keys_cap = std::max({(size_t)kIdxBatch * kstride, (size_t)Q * kPoolBlocks * 8, (size_t)Q * dspark::kMainK});
          const int chunk = std::max(1, (int)(keys_cap / std::max(1, kstr)));
          for (int i0 = 0; i0 < n; i0 += chunk) {
            const int m = std::min(chunk, n - i0);
            ik.slot = p.slot_d + r0 + i0;
            const attn::IndexSel top{kIdxTopk, p.topk[0] + (size_t)i0 * kIdxTopk, nullptr, kIdxTopk};
            attn::index_fused(U(p.iq) + (size_t)i0 * kIdxQ, p.wpf + (size_t)i0 * kIdxHeads,
                              p.pos + r0 + i0, rope_yarn, m, ratio, ik, attn::IndexScan{}, max_nc,
                              p.keys, kstr, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
          }
        } else if (max_nc <= kIdxTopk && kv_src(L)) {
          const size_t tot = (size_t)n * kmax;
          k_fill_batch_topk<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(p.topk[0], p.pos + r0, n, ratio, kmax);
          CUDA_CHECK(cudaGetLastError());
        }
        tk = p.topk[0];
      }
      if (p.dp_attn32) {
        const int out_fmt = g.woa_4 ? 2 : (p.woa_fp8 ? 1 : 0);
        dsk::sparse_attn_dp32_p(U(p.q), p.pos + r0, n, tab, lin_win, ckv, tk, kmax, g.sink, U(p.o),
                                st, 0, out_fmt, p.seg_base + r0);
      } else {
        dsk::sparse_attn_dp_p(U(p.q), p.pos + r0, n, tab, lin_win, ckv, tk, kmax, g.sink, U(p.o),
                              st, 0, p.seg_base + r0);
      }
    }
    if (n > 0) {
      if (g.woa_4) {
        const uint8_t* oq4 = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os4 = oq4 + (size_t)n * (kRanks * (kQ / 2));
        dsk::gemm_mxf4_woa_p(oq4, os4, n, g.woa_4, g.soa_4, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
      } else if (p.woa_fp8 && p.dp_attn32) {
        const uint8_t* oq = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os = oq + (size_t)n * (kRanks * kQ);
        dsk::gemm_woa_fp8_p(oq, os, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st,
                            g.wob_4 != nullptr);
      } else {
        dsk::gemm_woa_p(p.o, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
      }
      if (g.wob_4) {
        dsk::gemm_mxf4_k64_p(p.oq, p.os, n, g.wob_4, g.sob_4, kDim, kRanks * kOPart, p.sub, st);
      } else {
        const dsk::Fp8Seg wob_seg{g.wob_all, g.sob_all, p.sub, kDim};
        dsk::gemm_fp8_p(p.oq, p.os, n, &wob_seg, 1, kRanks * kOPart, st);
      }
      static const int pf_fp4_min_m = std::getenv("DSGB10_PF_FP4_MINM") ? std::atoi(std::getenv("DSGB10_PF_FP4_MINM")) : 1024;
      const bool fp4_down_ok =
          p.moe_at > 0 || dsk::moe_down_p24a_dmr_can(ch, M, Q, nullptr, true, p.moe_bf16rs);
      const bool fp4_ffn = p.moe_fp4 && fp4_down_ok && L < 20 && (!dsk::moe_prefill_fuses(M) || M >= pf_fp4_min_m);
      p.ag_slices = 1;
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb, fp4_ffn);
    } else {
      p.ag_slices = 1;
    }
    return;
  }
  const comm::AgSeg ag[4] = {{p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2},
                             {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
                             {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4},
                             {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4}};
  comm::allgather_multi(pf_ag_ch(ch), ag, 2 + ncomp, st);
  if (any_warm)
    attn::kv_copy_ring_prefix(ring_win, p.pb_pre_d, p.pb_pre_d + N, p.pb_pre_d + 2 * N, p.pb_pre_d + 3 * N, N,
                              p.lin_kv, p.lin_sc, st);
  attn::kv_write_packed(U(p.kvx), U(w.kv_norm), p.pos, tab, p.lin_kv, p.lin_sc, ring_win, M, st, p.seg_len,
                        any_warm ? p.seg_base : nullptr);
  emit_comp();
  static const bool rep_fp4 = getenv("DSGB10_PF_REPLAY_FP4") && atoi(getenv("DSGB10_PF_REPLAY_FP4")) != 0;
  const bool use_rep_fp4 = rep_fp4 && p.dense_fp4 && L >= 20 && L < kLayers - 1 && w.wqb_4 && w.wob_4;
  auto run_batch_idx = [&] {
    if (!need_idx) return;
    if (n > 0) {
      static_assert(kSpecLayer0 > 36, "p.keys shared between batch indexer (L<=36) and main_hidden (L>=37)");
      const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
      const size_t qoff = (size_t)r0 * kQLora;
      dsk::gemm_fp8_p(p.qq + qoff, p.qs + qoff / 32, n, &qs, 1, kQLora, st);
      dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
      ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
      const int kslot = kv_slot(kv_source(L));
      attn::IndexKeys ik = kvs0[kslot].keys();
      ik.k_stride = kvs0[kslot].ik_stride();
      ik.sc_stride = kvs0[kslot].iksc_stride();
      const bool use_pool = reindex(L) && max_end > kPoolBlocks * 8;
      const bool make_pool = (L == 20) && max_end > kPoolBlocks * 8;
      if (use_pool) {
        attn::IndexScan sc;
        sc.blocks = p.pool;
        sc.nblocks = kPoolBlocks;
        ik.slot = p.slot_d + r0;
        const attn::IndexSel top{kIdxTopk, p.topk_mine, nullptr, kIdxTopk};
        attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, sc, kPoolBlocks * 8,
                          p.keys, kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
      } else {
        const int kstr = (max_nc + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;
        const int bstr = (kstr + 7) / 8;
        const size_t keys_cap = std::max({(size_t)kIdxBatch * kstride, (size_t)Q * kPoolBlocks * 8, (size_t)Q * dspark::kMainK});
        const size_t bkeys_cap = (size_t)kIdxBatch * kstride / 8;
        int chunk = std::max(1, (int)(keys_cap / std::max(1, kstr)));
        if (make_pool) chunk = std::min(chunk, std::max(1, (int)(bkeys_cap / std::max(1, bstr))));
        for (int i0 = 0; i0 < n; i0 += chunk) {
          const int m = std::min(chunk, n - i0);
          ik.slot = p.slot_d + r0 + i0;
          const attn::IndexSel top{kIdxTopk, p.topk_mine + (size_t)i0 * kIdxTopk, nullptr, kIdxTopk};
          const attn::IndexSel ps = make_pool
              ? attn::IndexSel{kPoolBlocks, p.pool + (size_t)i0 * kPoolBlocks, nullptr, kPoolBlocks}
              : attn::IndexSel{};
          attn::index_fused(U(p.iq) + (size_t)i0 * kIdxQ, p.wpf + (size_t)i0 * kIdxHeads,
                            p.pos + r0 + i0, rope_yarn, m, ratio, ik, attn::IndexScan{}, max_nc,
                            p.keys, kstr, make_pool ? p.bkeys : nullptr, make_pool ? bstr : 0,
                            top, ps, p.counters, false, st);
        }
      }
    }
    comm::allgather(ch, p.topk_mine, p.topk[0], (size_t)Q * kIdxTopk * 4, st);
  };
  attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
  if (use_rep_fp4) {
    if (need_idx) {
      dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
      run_batch_idx();
    }
    dsk::quant_mxf4_perm_p(p.qr, M, kQLora, p.qq, p.qs, st);
    dsk::gemm_mxf4_k64_p(p.qq, p.qs, M, w.wqb_4, w.sqb_4, kQ, kQLora, p.q, st);
  } else {
    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
    run_batch_idx();
  }
  {
    attn::Compressed ckv{};
    const int* tk = nullptr;
    if (kmax > 0) {
      const int kslot = kv_slot(kv_source(L));
      ckv = kvs0[kslot].compressed();
      ckv.slot = p.slot_d;
      ckv.kv_stride = kvs0[kslot].ckv_stride();
      ckv.sc_stride = kvs0[kslot].csc_stride();
      if (max_nc <= kIdxTopk && kv_src(L)) {
        const size_t tot = (size_t)M * kmax;
        k_fill_batch_topk<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(p.topk[0], p.pos, M, ratio, kmax);
        CUDA_CHECK(cudaGetLastError());
      }
      tk = p.topk[0];
    }
    dsk::sparse_attn_p(U(p.q), p.pos, M, tab, lin_win, ckv, tk, kmax, w.sink, U(p.o), st, 0, p.seg_base, win_lo_d);
  }
  if (use_rep_fp4) {
    uint8_t* o8q = reinterpret_cast<uint8_t*>(p.part);
    uint8_t* o8s = o8q + (size_t)M * kQ;
    dsk::act_quant(p.o, M, kQ, o8q, o8s, st);
    dsk::gemm_woa_fp8_p(o8q, o8s, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st, true);
    dsk::gemm_mxf4_k64_p(p.oq, p.os, M, w.wob_4, w.sob_4, kDim, kOPart, p.part, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, pf_rsb()[2]);
    if (n > 0) boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  } else if (([&]{ static const bool on = !std::getenv("DSGB10_PF_WOB_RS") || std::atoi(std::getenv("DSGB10_PF_WOB_RS")) != 0; return on; })() && M <= 512) {
    // Match solo attention_p() local wo_b + BF16 reduce-scatter for M <= 512 (4x less wob DRAM & 0-ULP parity).
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
    dsk::gemm_fp8_p(p.oq, p.os, M, &wob_seg, 1, kOPart, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (n > 0) boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  } else {
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    cs_after(p, st, 0);
    const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                                {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
    comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
    auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
      const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                            p.part + (size_t)k * Q * kDim, kDim};
      dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
    };
    if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
    rs_join(p, st);
    if (n > 0) {
      for (int k = 0; k < kRanks; ++k)
        if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
      dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
  }
}

uint64_t Model::Impl::prefill_batch(int N, const int* slots, const int* lens, const int32_t* tokens,
                                    const Sampling* sp, bool spec_accept, const int* pos0, bool ced) {
  NVTX_RANGE("prefill_batch N=%d%s", N, ced ? " ced" : "");
  if (!bound) die("model: prefill_batch before bind");
  dsk::l2pf_tune_poll();
  prefill_alloc();
  Prefill& p = *pf;
  if (N < 1 || N > ops::kMaxSess) die("model: prefill_batch N=%d", N);
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill_batch runs the whole model");
  std::vector<int> off(N + 1, 0), lin_off(N + 1, 0), pre(N, 0);
  bool any_warm = false;
  for (int k = 0; k < N; ++k) {
    const int p0 = pos0 ? pos0[k] : 0;
    const int end = p0 + lens[k];
    if (slots[k] < 0 || slots[k] >= nslots || unit_of[slots[k]] < 0 || p0 < 0 || lens[k] < (ced ? kReplay : 1) ||
        end >= slot_ctx_[slots[k]])
      die("model: prefill_batch entry %d: slot %d pos0 %d len %d ced %d", k, slots[k], p0, lens[k], (int)ced);
    if (p0 > 0) any_warm = true;
    pre[k] = std::min(p0, attn::kWindow - 1);
    off[k + 1] = off[k] + lens[k];
    lin_off[k + 1] = lin_off[k] + pre[k] + lens[k];
  }
  const int M = off[N];
  const int M_rep = ced ? N * kReplay : M;
  const int lin_cap = p.cap + ops::kMaxSess * (attn::kWindow - 1);
  if (M < 4 || M > p.cap || M_rep > p.cap || lin_off[N] > lin_cap)
    die("model: prefill_batch M=%d M_rep=%d lin=%d (cap %d/%d)", M, M_rep, lin_off[N], p.cap, lin_cap);
  drain();
  dsk::prefill_tune_poll();
  for (auto& tr : p.idx_sb_track) tr.end_pos = -1;
  const int set = next_engram_bank(p);
  prefill_engram_batch(N, slots, off.data(), lens, tokens, M, set, pos0);
  p.e_last = set;

  const int Q = q_rows_small(M), r0 = rank * Q, n = std::max(0, std::min(Q, M - r0));
  const int Q_rep = ced ? q_rows(M_rep) : Q;
  const int r0_rep = rank * Q_rep, n_rep = std::max(0, std::min(Q_rep, M_rep - r0_rep));
  p.rq = Q, p.r0 = r0, p.n = n, p.a_cur = 0, p.ced_end = -1;
  // Pinned metadata layout: pos[M], seg_base[M], seg_len[M], slot[M], acc_pos[4*Q_rep], acc_slot[4*Q_rep],
  // last[N], owner[N], pre[4*N], and (if ced) rep_pos/seg/slen/slot/wlo [M_rep] each.
  int* pos_h = p.pb_meta_h;
  int* seg_h = pos_h + M;
  int* slen_h = seg_h + M;
  int* slot_h = slen_h + M;
  int* acc_pos_h = slot_h + M;
  int* acc_slot_h = acc_pos_h + 4 * Q_rep;
  int* last_h = acc_slot_h + 4 * Q_rep;
  int* owner_h = last_h + N;
  int* pre_h = owner_h + N;
  int* rep_pos_h = pre_h + 4 * N;
  int* rep_seg_h = rep_pos_h + M_rep;
  int* rep_slen_h = rep_seg_h + M_rep;
  int* rep_slot_h = rep_slen_h + M_rep;
  int* rep_wlo_h = rep_slot_h + M_rep;
  std::vector<int> rep_off, rep_lens, rep_pos0;
  if (ced) rep_off.resize(N), rep_lens.resize(N, kReplay), rep_pos0.resize(N);
  for (int k = 0; k < N; ++k) {
    const int u = unit_of[slots[k]];
    const int p0 = pos0 ? pos0[k] : 0;
    const int sbase = lin_off[k] - (p0 - pre[k]);
    const int end = p0 + lens[k];
    for (int j = 0; j < lens[k]; ++j) {
      const int gr = off[k] + j;
      pos_h[gr] = p0 + j;
      seg_h[gr] = sbase;
      slen_h[gr] = end;
      slot_h[gr] = u;
    }
    if (ced) {
      const int wlo = end - kReplay;
      rep_off[k] = k * kReplay;
      rep_pos0[k] = wlo;
      for (int j = 0; j < kReplay; ++j) {
        const int gr = k * kReplay + j;
        rep_pos_h[gr] = wlo + j;
        rep_seg_h[gr] = k * kReplay - wlo;
        rep_slen_h[gr] = end;
        rep_slot_h[gr] = u;
        rep_wlo_h[gr] = wlo;
      }
      last_h[k] = k * kReplay + kReplay - 1;
      owner_h[k] = last_h[k] / Q_rep;
    } else {
      last_h[k] = off[k] + lens[k] - 1;
      owner_h[k] = last_h[k] / Q;
    }
    pre_h[k] = lin_off[k];
    pre_h[N + k] = p0;
    pre_h[2 * N + k] = pre[k];
    pre_h[3 * N + k] = u;
  }
  // Pre-pack accept_wide chunk order: only tail <= kRing positions per session (runs on final pass M_rep / Q_rep)
  const int* f_pos_h = ced ? rep_pos_h : pos_h;
  const int* f_slen_h = ced ? rep_slen_h : slen_h;
  const int* f_slot_h = ced ? rep_slot_h : slot_h;
  int acc_w = 0;
  std::vector<char> acc_chunk_live;
  for (int off_r = 0; off_r < Q_rep; off_r += 64) {
    const int m_r = std::min(64, Q_rep - off_r);
    char live = 0;
    for (int rr = 0; rr < kRanks; ++rr) {
      for (int j = 0; j < m_r; ++j) {
        const int gr = rr * Q_rep + off_r + j;
        if (gr < M_rep && (f_slen_h[gr] - f_pos_h[gr]) <= attn::kRing) {
          acc_pos_h[acc_w] = f_pos_h[gr];
          acc_slot_h[acc_w] = f_slot_h[gr];
          live = 1;
        } else {
          acc_pos_h[acc_w] = -1;
          acc_slot_h[acc_w] = 0;
        }
        ++acc_w;
      }
    }
    acc_chunk_live.push_back(live);
  }
  const int ev_slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[ev_slot], st));
  std::memcpy(p.tok_h, tokens, (size_t)M * 4);
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.pos, pos_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.seg_base, seg_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.seg_len, slen_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.slot_d, slot_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.pb_last_d, last_h, (size_t)N * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.pb_owner_d, owner_h, (size_t)N * 4, cudaMemcpyHostToDevice, st));
  if (any_warm)
    CUDA_CHECK(cudaMemcpyAsync(p.pb_pre_d, pre_h, (size_t)(4 * N) * 4, cudaMemcpyHostToDevice, st));
  const bool do_spec = spec_accept && spec && spec->draft && spec->acc_pos && spec->bents >= 2;
  if (do_spec) {
    CUDA_CHECK(cudaMemcpyAsync(p.acc_pos_d, acc_pos_h, (size_t)acc_w * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.acc_slot_d, acc_slot_h, (size_t)acc_w * 4, cudaMemcpyHostToDevice, st));
  }
  std::vector<int> bos_rows;
  bos_rows.reserve(N);
  for (int k = 0; k < N; ++k)
    if ((pos0 ? pos0[k] : 0) == 0) bos_rows.push_back(off[k]);
  if (n > 0) ops::embed(embed, p.tok + r0, n, p.x, p.pm, st);
  const int enc_end = ced ? 20 : kLayers;
  for (int L = 0; L < enc_end; ++L) {
    bool fresh = L == 0;
    if (engram_layer(L) && store) {
      engram_apply_p(L, M, set);
      fresh = true;
    }
    if (fresh && n > 0)
      boundary_p(n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    if (!ced && do_spec && L >= kSpecLayer0 && n > 0) {
      for (int i = 0; i < n; i += dspark::kMaxHidden) {
        const int m = std::min(dspark::kMaxHidden, n - i);
        dspark::main_hidden(U(p.x) + (size_t)i * kHcDim, m, L - kSpecLayer0,
                            p.keys + (size_t)i * dspark::kMainK, false, st);
      }
    }
    attention_p_batch(L, M, N, off.data(), lens, slots, pos0, any_warm, nullptr);
    ffn_p(L, M, bos_rows.data(), (int)bos_rows.size());
  }
  p.e_pos0[set] = -1;
  if (ced) {
    // Packed CED: layer 20 compressor over all M rows, repack last kReplay=128 rows/session, replay L=20..39.
    constexpr int L20 = 20;
    const LayerW& w20 = lw[L20];
    if (n > 0) {
      dsk::gemm_bf16_p(p.y, n, p.pl[L20].ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);
    }
    const comm::AgSeg cag{p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
    comm::allgather_multi(pf_ag_ch(ch), &cag, 1, st);
    {
      const attn::CompressorWeights cw{ratio_of(L20), nullptr, nullptr, U(w20.c_norm), U(w20.c_wk), U(w20.c_knorm)};
      const int kslot = kv_slot(L20);
      for (int k = 0; k < N; ++k) {
        const KvSrc kk = kvs0[kslot].at(unit_of[slots[k]]);
        attn::compressor_emit(p.ckvf + (size_t)off[k] * kHead, p.cscf + (size_t)off[k] * kHead, p.pos + off[k],
                              lens[k], cw, attn::CompressorCarry{kk.carry_kv, kk.carry_sc}, rope_yarn,
                              kk.compressed(), kk.keys(), nullptr, 0, st);
      }
    }
    uint8_t* yq_stg = reinterpret_cast<uint8_t*>(p.q);
    uint8_t* ys_stg = yq_stg + (size_t)Q_rep * kDim;
    auto unpack_stg = [&](const uint8_t* rec, int i_dst, int cnt) {
      const struct {
        uint8_t* buf;
        size_t off, row;
      } f[7] = {{reinterpret_cast<uint8_t*>(p.mid + (size_t)i_dst * kHcDim), kCedX, (size_t)kHcDim * 2},
                {reinterpret_cast<uint8_t*>(p.sub + (size_t)i_dst * kDim), kCedY, (size_t)kDim * 2},
                {yq_stg + (size_t)i_dst * kDim, kCedYq, (size_t)kDim},
                {ys_stg + (size_t)i_dst * (kDim / 32), kCedYs, (size_t)kDim / 32},
                {reinterpret_cast<uint8_t*>(p.pm + (size_t)i_dst * kHc), kCedPre, (size_t)kHc * 4},
                {reinterpret_cast<uint8_t*>(p.f_post + (size_t)i_dst * kHc), kCedPost, (size_t)kHc * 4},
                {reinterpret_cast<uint8_t*>(p.f_comb + (size_t)i_dst * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
      for (const auto& e : f)
        CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    };
    for (int k = 0; k < N; ++k) {
      const int g0 = off[k] + lens[k] - kReplay;
      const int lo_g = std::max(g0, r0), hi_g = std::min(g0 + kReplay, r0 + n);
      if (lo_g < hi_g) ced_copy(p, p.ced_rows + (size_t)(lo_g - g0) * kCedRow, lo_g - r0, hi_g - lo_g, true, st);
      comm::allgather(pf_ag_ch(ch), p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
      const int d0 = std::max(k * kReplay, r0_rep), d1 = std::min((k + 1) * kReplay, r0_rep + n_rep);
      for (int d = d0; d < d1;) {
        const int j = d - k * kReplay;
        const int src = (g0 + j) / Q;
        int cnt = 1;
        while (d + cnt < d1 && (g0 + j + cnt) / Q == src) ++cnt;
        unpack_stg(p.ced_gath + ((size_t)src * kReplay + j) * kCedRow, d - r0_rep, cnt);
        d += cnt;
      }
    }
    if (n_rep > 0) {
      CUDA_CHECK(cudaMemcpyAsync(p.x, p.mid, (size_t)n_rep * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.y, p.sub, (size_t)n_rep * kDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.yq + (size_t)r0_rep * kDim, yq_stg, (size_t)n_rep * kDim, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.ys + (size_t)r0_rep * (kDim / 32), ys_stg, (size_t)n_rep * (kDim / 32),
                                 cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.a_pre, p.pm, (size_t)n_rep * kHc * 4, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.a_post, p.f_post, (size_t)n_rep * kHc * 4, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.a_comb, p.f_comb, (size_t)n_rep * kHc * kHc * 4, cudaMemcpyDeviceToDevice, st));
    }
    p.rq = Q_rep, p.r0 = r0_rep, p.n = n_rep;
    CUDA_CHECK(cudaMemcpyAsync(p.pos, rep_pos_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.seg_base, rep_seg_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.seg_len, rep_slen_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.slot_d, rep_slot_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.pb_win_lo_d, rep_wlo_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    std::vector<int> rep_bos_rows;
    rep_bos_rows.reserve(N);
    for (int k = 0; k < N; ++k)
      if (rep_pos0[k] == 0) rep_bos_rows.push_back(rep_off[k]);
    for (int L = 20; L < kLayers; ++L) {
      if (do_spec && L >= kSpecLayer0 && n_rep > 0) {
        for (int i = 0; i < n_rep; i += dspark::kMaxHidden) {
          const int m = std::min(dspark::kMaxHidden, n_rep - i);
          dspark::main_hidden(U(p.x) + (size_t)i * kHcDim, m, L - kSpecLayer0,
                              p.keys + (size_t)i * dspark::kMainK, false, st);
        }
      }
      attention_p_batch(L, M_rep, N, rep_off.data(), rep_lens.data(), slots, rep_pos0.data(), false, p.pb_win_lo_d);
      ffn_p(L, M_rep, rep_bos_rows.data(), (int)rep_bos_rows.size());
    }
  }
  // Populate DSpark KV windows for all N sessions in chunks of <= 256 rows (0 extra VRAM)
  if (do_spec) {
    int aoff = 0, ci = 0;
    for (int off_r = 0; off_r < Q_rep; off_r += 64, ++ci) {
      const int m_r = std::min(64, Q_rep - off_r);
      if (acc_chunk_live[ci]) {
        const comm::AgSeg seg{p.keys + (size_t)off_r * dspark::kMainK, spec->mh,
                              (size_t)m_r * dspark::kMainK * 2};
        comm::allgather_multi(ch, &seg, 1, st);
        spec->draft->accept_wide(spec->mh, kRanks * m_r, p.acc_pos_d + aoff, p.acc_slot_d + aoff, st);
      }
      aoff += kRanks * m_r;
    }
  }
  // Gather the N final prompt rows of p.yraw into decode yraw[0..N), run single-read coded LM head + sample
  k_gather_last_rows<<<N, 256, 0, st>>>(p.yraw, r0_rep, n_rep, p.pb_last_d, N, p.part + (size_t)rank * N * kDim);
  CUDA_CHECK(cudaGetLastError());
  const comm::AgSeg yseg{p.part + (size_t)rank * N * kDim, p.part, (size_t)N * kDim * 2};
  comm::allgather_multi(ch, &yseg, 1, st);
  k_pick_owner_rows<<<N, 256, 0, st>>>(p.part, p.pb_owner_d, N, yraw);
  CUDA_CHECK(cudaGetLastError());

  const uint64_t n_step = n_steps;
  if (n_step >= (uint64_t)ops::kInSlots) wait_done(n_step - ops::kInSlots);
  ops::StepIn& in = in_h[n_step % ops::kInSlots];
  in = ops::StepIn{};
  for (int r = 0; r < kMaxRows; ++r) {
    const int q = std::min(r, N - 1);
    in.tokens[r] = r < N ? tokens[off[r] + lens[r] - 1] : 0;
    in.pos[r] = (pos0 ? pos0[q] : 0) + lens[q] - 1;
    in.slot[r] = unit_of[slots[q]];
    in.sess[r] = q;
  }
  for (int k = 0; k < ops::kMaxSess; ++k) { const Sampling& sk = sp[std::min(k, N - 1)]; in.samp[k] = ops::StepSamp{sk.seed, sk.temperature, sk.top_p, sk.top_k, sk.n_top}; }
  in.rows = N;
  in.nsess = N;
  in.step = (uint32_t)n_step;
  in.sbatch = 0;
  in.spec = ops::kSpecOff;
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  static const bool head_gemm = !getenv("DSGB10_HEAD_GEMM") || atoi(getenv("DSGB10_HEAD_GEMM")) != 0;
  if (N >= 32 && head_coded && head_gemm)
    dsk::gemm_bf16x_head(yraw, norm_w, kNormEps, N, head, kVocabPart, kDim, logits, hfin, st);
  else if (N > kDecodeRows)
    dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, N, head, head_coded, kVocabPart, kDim, logits, chead, st, hfin);
  else if (head_coded)
    dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, N, head, kVocabPart, kDim, logits, nullptr, chead, st);
  else
    dsk::gemv_bf16_norm(yraw, norm_w, kNormEps, N, head, kVocabPart, kDim, logits, nullptr, chead, st);
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, N > kDecodeRows ? N : ops::row_budget(N), dsml_state);
  n_steps = n_step + 1;
  CUDA_CHECK(cudaEventRecord(ev_end[ev_slot], st));
  return n_step;
}

// ---- Model -----------------------------------------------------------------------------------------

void Model::set_tokens(int pos0, int n, const int32_t* tokens) {
  auto& h = d_->hist;
  if (pos0 < 0 || n < 0) die("model: set_tokens(%d, %d)", pos0, n);
  h.resize(pos0 + n);
  std::copy(tokens, tokens + n, h.begin() + pos0);
}

size_t Model::prefill_init(comm::Ring& ring) {
  d_->prefill_alloc(&ring);
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

void Model::prefill_lookup(int a, int M) {
  d_->prefill_alloc();
  Prefill& p = *d_->pf;
  const int bank = next_engram_bank(p);
  if (p.paired && M > p.cap && M <= 2 * p.cap) {
    const int M0 = paired_split_m0(M, p.cap), M1 = M - M0;
    d_->prefill_engram_pair(a, M0, bank, a + M0, M1, bank + 1);
  } else if (p.paired && M == p.cap && (int)d_->hist.size() >= a + 2 * p.cap) {
    // Vision/non-adapt callers (serve.cpp !adapt) pass c.next = prefill_rows (= p.cap) before a 2*cap paired chunk.
    // Prefetch BOTH halves [a, a+cap) and [a+cap, a+2*cap) so Half 1 hits async NVMe Engram without stalling at L=1,
    // while keeping set0 = (a, cap) an exact match even if the caller runs a single cap-row chunk.
    d_->prefill_engram_pair(a, p.cap, bank, a + p.cap, p.cap, bank + 1);
  } else if (M >= 1 && M <= p.cap) {
    d_->prefill_engram(a, M, bank);
  }
}

uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced) {
  return d_->prefill(a, M, sp, handle, snaps, ced);
}

int Model::prefill_cap() const { return d_->pf ? d_->pf->cap : d_->opt.prefill_rows; }
int Model::prefill_paired_rows() const {
  return (d_->pf && d_->pf->paired) ? 2 * d_->pf->cap : d_->opt.prefill_rows;
}

uint64_t Model::prefill_batch(int N, const int* slots, const int* lens, const int32_t* tokens, const Sampling* sp,
                              bool spec_accept, const int* pos0, bool ced) {
  return d_->prefill_batch(N, slots, lens, tokens, sp, spec_accept, pos0, ced);
}

}  // namespace model
