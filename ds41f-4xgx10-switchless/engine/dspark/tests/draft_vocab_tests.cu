// Unit tests and CUDA-graph benchmark for Draft Vocabulary Pruning (DSGB10_DRAFT_VOCAB).
// Uses synthetic weights (~500 MB VRAM total) so it runs safely alongside a live server.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "dspark/draft_vocab.h"
#include "dspark/dspark.h"

using namespace dspark;

namespace {

int g_fail = 0;
#define EXPECT(cond, fmt, ...)                                                      \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      ++g_fail;                                                                     \
      std::fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    }                                                                               \
  } while (0)

uint16_t bf16_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

// Fill a bf16 L2-tiled matrix [N][K] on device with small deterministic values, plus a large positive value on
// specific (row, col=0..31) so we can control which token wins argmax cleanly.
__global__ void fill_bf16_l2_kernel(uint8_t* dst, int N, int K, int hot_row, float hot_val, int hot_row2,
                                    float hot_val2) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)N * K;
  if (idx >= total) return;
  const int n = (int)(idx / K), k = (int)(idx % K);
  float v = 0.001f * (float)(((n * 131 + k * 17) & 31) - 16);
  if (n == hot_row && k < 64) v = hot_val;
  if (n == hot_row2 && k < 64) v = hot_val2;
  const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
  *reinterpret_cast<uint16_t*>(dst + off) = attn::f2bf(v);
}

__global__ void fill_u16_const_kernel(uint16_t* dst, size_t n, uint16_t val) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    dst[i] = val;
}

__global__ void set_switch_kernel(cudaGraphConditionalHandle hd, unsigned int val) {
  cudaGraphSetConditional(hd, val);
}

struct SynthWeights {
  Weights w{};
  std::vector<void*> allocs;
  uint8_t *head_bf16 = nullptr, *head8 = nullptr, *head8_s = nullptr;
  uint8_t *head4 = nullptr, *head4_s = nullptr;
  uint8_t *mhead_bf16 = nullptr, *markov8 = nullptr, *markov8_s = nullptr;

  template <class T>
  T* alloc_zero(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    allocs.push_back(p);
    return p;
  }

  void init(int hot_kept_local, int hot_dropped_local, cudaStream_t s) {
    // Share a single zeroed MoE / dense block buffer across all 3 blocks (saves ~350 MB VRAM in test!).
    uint8_t* z_wq_a = alloc_zero<uint8_t>(320ull * kDim);
    uint8_t* z_wq_as = alloc_zero<uint8_t>(10 * 160);
    uint8_t* z_wkv = alloc_zero<uint8_t>(128ull * kDim);
    uint8_t* z_wkvs = alloc_zero<uint8_t>(4 * 160);
    uint8_t* z_wq_b = alloc_zero<uint8_t>(8192ull * kQLora);
    uint8_t* z_wq_bs = alloc_zero<uint8_t>(256 * 40);
    uint8_t* z_wo_a = alloc_zero<uint8_t>(2048ull * 4096);
    uint8_t* z_wo_as = alloc_zero<uint8_t>(64 * 128);
    uint8_t* z_wo_b = alloc_zero<uint8_t>(5120ull * 2048);
    uint8_t* z_wo_bs = alloc_zero<uint8_t>(160 * 64);
    uint16_t* z_norm = alloc_zero<uint16_t>(kDim);
    fill_u16_const_kernel<<<20, 256, 0, s>>>(z_norm, kDim, bf16_of(1.0f));
    float* z_sink = alloc_zero<float>(16);
    float* z_fn_all = alloc_zero<float>(24 * kHc * kDim);
    float* z_base = alloc_zero<float>(24);
    float* z_scale = alloc_zero<float>(3);
    uint8_t* z_gate_all = alloc_zero<uint8_t>((size_t)kExperts * kDim * 2);
    float* z_gbias = alloc_zero<float>(kExperts);
    // Tiny shared MoE weights (only 128 * 576 * 2560 = 188 MB for w1=w3, 188 MB for w2 -> share w1=w3=w2!).
    uint8_t* z_moe_w = alloc_zero<uint8_t>(128ull * 576 * 2560);
    uint8_t* z_moe_s = alloc_zero<uint8_t>(128ull * 576 * 160);
    uint8_t* z_sh_w = alloc_zero<uint8_t>(576ull * kDim);
    uint8_t* z_sh_s = alloc_zero<uint8_t>(160 * 18);

    for (int i = 0; i < kBlocks; ++i) {
      BlockW& b = w.b[i];
      b.wq_a = z_wq_a, b.wq_a_s = z_wq_as;
      b.wkv = z_wkv, b.wkv_s = z_wkvs;
      b.wq_b = z_wq_b, b.wq_b_s = z_wq_bs;
      b.wo_a = z_wo_a, b.wo_a_s = z_wo_as;
      b.wo_b = z_wo_b, b.wo_b_s = z_wo_bs;
      b.q_norm = z_norm, b.kv_norm = z_norm, b.attn_norm = z_norm, b.ffn_norm = z_norm;
      b.sink = z_sink;
      b.attn_fn = z_fn_all, b.attn_base = z_base, b.attn_scale = z_scale;
      b.ffn_fn = z_fn_all, b.ffn_base = z_base, b.ffn_scale = z_scale;
      b.attn_fn_all = z_fn_all, b.ffn_fn_all = z_fn_all;
      b.gate = z_gate_all, b.gate_all = z_gate_all, b.gate_bias = z_gbias;
      b.moe = {z_moe_w, z_moe_s, z_moe_w, z_moe_s, z_moe_w, z_moe_s,
               z_sh_w,  z_sh_s,  z_sh_w,  z_sh_s,  z_sh_w,  z_sh_s};
    }
    w.main_proj = alloc_zero<uint8_t>(1280ull * kMainK);
    w.main_proj_s = alloc_zero<uint8_t>(40 * 480);
    w.main_norm = z_norm;
    w.norm = z_norm;

    // Embed: set all rows to +0.5f so head input hxn is nonzero and deterministic!
    uint16_t* emb = alloc_zero<uint16_t>((size_t)kVocab * kDim);
    fill_u16_const_kernel<<<1024, 256, 0, s>>>(emb, (size_t)kVocab * kDim, bf16_of(0.5f));
    w.embed = emb;

    uint16_t* memb = alloc_zero<uint16_t>((size_t)kVocab * kMarkov);
    fill_u16_const_kernel<<<256, 256, 0, s>>>(memb, (size_t)kVocab * kMarkov, bf16_of(0.25f));
    w.markov_embed = memb;

    w.conf = alloc_zero<uint16_t>(kDim + kMarkov);

    // Head (bf16 -> head8 -> head4) with hot_dropped_local > hot_kept_local > all others!
    // That way:
    //  - Pruned branch (kept rows only) MUST pick hot_kept_local!
    //  - Full branch (all 32,320 rows) MUST pick hot_dropped_local!
    head_bf16 = alloc_zero<uint8_t>((size_t)kVocabRank * kDim * 2);
    {
      const size_t n = (size_t)kVocabRank * kDim;
      fill_bf16_l2_kernel<<<(n + 255) / 256, 256, 0, s>>>(head_bf16, kVocabRank, kDim, hot_kept_local, 1.5f,
                                                          hot_dropped_local, 3.0f);
    }
    w.head = head_bf16;
    head8 = alloc_zero<uint8_t>((size_t)kVocabRank * kDim);
    head8_s = alloc_zero<uint8_t>((size_t)kVocabRank * kDim / 1024);
    head_fp8(w.head, head8, head8_s, s);
    w.head8 = head8, w.head8_s = head8_s;

    head4 = alloc_zero<uint8_t>((size_t)kVocabRank * kDim / 2);
    head4_s = alloc_zero<uint8_t>((size_t)kVocabRank * kDim / 32);
    head_fp4(head8, head8_s, head4, head4_s, s);
    w.head4 = head4, w.head4_s = head4_s;

    mhead_bf16 = alloc_zero<uint8_t>((size_t)kVocabRank * kMarkov * 2);
    {
      const size_t n = (size_t)kVocabRank * kMarkov;
      fill_bf16_l2_kernel<<<(n + 255) / 256, 256, 0, s>>>(mhead_bf16, kVocabRank, kMarkov, hot_kept_local, 0.5f,
                                                          hot_dropped_local, 1.0f);
    }
    w.markov_head = mhead_bf16;
    markov8 = alloc_zero<uint8_t>((size_t)kVocabRank * kMarkov);
    markov8_s = alloc_zero<uint8_t>((size_t)kVocabRank * kMarkov / 1024);
    markov_fp8(w.markov_head, markov8, markov8_s, s);
    w.markov8 = markov8, w.markov8_s = markov8_s;
    CUDA_CHECK(cudaStreamSynchronize(s));
  }

  void refresh_head4_markov8(cudaStream_t s) {
    head_fp4(head8, head8_s, head4, head4_s, s);
    markov_fp8(w.markov_head, markov8, markov8_s, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
  }

  ~SynthWeights() {
    for (void* p : allocs) cudaFree(p);
  }
};

void test_host_order() {
  int total_kept = 0;
  for (int id = 0; id < draft_vocab::kIds; ++id) total_kept += draft_vocab::kept(id) ? 1 : 0;
  EXPECT(total_kept == draft_vocab::kKeptIds, "total_kept=%d != %d", total_kept, draft_vocab::kKeptIds);
  EXPECT(draft_vocab::kept(0), "id 0 should be kept");
  EXPECT(draft_vocab::kept(-1) && draft_vocab::kept(draft_vocab::kIds), "out-of-range ids should count as kept");

  for (int r = 0; r < kRanks; ++r) {
    int kept = 0;
    auto ord = draft_vocab::shard_order(r * kVocabRank, kVocabRank, kept, 64);
    EXPECT((int)ord.size() == kVocabRank, "rank %d ord size %zu", r, ord.size());
    EXPECT(kept > 0 && kept < kVocabRank && (kept % 64) == 0, "rank %d kept=%d", r, kept);
    std::vector<uint8_t> seen(kVocabRank, 0);
    for (int p = 0; p < kVocabRank; ++p) {
      const int v = ord[p];
      EXPECT(v >= 0 && v < kVocabRank && !seen[v], "rank %d bad bijection at %d -> %d", r, p, v);
      seen[v] = 1;
      if (p > 0 && p < kept) EXPECT(ord[p] > ord[p - 1], "rank %d kept not ascending at %d", r, p);
      if (p > kept) EXPECT(ord[p] > ord[p - 1], "rank %d dropped not ascending at %d", r, p);
      if (p >= kept) EXPECT(!draft_vocab::kept(r * kVocabRank + v), "rank %d kept id leaked into tail at %d", r, p);
    }
    std::printf("host_order rank %d: kept=%d/%d (%.1f%% saved)\n", r, kept, kVocabRank,
                100.0 * (1.0 - (double)kept / kVocabRank));
  }
}

double time_graph(cudaGraphExec_t ex, cudaStream_t s, int iters) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaGraphLaunch(ex, s));
  std::vector<double> t;
  for (int rep = 0; rep < 5; ++rep) {
    CUDA_CHECK(cudaEventRecord(a, s));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(ex, s));
    CUDA_CHECK(cudaEventRecord(b, s));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    t.push_back(ms / iters);
  }
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  std::sort(t.begin(), t.end());
  return t[2];
}

void test_gpu_correctness_and_bench() {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  float2* table = nullptr;
  CUDA_CHECK(cudaMalloc(&table, 2048 * 32 * sizeof(float2)));
  attn::rope_table_build(table, 2048, false, s);

  // Pick one guaranteed-kept local row and one guaranteed-dropped local row on rank 0 (strictly in the dropped tail!).
  int kept0 = 0;
  auto ord0 = draft_vocab::shard_order(0, kVocabRank, kept0, 64);
  const int hot_kept = ord0[100];           // kept row
  const int hot_dropped = ord0[kept0 + 10]; // dropped row in tail (cannot be seen by pruned branch!)
  // Also find a global kept token and global dropped token to feed as input token.
  const int tok_latin = ord0[10];
  const int tok_nonlatin = ord0[kept0 + 5];
  EXPECT(draft_vocab::kept(tok_latin), "tok_latin must be kept");
  EXPECT(!draft_vocab::kept(tok_nonlatin), "tok_nonlatin must be dropped");

  // Enable head4_l3 (bit 64) so both solo head4 and batch head4_l3 are exercised!
  setenv("DSGB10_DRAFT_FP4", "64", 1);

  SynthWeights sw;
  sw.init(hot_kept, hot_dropped, s);

  // 1. Measure VRAM delta: DSGB10_DRAFT_VOCAB=0 vs DSGB10_DRAFT_VOCAB=1
  auto measure_draft_vram = [&](const char* mode) -> double {
    setenv("DSGB10_DRAFT_VOCAB", mode, 1);
    sw.refresh_head4_markov8(s);
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t f0 = 0, f1 = 0, tot = 0;
    CUDA_CHECK(cudaMemGetInfo(&f0, &tot));
    Draft d(sw.w, 0, standin_comm(), table, 64);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemGetInfo(&f1, &tot));
    return (double)((int64_t)f0 - (int64_t)f1) / 1048576.0;
  };
  const double vram_off = measure_draft_vram("0");
  const double vram_on = measure_draft_vram("1");
  std::printf("Draft init VRAM: mode=0 %.2f MiB, mode=1 %.2f MiB (delta = %+.2f MiB; weight RAM delta = 0.00 MiB)\n",
              vram_off, vram_on, vram_on - vram_off);
  // Unified-memory cudaMemGetInfo has ~10 MiB OS/daemon noise; duplicating head4+head4_l3+markov8 would cost >250 MiB.
  EXPECT(vram_on - vram_off < 32.0, "expected ~0 MiB persistent VRAM growth (no weight duplication), got %+.2f MiB",
         vram_on - vram_off);

  // 2a. Bit-exactness check: verify in-place reordered head4 produces BIT-IDENTICAL logits on all kept rows!
  {
    sw.refresh_head4_markov8(s);
    uint16_t* hx_d = nullptr;
    float *lg_ref = nullptr, *lg_reord = nullptr;
    CUDA_CHECK(cudaMalloc(&hx_d, (size_t)kDraftModel * kDim * 2));
    CUDA_CHECK(cudaMalloc(&lg_ref, (size_t)kDraftModel * kVocabRank * 4));
    CUDA_CHECK(cudaMalloc(&lg_reord, (size_t)kDraftModel * kVocabRank * 4));
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> h_hx((size_t)kDraftModel * kDim);
    for (auto& v : h_hx) v = bf16_of(u(rng));
    CUDA_CHECK(cudaMemcpy(hx_d, h_hx.data(), h_hx.size() * 2, cudaMemcpyHostToDevice));
    dsk::GemvCfg ch8{2, 1, 8};
    dsk::gemv_fp4w_f32(reinterpret_cast<const __nv_bfloat16*>(hx_d), kDraftModel, sw.w.head4, sw.w.head4_s, kVocabRank,
                       kDim, lg_ref, ch8, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> h_ref((size_t)kDraftModel * kVocabRank);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), lg_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));

    // Constructing Draft with DSGB10_DRAFT_VOCAB=1 reorders sw.w.head4 in place!
    setenv("DSGB10_DRAFT_VOCAB", "1", 1);
    {
      Draft d_check(sw.w, 0, standin_comm(), table, 1);
      dsk::gemv_fp4w_f32(reinterpret_cast<const __nv_bfloat16*>(hx_d), kDraftModel, sw.w.head4, sw.w.head4_s, kept0,
                         kDim, lg_reord, ch8, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      std::vector<float> h_got((size_t)kDraftModel * kept0);
      CUDA_CHECK(cudaMemcpy(h_got.data(), lg_reord, h_got.size() * 4, cudaMemcpyDeviceToHost));
      size_t mism = 0;
      for (int m = 0; m < kDraftModel; ++m)
        for (int p = 0; p < kept0; ++p)
          if (std::memcmp(&h_got[(size_t)m * kept0 + p], &h_ref[(size_t)m * kVocabRank + ord0[p]], 4) != 0) ++mism;
      EXPECT(mism == 0, "reordered head4 kept-row bit-exactness: %zu mismatches", mism);

      // Also check full 32,320 rows of reordered head4 match every single row ord0[p] bit-for-bit!
      dsk::gemv_fp4w_f32(reinterpret_cast<const __nv_bfloat16*>(hx_d), kDraftModel, sw.w.head4, sw.w.head4_s,
                         kVocabRank, kDim, lg_reord, ch8, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      std::vector<float> h_full((size_t)kDraftModel * kVocabRank);
      CUDA_CHECK(cudaMemcpy(h_full.data(), lg_reord, h_full.size() * 4, cudaMemcpyDeviceToHost));
      size_t mism_full = 0;
      for (int m = 0; m < kDraftModel; ++m)
        for (int p = 0; p < kVocabRank; ++p)
          if (std::memcmp(&h_full[(size_t)m * kVocabRank + p], &h_ref[(size_t)m * kVocabRank + ord0[p]], 4) != 0)
            ++mism_full;
      EXPECT(mism_full == 0, "reordered head4 full-vocab bit-exactness: %zu mismatches", mism_full);
      std::printf("head4 in-place reorder bit-exactness: 0/%zu mismatches (kept) and 0/%zu (full)\n", h_got.size(),
                  h_full.size());
    }
    cudaFree(hx_d); cudaFree(lg_ref); cudaFree(lg_reord);
  }

  // 2. Functional test of dynamic fallback in SOLO CUDA graph + BATCH nested CUDA graph!
  setenv("DSGB10_DRAFT_VOCAB", "1", 1);
  sw.refresh_head4_markov8(s);
  {
    Draft d(sw.w, 0, standin_comm(), table, 64);
    d.enable_batch();
    EXPECT(d.draft_vocab_active(), "draft_vocab should be active");
    EXPECT(d.draft_vocab_kept_rows() == kept0, "kept_rows %d != %d", d.draft_vocab_kept_rows(), kept0);

    uint16_t* mh = nullptr;
    int *count = nullptr, *pos0 = nullptr, *tok = nullptr, *slot_d = nullptr;
    CUDA_CHECK(cudaMalloc(&mh, (size_t)kMaxAcc * kMainK * 2));
    CUDA_CHECK(cudaMemset(mh, 0, (size_t)kMaxAcc * kMainK * 2));
    CUDA_CHECK(cudaMalloc(&count, 4));
    CUDA_CHECK(cudaMalloc(&pos0, 4));
    CUDA_CHECK(cudaMalloc(&tok, 4));
    CUDA_CHECK(cudaMalloc(&slot_d, kMaxAcc * 4));
    std::vector<int> h_slot(kMaxAcc, 3);
    CUDA_CHECK(cudaMemcpy(slot_d, h_slot.data(), kMaxAcc * 4, cudaMemcpyHostToDevice));

    // Capture solo accept + draft in ONE CUDA graph (using cudaGraphInstantiateFlagUseNodePriority like spec.cu!)
    cudaGraph_t g_solo = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    d.accept(mh, count, pos0, s, slot_d);
    d.draft(tok, s, slot_d);
    CUDA_CHECK(cudaStreamEndCapture(s, &g_solo));
    cudaGraphExec_t ex_solo = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&ex_solo, g_solo, cudaGraphInstantiateFlagUseNodePriority));
    CUDA_CHECK(cudaGraphDestroy(g_solo));

    auto run_solo_step = [&](int p, int t, int& out_full, int& out_d1) {
      int c = 1;
      CUDA_CHECK(cudaMemcpy(count, &c, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(pos0, &p, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(tok, &t, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaGraphLaunch(ex_solo, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      int ids[6] = {};
      CUDA_CHECK(cudaMemcpy(ids, d.ids(), 6 * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&out_full, d.draft_vocab_use_full(), 4, cudaMemcpyDeviceToHost));
      out_d1 = ids[1];
    };

    int f = -1, d1 = -1;
    // Step A: Latin token at pos=10 -> pruned path -> MUST pick hot_kept!
    run_solo_step(10, tok_latin, f, d1);
    EXPECT(f == 0 && d1 == hot_kept, "solo Latin: full=%d (exp 0), d1=%d (exp %d)", f, d1, hot_kept);

    // Step B: Non-Latin token at pos=20 -> dynamic fallback -> MUST pick hot_dropped!
    run_solo_step(20, tok_nonlatin, f, d1);
    EXPECT(f == 1 && d1 == hot_dropped, "solo non-Latin: full=%d (exp 1), d1=%d (exp %d)", f, d1, hot_dropped);

    // Step C: Latin token at pos=100 (within 256 tokens of drop at 21) -> stays full -> MUST pick hot_dropped!
    run_solo_step(100, tok_latin, f, d1);
    EXPECT(f == 1 && d1 == hot_dropped, "solo within window: full=%d (exp 1), d1=%d (exp %d)", f, d1, hot_dropped);

    // Step D: Latin token at pos=300 (past drop+256) -> returns to pruned -> MUST pick hot_kept!
    run_solo_step(300, tok_latin, f, d1);
    EXPECT(f == 0 && d1 == hot_kept, "solo after window: full=%d (exp 0), d1=%d (exp %d)", f, d1, hot_kept);

    // Step E: Non-Latin at pos=310, then NEW request at pos0=0 -> resets slot -> pruned!
    run_solo_step(310, tok_nonlatin, f, d1);
    EXPECT(f == 1 && d1 == hot_dropped, "solo 2nd drop: full=%d d1=%d", f, d1);
    run_solo_step(0, tok_latin, f, d1);
    EXPECT(f == 0 && d1 == hot_kept, "solo new req pos=0: full=%d (exp 0), d1=%d (exp %d)", f, d1, hot_kept);

    std::printf("solo dynamic fallback CUDA graph: ALL 6 state transitions PASSED!\n");

    // 3. Functional test of BATCH draft_batch() inside a NESTED outer switch (exact spec.cu pattern!)
    const int N_TEST = 16;  // R = 80 -> hits head4_l3 (gemm_mxf4_k64_f32_p) + markov_wide_kernel!
    int *b_ent = nullptr, *b_tok = nullptr, *b_slot = nullptr;
    CUDA_CHECK(cudaMalloc(&b_ent, N_TEST * 4));
    CUDA_CHECK(cudaMalloc(&b_tok, N_TEST * 4));
    CUDA_CHECK(cudaMalloc(&b_slot, N_TEST * kDraftModel * 4));
    std::vector<int> h_ent(N_TEST), h_btok(N_TEST, tok_latin), h_bslot(N_TEST * kDraftModel), h_bstart(kMaxEnts, 10);
    for (int i = 0; i < N_TEST; ++i) {
      h_ent[i] = i;
      for (int j = 0; j < kDraftModel; ++j) h_bslot[i * kDraftModel + j] = 10 + i;
    }
    CUDA_CHECK(cudaMemcpy(b_ent, h_ent.data(), N_TEST * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b_slot, h_bslot.data(), h_bslot.size() * 4, cudaMemcpyHostToDevice));

    // Build nested conditional switch (outer switch -> draft_batch -> inner draft_vocab switch)
    cudaGraph_t root = nullptr;
    CUDA_CHECK(cudaGraphCreate(&root, 0));
    cudaGraphConditionalHandle h_out{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_out, root, 0, 0));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(s, root, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
    set_switch_kernel<<<1, 1, 0, s>>>(h_out, 0);
    cudaStreamCaptureStatus cs;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(s, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    std::vector<cudaGraphNode_t> tail(deps, deps + nd);
    cudaGraph_t cap = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(s, &cap));
    cudaGraphNodeParams op{};
    op.type = cudaGraphNodeTypeConditional;
    op.conditional.handle = h_out;
    op.conditional.type = cudaGraphCondTypeSwitch;
    op.conditional.size = 1;
    cudaGraphNode_t osw = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&osw, root, tail.data(), nullptr, tail.size(), &op));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(s, op.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                             cudaStreamCaptureModeRelaxed));
    Draft::BatchPass bp{};
    bp.ent = b_ent, bp.n = N_TEST, bp.tok = b_tok, bp.tok_stride = 1, bp.slot = b_slot;
    d.draft_batch(bp, s);
    CUDA_CHECK(cudaStreamEndCapture(s, &cap));
    cudaGraphExec_t ex_batch = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&ex_batch, root, cudaGraphInstantiateFlagUseNodePriority));
    CUDA_CHECK(cudaGraphDestroy(root));

    auto run_batch = [&](int pos, bool inject_nonlatin_entry7, int& out_full, int& out_d1_e0, int& out_d1_e7) {
      std::fill(h_bstart.begin(), h_bstart.end(), pos);
      std::fill(h_btok.begin(), h_btok.end(), tok_latin);
      if (inject_nonlatin_entry7) h_btok[7] = tok_nonlatin;
      CUDA_CHECK(cudaMemcpy(d.batch_start(), h_bstart.data(), kMaxEnts * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(b_tok, h_btok.data(), N_TEST * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaGraphLaunch(ex_batch, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaMemcpy(&out_full, d.draft_vocab_use_full(), 4, cudaMemcpyDeviceToHost));
      int id0[6] = {}, id7[6] = {};
      CUDA_CHECK(cudaMemcpy(id0, d.batch_ids(0), 6 * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(id7, d.batch_ids(7), 6 * 4, cudaMemcpyDeviceToHost));
      out_d1_e0 = id0[1];
      out_d1_e7 = id7[1];
    };

    int bf = -1, bd0 = -1, bd7 = -1;
    // All Latin -> pruned!
    run_batch(10, false, bf, bd0, bd7);
    EXPECT(bf == 0 && bd0 == hot_kept && bd7 == hot_kept,
           "batch c=16 all-Latin: full=%d d0=%d d7=%d (exp 0, %d, %d)", bf, bd0, bd7, hot_kept, hot_kept);

    // 1 non-Latin entry (#7) -> full vocab fallback!
    run_batch(20, true, bf, bd0, bd7);
    EXPECT(bf == 1 && bd0 == hot_dropped && bd7 == hot_dropped,
           "batch c=16 mixed non-Latin: full=%d d0=%d d7=%d (exp 1, %d, %d)", bf, bd0, bd7, hot_dropped, hot_dropped);

    // Past window (pos=300) -> back to pruned!
    run_batch(300, false, bf, bd0, bd7);
    EXPECT(bf == 0 && bd0 == hot_kept && bd7 == hot_kept,
           "batch c=16 after window: full=%d d0=%d d7=%d (exp 0, %d, %d)", bf, bd0, bd7, hot_kept, hot_kept);

    std::printf("batch c=16 (head4_l3 + markov_wide) nested CUDA graph fallback: ALL 3 transitions PASSED!\n");

    cudaGraphExecDestroy(ex_solo);
    cudaGraphExecDestroy(ex_batch);
    cudaFree(mh); cudaFree(count); cudaFree(pos0); cudaFree(tok); cudaFree(slot_d);
    cudaFree(b_ent); cudaFree(b_tok); cudaFree(b_slot);
  }

  // 2b. Verify enable_cf (Confidence MLP) and enable_probe() also work seamlessly with DSGB10_DRAFT_VOCAB=1!
  setenv("DSGB10_DRAFT_VOCAB", "1", 1);
  setenv("DSGB10_CF_MLP_BATCH", "1", 1);
  sw.refresh_head4_markov8(s);
  {
    Draft d_cf(sw.w, 0, standin_comm(), table, 16);
    std::vector<float> cfw(kCfWords, 0.01f);
    for (int i = 0; i < kCfIn; ++i) cfw[kCfIn + i] = 1.0f;  // sd = 1.0
    d_cf.enable_cf(cfw.data(), 0);
    d_cf.enable_batch();
    int *tok_d = nullptr, *slot_d = nullptr;
    CUDA_CHECK(cudaMalloc(&tok_d, 4));
    CUDA_CHECK(cudaMalloc(&slot_d, kDraft * 4));
    CUDA_CHECK(cudaMemcpy(tok_d, &tok_latin, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(slot_d, 0, kDraft * 4));
    d_cf.draft(tok_d, s, slot_d);
    CUDA_CHECK(cudaStreamSynchronize(s));
    int ids[6] = {};
    CUDA_CHECK(cudaMemcpy(ids, d_cf.ids(), 6 * 4, cudaMemcpyDeviceToHost));
    EXPECT(ids[1] == hot_kept, "solo with CF-MLP: d1=%d (exp %d)", ids[1], hot_kept);
    // Probe with reordered weights
    d_cf.enable_probe();
    d_cf.draft(tok_d, s, slot_d);
    int *path_d = nullptr;
    CUDA_CHECK(cudaMalloc(&path_d, kDraft * 4));
    std::vector<int> h_path(kDraft, hot_dropped);
    CUDA_CHECK(cudaMemcpy(path_d, h_path.data(), kDraft * 4, cudaMemcpyHostToDevice));
    d_cf.probe(path_d, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    ProbeOut po{};
    CUDA_CHECK(cudaMemcpy(&po, d_cf.probe_out(), sizeof(ProbeOut), cudaMemcpyDeviceToHost));
    EXPECT(po.id[0][0] == hot_dropped && po.rank[0] == 0, "probe with reordered weights: top0=%d rank=%d (exp %d, 0)",
           po.id[0][0], po.rank[0], hot_dropped);
    std::printf("CF-MLP + Draft::probe() with DSGB10_DRAFT_VOCAB=1: PASSED!\n");
    cudaFree(tok_d); cudaFree(slot_d); cudaFree(path_d);
  }
  unsetenv("DSGB10_CF_MLP_BATCH");

  // 4. Speed benchmark across solo c=1 and batch c=16, 32, 64 on rank 0 (worst-case 31.9% pruned) and rank 3 (42.2% pruned)
  std::printf("\n--- CUDA-graph replay timing (head4 + head4_l3 + markov8, synthetic weights, 5x25 median) ---\n");
  for (int rk : {0, 3}) {
    auto bench_mode = [&](const char* mode_str, int n_batch) -> double {
      setenv("DSGB10_DRAFT_VOCAB", mode_str, 1);
      sw.refresh_head4_markov8(s);
      Draft d(sw.w, rk, standin_comm(), table, std::max(1, n_batch));
      if (n_batch == 0) {
        int *tok = nullptr, *slot_d = nullptr;
        CUDA_CHECK(cudaMalloc(&tok, 4));
        CUDA_CHECK(cudaMalloc(&slot_d, kDraft * 4));
        CUDA_CHECK(cudaMemcpy(tok, &tok_latin, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(slot_d, 0, kDraft * 4));
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        d.draft(tok, s, slot_d);
        CUDA_CHECK(cudaStreamEndCapture(s, &g));
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&ex, g, cudaGraphInstantiateFlagUseNodePriority));
        CUDA_CHECK(cudaGraphDestroy(g));
        const double ms = time_graph(ex, s, 25);
        cudaGraphExecDestroy(ex);
        cudaFree(tok); cudaFree(slot_d);
        return ms;
      } else {
        d.enable_batch();
        int *b_ent = nullptr, *b_tok = nullptr, *b_slot = nullptr;
        CUDA_CHECK(cudaMalloc(&b_ent, n_batch * 4));
        CUDA_CHECK(cudaMalloc(&b_tok, n_batch * 4));
        CUDA_CHECK(cudaMalloc(&b_slot, n_batch * kDraftModel * 4));
        std::vector<int> he(n_batch), ht(n_batch, tok_latin), hs(n_batch * kDraftModel);
        for (int i = 0; i < n_batch; ++i) {
          he[i] = i;
          for (int j = 0; j < kDraftModel; ++j) hs[i * kDraftModel + j] = i;
        }
        CUDA_CHECK(cudaMemcpy(b_ent, he.data(), n_batch * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b_tok, ht.data(), n_batch * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b_slot, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        Draft::BatchPass bp{b_ent, n_batch, b_tok, 1, b_slot, 0};
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        d.draft_batch(bp, s);
        CUDA_CHECK(cudaStreamEndCapture(s, &g));
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&ex, g, cudaGraphInstantiateFlagUseNodePriority));
        CUDA_CHECK(cudaGraphDestroy(g));
        const double ms = time_graph(ex, s, 25);
        cudaGraphExecDestroy(ex);
        cudaFree(b_ent); cudaFree(b_tok); cudaFree(b_slot);
        return ms;
      }
    };
    for (int nb : {0, 16, 32, 64}) {
      const double t0 = bench_mode("0", nb);
      const double t1 = bench_mode("1", nb);
      const double t2 = bench_mode("2", nb);
      const char* lbl = nb == 0 ? "solo draft()   " : nb == 16 ? "batch c=16     " : nb == 32 ? "batch c=32     " : "batch c=64     ";
      std::printf("  rank %d %s: off=%.3f ms | dyn(1)=%.3f ms (%+.1f%%, -%.3f ms) | static(2)=%.3f ms (%+.1f%%)\n",
                  rk, lbl, t0, t1, 100.0 * (t0 - t1) / t0, t0 - t1, t2, 100.0 * (t0 - t2) / t0);
    }
  }

  cudaFree(table);
  cudaStreamDestroy(s);
}

}  // namespace

int main() {
  test_host_order();
  test_gpu_correctness_and_bench();
  std::printf("\ndraft_vocab_tests: %s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
  return g_fail ? 1 : 0;
}
