// Standalone 0-ULP parity & CUDA-graph latency test for dsk::lmhead_g16_finish_direct.
// Verifies lmhead_g16_finish_direct vs lmhead_g16_finish + reference exact argmax across:
//   - R = 1, 2, 3, 4, 6, 8 (and R = 16, 32)
//   - greedy, Gumbel (T=0.6, 0.8, 1.0), no_cjk, fallback_all (multi-CTA > 8 survivors),
//     empty-rank (n_surv == 0), both kBF16X-coded and raw L2-tiled BF16 heads,
//     and local_win == gcand aliasing
//   - 0 mismatches on token ID and 0 bit diffs on score, plus CUDA-graph latency vs lmhead_g16_finish.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/lmhead_g16.h"
#include "model/cjk_ban_mask.h"

namespace {

constexpr int kN = 32320;
constexpr int kK = 5120;

__host__ __device__ __forceinline__ uint64_t ref_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}

__host__ __device__ __forceinline__ float ref_gumbel(uint64_t h) {
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}

__global__ void k_dump_cjk(uint8_t* out, int vocab0, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) out[i] = cjk_mask::is_banned(vocab0 + i) ? 1 : 0;
}

__global__ void k_gen_bf16_gauss(uint16_t* out, size_t n, float sigma, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint64_t h = ref_mix64(seed + i * 0x9E3779B97F4A7C15ull);
    const float u0 = (float)(uint16_t)(h) * (1.0f / 65536.0f) - 0.5f;
    const float u1 = (float)(uint16_t)(h >> 16) * (1.0f / 65536.0f) - 0.5f;
    const float u2 = (float)(uint16_t)(h >> 32) * (1.0f / 65536.0f) - 0.5f;
    const float u3 = (float)(uint16_t)(h >> 48) * (1.0f / 65536.0f) - 0.5f;
    const float v = (u0 + u1 + u2 + u3) * (1.7320508f * sigma);
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    out[i] = *reinterpret_cast<const uint16_t*>(&b);
  }
}

__global__ void k_inject_peaks(__nv_bfloat16* x, const uint16_t* w_rowmajor, int R, int N, int K, float alpha) {
  const int m = blockIdx.x;
  const int k = threadIdx.x;
  if (m >= R) return;
  const int target_v = (m * 997 + 137) % N;
  const int runner_v = (m * 997 + 503) % N;
  for (int i = k; i < K; i += blockDim.x) {
    const float xv = __bfloat162float(x[(size_t)m * K + i]);
    const uint16_t w1 = w_rowmajor[(size_t)target_v * K + i];
    const uint16_t w2 = w_rowmajor[(size_t)runner_v * K + i];
    const float f1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w1));
    const float f2 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w2));
    x[(size_t)m * K + i] = __float2bfloat16_rn(xv + alpha * f1 + (0.65f * alpha) * f2);
  }
}

void ref_exact_logits(const __nv_bfloat16* x, int R, const uint8_t* head_x, int N, int K,
                      float* out, cudaStream_t st) {
  const dsk::GemvCfg cfg{2, 1, 8, true, true};
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int m = std::min(8, R - r0);
    dsk::gemv_bf16x(x + (size_t)r0 * K, m, head_x, N, K, out + (size_t)r0 * N, nullptr, cfg, st);
  }
}

comm::ArgMax host_argmax_row(const float* logits_row, int N, int vocab0, const dsk::LmHeadG16Row& rc,
                             const std::vector<uint8_t>& cjk_banned) {
  const bool use_gum = ((rc.flags & dsk::kG16FlagGumbel) != 0u) && std::isfinite(rc.invT) && rc.invT > 0.0f;
  const bool no_cjk = (rc.flags & dsk::kG16FlagNoCjk) != 0u;
  comm::ArgMax best{-INFINITY, INT_MAX};
  for (int i = 0; i < N; ++i) {
    if (no_cjk && cjk_banned[i]) continue;
    const float y = logits_row[i];
    if (!(y > -INFINITY)) continue;
    const int gid = vocab0 + i;
    const float sc =
        use_gum ? (y * rc.invT + ref_gumbel(ref_mix64(rc.gumbel_base + (uint64_t)(uint32_t)gid * 0xD1B54A32D192ED03ull)))
                : y;
    if (sc > best.v || (sc == best.v && gid < best.i)) {
      best.v = sc;
      best.i = gid;
    }
  }
  return best;
}

uint32_t fbits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return u;
}

template <class Fn>
double bench_graph_ms(cudaStream_t st, Fn&& fn, int warmup = 10, int iters = 100) {
  for (int i = 0; i < warmup; ++i) fn(st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaGraph_t g;
  cudaGraphExec_t exec;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < iters; ++i) fn(st);
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  std::vector<double> ts;
  for (int r = 0; r < 7; ++r) {
    CUDA_CHECK(cudaEventRecord(a, st));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaEventRecord(b, st));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    ts.push_back((double)ms / iters);
  }
  std::sort(ts.begin(), ts.end());
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(g);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return ts[ts.size() / 2];
}

}  // namespace

int main() {
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== test_lmhead_direct on %s (SM %d.%d, %d SMs) ===\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  const int vocab0 = 32320;  // non-zero rank offset (rank 1)

  uint16_t* head_rm = nullptr;
  uint8_t* head_l2 = nullptr;
  CUDA_CHECK(cudaMalloc(&head_rm, (size_t)kN * kK * 2));
  CUDA_CHECK(cudaMalloc(&head_l2, (size_t)kN * kK * 2));
  k_gen_bf16_gauss<<<512, 256, 0, st>>>(head_rm, (size_t)kN * kK, 0.02f, 0x123456789ABCDEF0ull);
  CUDA_CHECK(cudaGetLastError());
  dsk::tile_fp8(reinterpret_cast<const uint8_t*>(head_rm), head_l2, kN, kK * 2, st);

  size_t bf16x_bytes = 0;
  int bf16x_raw = 0;
  uint8_t* head_x = dsk::bf16x_encode(head_l2, kN, kK, &bf16x_bytes, &bf16x_raw, st);

  dsk::LmHeadG16 g16{};
  dsk::lmhead_g16_build(head_l2, kN, kK, 32, &g16, st, true);

  // Activations X [32, 5120]: rows 0..23 peaked, rows 24..31 flat Gaussian (stress case with many survivors)
  __nv_bfloat16* x_d = nullptr;
  __nv_bfloat16* x_bench_d = nullptr;
  CUDA_CHECK(cudaMalloc(&x_d, (size_t)32 * kK * 2));
  CUDA_CHECK(cudaMalloc(&x_bench_d, (size_t)32 * kK * 2));
  k_gen_bf16_gauss<<<256, 256, 0, st>>>(reinterpret_cast<uint16_t*>(x_d), (size_t)32 * kK, 0.8f, 0xFEDCBA9876543210ull);
  CUDA_CHECK(cudaMemcpyAsync(x_bench_d, x_d, (size_t)32 * kK * 2, cudaMemcpyDeviceToDevice, st));
  k_inject_peaks<<<24, 256, 0, st>>>(x_d, head_rm, 24, kN, kK, 10.0f);
  k_inject_peaks<<<32, 256, 0, st>>>(x_bench_d, head_rm, 32, kN, kK, 10.0f);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFree(head_rm));

  std::vector<uint8_t> cjk_banned(kN);
  {
    uint8_t* cjk_d = nullptr;
    CUDA_CHECK(cudaMalloc(&cjk_d, kN));
    k_dump_cjk<<<(kN + 255) / 256, 256, 0, st>>>(cjk_d, vocab0, kN);
    CUDA_CHECK(cudaMemcpyAsync(cjk_banned.data(), cjk_d, kN, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaFree(cjk_d));
  }

  float* ref_logits_d = nullptr;
  float* g16_logits_d = nullptr;
  comm::ArgMax* cand_d = nullptr;
  comm::ArgMax* win_d = nullptr;
  CUDA_CHECK(cudaMalloc(&ref_logits_d, (size_t)32 * kN * 4));
  CUDA_CHECK(cudaMalloc(&g16_logits_d, (size_t)32 * kN * 4));
  CUDA_CHECK(cudaMalloc(&cand_d, 32 * sizeof(comm::ArgMax)));
  CUDA_CHECK(cudaMalloc(&win_d, 32 * sizeof(comm::ArgMax)));

  ref_exact_logits(x_d, 32, head_x, kN, kK, ref_logits_d, st);
  std::vector<float> ref_logits((size_t)32 * kN);
  CUDA_CHECK(cudaMemcpyAsync(ref_logits.data(), ref_logits_d, ref_logits.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  // 1. Exact 0-ULP parity across R = 1, 2, 3, 4, 6, 8, 16, 32
  std::printf("[1] 0-ULP parity: lmhead_g16_finish_direct vs lmhead_g16_finish & reference exact argmax\n");
  const int test_Rs[] = {1, 2, 3, 4, 6, 8, 16, 32};
  int total_rows_checked = 0;
  for (int R : test_Rs) {
    const int R_pad = (R + 1) & ~1;
    // mode 0: pure greedy (kBF16X)
    // mode 1: Gumbel T=0.8 (kBF16X)
    // mode 2: Gumbel T=0.6 + no_cjk (raw L2-tiled BF16)
    // mode 3: mixed greedy/Gumbel + no_cjk + local_win aliases gcand
    // mode 4: fallback_all (all 32,320 rows survive -> exercises multi-CTA reduction path!)
    for (int mode = 0; mode < 5; ++mode) {
      std::vector<dsk::LmHeadG16Row> rows_h(R);
      for (int m = 0; m < R; ++m) {
        dsk::LmHeadG16Row rc{};
        rc.force_vocab_id = -1;
        if (mode == 0) {
          rc.invT = 1.0f;
          rc.flags = 0u;
        } else if (mode == 1) {
          rc.gumbel_base = ref_mix64(0xCAFEBABE00000000ull + (uint64_t)m) ^ ((uint64_t)(100 + m) * 0x9E3779B97F4A7C15ull);
          rc.invT = 1.0f / 0.8f;
          rc.flags = dsk::kG16FlagGumbel;
        } else if (mode == 2) {
          rc.gumbel_base = ref_mix64(0x13579BDF00000000ull + (uint64_t)m) ^ ((uint64_t)(250 + m) * 0x9E3779B97F4A7C15ull);
          rc.invT = 1.0f / 0.6f;
          rc.flags = dsk::kG16FlagGumbel | dsk::kG16FlagNoCjk;
        } else if (mode == 3) {
          rc.gumbel_base = ref_mix64(0xDEAD0000BEEF0000ull + (uint64_t)m) ^ ((uint64_t)(777 + m) * 0x9E3779B97F4A7C15ull);
          const float T = (m % 3 == 0) ? 0.0f : ((m % 3 == 1) ? 0.7f : 1.0f);
          rc.invT = T > 0.0f ? (1.0f / T) : 1.0f;
          rc.flags = (T > 0.0f ? dsk::kG16FlagGumbel : 0u) | ((m & 1) ? dsk::kG16FlagNoCjk : 0u);
        } else {
          rc.gumbel_base = ref_mix64(0xFACEFEED00000000ull + (uint64_t)m) ^ ((uint64_t)(42 + m) * 0x9E3779B97F4A7C15ull);
          rc.invT = (m & 1) ? (1.0f / 0.9f) : 1.0f;
          rc.flags = dsk::kG16FlagFallbackAll | ((m & 1) ? dsk::kG16FlagGumbel : 0u) | ((m % 3 == 0) ? dsk::kG16FlagNoCjk : 0u);
        }
        rows_h[m] = rc;
      }
      CUDA_CHECK(cudaMemcpyAsync(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice, st));

      const bool head_coded = (mode != 2);
      const uint8_t* hptr = head_coded ? head_x : head_l2;

      // Path A: existing lmhead_g16_finish into logits
      dsk::lmhead_g16_stage1(g16, x_d, R, R_pad, hptr, head_coded, vocab0, g16.rows_d, cand_d, st);
      dsk::lmhead_g16_finish(g16, x_d, R, hptr, head_coded, vocab0, g16.rows_d, cand_d, g16_logits_d, st);
      std::vector<float> fin_logits((size_t)R * kN);
      CUDA_CHECK(cudaMemcpyAsync(fin_logits.data(), g16_logits_d, fin_logits.size() * 4, cudaMemcpyDeviceToHost, st));

      // Path B: new lmhead_g16_finish_direct directly into local_win
      comm::ArgMax* out_win = (mode == 3) ? cand_d : win_d;  // mode 3 tests local_win == gcand aliasing
      dsk::lmhead_g16_stage1(g16, x_d, R, R_pad, hptr, head_coded, vocab0, g16.rows_d, cand_d, st);
      dsk::lmhead_g16_finish_direct(g16, x_d, R, R_pad, hptr, head_coded, vocab0, g16.rows_d, cand_d, out_win, st);
      std::vector<comm::ArgMax> got_win(R_pad);
      CUDA_CHECK(cudaMemcpyAsync(got_win.data(), out_win, R_pad * sizeof(comm::ArgMax), cudaMemcpyDeviceToHost, st));
      int32_t surv[3] = {-1, -1, -1};
      CUDA_CHECK(cudaMemcpyAsync(surv, g16.n_surv, 12, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      if (surv[2] != 0) {
        std::fprintf(stderr, "FAIL: n_surv[2] not reset to 0 (got %d) at R=%d mode=%d\n", surv[2], R, mode);
        return 1;
      }

      for (int m = 0; m < R; ++m) {
        const comm::ArgMax w_ref = host_argmax_row(&ref_logits[(size_t)m * kN], kN, vocab0, rows_h[m], cjk_banned);
        const comm::ArgMax w_fin = host_argmax_row(&fin_logits[(size_t)m * kN], kN, vocab0, rows_h[m], cjk_banned);
        const comm::ArgMax w_dir = got_win[m];
        if (w_dir.i != w_ref.i || fbits(w_dir.v) != fbits(w_ref.v) ||
            w_dir.i != w_fin.i || fbits(w_dir.v) != fbits(w_fin.v)) {
          std::fprintf(stderr,
                       "FAIL R=%d mode=%d row=%d: ref=(%d, 0x%08x %.6f) fin=(%d, 0x%08x %.6f) dir=(%d, 0x%08x %.6f)\n",
                       R, mode, m, w_ref.i, fbits(w_ref.v), w_ref.v, w_fin.i, fbits(w_fin.v), w_fin.v,
                       w_dir.i, fbits(w_dir.v), w_dir.v);
          return 1;
        }
        ++total_rows_checked;
      }
      for (int m = R; m < R_pad; ++m) {
        if (got_win[m].i != INT_MAX || !std::isinf(got_win[m].v) || !(got_win[m].v < 0.0f)) {
          std::fprintf(stderr, "FAIL padding row m=%d at R=%d R_pad=%d: got=(%d, %g)\n",
                       m, R, R_pad, got_win[m].i, got_win[m].v);
          return 1;
        }
      }
    }
    std::printf("    R=%2d (R_pad=%2d): greedy / gumbel / no_cjk / alias / fallback_all -> 0 token mismatches, 0 bit diffs\n",
                R, R_pad);
  }
  std::printf("    Total rows verified bit-exact: %d\n", total_rows_checked);

  // 2. Empty-rank test (n_surv == 0) AND partial-empty-row test (some rows 0 survivors, others > 0 survivors)
  std::printf("[2] Empty-rank (n_surv == 0) and mixed empty/non-empty rows:\n");
  for (int R : {1, 2, 3, 4, 6, 8}) {
    const int R_pad = (R + 1) & ~1;
    std::vector<dsk::LmHeadG16Row> rows_h(R);
    for (int m = 0; m < R; ++m) rows_h[m] = dsk::LmHeadG16Row{0ull, 1.0f, 0u, -1, 0};
    CUDA_CHECK(cudaMemcpyAsync(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice, st));

    // Case 2a: all rows pruned (n_surv == 0)
    dsk::lmhead_g16_stage1(g16, x_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, st);
    std::vector<comm::ArgMax> hi(R_pad, comm::ArgMax{1e6f, 0});
    CUDA_CHECK(cudaMemcpyAsync(cand_d, hi.data(), R_pad * sizeof(comm::ArgMax), cudaMemcpyHostToDevice, st));
    dsk::lmhead_g16_finish_direct(g16, x_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, win_d, st);
    std::vector<comm::ArgMax> got(R_pad);
    int32_t surv[2] = {-1, -1};
    CUDA_CHECK(cudaMemcpyAsync(got.data(), win_d, R_pad * sizeof(comm::ArgMax), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(surv, g16.n_surv, 8, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (surv[0] != 0 || surv[1] != 0) {
      std::fprintf(stderr, "FAIL empty-rank R=%d: expected surv=0/0, got %d/%d\n", R, surv[0], surv[1]);
      return 1;
    }
    for (int m = 0; m < R_pad; ++m) {
      if (got[m].i != INT_MAX || !std::isinf(got[m].v) || !(got[m].v < 0.0f)) {
        std::fprintf(stderr, "FAIL empty-rank R=%d row=%d: got=(%d, %g)\n", R, m, got[m].i, got[m].v);
        return 1;
      }
    }

    // Case 2b: even rows pruned by other rank (+1e6), odd rows survive locally
    if (R >= 2) {
      dsk::lmhead_g16_stage1(g16, x_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, st);
      std::vector<comm::ArgMax> mixed(R_pad);
      CUDA_CHECK(cudaMemcpyAsync(mixed.data(), cand_d, R_pad * sizeof(comm::ArgMax), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int m = 0; m < R; m += 2) mixed[m] = comm::ArgMax{1e6f, 0};
      CUDA_CHECK(cudaMemcpyAsync(cand_d, mixed.data(), R_pad * sizeof(comm::ArgMax), cudaMemcpyHostToDevice, st));
      dsk::lmhead_g16_finish_direct(g16, x_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, win_d, st);
      CUDA_CHECK(cudaMemcpyAsync(got.data(), win_d, R_pad * sizeof(comm::ArgMax), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int m = 0; m < R; ++m) {
        if ((m & 1) == 0) {
          if (got[m].i != INT_MAX || !std::isinf(got[m].v) || !(got[m].v < 0.0f)) {
            std::fprintf(stderr, "FAIL mixed-empty R=%d row=%d expected sentinel, got=(%d, %g)\n", R, m, got[m].i, got[m].v);
            return 1;
          }
        } else {
          const comm::ArgMax w_ref = host_argmax_row(&ref_logits[(size_t)m * kN], kN, vocab0, rows_h[m], cjk_banned);
          if (got[m].i != w_ref.i || fbits(got[m].v) != fbits(w_ref.v)) {
            std::fprintf(stderr, "FAIL mixed-empty R=%d row=%d ref=(%d, 0x%08x) got=(%d, 0x%08x)\n",
                         R, m, w_ref.i, fbits(w_ref.v), got[m].i, fbits(got[m].v));
            return 1;
          }
        }
      }
    }
  }
  std::printf("    All empty-rank & mixed-empty cases PASS!\n");

  // 3. CUDA-graph latency comparison: lmhead_g16_finish_direct vs lmhead_g16_finish
  std::printf("\n[3] CUDA-Graph Latency: lmhead_g16_finish_direct vs lmhead_g16_finish (Gumbel T=0.8):\n");
  std::printf("  %4s | %12s | %12s | %10s | %10s\n", "R", "finish (ms)", "direct (ms)", "saved (us)", "surv1/2");
  std::printf("  -----+--------------+--------------+------------+-----------\n");
  for (int R : {1, 2, 3, 4, 6, 8}) {
    const int R_pad = (R + 1) & ~1;
    std::vector<dsk::LmHeadG16Row> rows_h(R);
    for (int m = 0; m < R; ++m) {
      rows_h[m] = dsk::LmHeadG16Row{
          ref_mix64(0xCAFEBABE00000000ull + (uint64_t)m) ^ ((uint64_t)(100 + m) * 0x9E3779B97F4A7C15ull),
          1.0f / 0.8f, dsk::kG16FlagGumbel, -1, 0};
    }
    CUDA_CHECK(cudaMemcpy(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice));

    dsk::lmhead_g16_stage1(g16, x_bench_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, st);
    dsk::lmhead_g16_finish_direct(g16, x_bench_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, win_d, st);
    int32_t surv[2] = {};
    CUDA_CHECK(cudaMemcpyAsync(surv, g16.n_surv, 8, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    const double fin_ms = bench_graph_ms(st, [&](cudaStream_t s) {
      dsk::lmhead_g16_stage1(g16, x_bench_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, s);
      dsk::lmhead_g16_finish(g16, x_bench_d, R, head_x, true, vocab0, g16.rows_d, cand_d, g16_logits_d, s);
    });

    const double dir_ms = bench_graph_ms(st, [&](cudaStream_t s) {
      dsk::lmhead_g16_stage1(g16, x_bench_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, s);
      dsk::lmhead_g16_finish_direct(g16, x_bench_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, win_d, s);
    });

    std::printf("  %4d | %12.4f | %12.4f | %10.1f | %4d / %4d\n",
                R, fin_ms, dir_ms, (fin_ms - dir_ms) * 1000.0, surv[0], surv[1]);
  }

  CUDA_CHECK(cudaFree(head_l2));
  CUDA_CHECK(cudaFree(head_x));
  CUDA_CHECK(cudaFree(x_d));
  CUDA_CHECK(cudaFree(x_bench_d));
  CUDA_CHECK(cudaFree(ref_logits_d));
  CUDA_CHECK(cudaFree(g16_logits_d));
  CUDA_CHECK(cudaFree(cand_d));
  CUDA_CHECK(cudaFree(win_d));
  dsk::lmhead_g16_free(&g16);
  CUDA_CHECK(cudaStreamDestroy(st));

  std::printf("\nALL TESTS PASSED!\n");
  return 0;
}
