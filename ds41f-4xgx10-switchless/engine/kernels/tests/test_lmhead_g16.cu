// Standalone GPU parity, bound-tightness, CUDA-graph, and latency test for dsk::LmHeadG16.
// Adapted from knapcio/ds41-fast (MIT License).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

// Host CJK ban check mirroring model/cjk_ban_mask.h (copied from device constant table via tiny kernel)
__global__ void k_dump_cjk(uint8_t* out, int vocab0, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) out[i] = cjk_mask::is_banned(vocab0 + i) ? 1 : 0;
}

// Fast deterministic GPU Gaussian-like BF16 generator (sum of 4 uniforms -> approx N(0, sigma^2))
__global__ void k_gen_bf16_gauss(uint16_t* out, size_t n, float sigma, uint64_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t h = ref_mix64(seed + i * 0x9E3779B97F4A7C15ull);
    // 4 independent 16-bit uniforms in [-0.5, 0.5]; sum has var = 4/12 = 1/3 -> scale by sqrt(3) * sigma
    float u0 = (float)(uint16_t)(h) * (1.0f / 65536.0f) - 0.5f;
    float u1 = (float)(uint16_t)(h >> 16) * (1.0f / 65536.0f) - 0.5f;
    float u2 = (float)(uint16_t)(h >> 32) * (1.0f / 65536.0f) - 0.5f;
    float u3 = (float)(uint16_t)(h >> 48) * (1.0f / 65536.0f) - 0.5f;
    float v = (u0 + u1 + u2 + u3) * (1.7320508f * sigma);
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    out[i] = *reinterpret_cast<uint16_t*>(&b);
  }
}

// Inject realistic peaked logits by aligning a few hidden rows with specific vocab rows (margin ~5-12)
__global__ void k_inject_peaks(__nv_bfloat16* x, const uint16_t* w_rowmajor, int R, int N, int K, float alpha) {
  const int m = blockIdx.x;
  const int k = threadIdx.x;
  if (m >= R) return;
  const int target_v = (m * 997 + 137) % N;
  const int runner_v = (m * 997 + 503) % N;
  for (int i = k; i < K; i += blockDim.x) {
    float xv = __bfloat162float(x[(size_t)m * K + i]);
    uint16_t w1 = w_rowmajor[(size_t)target_v * K + i];
    uint16_t w2 = w_rowmajor[(size_t)runner_v * K + i];
    float f1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w1));
    float f2 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w2));
    // Strong peak on target_v, runner-up ~0.7x as strong so margins look like real LLM logits
    x[(size_t)m * K + i] = __float2bfloat16_rn(xv + alpha * f1 + (0.65f * alpha) * f2);
  }
}

// Quantize L2-tiled BF16 head to FP8 L1 tiles + ue8m0 [N/32][K/32] scales (matching dspark::head_fp8 for bench)
__global__ void k_head_l2_to_fp8(const uint8_t* head_l2, uint8_t* q, uint8_t* s, int N, int K) {
  const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int kb = K / 32;
  if (blk >= (N / 32) * kb) return;
  const int n0 = (blk / kb) * 32;
  const int k = (blk % kb) * 32 + lane;
  float v[32], amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(head_l2 + off);
    v[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = dsk::warp_max(amax);
  const uint32_t e = dsk::act_scale_byte(amax);
  const float inv = __uint_as_float((254u - e) << 23);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float fv = fminf(fmaxf(v[i] * inv, -448.0f), 448.0f);
    q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + (k % 64)] =
        (uint8_t)__nv_cvt_float_to_fp8(fv, __NV_SATFINITE, __NV_E4M3);
  }
  if (lane == 0) s[blk] = (uint8_t)e;
}

// Compute exact reference logits for arbitrary R (1..64) using dsk::gemv_bf16x (chunks of 8 rows, wk=8)
void ref_exact_logits(const __nv_bfloat16* x, int R, const uint8_t* head_x, int N, int K,
                      float* out, cudaStream_t st) {
  const dsk::GemvCfg cfg{2, 1, 8, true, true};
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int m = std::min(8, R - r0);
    dsk::gemv_bf16x(x + (size_t)r0 * K, m, head_x, N, K, out + (size_t)r0 * N, nullptr, cfg, st);
  }
}

struct Winner {
  float score;
  float logit;
  int id;
};

Winner host_argmax_row(const float* logits_row, int N, int vocab0, const dsk::LmHeadG16Row& rc,
                       const std::vector<uint8_t>& cjk_banned) {
  const bool use_gum = ((rc.flags & dsk::kG16FlagGumbel) != 0u) && std::isfinite(rc.invT) && rc.invT > 0.0f;
  const bool no_cjk = (rc.flags & dsk::kG16FlagNoCjk) != 0u;
  Winner best{-INFINITY, -INFINITY, INT_MAX};
  for (int i = 0; i < N; ++i) {
    if (no_cjk && cjk_banned[i]) continue;
    const float y = logits_row[i];
    if (!(y > -INFINITY)) continue;
    const float sc = use_gum ? (y * rc.invT + ref_gumbel(ref_mix64(rc.gumbel_base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)))
                             : y;
    if (sc > best.score || (sc == best.score && i < best.id)) {
      best.score = sc;
      best.logit = y;
      best.id = i;
    }
  }
  return best;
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
  std::printf("=== test_lmhead_g16 on %s (SM %d.%d, %d SMs) ===\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  const int vocab0 = 32320;  // test non-zero rank offset (rank 1)

  // 1. Allocate synthetic Gaussian BF16 head (row-major + L2-tiled + BF16X coded)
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
  const uint64_t bad_x = dsk::bf16x_check(head_x, head_l2, kN, kK, st);
  if (bad_x != 0) {
    std::fprintf(stderr, "FAIL: bf16x_check reported %llu mismatches\n", (unsigned long long)bad_x);
    return 1;
  }

  // 2. Build LmHeadG16 from L2-tiled head_l2 and time it
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  dsk::LmHeadG16 g16{};
  CUDA_CHECK(cudaEventRecord(ev0, st));
  dsk::lmhead_g16_build(head_l2, kN, kK, 64, &g16, st, true);
  CUDA_CHECK(cudaEventRecord(ev1, st));
  CUDA_CHECK(cudaEventSynchronize(ev1));
  float build_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&build_ms, ev0, ev1));
  std::printf("[1] Build from L2-tiled BF16 (%d x %d): %.2f ms (tables %.2f MB, work %.2f MB, bf16x %.2f MB)\n",
              kN, kK, build_ms, g16.tables_bytes / 1e6, g16.work_bytes / 1e6, bf16x_bytes / 1e6);

  // Verify row-major build produces bit-identical planes & bounds as L2-tiled build
  {
    dsk::LmHeadG16 g16_rm{};
    dsk::lmhead_g16_build(reinterpret_cast<const uint8_t*>(head_rm), kN, kK, 8, &g16_rm, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<uint8_t> t_l2(g16.tables_bytes), t_rm(g16_rm.tables_bytes);
    CUDA_CHECK(cudaMemcpy(t_l2.data(), g16.tables_mem, g16.tables_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(t_rm.data(), g16_rm.tables_mem, g16_rm.tables_bytes, cudaMemcpyDeviceToHost));
    if (t_l2 != t_rm) {
      std::fprintf(stderr, "FAIL: l2_tiled=true vs l2_tiled=false build mismatch!\n");
      return 1;
    }
    dsk::lmhead_g16_free(&g16_rm);
    std::printf("    l2_tiled vs row-major build parity: PASS (bit-identical)\n");
  }

  // Prepare activations X [64, 5120] BF16:
  //   - x_d: rows 0..47 realistic peaked logits, rows 48..63 pure flat Gaussian (hardest pruning stress case!)
  //   - x_bench_d: all 64 rows realistic peaked logits (for realistic R=64 latency benchmark)
  __nv_bfloat16* x_d = nullptr;
  __nv_bfloat16* x_bench_d = nullptr;
  CUDA_CHECK(cudaMalloc(&x_d, (size_t)64 * kK * 2));
  CUDA_CHECK(cudaMalloc(&x_bench_d, (size_t)64 * kK * 2));
  k_gen_bf16_gauss<<<256, 256, 0, st>>>(reinterpret_cast<uint16_t*>(x_d), (size_t)64 * kK, 0.8f, 0xFEDCBA9876543210ull);
  CUDA_CHECK(cudaMemcpyAsync(x_bench_d, x_d, (size_t)64 * kK * 2, cudaMemcpyDeviceToDevice, st));
  k_inject_peaks<<<48, 256, 0, st>>>(x_d, head_rm, 48, kN, kK, 10.0f);
  k_inject_peaks<<<64, 256, 0, st>>>(x_bench_d, head_rm, 64, kN, kK, 10.0f);
  CUDA_CHECK(cudaGetLastError());

  // We no longer need head_rm (keep VRAM lean)
  CUDA_CHECK(cudaFree(head_rm));
  head_rm = nullptr;

  // Dump host CJK ban table for [vocab0, vocab0 + kN)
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
  float* y2_dbg_d = nullptr;
  comm::ArgMax* cand_d = nullptr;
  CUDA_CHECK(cudaMalloc(&ref_logits_d, (size_t)64 * kN * 4));
  CUDA_CHECK(cudaMalloc(&g16_logits_d, (size_t)64 * kN * 4));
  CUDA_CHECK(cudaMalloc(&y2_dbg_d, (size_t)8 * kN * 4));
  CUDA_CHECK(cudaMalloc(&cand_d, 64 * sizeof(comm::ArgMax)));

  // Compute exact reference logits for all 64 rows
  ref_exact_logits(x_d, 64, head_x, kN, kK, ref_logits_d, st);
  std::vector<float> ref_logits((size_t)64 * kN);
  CUDA_CHECK(cudaMemcpyAsync(ref_logits.data(), ref_logits_d, ref_logits.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  // 3. Round-trip encode & Cauchy-Schwarz bound tightness across all 32,320 rows (R = 8)
  {
    const int R = 8;
    std::vector<dsk::LmHeadG16Row> rows_h(R);
    for (int m = 0; m < R; ++m) rows_h[m] = dsk::LmHeadG16Row{0ull, 1.0f, dsk::kG16FlagFallbackAll, -1, 0};
    CUDA_CHECK(cudaMemcpyAsync(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice, st));
    dsk::lmhead_g16_stage1(g16, x_d, R, R, head_x, true, vocab0, g16.rows_d, cand_d, st);
    dsk::lmhead_g16_finish(g16, x_d, R, head_x, true, vocab0, g16.rows_d, cand_d, g16_logits_d, st, y2_dbg_d);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<float> h_y1((size_t)R * kN), h_y2((size_t)R * kN), h_exact((size_t)R * kN);
    std::vector<float> h_b1(kN), h_b2(kN), h_xn(R);
    CUDA_CHECK(cudaMemcpy(h_y1.data(), g16.y1, h_y1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y2.data(), y2_dbg_d, h_y2.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_exact.data(), g16_logits_d, h_exact.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b1.data(), g16.bound1, kN * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b2.data(), g16.bound2, kN * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xn.data(), g16.x_norms, R * 4, cudaMemcpyDeviceToHost));

    double max_ratio1 = 0.0, max_ratio2 = 0.0, mean_b1 = 0.0, mean_b2 = 0.0;
    uint64_t bit_diffs = 0;
    for (int v = 0; v < kN; ++v) {
      mean_b1 += h_b1[v];
      mean_b2 += h_b2[v];
    }
    mean_b1 /= kN;
    mean_b2 /= kN;
    for (int m = 0; m < R; ++m) {
      const double xn = h_xn[m];
      for (int v = 0; v < kN; ++v) {
        const float ye = ref_logits[(size_t)m * kN + v];
        const float y3 = h_exact[(size_t)m * kN + v];
        uint32_t u1, u2;
        std::memcpy(&u1, &ye, 4);
        std::memcpy(&u2, &y3, 4);
        if (u1 != u2) ++bit_diffs;
        const double r1 = std::fabs((double)ye - (double)h_y1[(size_t)m * kN + v]) / (xn * (double)h_b1[v]);
        const double r2 = std::fabs((double)ye - (double)h_y2[(size_t)m * kN + v]) / (xn * (double)h_b2[v]);
        if (r1 > max_ratio1) max_ratio1 = r1;
        if (r2 > max_ratio2) max_ratio2 = r2;
      }
    }
    std::printf("[2] Bound tightness (%d x %d = %d dots):\n", R, kN, R * kN);
    std::printf("    Stage-1 max |y - y1| / (||x||*B1) = %.6f (<= 1.0), mean B1 = %.5f\n", max_ratio1, mean_b1);
    std::printf("    Stage-2 max |y - y2| / (||x||*B2) = %.6f (<= 1.0), mean B2 = %.5f\n", max_ratio2, mean_b2);
    std::printf("    Stage-3 exact vs gemv_bf16x 0-ULP bit diffs = %llu\n", (unsigned long long)bit_diffs);
    if (max_ratio1 > 1.0 || max_ratio2 > 1.0 || bit_diffs != 0) {
      std::fprintf(stderr, "FAIL: bound violation or Stage-3 exact mismatch!\n");
      return 1;
    }
  }
  CUDA_CHECK(cudaFree(y2_dbg_d));
  y2_dbg_d = nullptr;

  // 4. 0-mismatch parity across R = 1, 2, 4, 8, 16, 32, 64 (Greedy, Gumbel T=0.7/1.0, CJK ban, coded & uncoded)
  std::printf("[3] 0-mismatch parity across R = 1, 2, 4, 8, 16, 32, 64:\n");
  const int test_Rs[] = {1, 2, 4, 8, 16, 32, 64};
  for (int R : test_Rs) {
    const int R_pad = (R + 1) & ~1;
    for (int mode = 0; mode < 3; ++mode) {
      // mode 0: pure greedy; mode 1: Gumbel T=0.8; mode 2: mixed (greedy + Gumbel + CJK ban + force_vocab_id)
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
        } else {
          rc.gumbel_base = ref_mix64(0xDEAD0000BEEF0000ull + (uint64_t)m) ^ ((uint64_t)(777 + m) * 0x9E3779B97F4A7C15ull);
          const float T = (m % 3 == 0) ? 0.0f : ((m % 3 == 1) ? 0.6f : 1.0f);
          rc.invT = T > 0.0f ? (1.0f / T) : 1.0f;
          rc.flags = (T > 0.0f ? dsk::kG16FlagGumbel : 0u) | ((m & 1) ? dsk::kG16FlagNoCjk : 0u);
          if (m % 5 == 0) rc.force_vocab_id = (m * 131 + 17) % kN;
        }
        rows_h[m] = rc;
      }
      CUDA_CHECK(cudaMemcpyAsync(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice, st));

      const bool head_coded = (mode != 2);  // test both kBF16X and raw L2-tiled BF16!
      const uint8_t* hptr = head_coded ? head_x : head_l2;
      dsk::lmhead_g16_stage1(g16, x_d, R, R_pad, hptr, head_coded, vocab0, g16.rows_d, cand_d, st);
      dsk::lmhead_g16_finish(g16, x_d, R, hptr, head_coded, vocab0, g16.rows_d, cand_d, g16_logits_d, st);
      int32_t surv[2] = {};
      CUDA_CHECK(cudaMemcpyAsync(surv, g16.n_surv, 8, cudaMemcpyDeviceToHost, st));
      std::vector<float> got_logits((size_t)R * kN);
      CUDA_CHECK(cudaMemcpyAsync(got_logits.data(), g16_logits_d, got_logits.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      int mismatches = 0;
      for (int m = 0; m < R; ++m) {
        const Winner w_ref = host_argmax_row(&ref_logits[(size_t)m * kN], kN, vocab0, rows_h[m], cjk_banned);
        const Winner w_got = host_argmax_row(&got_logits[(size_t)m * kN], kN, vocab0, rows_h[m], cjk_banned);
        uint32_t b_ref, b_got;
        std::memcpy(&b_ref, &w_ref.logit, 4);
        std::memcpy(&b_got, &w_got.logit, 4);
        if (w_ref.id != w_got.id || b_ref != b_got) {
          ++mismatches;
          std::fprintf(stderr, "MISMATCH R=%d mode=%d row=%d: ref=(id=%d, logit=%.6f, sc=%.6f) got=(id=%d, logit=%.6f, sc=%.6f)\n",
                       R, mode, m, w_ref.id, w_ref.logit, w_ref.score, w_got.id, w_got.logit, w_got.score);
        }
        // Check force_vocab_id was evaluated bit-exact if unbanned
        const int fid = rows_h[m].force_vocab_id;
        if (fid >= 0 && !((rows_h[m].flags & dsk::kG16FlagNoCjk) && cjk_banned[fid])) {
          uint32_t f_ref, f_got;
          std::memcpy(&f_ref, &ref_logits[(size_t)m * kN + fid], 4);
          std::memcpy(&f_got, &got_logits[(size_t)m * kN + fid], 4);
          if (f_ref != f_got) {
            ++mismatches;
            std::fprintf(stderr, "FORCE_ID MISMATCH R=%d mode=%d row=%d fid=%d\n", R, mode, m, fid);
          }
        }
      }
      if (mismatches != 0) {
        std::fprintf(stderr, "FAIL: %d mismatches at R=%d mode=%d\n", mismatches, R, mode);
        return 1;
      }
      if (mode == 1) {
        std::printf("    R=%2d: greedy/gumbel/mixed 0 mismatches (gumbel surv1=%d, surv2=%d / %d)\n",
                    R, surv[0], surv[1], kN);
      }
    }
  }

  // 5. Test CTA mask mode (lmhead_g16_finish_mask + gemv_bf16x_norm_masked) for R = 1, 4, 8
  {
    constexpr int kCtaRows = 16;
    constexpr int kCtas = kN / kCtaRows;
    uint8_t* mask_d = nullptr;
    __nv_bfloat16* norm_w = nullptr;
    CUDA_CHECK(cudaMalloc(&mask_d, kCtas));
    CUDA_CHECK(cudaMalloc(&norm_w, kK * 2));
    std::vector<uint16_t> ones(kK, 0x3F80u);  // BF16 1.0
    CUDA_CHECK(cudaMemcpy(norm_w, ones.data(), kK * 2, cudaMemcpyHostToDevice));
    __nv_bfloat16* hfin_d = nullptr;
    CUDA_CHECK(cudaMalloc(&hfin_d, (size_t)8 * kK * 2));
    float* ref_norm_d = nullptr;
    CUDA_CHECK(cudaMalloc(&ref_norm_d, (size_t)8 * kN * 4));

    const dsk::GemvCfg chead{2, 1, 8, true, true};
    for (int R : {1, 4, 8}) {
      // rmsnorm with threads=256 matches gemv_bf16x_norm's internal rmsnorm bit-for-bit!
      dsk::rmsnorm(x_d, norm_w, R, kK, 1e-20f, hfin_d, nullptr, nullptr, st, 256);
      dsk::gemv_bf16x_norm(x_d, norm_w, 1e-20f, R, head_x, kN, kK, ref_norm_d, nullptr, chead, st);

      std::vector<dsk::LmHeadG16Row> rows_h(R);
      for (int m = 0; m < R; ++m) {
        rows_h[m] = dsk::LmHeadG16Row{
            ref_mix64(0x11223344ull + (uint64_t)m) ^ ((uint64_t)m * 0x9E3779B97F4A7C15ull),
            1.0f / 0.8f, dsk::kG16FlagGumbel | dsk::kG16FlagNoCjk, -1, 0};
      }
      CUDA_CHECK(cudaMemcpyAsync(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice, st));
      dsk::lmhead_g16_stage1(g16, hfin_d, R, 8, head_x, true, vocab0, g16.rows_d, cand_d, st);
      dsk::lmhead_g16_finish_mask(g16, hfin_d, R, vocab0, g16.rows_d, cand_d, mask_d, kCtaRows, g16_logits_d, st);
      dsk::gemv_bf16x_norm_masked(x_d, norm_w, 1e-20f, R, head_x, kN, kK, g16_logits_d, chead, mask_d, st);

      std::vector<float> h_ref((size_t)R * kN), h_got((size_t)R * kN);
      std::vector<uint8_t> h_mask(kCtas);
      CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), ref_norm_d, h_ref.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(h_got.data(), g16_logits_d, h_got.size() * 4, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(h_mask.data(), mask_d, kCtas, cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      int active_ctas = 0;
      for (uint8_t b : h_mask) active_ctas += (b != 0);
      for (int m = 0; m < R; ++m) {
        const Winner w_ref = host_argmax_row(&h_ref[(size_t)m * kN], kN, vocab0, rows_h[m], cjk_banned);
        const Winner w_got = host_argmax_row(&h_got[(size_t)m * kN], kN, vocab0, rows_h[m], cjk_banned);
        uint32_t b_ref, b_got;
        std::memcpy(&b_ref, &w_ref.logit, 4);
        std::memcpy(&b_got, &w_got.logit, 4);
        if (w_ref.id != w_got.id || b_ref != b_got) {
          std::fprintf(stderr, "FAIL: mask mode mismatch R=%d row=%d ref=(%d,%.6f) got=(%d,%.6f)\n",
                       R, m, w_ref.id, w_ref.logit, w_got.id, w_got.logit);
          return 1;
        }
      }
      std::printf("[4] Mask mode + gemv_bf16x_norm_masked (R=%d): PASS 0-ULP (%d / %d CTAs active)\n",
                  R, active_ctas, kCtas);
    }
    CUDA_CHECK(cudaFree(mask_d));
    CUDA_CHECK(cudaFree(norm_w));
    CUDA_CHECK(cudaFree(hfin_d));
    CUDA_CHECK(cudaFree(ref_norm_d));
  }

  // 6. Test cross-rank pruning (simulated higher threshold from another rank -> 0 survivors)
  {
    const int R = 4;
    std::vector<dsk::LmHeadG16Row> rows_h(R);
    for (int m = 0; m < R; ++m) rows_h[m] = dsk::LmHeadG16Row{0ull, 1.0f, 0u, -1, 0};
    CUDA_CHECK(cudaMemcpyAsync(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice, st));
    dsk::lmhead_g16_stage1(g16, x_d, R, R, head_x, true, vocab0, g16.rows_d, cand_d, st);
    // Overwrite gcand with huge threshold from another rank
    std::vector<comm::ArgMax> hi(R, comm::ArgMax{1e6f, 0});
    CUDA_CHECK(cudaMemcpyAsync(cand_d, hi.data(), R * sizeof(comm::ArgMax), cudaMemcpyHostToDevice, st));
    dsk::lmhead_g16_finish(g16, x_d, R, head_x, true, vocab0, g16.rows_d, cand_d, g16_logits_d, st);
    int32_t surv[2] = {-1, -1};
    CUDA_CHECK(cudaMemcpyAsync(surv, g16.n_surv, 8, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (surv[0] != 0 || surv[1] != 0) {
      std::fprintf(stderr, "FAIL: cross-rank prune expected 0 survivors, got %d / %d\n", surv[0], surv[1]);
      return 1;
    }
    std::printf("[5] Cross-rank full-prune (n_surv == 0): PASS\n");
  }

  // 7. GB10 Latency Benchmark (CUDA-graph captured): lmhead_g16 vs FP8 coarse head vs BF16X head
  // Build FP8 head for apples-to-apples comparison on the same GPU
  uint8_t* h8_d = nullptr;
  uint8_t* h8s_d = nullptr;
  CUDA_CHECK(cudaMalloc(&h8_d, (size_t)kN * kK));
  CUDA_CHECK(cudaMalloc(&h8s_d, (size_t)(kN / 32) * (kK / 32)));
  k_head_l2_to_fp8<<<(kN / 32) * (kK / 32) / 8, 256, 0, st>>>(head_l2, h8_d, h8s_d, kN, kK);
  CUDA_CHECK(cudaStreamSynchronize(st));

  // Free head_l2 before bench (we benchmark against head_x, which is what the engine uses!)
  CUDA_CHECK(cudaFree(head_l2));
  head_l2 = nullptr;

  std::printf("\n[6] GB10 CUDA-Graph Latency Benchmark (N=%d, K=%d, Gumbel T=0.8):\n", kN, kK);
  std::printf("  %4s | %10s | %10s | %10s | %8s | %10s\n",
              "R", "g16 (ms)", "fp8 (ms)", "bf16x (ms)", "g16/fp8", "surv1/surv2");
  std::printf("  -----+------------+------------+------------+----------+-----------\n");

  const dsk::GemvCfg fp8_cfg{2, 1, 8, true, true};
  const dsk::GemvCfg bf16x_cfg{2, 1, 8, true, true};
  __nv_bfloat16* bench_nw = nullptr;
  __nv_bfloat16* bench_pre = nullptr;
  CUDA_CHECK(cudaMalloc(&bench_nw, kK * 2));
  CUDA_CHECK(cudaMalloc(&bench_pre, (size_t)64 * kK * 2));
  {
    std::vector<uint16_t> ones(kK, 0x3F80u);
    CUDA_CHECK(cudaMemcpy(bench_nw, ones.data(), kK * 2, cudaMemcpyHostToDevice));
  }

  for (int R : {1, 4, 8, 16, 32, 64}) {
    const int R_pad = (R + 1) & ~1;
    std::vector<dsk::LmHeadG16Row> rows_h(R);
    for (int m = 0; m < R; ++m) {
      rows_h[m] = dsk::LmHeadG16Row{
          ref_mix64(0xCAFEBABE00000000ull + (uint64_t)m) ^ ((uint64_t)(100 + m) * 0x9E3779B97F4A7C15ull),
          1.0f / 0.8f, dsk::kG16FlagGumbel, -1, 0};
    }
    CUDA_CHECK(cudaMemcpy(g16.rows_d, rows_h.data(), R * sizeof(dsk::LmHeadG16Row), cudaMemcpyHostToDevice));

    // Measure survivors once (realistic peaked logits across all R rows)
    dsk::lmhead_g16_stage1(g16, x_bench_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, st);
    dsk::lmhead_g16_finish(g16, x_bench_d, R, head_x, true, vocab0, g16.rows_d, cand_d, g16_logits_d, st);
    int32_t surv[2] = {};
    CUDA_CHECK(cudaMemcpyAsync(surv, g16.n_surv, 8, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    const double g16_ms = bench_graph_ms(st, [&](cudaStream_t s) {
      dsk::lmhead_g16_stage1(g16, x_bench_d, R, R_pad, head_x, true, vocab0, g16.rows_d, cand_d, s);
      dsk::lmhead_g16_finish(g16, x_bench_d, R, head_x, true, vocab0, g16.rows_d, cand_d, g16_logits_d, s);
    });

    const double fp8_ms = bench_graph_ms(st, [&](cudaStream_t s) {
      if (R <= 8) dsk::gemv_fp8w_f32(x_bench_d, R, h8_d, h8s_d, kN, kK, ref_logits_d, fp8_cfg, s);
      else        dsk::gemm_fp8w_f32_p(x_bench_d, R, h8_d, h8s_d, kN, kK, ref_logits_d, s);
    });

    const double bf16x_ms = bench_graph_ms(st, [&](cudaStream_t s) {
      if (R <= 16) dsk::gemv_bf16x(x_bench_d, R, head_x, kN, kK, ref_logits_d, nullptr, bf16x_cfg, s);
      else         dsk::gemm_bf16x_head(x_bench_d, bench_nw, 1e-20f, R, head_x, kN, kK, ref_logits_d, bench_pre, s);
    });

    std::printf("  %4d | %10.3f | %10.3f | %10.3f | %7.2fx | %4d / %4d\n",
                R, g16_ms, fp8_ms, bf16x_ms, fp8_ms / g16_ms, surv[0], surv[1]);
  }

  CUDA_CHECK(cudaFree(bench_nw));
  CUDA_CHECK(cudaFree(bench_pre));

  CUDA_CHECK(cudaFree(h8_d));
  CUDA_CHECK(cudaFree(h8s_d));
  CUDA_CHECK(cudaFree(head_x));
  CUDA_CHECK(cudaFree(x_d));
  CUDA_CHECK(cudaFree(x_bench_d));
  CUDA_CHECK(cudaFree(ref_logits_d));
  CUDA_CHECK(cudaFree(g16_logits_d));
  CUDA_CHECK(cudaFree(cand_d));
  dsk::lmhead_g16_free(&g16);
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaStreamDestroy(st));

  std::printf("\nALL TESTS PASSED!\n");
  return 0;
}
