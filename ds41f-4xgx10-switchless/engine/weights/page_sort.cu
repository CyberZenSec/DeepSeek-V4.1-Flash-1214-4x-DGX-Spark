// GB10 2 MiB physical page-kind sorting wrapper around knapcio/ds41-fast (MIT License).
#include "weights/page_sort.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

#include "weights/ds41_sort_memory.cuh"

namespace dsw {

bool page_kinds_enabled() noexcept {
  const char* e = std::getenv("DSGB10_PAGE_KINDS");
  if (!e || !e[0]) return true;
  return std::atoi(e) != 0;
}

struct SortedArenaAlloc::Impl {
  ds41::sort_memory::SortedMemory sm;
  bool is_sorted = false;
  bool is_broken = false;
};

SortedArenaAlloc::SortedArenaAlloc() : d_(std::make_unique<Impl>()) {}
SortedArenaAlloc::~SortedArenaAlloc() {
  if (d_) (void)d_->sm.end();
}

bool SortedArenaAlloc::take(size_t leave_bytes, double limit_ms) {
  (void)cudaFree(0);  // ensure CUDA primary context is active before cuCtxGetDevice()
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (attempt > 0) {
      d_ = std::make_unique<Impl>();
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    auto r = d_->sm.take(leave_bytes, limit_ms);
    d_->is_sorted = (r.state == ds41::sort_memory::State::kSorted);
    d_->is_broken = (r.state == ds41::sort_memory::State::kBroken);
    if (d_->is_broken) return false;
    if (d_->is_sorted || r.state == ds41::sort_memory::State::kNotNeeded) return true;
    // Retry once on transient kNotDone (e.g. "all pages look alike" or check() jitter right after process exit).
  }
  return true;
}

bool SortedArenaAlloc::sorted() const noexcept { return d_ && d_->is_sorted; }

cudaError_t SortedArenaAlloc::malloc_kind(void** p, size_t bytes, int prefer_kind) {
  if (!d_ || !d_->is_sorted) return cudaMalloc(p, bytes);
  if (prefer_kind == 1 || prefer_kind == 2) {
    // ds41::sort_memory::SortedMemory::malloc() prefers its active kind (starting at 1) and
    // automatically switches to the other kind if the preferred pile is smaller than `bytes`.
    // For prefer_kind == 2, if kind 1 is currently active we let malloc() pick whichever pile
    // fits (after half 0 consumed ~34 GiB of kind 1, kind 2 is automatically the larger pile!).
    (void)prefer_kind;
  }
  return d_->sm.malloc(p, bytes);
}

bool SortedArenaAlloc::end() {
  if (!d_) return true;
  auto r = d_->sm.end(ds41::sort_memory::Order::kOneThenTwo);
  d_->is_broken = (r.state == ds41::sort_memory::State::kBroken);
  return !d_->is_broken;
}

double measure_memory_gbps(const void* p, size_t bytes, bool* broken) {
  bool b = false;
  const double gbps = ds41::sort_memory::memory_speed(p, bytes, &b);
  if (broken) *broken = b;
  return gbps;
}

namespace {
std::mutex g_sort_mu;
std::unique_ptr<SortedArenaAlloc> g_sort_alloc;
std::atomic<bool> g_sort_active{false};
constexpr size_t kSortedMinBytes = 2ull << 20;  // only pull 2 MiB sorted slabs for >= 2 MiB buffers
}  // namespace

bool sorted_begin(size_t leave_bytes, double limit_ms) {
  std::lock_guard<std::mutex> lk(g_sort_mu);
  if (g_sort_alloc) return true;
  auto sm = std::make_unique<SortedArenaAlloc>();
  if (!sm->take(leave_bytes, limit_ms)) return false;
  if (sm->sorted()) {
    g_sort_alloc = std::move(sm);
    g_sort_active.store(true, std::memory_order_release);
  }
  return true;
}

bool sorted_active() noexcept { return g_sort_active.load(std::memory_order_acquire); }

cudaError_t sorted_malloc(void** p, size_t bytes, int prefer_kind) {
  if (!g_sort_active.load(std::memory_order_acquire) || bytes < kSortedMinBytes) return cudaMalloc(p, bytes);
  std::lock_guard<std::mutex> lk(g_sort_mu);
  if (!g_sort_alloc || !g_sort_alloc->sorted()) return cudaMalloc(p, bytes);
  return g_sort_alloc->malloc_kind(p, bytes, prefer_kind);
}

bool sorted_finish() {
  std::lock_guard<std::mutex> lk(g_sort_mu);
  g_sort_active.store(false, std::memory_order_release);
  if (!g_sort_alloc) return true;
  const bool ok = g_sort_alloc->end();
  g_sort_alloc.reset();
  return ok;
}

}  // namespace dsw
