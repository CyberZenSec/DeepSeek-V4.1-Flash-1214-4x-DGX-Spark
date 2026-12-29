// GB10 2 MiB physical page-kind sorting for weight arenas (DSGB10_PAGE_KINDS=1).
// Adapted from knapcio/ds41-fast (MIT License): separates GB10's two LPDDR5X 2 MiB page kinds
// (~257-259 GB/s pure vs ~234 GB/s mixed) so layers 0..19 and layers 20..39+mtp each land on
// pure single-kind pages via plain cudaMalloc (zero steady-state VMM handle overhead, 0-bit exact).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace dsw {

// DSGB10_PAGE_KINDS: 1 (default) enables 2 MiB page-kind sorting; 0 disables it.
bool page_kinds_enabled() noexcept;

class SortedArenaAlloc {
 public:
  SortedArenaAlloc();
  ~SortedArenaAlloc();
  SortedArenaAlloc(const SortedArenaAlloc&) = delete;
  SortedArenaAlloc& operator=(const SortedArenaAlloc&) = delete;

  // Takes free memory except `leave_bytes`, runs the GB10 page-kind classifier (up to `limit_ms`),
  // and holds sorted Kind-1 / Kind-2 piles ready for malloc_kind(). Safe fallback to unsorted if
  // pages are already one kind or cannot be separated. Returns false only on fatal GPU failure.
  bool take(size_t leave_bytes, double limit_ms);

  // Returns true if pages were separated into two kinds and are currently held.
  bool sorted() const noexcept;

  // Allocates `bytes` via plain cudaMalloc, preferring `prefer_kind` (1 or 2) when sorted.
  cudaError_t malloc_kind(void** p, size_t bytes, int prefer_kind);

  // Releases all remaining held pages back to the CUDA driver kind-after-kind.
  bool end();

 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

// Measures read bandwidth (GB/s) of 3 random sets of 128 x 2 MiB pages inside [p, p + bytes).
// Returns 0 if bytes < 256 MiB or measurement could not complete.
double measure_memory_gbps(const void* p, size_t bytes, bool* broken = nullptr);

// Process-wide boot-time sorted allocator: keeps sorted 2 MiB page piles active from WeightFile::load()
// through bind(), bind_spec(), code_head(), and prefill_init(), so PLayer, w.gate, code_head, cert,
// and KV pools also land on pure single-kind ~252 GB/s pages. Call sorted_finish() once startup
// allocations complete to return remaining pages kind-after-kind (zero steady-state VMM overhead).
bool sorted_begin(size_t leave_bytes, double limit_ms);
bool sorted_active() noexcept;
cudaError_t sorted_malloc(void** p, size_t bytes, int prefer_kind = 1);
bool sorted_finish();

}  // namespace dsw
