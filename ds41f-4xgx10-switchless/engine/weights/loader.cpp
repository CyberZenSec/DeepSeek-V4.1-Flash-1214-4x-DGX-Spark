#include "weights/loader.h"

#include <cuda_runtime.h>

#include <atomic>
#include <thread>
#include <utility>

#include "weights/io.h"
#include "weights/page_sort.h"

namespace dsw {

WeightFile::WeightFile(const std::string& path, int rank, int world) : path_(path) {
  fd_ = open_or_die(path, O_RDONLY | O_DIRECT);
  uint64_t fsize = file_size_of(fd_);
  AlignedBuf hb(sizeof(Header));
  pread_all(fd_, hb.p, sizeof(Header), 0);
  std::memcpy(&header_, hb.p, sizeof(Header));
  const Header& h = header_;
  if (std::memcmp(h.magic, kMagic, 8) != 0) die("%s: not a dsw file", path.c_str());
  if (h.version < kMinVersion || h.version > kVersion || h.header_bytes != sizeof(Header) ||
      h.toc_entry_bytes != sizeof(TocEntry) || h.alignment != kAlign || h.file_bytes != fsize ||
      h.data_offset + h.data_bytes != fsize || h.data_offset % kAlign ||
      h.n_tensors * sizeof(TocEntry) > h.data_offset - h.toc_offset)
    die("%s: bad header (version %u, %llu bytes)", path.c_str(), h.version, (unsigned long long)fsize);
  if (rank >= 0) {
    const std::string why = rank_mismatch(h, uint32_t(rank), uint32_t(world));
    if (!why.empty()) die("%s: %s (a weight file serves only the rank it was cut for)", path.c_str(), why.c_str());
  }
  uint64_t toc_padded = h.data_offset - h.toc_offset;
  AlignedBuf tb(toc_padded);
  pread_all(fd_, tb.p, toc_padded, h.toc_offset);
  if (crc32c(tb.p, h.n_tensors * sizeof(TocEntry)) != h.toc_crc32c) die("%s: TOC CRC mismatch", path.c_str());
  auto* toc = reinterpret_cast<const TocEntry*>(tb.p);
  tensors_.resize(h.n_tensors);
  for (uint32_t i = 0; i < h.n_tensors; i++) {
    const TocEntry& e = toc[i];
    DeviceTensor& t = tensors_[i];
    t.name.assign(e.name, strnlen(e.name, sizeof e.name));
    t.dtype = DType(e.dtype);
    if (e.layout > uint32_t(Layout::L3) || (h.version < 2 && e.layout != 0)) die("%s: bad layout %u", e.name, e.layout);
    t.layout = Layout(e.layout);
    t.ndim = int(e.ndim);
    for (uint32_t d = 0; d < e.ndim && d < 4; d++) t.shape[d] = int64_t(e.shape[d]);
    t.bytes = e.bytes;
    t.file_offset = e.offset;
    t.offset = e.offset - h.data_offset;
    t.crc32c = e.crc32c;
    if (e.offset < h.data_offset || e.offset % kAlign || e.offset + e.bytes > fsize) die("%s: bad extent", e.name);
    if (!index_.emplace(t.name, i).second) die("%s: tensor %s twice", path.c_str(), e.name);
  }
}

WeightFile::~WeightFile() {
  if (arena_) cudaFree(arena_);
  for (void* g : group_)
    if (g) cudaFree(g);
  if (fd_ >= 0) ::close(fd_);
}

uint64_t WeightFile::drop(int group) {
  if (group < 1 || group >= kGroups) die("%s: no weight group %d", path_.c_str(), group);
  if (!group_[group]) return 0;
  for (DeviceTensor& t : tensors_)
    if (t.group == group) t.data = nullptr;
  CUDA_CHECK(cudaFree(std::exchange(group_[group], nullptr)));
  return std::exchange(group_bytes_[group], 0);
}

const DeviceTensor* WeightFile::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

const DeviceTensor& WeightFile::operator[](const std::string& name) const {
  const DeviceTensor* t = find(name);
  if (!t) die("%s: no tensor %s", path_.c_str(), name.c_str());
  if (!t->data) die("%s: tensor %s is not loaded", path_.c_str(), name.c_str());
  return *t;
}

LoadStats WeightFile::load(const LoadOptions& opt) {
  if (arena_) die("%s: already loaded", path_.c_str());
  const uint64_t chunk = align_up(opt.chunk);

  // The chosen tensors, packed in file order (with no selection the arena is the file's data region
  // byte for byte); runs of tensors adjacent in the file are read as one extent.
  struct Job {
    uint64_t file, arena, len;
    int group;
  };
  std::vector<Job> ext, jobs;
  std::vector<size_t> chosen;
  uint64_t used[kGroups] = {}, reserved_all = 0, read_bytes = 0;
  for (size_t i = 0; i < tensors_.size(); i++) {
    DeviceTensor& t = tensors_[i];
    if (opt.select && !opt.select(t)) continue;
    const int g = opt.group ? opt.group(t) : 0;
    if (g < 0 || g >= kGroups) die("%s: %s weight group %d out of range", path_.c_str(), t.name.c_str(), g);
    const uint64_t padded = align_up(t.bytes);
    if (opt.limit && reserved_all + padded > opt.limit) break;
    uint64_t& end = used[g];
    t.group = g;
    t.offset = end;
    chosen.push_back(i);
    if (!ext.empty() && ext.back().group == g && ext.back().file + ext.back().len == t.file_offset &&
        ext.back().arena + ext.back().len == end)
      ext.back().len += padded;
    else
      ext.push_back({t.file_offset, end, padded, g});
    end += padded;
    reserved_all += padded;
    read_bytes += padded;
  }
  if (!used[0]) die("%s: no tensor selected", path_.c_str());
  for (auto& x : ext)
    for (uint64_t o = 0; o < x.len; o += chunk)
      jobs.push_back({x.file + o, x.arena + o, std::min(chunk, x.len - o), x.group});
  const bool do_sort = opt.sort_pages && page_kinds_enabled() && (used[0] + used[5]) >= (4ull << 30);
  if (do_sort && opt.keep_sorted) {
    if (!sorted_begin(6ull << 30, 8000.0)) die("%s: GB10 page-kind sort failed (GPU unresponsive)", path_.c_str());
    CUDA_CHECK(sorted_malloc(&arena_, used[0], 1));
    arena_bytes_ = used[0];
    if (used[5]) CUDA_CHECK(sorted_malloc(&group_[5], used[5], 2));
    group_bytes_[5] = used[5];
    for (int g = 1; g < 5; ++g) {
      if (used[g]) CUDA_CHECK(cudaMalloc(&group_[g], used[g]));
      group_bytes_[g] = used[g];
    }
  } else if (do_sort) {
    SortedArenaAlloc sm;
    if (!sm.take(4ull << 30, 8000.0)) die("%s: GB10 page-kind sort failed (GPU unresponsive)", path_.c_str());
    CUDA_CHECK(sm.malloc_kind(&arena_, used[0], 1));
    arena_bytes_ = used[0];
    if (used[5]) CUDA_CHECK(sm.malloc_kind(&group_[5], used[5], 2));
    group_bytes_[5] = used[5];
    if (!sm.end()) die("%s: GB10 page-kind sort release failed", path_.c_str());
    for (int g = 1; g < 5; ++g) {
      if (used[g]) CUDA_CHECK(cudaMalloc(&group_[g], used[g]));
      group_bytes_[g] = used[g];
    }
  } else {
    CUDA_CHECK(cudaMalloc(&arena_, used[0]));
    arena_bytes_ = used[0];
    for (int g = 1; g < kGroups; ++g) {
      if (used[g]) CUDA_CHECK(cudaMalloc(&group_[g], used[g]));
      group_bytes_[g] = used[g];
    }
  }
  const auto base = [&](int g) { return static_cast<uint8_t*>(g ? group_[g] : arena_); };

  double t0 = now_s();
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    void* buf[2];
    cudaEvent_t ev[2];
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    for (int b = 0; b < 2; b++) {
      CUDA_CHECK(cudaHostAlloc(&buf[b], chunk, cudaHostAllocDefault));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
    }
    bool pending[2] = {false, false};
    int cur = 0;
    for (size_t k; (k = next.fetch_add(1)) < jobs.size();) {
      const Job& j = jobs[k];
      if (pending[cur]) CUDA_CHECK(cudaEventSynchronize(ev[cur]));
      pread_all(fd_, buf[cur], j.len, j.file);
      CUDA_CHECK(cudaMemcpyAsync(base(j.group) + j.arena, buf[cur], j.len, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaEventRecord(ev[cur], st));
      pending[cur] = true;
      cur ^= 1;
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int b = 0; b < 2; b++) {
      CUDA_CHECK(cudaFreeHost(buf[b]));
      CUDA_CHECK(cudaEventDestroy(ev[b]));
    }
    CUDA_CHECK(cudaStreamDestroy(st));
  };
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, opt.threads); t++) pool.emplace_back(worker);
  for (auto& t : pool) t.join();

  LoadStats s;
  s.bytes = read_bytes;
  s.seconds = now_s() - t0;
  s.gbps = read_bytes / s.seconds / 1e9;
  for (size_t i : chosen) tensors_[i].data = base(tensors_[i].group) + tensors_[i].offset;

  if (do_sort) {
    bool broken = false;
    s.mem_gbps[0] = measure_memory_gbps(arena_, arena_bytes_, &broken);
    if (broken) die("%s: GPU unresponsive during memory_speed check (half 0)", path_.c_str());
    if (group_[5] && group_bytes_[5]) {
      s.mem_gbps[1] = measure_memory_gbps(group_[5], group_bytes_[5], &broken);
      if (broken) die("%s: GPU unresponsive during memory_speed check (half 1)", path_.c_str());
    }
  }

  if (opt.verify_crc) {
    double t1 = now_s();
    void* host;
    CUDA_CHECK(cudaHostAlloc(&host, chunk, cudaHostAllocDefault));
    for (auto& t : tensors_) {
      if (!t.data) continue;
      uint32_t crc = 0;
      for (uint64_t o = 0; o < t.bytes; o += chunk) {
        uint64_t n = std::min(chunk, t.bytes - o);
        CUDA_CHECK(cudaMemcpy(host, static_cast<uint8_t*>(t.data) + o, n, cudaMemcpyDeviceToHost));
        crc = crc32c(host, n, crc);
      }
      if (crc != t.crc32c) die("%s: %s CRC mismatch after load", path_.c_str(), t.name.c_str());
    }
    CUDA_CHECK(cudaFreeHost(host));
    s.verify_seconds = now_s() - t1;
  }
  return s;
}

}  // namespace dsw
