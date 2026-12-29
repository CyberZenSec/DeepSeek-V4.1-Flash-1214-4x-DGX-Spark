// Loading a rank's weight file into one device arena: O_DIRECT reads by several threads into pinned
// staging buffers (two per thread), each copied to the device while the next is read. Reads format
// versions 1 and 2; DeviceTensor::layout says how each tensor's bytes are arranged (dsw.h).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "weights/dsw.h"

namespace dsw {

struct DeviceTensor {
  std::string name;
  DType dtype = DType::F32;
  Layout layout = Layout::Natural;
  int ndim = 0;
  int64_t shape[4] = {0, 0, 0, 0};  // natural (logical) shape, whatever the layout
  uint64_t bytes = 0;
  uint64_t file_offset = 0;  // absolute, in the file
  uint64_t offset = 0;       // in its group's arena, once loaded
  int group = 0;             // LoadOptions::group's: 0 the weights that stay
  uint32_t crc32c = 0;
  void* data = nullptr;  // device pointer, nullptr until loaded (or not selected)
};

constexpr int kGroups = 6;  // LoadOptions::group: 0 & 5 stay (layers 0..19, 20..39+mtp); 1..4 droppable

struct LoadOptions {
  int threads = 4;               // concurrent O_DIRECT reads
  uint64_t chunk = 64ull << 20;  // bytes per read
  uint64_t limit = 0;            // stop once the arena would exceed this many bytes (tests); 0 = no limit
  bool verify_crc = false;       // afterwards copy every loaded tensor back and check its CRC
  bool sort_pages = false;       // GB10 2 MiB page-kind sorting for persistent arenas (DSGB10_PAGE_KINDS=1)
  bool keep_sorted = false;      // keep boot sorted allocator active after load() until dsw::sorted_finish()
  // load only the tensors this accepts (in file order, packed into a smaller arena); empty = all
  std::function<bool(const DeviceTensor&)> select;
  // a tensor's group, 0 .. kGroups - 1; empty = all 0. Each other group has an arena of its own, for tensors that go
  // once something else replaces them: drop(group)
  std::function<int(const DeviceTensor&)> group;
};

struct LoadStats {
  uint64_t bytes = 0;
  double seconds = 0, gbps = 0;      // streaming file -> device
  double verify_seconds = 0;         // when verify_crc
  double mem_gbps[2] = {0, 0};       // measured device read GB/s of group 0 and group 5 when sort_pages
};

class WeightFile {
 public:
  // Reads and validates the header and TOC; with rank >= 0, also that the file is rank `rank` of `world`'s
  // (dsw::rank_mismatch), dying with the path and both ranks if not.
  explicit WeightFile(const std::string& path, int rank = -1, int world = 0);
  ~WeightFile();
  WeightFile(const WeightFile&) = delete;
  WeightFile& operator=(const WeightFile&) = delete;

  LoadStats load(const LoadOptions& opt = {});  // allocates the arena and streams the data in

  const DeviceTensor& operator[](const std::string& name) const;  // dies if missing or not loaded
  const DeviceTensor* find(const std::string& name) const;        // nullptr if missing
  const std::vector<DeviceTensor>& tensors() const { return tensors_; }
  const Header& header() const { return header_; }
  void* arena() const { return arena_; }
  uint64_t arena_bytes() const { return arena_bytes_; }
  // Frees the tensors of a LoadOptions::group past 0 (data: nullptr again); returns their bytes, 0 if none are loaded.
  uint64_t drop(int group);

 private:
  std::string path_;
  int fd_ = -1;
  Header header_{};
  std::vector<DeviceTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
  void* arena_ = nullptr;
  uint64_t arena_bytes_ = 0;
  void* group_[kGroups] = {};  // [0]: unused (arena_)
  uint64_t group_bytes_[kGroups] = {};
};

}  // namespace dsw
