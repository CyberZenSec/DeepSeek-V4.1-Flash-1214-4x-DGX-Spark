// Host only: g++ -std=c++17 -O3 tests/copy_sam_test.cpp -o /tmp/copy_test && /tmp/copy_test
#undef NDEBUG
#include "../copy.h"

#include <atomic>
#include <cassert>
#include <thread>
#include <cstdio>
#include <random>

// Extending a cached prompt must give the same matches and draft windows as a fresh build.
int main() {
  setenv("DSGB10_COPY_SAM", "1", 1);
  setenv("DSGB10_COPY_SELF", "1", 1);
  // Shared prompt drafts require a long prompt match. Do not use matches
  // in a session's own generated text or its client's prediction here.
  srv::CopyKnobs kn;
  assert(!kn.prompt_candidate(1024, 128, 0.f));
  kn.prompt_pair_limit = 8192;
  assert(kn.prompt_candidate(8192, 48, 0.f));
  assert(!kn.prompt_candidate(8193, 256, 0.f));
  assert(!kn.prompt_candidate(1024, 47, 0.f));
  assert(!kn.prompt_candidate(1024, 256, 0.7f));
  srv::CopySrc match;
  match.src = 0;
  match.sp = 100;
  match.mlen = 23;
  assert(!match.prompt_ready());
  match.mlen = 24;
  assert(match.prompt_ready());
  match.src = 1;
  assert(!match.prompt_ready());
  match.src = 2;
  assert(!match.prompt_ready());
  match.src = 0;
  match.fails = 1;
  assert(!match.prompt_ready());

  std::mt19937 rng(1214);
  std::vector<int32_t> prompt(32768);
  for (int i = 0; i < (int)prompt.size(); ++i)
    prompt[i] = i % 503 == 0 ? -1 : (i > 256 && i % 41 < 19 ? prompt[i - 251] : int(rng() % 512));

  // A fork or cancellation can reuse a slot while an earlier index is
  // pending. The worker must read its own snapshot and publish only on
  // a full token match. A second request must not queue or steal the job.
  static std::atomic<bool> wait{true};
  srv::CopyPrebuild pending;
  srv::CopyCorpus staged;
  assert(pending.start(3, prompt.data(), 16384, staged, [] {
    while (wait.load()) std::this_thread::yield();
  }));
  assert(!pending.start(4, prompt.data(), 16384, staged));
  assert(!pending.take(4, prompt.data(), 16384, staged));
  prompt[8191] += 1;
  wait.store(false);
  assert(!pending.take(3, prompt.data(), 16384, staged));
  assert(staged.c.empty());
  assert(pending.start(3, prompt.data(), 16384, staged));
  assert(!pending.take(3, prompt.data(), 16383, staged));
  assert(pending.start(4, prompt.data(), 16384, staged));
  assert(pending.take(4, prompt.data(), 16384, staged));
  assert(!pending.take(4, prompt.data(), 16384, staged));
  assert(!pending.start(4, prompt.data(), 32768, staged));  // append
  assert(staged.sam.size() == 16384);
  {
    srv::CopyPrebuild cancelled;
    assert(cancelled.start(2, prompt.data(), 32768, srv::CopyCorpus{}));
  }  // destructor joins before releasing the snapshot

  srv::CopyCorpus cached;
  for (int n : {4096, 4160, 4225, 4737, 5249, 16384, 32768, 8192, 8704}) {
    if (pending.start(1, prompt.data(), n, cached)) {
      assert(pending.take(1, prompt.data(), n, cached));
    } else {
      cached.set(prompt.data(), n);
    }
    srv::CopyCorpus fresh;
    fresh.set(prompt.data(), n);
    assert(cached.sam.size() == n);
    for (int i = 0; i < 128; ++i) {
      const int start = rng() % (n - 128);
      const int near = rng() % n;
      int l1, l2;
      const int p = cached.sam.find(prompt.data() + start, 64, n, &l1, near);
      const int q = fresh.sam.find(prompt.data() + start, 64, n, &l2, near);
      assert(p == q && l1 == l2);
      srv::CopySrc a, b;
      a.init(&cached, prompt.data(), n, prompt[start], {});
      b.init(&fresh, prompt.data(), n, prompt[start], {});
      for (int j = 1; j < 64; ++j) {
        a.feed(prompt[start + j]);
        b.feed(prompt[start + j]);
        int32_t x[64], y[64];
        const int count = a.window(x, 64);
        assert(count == b.window(y, 64) && std::equal(x, x + count, y));
      }
    }
  }
  std::puts("copy_sam_test PASS");
}
