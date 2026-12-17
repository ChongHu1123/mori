// SPDX-License-Identifier: MIT
// Captured host callback. Only the worker-owned file is readable. No Python,
// HIP, allocation or per-step logging in this callback.
#include <Python.h>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <mutex>
#include <new>
#include <random>

namespace {
constexpr int page = 4096, depth = 256;

struct Reservoir {
  std::mutex lock;
  std::mt19937_64 rng;
  int32_t* samples;
  int rows, width;
  uint64_t seen = 0;
  Reservoir(int32_t* data, int n, int w, uint32_t seed)
      : rng(seed), samples(data), rows(n), width(w) {}
  void record(int offset, const int32_t* ids, int n) {
    std::lock_guard<std::mutex> guard(lock);
    const uint64_t step = seen++;
    const uint64_t slot =
        step < uint64_t(rows) ? step : std::uniform_int_distribution<uint64_t>(0, step)(rng);
    if (slot >= uint64_t(rows)) return;
    int32_t* dst = samples + slot * width;
    std::fill_n(dst, width, -1);
    for (int j = 0; j < n; ++j) {
      int i = j < width ? j : std::uniform_int_distribution<int>(0, j)(rng);
      if (i < width) dst[i] = offset + ids[j];
    }
  }
};

struct Queue {
  int fd, total, offset, capacity;
  const int32_t *map, *ids, *size, *ready;
  int32_t* status;
  char* out;
  Reservoir* sample;
  int failure = 0;
  std::atomic<bool> active{false};
  std::atomic<bool> collision{false};
  uint64_t pages = 0;
  aio_context_t ctx = 0;
  iocb ops[depth]{}, *list[depth]{};
  io_event events[depth]{};

  int read_chunk(int start, int count) {
    for (int j = 0; j < count; ++j) {
      int logical = ids[start + j];
      if (logical < 0 || logical >= capacity) return 2;
      int phys = map[offset + logical];
      if (phys < 0 || phys >= total) return 3;
      auto& op = ops[j];
      op = {};
      op.aio_data = j;
      op.aio_fildes = fd;
      op.aio_lio_opcode = IOCB_CMD_PREAD;
      op.aio_nbytes = page;
      op.aio_offset = int64_t(phys) * page;
      op.aio_buf = reinterpret_cast<uintptr_t>(out + int64_t(start + j) * page);
      list[j] = &op;
    }
    long posted = syscall(SYS_io_submit, ctx, count, list);
    if (posted <= 0 || posted > count) return 4;
    for (int done = 0; done < posted;) {
      timespec timeout{3, 0};
      long n = syscall(SYS_io_getevents, ctx, 1, posted - done, events + done, &timeout);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0 || n > posted - done) return 5;
      done += n;
    }
    if (posted != count) return 6;
    bool seen[depth]{};
    for (int i = 0; i < count; i++) {
      const auto& e = events[i];
      if (e.res != page || e.res2 || e.data >= unsigned(count) || seen[e.data]) return 7;
      seen[e.data] = true;
    }
    return 0;
  }
  int run() {
    int count = *size;
    if (count < 0 || count > capacity || (count && !*ready)) return 1;
    for (int start = 0; start < count;) {
      const int n = std::min(depth, count - start);
      if (int rc = read_chunk(start, n)) return rc;
      start += n;
    }
    pages += count;
    if (count && sample) sample->record(offset, ids, count);
    return 0;
  }
};
}  // namespace

extern "C" {
Reservoir* planner_sample(int32_t* data, int rows, int width, uint32_t seed) {
  if (!data || rows < 1 || rows > 4096 || width < 1 || width > 512) return nullptr;
  return new (std::nothrow) Reservoir(data, rows, width, seed);
}
// Only call after every queue has drained.
uint64_t planner_drain(Reservoir* r) {
  std::lock_guard<std::mutex> guard(r->lock);
  auto n = r->seen;
  r->seen = 0;
  return n;
}
void planner_delete(Reservoir* r) { delete r; }

Queue* planner_create(int fd, int total, int offset, int capacity, const int32_t* map,
                      const int32_t* ready, const int32_t* ids, const int32_t* size,
                      int32_t* status, char* out, Reservoir* sample) {
  struct stat st{};
  int flags = fcntl(fd, F_GETFL);
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 0 || flags < 0 ||
      !(flags & O_DIRECT) || total < 1 || st.st_size != int64_t(total) * page || capacity < 1 ||
      offset < 0 || offset > total - capacity || !map || !ids || !size || !ready || !status ||
      !out || uintptr_t(out) % page || uintptr_t(status) % alignof(int32_t))
    return nullptr;
  auto q = new (std::nothrow) Queue{};
  if (!q) return nullptr;
  if (syscall(SYS_io_setup, std::min(capacity, depth), &q->ctx)) {
    delete q;
    return nullptr;
  }
  q->fd = fd;
  q->total = total;
  q->offset = offset;
  q->capacity = capacity;
  q->map = map;
  q->ready = ready;
  q->ids = ids;
  q->size = size;
  *status = 0;
  q->status = status;
  q->out = out;
  q->sample = sample;
  return q;
}
void planner_read(Queue* q) {
  // A collision poisons this queue until teardown. Never clear its status
  // on a successful callback or touch another transfer payload.
  if (q->active.exchange(true)) {
    q->collision.store(true);
    __atomic_fetch_or(q->status, 8, __ATOMIC_RELEASE);
    return;
  }
  if (!q->failure) q->failure = q->run();
  if (q->failure) __atomic_fetch_or(q->status, q->failure, __ATOMIC_RELEASE);
  q->active.store(false);
}
int64_t planner_count(Queue* q) {
  if (q->active.load() || q->collision.load() || q->failure) return -1;
  auto n = q->pages;
  q->pages = 0;
  return int64_t(n);
}
int planner_destroy(Queue* q) {
  if (q->active.load() || syscall(SYS_io_destroy, q->ctx)) return -1;
  delete q;
  return 0;
}
}

static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_aio", nullptr, -1, nullptr, nullptr, nullptr, nullptr, nullptr};
PyMODINIT_FUNC PyInit__aio() { return PyModule_Create(&module); }
