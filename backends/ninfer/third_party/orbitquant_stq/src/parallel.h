#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "orbitquant/stq.h"

namespace orbitquant::stq {

// body(i) for every i in [0, count), with `parallel` or on all hardware threads.
inline void run(const ParallelFor& parallel, std::int64_t count,
         const std::function<void(std::int64_t)>& body) {
  if (parallel) {
    parallel(count, body);
    return;
  }
  const auto threads =
      std::min<std::int64_t>(count, std::max(1u, std::thread::hardware_concurrency()));
  std::atomic<std::int64_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&] {
    try {
      for (std::int64_t i; (i = next.fetch_add(1)) < count;) body(i);
    } catch (...) {
      const std::lock_guard<std::mutex> lock(error_mutex);
      error = std::current_exception();
      next = count;
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(std::size_t(threads));
  try {
    for (std::int64_t i = 1; i < threads; ++i) pool.emplace_back(work);
  } catch (const std::exception&) {
    // The system allows no more threads: the ones that run share the work.
  }
  work();
  for (auto& thread : pool) thread.join();
  if (error) std::rethrow_exception(error);
}

}  // namespace orbitquant::stq
