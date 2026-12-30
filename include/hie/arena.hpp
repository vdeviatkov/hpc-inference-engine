#pragma once

#include <cstddef>
#include <memory>
#include <span>

namespace hie {

/// Single-threaded scratch storage. Reset or destruction invalidates all
/// outstanding spans and tensor views. Storage is uninitialized.
class Arena {
 public:
  static constexpr std::size_t kAlignment = 64;

  /// Acquires the entire buffer up front. May throw std::bad_alloc.
  explicit Arena(std::size_t capacity);
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&&) = delete;
  Arena& operator=(Arena&&) = delete;
  ~Arena() = default;

  /// Returns an empty span for zero bytes or insufficient space, without
  /// consuming any capacity. Each successful allocation starts at kAlignment.
  [[nodiscard]] std::span<std::byte> allocate(std::size_t bytes) noexcept;
  void reset() noexcept { used_ = 0; }

  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  /// Includes padding between allocations.
  [[nodiscard]] std::size_t used() const noexcept { return used_; }

 private:
  struct Deleter {
    void operator()(std::byte* buffer) const noexcept;
  };

  std::unique_ptr<std::byte, Deleter> buffer_;
  std::size_t capacity_;
  std::size_t used_ = 0;
};

}  // namespace hie
