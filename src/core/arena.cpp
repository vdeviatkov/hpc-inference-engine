#include "hie/arena.hpp"

#include <new>

namespace hie {

Arena::Arena(std::size_t capacity)
    : buffer_(capacity == 0 ? nullptr
                            : static_cast<std::byte*>(
                                  ::operator new(capacity, std::align_val_t{kAlignment}))),
      capacity_(capacity) {}

void Arena::Deleter::operator()(std::byte* buffer) const noexcept {
  ::operator delete(buffer, std::align_val_t{kAlignment});
}

std::span<std::byte> Arena::allocate(std::size_t bytes) noexcept {
  // Align only the start so the last allocation may use an unaligned tail.
  const auto padding = (kAlignment - used_ % kAlignment) % kAlignment;
  const auto remaining = capacity_ - used_;
  if (bytes == 0 || padding > remaining || bytes > remaining - padding) {
    return {};
  }
  const auto start = used_ + padding;
  used_ = start + bytes;
  return {buffer_.get() + start, bytes};
}

}  // namespace hie
