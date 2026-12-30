#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace hie {

enum class DType : std::uint8_t { kF32, kF16, kBF16, kI32 };

[[nodiscard]] constexpr std::size_t element_size(DType dtype) noexcept {
  switch (dtype) {
    case DType::kF32:
    case DType::kI32:
      return 4;
    case DType::kF16:
    case DType::kBF16:
      return 2;
  }
  return 0;
}

/// Non-owning dense storage. The caller must keep the buffer alive and handle
/// alignment before typed access. Shape and byte strides are copied inline.
template <typename Byte>
class BasicTensorView {
  static_assert(std::is_same_v<Byte, std::byte> || std::is_same_v<Byte, const std::byte>);

 public:
  static constexpr std::size_t kMaxRank = 4;
  using Dimensions = std::span<const std::size_t>;

  /// Row-major layout. An empty shape is one scalar. Empty axes are unsupported.
  [[nodiscard]] static std::optional<BasicTensorView> contiguous(std::span<Byte> storage,
                                                                 DType dtype,
                                                                 Dimensions shape) noexcept {
    auto bytes = element_size(dtype);
    if (bytes == 0 || shape.size() > kMaxRank) {
      return std::nullopt;
    }
    BasicTensorView view(dtype, shape.size());
    for (auto i = shape.size(); i > 0; --i) {
      const auto extent = shape[i - 1];
      if (extent == 0 || extent > std::numeric_limits<std::size_t>::max() / bytes) {
        return std::nullopt;
      }
      view.shape_[i - 1] = extent;
      view.strides_[i - 1] = bytes;
      bytes *= extent;
    }
    if (bytes > storage.size()) {
      return std::nullopt;
    }
    view.storage_ = storage.first(bytes);
    return view;
  }

  [[nodiscard]] DType dtype() const noexcept { return dtype_; }
  [[nodiscard]] std::size_t rank() const noexcept { return rank_; }
  [[nodiscard]] Dimensions shape() const noexcept { return Dimensions(shape_).first(rank_); }
  [[nodiscard]] Dimensions byte_strides() const noexcept {
    return Dimensions(strides_).first(rank_);
  }
  [[nodiscard]] std::span<Byte> storage() const noexcept { return storage_; }
  [[nodiscard]] std::size_t numel() const noexcept {
    return storage_.size() / element_size(dtype_);
  }

  [[nodiscard]] bool is_contiguous() const noexcept {
    auto expected = element_size(dtype_);
    for (auto i = rank_; i > 0; --i) {
      if (shape_[i - 1] != 1 && strides_[i - 1] != expected) {
        return false;
      }
      expected *= shape_[i - 1];
    }
    return true;
  }

  [[nodiscard]] std::optional<std::size_t> byte_offset(Dimensions indices) const noexcept {
    if (indices.size() != rank_) {
      return std::nullopt;
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < rank_; ++i) {
      if (indices[i] >= shape_[i]) {
        return std::nullopt;
      }
      // Permutations preserve the checked storage bounds.
      offset += indices[i] * strides_[i];
    }
    return offset;
  }

  [[nodiscard]] std::optional<BasicTensorView> transpose(std::size_t a,
                                                         std::size_t b) const noexcept {
    if (a >= rank_ || b >= rank_) {
      return std::nullopt;
    }
    auto result = *this;
    std::swap(result.shape_[a], result.shape_[b]);
    std::swap(result.strides_[a], result.strides_[b]);
    return result;
  }

 private:
  BasicTensorView(DType dtype, std::size_t rank) noexcept : dtype_(dtype), rank_(rank) {}

  DType dtype_;
  std::size_t rank_;
  std::array<std::size_t, kMaxRank> shape_{};
  std::array<std::size_t, kMaxRank> strides_{};
  std::span<Byte> storage_;
};

using TensorView = BasicTensorView<std::byte>;
using ConstTensorView = BasicTensorView<const std::byte>;

}  // namespace hie
