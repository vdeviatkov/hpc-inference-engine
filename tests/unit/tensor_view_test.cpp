#include "hie/tensor_view.hpp"

#include <algorithm>
#include <array>
#include <limits>

#include <gtest/gtest.h>

namespace hie {
namespace {

TEST(TensorViewTest, AttentionLayout) {
  const std::array<std::byte, 512> buffer{};
  constexpr std::array<std::size_t, 4> kShape{2, 3, 4, 5};
  constexpr std::array<std::size_t, 4> kStrides{120, 40, 10, 2};
  const auto view = ConstTensorView::contiguous(buffer, DType::kBF16, kShape);
  if (!view) {
    FAIL() << "Expected valid view";
  }
  EXPECT_EQ(view->dtype(), DType::kBF16);
  EXPECT_EQ(view->rank(), 4U);
  EXPECT_EQ(view->numel(), 120U);
  EXPECT_EQ(view->storage().size(), 240U);
  EXPECT_EQ(view->storage().data(), buffer.data());
  EXPECT_TRUE(std::ranges::equal(view->byte_strides(), kStrides));
  EXPECT_EQ(view->byte_offset(std::array<std::size_t, 4>{1, 2, 3, 4}), 238U);
}

TEST(TensorViewTest, TransposeAliasesOriginalStorage) {
  std::array<std::byte, 24> buffer{};
  constexpr std::array<std::size_t, 2> kShape{2, 3};
  const auto view = TensorView::contiguous(buffer, DType::kF32, kShape);
  if (!view) {
    FAIL() << "Expected valid view";
  }
  const auto transposed = view->transpose(0, 1);
  if (!transposed) {
    FAIL() << "Expected valid view";
  }
  EXPECT_TRUE(view->is_contiguous());
  EXPECT_FALSE(transposed->is_contiguous());
  EXPECT_EQ(transposed->shape()[0], 3U);
  EXPECT_EQ(transposed->shape()[1], 2U);
  EXPECT_EQ(transposed->storage().data(), view->storage().data());
  const auto offset = transposed->byte_offset(std::array<std::size_t, 2>{2, 0});
  if (!offset) {
    FAIL() << "Missing offset";
  }
  ASSERT_EQ(*offset, 8U);
  transposed->storage()[*offset] = std::byte{42};
  EXPECT_EQ(buffer[8], std::byte{42});
  EXPECT_FALSE(view->transpose(0, 2));
  EXPECT_FALSE(view->byte_offset(std::array<std::size_t, 2>{0, 3}));
  EXPECT_FALSE(view->byte_offset({}));
}

TEST(TensorViewTest, ScalarAndSingletonAxes) {
  std::array<std::byte, 4> buffer{};
  const auto scalar = TensorView::contiguous(buffer, DType::kI32, {});
  if (!scalar) {
    FAIL() << "Expected valid view";
  }
  EXPECT_EQ(scalar->rank(), 0U);
  EXPECT_EQ(scalar->numel(), 1U);
  EXPECT_EQ(scalar->byte_offset({}), 0U);
  EXPECT_FALSE(scalar->transpose(0, 0));
  constexpr std::array<std::size_t, 2> kShape{1, 2};
  const auto view = TensorView::contiguous(buffer, DType::kF16, kShape);
  if (!view) {
    FAIL() << "Expected valid view";
  }
  const auto transposed = view->transpose(0, 1);
  if (!transposed) {
    FAIL() << "Expected valid view";
  }
  EXPECT_TRUE(transposed->is_contiguous());
}

TEST(TensorViewTest, RejectsInvalidLayouts) {
  std::array<std::byte, 8> buffer{};
  constexpr std::array<std::size_t, 5> kTooMany{1, 1, 1, 1, 1};
  constexpr std::array<std::size_t, 2> kEmpty{1, 0};
  constexpr std::array<std::size_t, 2> kOversized{2, 2};
  constexpr std::array<std::size_t, 2> kOverflow{std::numeric_limits<std::size_t>::max() / 8 + 1,
                                                 2};
  EXPECT_FALSE(TensorView::contiguous(buffer, DType::kF32, kTooMany));
  EXPECT_FALSE(TensorView::contiguous(buffer, DType::kF32, kEmpty));
  EXPECT_FALSE(TensorView::contiguous(buffer, DType::kF32, kOversized));
  EXPECT_FALSE(TensorView::contiguous(buffer, DType::kF32, kOverflow));
}

}  // namespace
}  // namespace hie
