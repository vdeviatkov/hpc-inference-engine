#include "hie/arena.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "hie/tensor_view.hpp"

namespace hie {
namespace {

TEST(ArenaTest, AlignsIndependentBuffersAndUsesExactTail) {
  Arena arena(67);
  EXPECT_EQ(arena.capacity(), 67U);
  auto first = arena.allocate(5);
  ASSERT_EQ(first.size(), 5U);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(first.data()) % 64U, 0U);
  first.back() = std::byte{42};
  EXPECT_EQ(arena.used(), 5U);

  auto second = arena.allocate(3);
  ASSERT_EQ(second.size(), 3U);
  EXPECT_EQ(second.data(), first.data() + 64);
  second.front() = std::byte{7};
  EXPECT_EQ(first.back(), std::byte{42});
  EXPECT_EQ(arena.used(), arena.capacity());
  EXPECT_TRUE(arena.allocate(1).empty());
}

TEST(ArenaTest, FailedRequestsDoNotConsumePaddingOrOverflow) {
  Arena arena(66);
  ASSERT_EQ(arena.allocate(1).size(), 1U);
  EXPECT_TRUE(arena.allocate(0).empty());
  EXPECT_TRUE(arena.allocate(3).empty());
  EXPECT_TRUE(arena.allocate(std::numeric_limits<std::size_t>::max()).empty());
  EXPECT_EQ(arena.used(), 1U);
  EXPECT_EQ(arena.allocate(2).size(), 2U);
}

TEST(ArenaTest, RejectsRequestsWhenPaddingAloneExceedsRemainingSpace) {
  Arena arena(10);
  ASSERT_EQ(arena.allocate(1).size(), 1U);
  EXPECT_TRUE(arena.allocate(1).empty());
  EXPECT_EQ(arena.used(), 1U);
}

TEST(ArenaTest, EmptyArenaStaysEmpty) {
  Arena arena(0);
  EXPECT_TRUE(arena.allocate(1).empty());
  arena.reset();
  EXPECT_EQ(arena.used(), 0U);
}

TEST(ArenaTest, ReusesTensorStorageAfterReset) {
  Arena arena(128);
  auto bytes = arena.allocate(64);
  const auto view = TensorView::contiguous(bytes, DType::kF32, std::array<std::size_t, 2>{4, 4});
  if (!view) {
    FAIL() << "Expected a tensor over arena storage";
  }
  EXPECT_EQ(view->storage().data(), bytes.data());
  EXPECT_EQ(arena.allocate(64).size(), 64U);
  arena.reset();
  EXPECT_EQ(arena.used(), 0U);
  auto whole = arena.allocate(128);
  ASSERT_EQ(whole.size(), 128U);
  EXPECT_EQ(whole.data(), bytes.data());
}

}  // namespace
}  // namespace hie
