#include "hie/mapped_file.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <system_error>

#include <gtest/gtest.h>

#include "hie/tensor_view.hpp"

namespace hie {
namespace {

TEST(MappedFileTest, TensorAliasesReadOnlyMappingAtNonzeroOffset) {
  const MappedFile file("tensors.f32");
  const auto bytes = file.bytes();
  ASSERT_EQ(bytes.size(), std::filesystem::file_size("tensors.f32"));

  // First prompt, layer.0 in golden/tiny-llama/manifest.json.
  constexpr std::size_t kOffset = 1280;
  constexpr std::array<std::size_t, 2> kShape{10, 32};
  ASSERT_GT(bytes.size(), kOffset);
  const auto view = ConstTensorView::contiguous(bytes.subspan(kOffset), DType::kF32, kShape);
  if (!view) {
    FAIL() << "Expected a mapped tensor";
  }
  EXPECT_EQ(view->storage().data(), bytes.data() + kOffset);
  EXPECT_EQ(view->storage().size(), 1280U);

  std::ifstream input("tensors.f32", std::ios::binary);
  input.seekg(kOffset);
  std::array<std::byte, 1280> expected{};
  ASSERT_TRUE(input.read(reinterpret_cast<char*>(expected.data()), expected.size()));
  EXPECT_TRUE(std::ranges::equal(view->storage(), expected));
}

TEST(MappedFileTest, RejectsMissingFile) {
  EXPECT_THROW(MappedFile{"missing.f32"}, std::system_error);
}

TEST(MappedFileTest, RejectsEmptyFile) {
  EXPECT_THROW(MappedFile{"empty.f32"}, std::system_error);
}

TEST(MappedFileTest, RejectsDirectory) {
  EXPECT_THROW(MappedFile{"."}, std::system_error);
}

}  // namespace
}  // namespace hie
