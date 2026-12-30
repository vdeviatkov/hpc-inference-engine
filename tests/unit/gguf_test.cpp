#include "hie/gguf.hpp"

#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace hie {
namespace {

struct FixtureBytes {
  std::string data = "GGUF";

  explicit FixtureBytes(std::uint64_t count = 1) {
    u32(3);
    u64(21);
    u64(count);
  }

  void u32(std::uint32_t n) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
      data.push_back(static_cast<char>((n >> shift) & 255U));
    }
  }
  void u64(std::uint64_t n) {
    u32(static_cast<std::uint32_t>(n));
    u32(static_cast<std::uint32_t>(n >> 32U));
  }
  void text(std::string_view s) {
    u64(s.size());
    data.append(s);
  }
  void field(std::string_view key, std::uint32_t tag) {
    text(key);
    u32(tag);
  }
  auto bytes() const { return std::as_bytes(std::span(data)); }
  GgufHeader parse() const { return read_gguf_header(bytes()); }
};

TEST(GgufTest, ReadsUnalignedFieldsAndBorrowsStrings) {
  FixtureBytes file(3);
  file.field("general.architecture", 8);
  file.text("llama");
  file.field("llama.block_count", 4);
  file.u32(2);
  file.field("tokenizer.ggml.tokens", 9);
  file.u32(8);
  file.u64(2);
  file.text("");
  file.text("hello");
  const auto end = file.data.size();
  file.data.append("tensor directory");
  const auto header = file.parse();
  EXPECT_EQ(header.version, 3U);
  EXPECT_EQ(header.tensor_count, 21U);
  EXPECT_EQ(header.tensor_info_offset, end);
  EXPECT_EQ(std::get<std::string_view>(header.metadata.at("general.architecture").data), "llama");
  EXPECT_EQ(std::get<std::uint32_t>(header.metadata.at("llama.block_count").data), 2U);
  const auto& tokens = std::get<GgufValue::Array>(header.metadata.at("tokenizer.ggml.tokens").data);
  ASSERT_EQ(tokens.elements.size(), 2U);
  EXPECT_EQ(tokens.element_type, GgufType::kString);
  EXPECT_TRUE(std::get<std::string_view>(tokens.elements.front().data).empty());
  EXPECT_EQ(std::get<std::string_view>(tokens.elements.back().data).data(),
            file.data.data() + end - 5);
  for (std::size_t i = 0; i < end; ++i) {
    EXPECT_THROW(static_cast<void>(read_gguf_header(file.bytes().first(i))), std::runtime_error);
  }
}

TEST(GgufTest, PreservesScalarWidthsAndSignedness) {
  FixtureBytes file(11);
  file.field("u8", 0);
  file.data.push_back('A');
  file.field("i8", 1);
  file.data.push_back('\xff');
  file.field("u16", 2);
  file.data.append("\x34\x12");
  file.field("i16", 3);
  file.data.append("\xfe\xff");
  file.field("u32", 4);
  file.u32(UINT32_MAX);
  file.field("i32", 5);
  file.u32(0x80000000U);
  file.field("f32", 6);
  file.u32(0x3fc00000U);
  file.field("flag", 7);
  file.data.push_back('\1');
  file.field("u64", 10);
  file.u64(UINT64_MAX);
  file.field("i64", 11);
  file.u64(UINT64_MAX - 2);
  file.field("f64", 12);
  file.u64(0xc004000000000000ULL);
  const auto header = file.parse();
  const auto& fields = header.metadata;
  EXPECT_EQ(std::get<std::uint8_t>(fields.at("u8").data), 65U);
  EXPECT_EQ(std::get<std::int8_t>(fields.at("i8").data), -1);
  EXPECT_EQ(std::get<std::uint16_t>(fields.at("u16").data), 0x1234U);
  EXPECT_EQ(std::get<std::int16_t>(fields.at("i16").data), -2);
  EXPECT_EQ(std::get<std::uint32_t>(fields.at("u32").data), UINT32_MAX);
  EXPECT_EQ(std::get<std::int32_t>(fields.at("i32").data), INT32_MIN);
  EXPECT_FLOAT_EQ(std::get<float>(fields.at("f32").data), 1.5F);
  EXPECT_TRUE(std::get<bool>(fields.at("flag").data));
  EXPECT_EQ(std::get<std::uint64_t>(fields.at("u64").data), UINT64_MAX);
  EXPECT_EQ(std::get<std::int64_t>(fields.at("i64").data), -3);
  EXPECT_DOUBLE_EQ(std::get<double>(fields.at("f64").data), -2.5);
}

TEST(GgufTest, PreservesEmptyNestedArrayType) {
  FixtureBytes file;
  file.field("a", 9);
  file.u32(9);
  file.u64(1);
  file.u32(6);
  file.u64(0);
  const auto header = file.parse();
  const auto& outer = std::get<GgufValue::Array>(header.metadata.at("a").data);
  ASSERT_EQ(outer.elements.size(), 1U);
  const auto& inner = std::get<GgufValue::Array>(outer.elements.front().data);
  EXPECT_EQ(inner.element_type, GgufType::kF32);
  EXPECT_TRUE(inner.elements.empty());
}

TEST(GgufTest, RejectsInvalidHeaderAndKeys) {
  FixtureBytes file(0);
  EXPECT_TRUE(file.parse().metadata.empty());
  file.data[0] = 'X';
  EXPECT_THROW(file.parse(), std::runtime_error);
  file.data[0] = 'G';
  file.data[4] = 2;
  EXPECT_THROW(file.parse(), std::runtime_error);
  for (const auto* key : {"", "Bad", "a..b", ".a", "a."}) {
    FixtureBytes invalid;
    invalid.field(key, 4);
    invalid.u32(42);
    EXPECT_THROW(invalid.parse(), std::runtime_error);
  }
  FixtureBytes duplicate(2);
  for (int i = 0; i < 2; ++i) {
    duplicate.field("a", 4);
    duplicate.u32(42);
  }
  EXPECT_THROW(duplicate.parse(), std::runtime_error);
}

TEST(GgufTest, RejectsBadTagsFlagsAndLengths) {
  for (const auto tag : {7U, 8U, 9U, 13U, 256U}) {
    FixtureBytes file;
    file.field("x", tag);
    if (tag == 9) {
      file.u32(0);
    }
    file.u64(UINT64_MAX);
    EXPECT_THROW(file.parse(), std::runtime_error);
  }
  FixtureBytes array;
  array.field("x", 9);
  array.u32(13);
  array.u64(0);
  EXPECT_THROW(array.parse(), std::runtime_error);
}

TEST(GgufTest, LimitsNestedArrays) {
  FixtureBytes file;
  file.field("a", 9);
  for (int i = 0; i < 16; ++i) {
    file.u32(9);
    file.u64(1);
  }
  file.u32(0);
  file.u64(0);
  EXPECT_THROW(file.parse(), std::runtime_error);
}

}  // namespace
}  // namespace hie
