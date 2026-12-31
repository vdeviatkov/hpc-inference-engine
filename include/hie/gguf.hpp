#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "hie/tensor_view.hpp"

namespace hie {

// GGUF v3 metadata wire tags, distinct from tensor storage types.
enum class GgufType : std::uint8_t {
  kU8 = 0,
  kI8 = 1,
  kU16 = 2,
  kI16 = 3,
  kU32 = 4,
  kI32 = 5,
  kF32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kU64 = 10,
  kI64 = 11,
  kF64 = 12
};

struct GgufValue {
  struct Array {
    GgufType element_type;
    std::vector<GgufValue> elements;
  };
  std::variant<std::uint8_t, std::int8_t, std::uint16_t, std::int16_t, std::uint32_t, std::int32_t,
               float, bool, std::string_view, Array, std::uint64_t, std::int64_t, double>
      data;
};

struct GgufHeader {
  std::uint32_t version;
  std::uint64_t tensor_count;
  std::map<std::string_view, GgufValue> metadata;
  std::size_t tensor_info_offset;
};

/// Reads only the little-endian v3 header and metadata. Keys and strings borrow
/// bytes from the input. Throws std::runtime_error on malformed or unsupported input.
[[nodiscard]] GgufHeader read_gguf_header(std::span<const std::byte> bytes);

struct GgufFile {
  GgufHeader header;
  std::size_t tensor_data_offset;
  std::map<std::string_view, ConstTensorView> tensors;
};

/// Reads a complete dense GGUF file. Keep the input alive and unchanged for
/// all borrowed names, metadata and row-major tensor views. Throws
/// std::runtime_error on invalid layouts or unsupported storage types.
[[nodiscard]] GgufFile read_gguf(std::span<const std::byte> bytes);

}  // namespace hie
