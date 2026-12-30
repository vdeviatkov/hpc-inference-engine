#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "hie/gguf.hpp"

namespace hie {
namespace {

static_assert(std::endian::native == std::endian::little);

class Reader {
 public:
  explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

  GgufHeader header() {
    if (text(4) != "GGUF") {
      fail("bad magic");
    }
    const auto version = read<std::uint32_t>();
    if (version != 3) {
      fail("expected little-endian version 3");
    }
    GgufHeader result{version, read<std::uint64_t>(), {}, 0};
    const auto count = read<std::uint64_t>();
    for (std::uint64_t i = 0; i < count; ++i) {
      const auto key = string();
      if (key.empty() || key.size() > 65535 || key.front() == '.' || key.back() == '.' ||
          key.find("..") != std::string_view::npos ||
          key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_.") !=
              std::string_view::npos) {
        fail("invalid metadata key");
      }
      if (!result.metadata.emplace(key, value(type(), 0)).second) {
        fail("duplicate metadata key");
      }
    }
    result.tensor_info_offset = offset_;
    return result;
  }

 private:
  [[noreturn]] void fail(const char* message) const {
    throw std::runtime_error("GGUF at byte " + std::to_string(offset_) + ": " + message);
  }

  std::span<const std::byte> take(std::uint64_t length) {
    if (length > bytes_.size() - offset_) {
      fail("truncated input");
    }
    const auto part = bytes_.subspan(offset_, length);
    offset_ += part.size();
    return part;
  }

  template <typename T>
  T read() {
    // A preceding variable-length string may leave this field unaligned.
    T result{};
    std::memcpy(&result, take(sizeof(T)).data(), sizeof(T));
    return result;
  }

  std::string_view text(std::uint64_t length) {
    const auto part = take(length);
    return {reinterpret_cast<const char*>(part.data()), part.size()};
  }

  std::string_view string() { return text(read<std::uint64_t>()); }

  GgufType type() {
    const auto tag = read<std::uint32_t>();
    if (tag > static_cast<std::uint32_t>(GgufType::kF64)) {
      fail("unknown metadata type");
    }
    return static_cast<GgufType>(tag);
  }

  // NOLINTNEXTLINE(misc-no-recursion) -- array depth is checked before descending.
  GgufValue value(GgufType tag, unsigned depth) {
    switch (tag) {
      case GgufType::kU8:
        return {read<std::uint8_t>()};
      case GgufType::kI8:
        return {read<std::int8_t>()};
      case GgufType::kU16:
        return {read<std::uint16_t>()};
      case GgufType::kI16:
        return {read<std::int16_t>()};
      case GgufType::kU32:
        return {read<std::uint32_t>()};
      case GgufType::kI32:
        return {read<std::int32_t>()};
      case GgufType::kU64:
        return {read<std::uint64_t>()};
      case GgufType::kI64:
        return {read<std::int64_t>()};
      case GgufType::kF32:
        return {read<float>()};
      case GgufType::kF64:
        return {read<double>()};
      case GgufType::kString:
        return {string()};
      case GgufType::kBool: {
        const auto flag = read<std::uint8_t>();
        if (flag > 1) {
          fail("invalid boolean");
        }
        return {flag != 0};
      }
      case GgufType::kArray: {
        if (depth >= 16) {
          fail("array nesting exceeds 16 levels");
        }
        GgufValue::Array array{type(), {}};
        const auto count = read<std::uint64_t>();
        if (count > bytes_.size() - offset_) {
          fail("impossible array length");
        }
        for (std::uint64_t i = 0; i < count; ++i) {
          array.elements.push_back(value(array.element_type, depth + 1));
        }
        return {std::move(array)};
      }
    }
    fail("unknown metadata type");
  }

  std::span<const std::byte> bytes_;
  std::size_t offset_ = 0;
};

}  // namespace

GgufHeader read_gguf_header(std::span<const std::byte> bytes) {
  return Reader(bytes).header();
}

}  // namespace hie
