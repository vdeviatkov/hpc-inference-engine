#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

namespace hie {

/// Owns a read-only mapping of a nonempty regular file. Keep the file contents
/// and length stable while mapped. All borrowed views expire with this owner.
class MappedFile {
 public:
  /// Throws std::system_error on open, validation or mapping failure.
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&&) = delete;
  MappedFile& operator=(MappedFile&&) = delete;

  [[nodiscard]] std::span<const std::byte> bytes() const& noexcept {
    return {static_cast<const std::byte*>(address_), size_};
  }
  std::span<const std::byte> bytes() const&& = delete;

 private:
  void* address_ = nullptr;
  std::size_t size_ = 0;
};

}  // namespace hie
