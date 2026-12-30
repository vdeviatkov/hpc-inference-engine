#include "hie/mapped_file.hpp"

#include <cerrno>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hie {
namespace {

struct FileDescriptor {
  int fd;
  ~FileDescriptor() { ::close(fd); }
  explicit FileDescriptor(int descriptor) : fd(descriptor) {}
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;
  FileDescriptor(FileDescriptor&&) = delete;
  FileDescriptor& operator=(FileDescriptor&&) = delete;
};

}  // namespace

MappedFile::MappedFile(const std::filesystem::path& path) {
  // Avoid blocking on a FIFO before we can check the file type.
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) {
    throw std::system_error(errno, std::generic_category(), "open");
  }
  const FileDescriptor owner(fd);
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    throw std::system_error(errno, std::generic_category(), "fstat");
  }
  if (!S_ISREG(info.st_mode) || info.st_size <= 0) {
    throw std::system_error(std::make_error_code(std::errc::invalid_argument),
                            "expected a nonempty regular file");
  }
  if (!std::in_range<std::size_t>(info.st_size)) {
    throw std::system_error(std::make_error_code(std::errc::file_too_large));
  }
  size_ = static_cast<std::size_t>(info.st_size);
  address_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  if (address_ == MAP_FAILED) {
    throw std::system_error(errno, std::generic_category(), "mmap");
  }
  // The mapping retains the file after the descriptor closes.
}

MappedFile::~MappedFile() {
  ::munmap(address_, size_);
}

}  // namespace hie
