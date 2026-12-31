#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hie {

struct GgufHeader;
using TokenId = std::uint32_t;

enum class TokenType : std::uint8_t {
  kNormal = 1,
  kUnknown = 2,
  kControl = 3,
  kUserDefined = 4,
  kUnused = 5,
  kByte = 6
};

struct Token {
  std::string_view piece;
  float score;
  TokenType type;
};

struct SpecialTokens {
  std::optional<TokenId> bos;
  std::optional<TokenId> eos;
  std::optional<TokenId> unknown;
  std::optional<TokenId> padding;
  std::optional<TokenId> separator;
  std::optional<TokenId> mask;
  bool add_bos = false;
  bool add_eos = false;
};

/// Token strings borrow the GGUF bytes. Keep the mapping alive and unchanged.
/// The parsed header itself may be destroyed after construction.
class Vocabulary {
 public:
  /// Throws std::runtime_error for malformed or inconsistent tokenizer metadata.
  explicit Vocabulary(const GgufHeader& header);

  [[nodiscard]] std::string_view model() const noexcept { return model_; }
  [[nodiscard]] std::string_view pre_tokenizer() const noexcept { return pre_tokenizer_; }
  [[nodiscard]] const SpecialTokens& special() const noexcept { return special_; }
  [[nodiscard]] std::span<const Token> tokens() const noexcept { return tokens_; }
  [[nodiscard]] const Token& at(TokenId id) const { return tokens_.at(id); }
  /// Exact lookup of a stored piece, without normalization or unknown substitution.
  [[nodiscard]] std::optional<TokenId> find(std::string_view piece) const;

  /// Wrap an unframed sequence once, following the explicit GGUF add flags.
  [[nodiscard]] std::vector<TokenId> with_boundaries(std::span<const TokenId> ids) const;

 private:
  std::string_view model_;
  std::string_view pre_tokenizer_;
  SpecialTokens special_;
  std::vector<Token> tokens_;
  std::unordered_map<std::string_view, TokenId> ids_;
};

}  // namespace hie
