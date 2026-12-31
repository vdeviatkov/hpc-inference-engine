#include "hie/vocabulary.hpp"

#include <limits>
#include <stdexcept>
#include <string>

#include "hie/gguf.hpp"

namespace hie {
namespace {

[[noreturn]] void invalid(std::string_view key) {
  throw std::runtime_error("Invalid GGUF tokenizer metadata: " + std::string(key));
}

template <typename T>
const T& checked(const GgufValue& value, std::string_view key) {
  const auto* item = std::get_if<T>(&value.data);
  if (item == nullptr) {
    invalid(key);
  }
  return *item;
}

template <typename T>
const T* field(const GgufHeader& header, std::string_view key) {
  const auto it = header.metadata.find(key);
  return it == header.metadata.end() ? nullptr : &checked<T>(it->second, key);
}

const GgufValue::Array* array_field(const GgufHeader& header, std::string_view key, GgufType type,
                                    std::optional<std::size_t> count = {}) {
  const auto* array = field<GgufValue::Array>(header, key);
  if (array != nullptr &&
      (array->element_type != type || (count && array->elements.size() != *count))) {
    invalid(key);
  }
  return array;
}

SpecialTokens read_special(const GgufHeader& header, std::size_t count) {
  const auto id = [&](std::string_view key) -> std::optional<TokenId> {
    const auto* value = field<TokenId>(header, key);
    if (value == nullptr) {
      return std::nullopt;
    }
    if (*value >= count) {
      invalid(key);
    }
    return *value;
  };
  const auto enabled = [&](std::string_view key, std::optional<TokenId> marker) {
    const auto* flag = field<bool>(header, key);
    if (flag == nullptr || !*flag) {
      return false;
    }
    if (!marker) {
      invalid(key);
    }
    return true;
  };

  SpecialTokens result;
  result.bos = id("tokenizer.ggml.bos_token_id");
  result.eos = id("tokenizer.ggml.eos_token_id");
  result.unknown = id("tokenizer.ggml.unknown_token_id");
  result.padding = id("tokenizer.ggml.padding_token_id");
  result.mask = id("tokenizer.ggml.mask_token_id");
  result.separator = id("tokenizer.ggml.separator_token_id");
  // Older GGUF converters spell this key "seperator".
  if (const auto legacy = id("tokenizer.ggml.seperator_token_id")) {
    if (result.separator && result.separator != legacy) {
      invalid("conflicting separator IDs");
    }
    result.separator = legacy;
  }
  result.add_bos = enabled("tokenizer.ggml.add_bos_token", result.bos);
  result.add_eos = enabled("tokenizer.ggml.add_eos_token", result.eos);
  return result;
}

}  // namespace

Vocabulary::Vocabulary(const GgufHeader& header) {
  const auto* model = field<std::string_view>(header, "tokenizer.ggml.model");
  if (model == nullptr || model->empty()) {
    invalid("tokenizer.ggml.model");
  }
  model_ = *model;
  if (const auto* pre = field<std::string_view>(header, "tokenizer.ggml.pre")) {
    pre_tokenizer_ = *pre;
  }

  const auto* pieces = array_field(header, "tokenizer.ggml.tokens", GgufType::kString);
  if (pieces == nullptr || pieces->elements.empty() ||
      pieces->elements.size() > std::numeric_limits<TokenId>::max()) {
    invalid("tokenizer.ggml.tokens");
  }
  const auto count = pieces->elements.size();
  const auto* scores = array_field(header, "tokenizer.ggml.scores", GgufType::kF32, count);
  const auto* types = array_field(header, "tokenizer.ggml.token_type", GgufType::kI32, count);
  special_ = read_special(header, count);
  tokens_.reserve(count);
  ids_.reserve(count);
  for (TokenId i = 0; i < count; ++i) {
    const auto piece = checked<std::string_view>(pieces->elements[i], "tokenizer.ggml.tokens");
    if (!ids_.emplace(piece, i).second) {
      invalid("duplicate token piece at ID " + std::to_string(i));
    }
    const auto score =
        scores == nullptr ? 0.0F : checked<float>(scores->elements[i], "tokenizer.ggml.scores");
    const auto type = types == nullptr
                          ? 1
                          : checked<std::int32_t>(types->elements[i], "tokenizer.ggml.token_type");
    if (type < 1 || type > 6) {
      invalid("tokenizer.ggml.token_type");
    }
    tokens_.push_back({piece, score, static_cast<TokenType>(type)});
  }
}

std::optional<TokenId> Vocabulary::find(std::string_view piece) const {
  const auto it = ids_.find(piece);
  if (it == ids_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::vector<TokenId> Vocabulary::with_boundaries(std::span<const TokenId> ids) const {
  std::vector<TokenId> result;
  result.reserve(ids.size() + 2);
  if (special_.add_bos && special_.bos) {
    result.push_back(special_.bos.value());
  }
  for (const auto id : ids) {
    if (id >= tokens_.size()) {
      throw std::out_of_range("Token ID outside vocabulary");
    }
    result.push_back(id);
  }
  if (special_.add_eos && special_.eos) {
    result.push_back(special_.eos.value());
  }
  return result;
}

}  // namespace hie
