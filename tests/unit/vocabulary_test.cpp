#include "hie/vocabulary.hpp"

#include <array>
#include <stdexcept>

#include <gtest/gtest.h>

#include "hie/gguf.hpp"

namespace hie {
namespace {
using namespace std::string_view_literals;

GgufHeader fixture() {
  GgufHeader header{};
  header.metadata["tokenizer.ggml.model"] = {"llama"sv};
  header.metadata["tokenizer.ggml.tokens"] = {
      GgufValue::Array{GgufType::kString, {{"<s>"sv}, {"</s>"sv}, {"▁hi"sv}, {"<0x00>"sv}}}};
  return header;
}

TEST(VocabularyTest, PreservesPiecesScoresAndTypes) {
  auto header = fixture();
  header.metadata["tokenizer.ggml.pre"] = {"default"sv};
  header.metadata["tokenizer.ggml.scores"] = {
      GgufValue::Array{GgufType::kF32, {{0.F}, {0.F}, {-2.5F}, {0.F}}}};
  header.metadata["tokenizer.ggml.token_type"] = {
      GgufValue::Array{GgufType::kI32, {{3}, {3}, {1}, {6}}}};
  const Vocabulary vocab(header);
  EXPECT_EQ(vocab.model(), "llama");
  EXPECT_EQ(vocab.pre_tokenizer(), "default");
  ASSERT_EQ(vocab.tokens().size(), 4U);
  EXPECT_EQ(vocab.at(0).type, TokenType::kControl);
  EXPECT_EQ(vocab.at(3).type, TokenType::kByte);
  EXPECT_FLOAT_EQ(vocab.at(2).score, -2.5F);
  EXPECT_EQ(vocab.find("▁hi"), 2U);
  EXPECT_FALSE(vocab.find("hi"));
  EXPECT_THROW(static_cast<void>(vocab.at(4)), std::out_of_range);
}

TEST(VocabularyTest, DefaultsDoNotInferMarkersFromText) {
  const Vocabulary vocab(fixture());
  EXPECT_FALSE(vocab.special().bos);
  EXPECT_FALSE(vocab.special().unknown);
  EXPECT_TRUE(vocab.with_boundaries({}).empty());
  EXPECT_EQ(vocab.at(0).type, TokenType::kNormal);
  EXPECT_FLOAT_EQ(vocab.at(2).score, 0.F);
  EXPECT_THROW(static_cast<void>(vocab.with_boundaries(std::array{4U})), std::out_of_range);
}

TEST(VocabularyTest, WrapsSequencesWithConfiguredMarkers) {
  auto header = fixture();
  header.metadata["tokenizer.ggml.bos_token_id"] = {0U};
  header.metadata["tokenizer.ggml.eos_token_id"] = {1U};
  header.metadata["tokenizer.ggml.add_bos_token"] = {true};
  header.metadata["tokenizer.ggml.add_eos_token"] = {true};
  const Vocabulary vocab(header);
  EXPECT_EQ(vocab.with_boundaries(std::array{2U}), (std::vector<TokenId>{0, 2, 1}));
  EXPECT_EQ(vocab.with_boundaries({}), (std::vector<TokenId>{0, 1}));
}

TEST(VocabularyTest, SharedZeroIdsDoNotForceInsertion) {
  auto header = fixture();
  header.metadata["tokenizer.ggml.model"] = {"gpt2"sv};
  header.metadata["tokenizer.ggml.bos_token_id"] = {0U};
  header.metadata["tokenizer.ggml.eos_token_id"] = {0U};
  header.metadata["tokenizer.ggml.unknown_token_id"] = {0U};
  header.metadata["tokenizer.ggml.add_bos_token"] = {false};
  const Vocabulary vocab(header);
  EXPECT_EQ(vocab.special().unknown, 0U);
  EXPECT_EQ(vocab.special().eos, 0U);
  EXPECT_EQ(vocab.special().bos, 0U);
  EXPECT_FALSE(vocab.find("absent"));
  EXPECT_EQ(vocab.with_boundaries(std::array{2U}), std::vector<TokenId>{2});
}

TEST(VocabularyTest, ChecksSpecialIdsAndLegacySeparator) {
  auto header = fixture();
  header.metadata["tokenizer.ggml.seperator_token_id"] = {1U};
  header.metadata["tokenizer.ggml.padding_token_id"] = {2U};
  header.metadata["tokenizer.ggml.mask_token_id"] = {3U};
  const Vocabulary vocab(header);
  EXPECT_EQ(vocab.special().separator, 1U);
  EXPECT_EQ(vocab.special().padding, 2U);
  EXPECT_EQ(vocab.special().mask, 3U);
  header.metadata["tokenizer.ggml.separator_token_id"] = {0U};
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
  header = fixture();
  header.metadata["tokenizer.ggml.eos_token_id"] = {4U};
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
  header = fixture();
  header.metadata["tokenizer.ggml.add_bos_token"] = {true};
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
}

TEST(VocabularyTest, RejectsMissingDuplicateOrInconsistentMetadata) {
  auto header = fixture();
  header.metadata.erase("tokenizer.ggml.tokens");
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
  header.metadata["tokenizer.ggml.tokens"] = {
      GgufValue::Array{GgufType::kString, {{"a"sv}, {"a"sv}}}};
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
  header = fixture();
  header.metadata["tokenizer.ggml.scores"] = {GgufValue::Array{GgufType::kF32, {{0.F}}}};
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
  header = fixture();
  header.metadata["tokenizer.ggml.token_type"] = {
      GgufValue::Array{GgufType::kI32, {{1}, {1}, {1}, {7}}}};
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
  header = fixture();
  header.metadata["tokenizer.ggml.add_eos_token"] = {1U};
  EXPECT_THROW(Vocabulary{header}, std::runtime_error);
}
}  // namespace
}  // namespace hie
