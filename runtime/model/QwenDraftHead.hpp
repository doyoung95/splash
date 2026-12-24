#pragma once

#include "model/QwenHybridLayout.hpp"
#include "ops/DraftSelector.hpp"

namespace splash::model {

// The rows [0, 58,112) and [238,912, 248,320) of a Qwen vocabulary head in the
// order of qwenDraftHeadOrder: the tokens of 74.7M a Qwen4-35B-A3B answered or
// read most often, every Hangul token, every token of a part of a character
// and the special ones, 67,520 of 248,320. No CJK token of
// kQwenDraftVocabulary's is among them.
inline constexpr ops::DraftVocabulary kQwenCommonDraftVocabulary{58'112, 238'912};

// That order. It swaps rows of [0, 95,744) with each other, and rows of
// [148,288, 248,000), so kQwenNarrowDraftVocabulary and kQwenDraftVocabulary
// hold the tokens they hold without it.
[[nodiscard]] const ops::DraftHeadOrder &qwenDraftHeadOrder();

// The order of the rows of `target`'s vocabulary head, null for the tokens' own
// (QwenTargetDimensions::commonDraftVocabulary).
[[nodiscard]] inline const ops::DraftHeadOrder *draftHeadOrder(const QwenTargetDimensions &target) {
  return target.commonDraftVocabulary ? &qwenDraftHeadOrder() : nullptr;
}

} // namespace splash::model
