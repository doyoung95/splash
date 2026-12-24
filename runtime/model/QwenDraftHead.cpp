#include "model/QwenDraftHead.hpp"

#include <cstdint>

namespace splash::model {
namespace {

constexpr uint64_t kCommonTokens[] = {
#include "model/QwenDraftTokens.inc"
};
static_assert(sizeof(kCommonTokens) * 8 == 248'320);

} // namespace

const ops::DraftHeadOrder &qwenDraftHeadOrder() {
  static const ops::DraftHeadOrder order(kCommonTokens, kQwenCommonDraftVocabulary, kQwenNarrowDraftVocabulary.leading,
                                         kQwenDraftVocabulary);
  return order;
}

} // namespace splash::model
