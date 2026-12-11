#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::models::speculative {

struct ContextLookupMatch {
    std::size_t source = 0;
    std::size_t count  = 0;
    bool operator==(const ContextLookupMatch&) const = default;
};

// Find the newest earlier occurrence of the trailing ngram, returning its available
// committed continuation. Tokens may be split across prompt/output without copying.
// This stateless search borrows both spans only for this call: mutation, restore and
// request reuse cannot leave a stale cursor. It does not license token acceptance.
// Scan visits at most scan_limit candidate starts; ngram and scan_limit bound work.
// A zero draft/scan limit, ngram<2 or insufficient history returns an empty match.
inline ContextLookupMatch find_context_continuation(std::span<const std::int32_t> prompt,
                                                    std::span<const std::int32_t> output,
                                                    std::size_t ngram,
                                                    std::size_t max_drafts,
                                                    std::size_t scan_limit) {
    if (output.size() > static_cast<std::size_t>(-1) - prompt.size())
        throw std::length_error("context lookup token count overflow");
    const auto total = prompt.size() + output.size();
    if (ngram < 2 || !max_drafts || !scan_limit || total <= ngram) return {};
    const auto token = [&](std::size_t i) {
        return i < prompt.size() ? prompt[i] : output[i - prompt.size()];
    };
    const auto suffix = total - ngram;
    const auto begin = suffix > scan_limit ? suffix - scan_limit : 0;
    // Candidate starts strictly precede suffix, so every hit has >=1 committed
    // continuation token. Overlapping matches may only read existing tokens.
    for (auto start = suffix; start > begin;) {
        --start;
        bool equal = true;
        for (std::size_t j = 0; j < ngram; ++j) {
            if (token(start + j) != token(suffix + j)) {
                equal = false;
                break;
            }
        }
        if (equal) {
            const auto source = start + ngram;
            return {source, std::min(max_drafts, total - source)};
        }
    }
    return {};
}

} // namespace ninfer::models::speculative
