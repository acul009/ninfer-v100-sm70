#include "models/common/speculative/context_lookup.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

using ninfer::models::speculative::ContextLookupMatch;
using ninfer::models::speculative::find_context_continuation;

namespace {
ContextLookupMatch reference(const std::vector<std::int32_t>& tokens, std::size_t n,
                             std::size_t drafts, std::size_t scan) {
    if (n < 2 || !drafts || !scan || tokens.size() <= n) return {};
    const auto suffix = tokens.size() - n;
    ContextLookupMatch result;
    // Independent forward enumeration: each newer match replaces the previous.
    for (std::size_t start = 0; start < suffix; ++start) {
        if (suffix - start > scan) continue;
        std::vector<std::int32_t> candidate(tokens.begin() + start, tokens.begin() + start + n);
        std::vector<std::int32_t> tail(tokens.end() - n, tokens.end());
        if (candidate == tail)
            result = {start + n, std::min(drafts, tokens.size() - start - n)};
    }
    return result;
}
void check(const std::vector<std::int32_t>& tokens, std::size_t n, std::size_t drafts,
           std::size_t scan) {
    const auto expected = reference(tokens, n, drafts, scan);
    // All prompt/output splits must denote the same committed corpus.
    for (std::size_t split = 0; split <= tokens.size(); ++split) {
        const std::span<const std::int32_t> all(tokens);
        const auto actual = find_context_continuation(all.first(split), all.subspan(split),
                                                       n, drafts, scan);
        if (actual != expected) throw std::runtime_error("context continuation mismatch");
        if (actual.count && (actual.source >= tokens.size() ||
                             actual.count > tokens.size() - actual.source))
            throw std::runtime_error("context continuation outside committed corpus");
    }
}
} // namespace
int main() {
    try {
        for (const auto& tokens : std::vector<std::vector<std::int32_t>>{
                 {}, {1}, {1, 2}, {1, 2, 3, 1, 2}, {1, 1, 1, 1, 1},
                 {1, 2, 3, 4, 1, 2, 7, 1, 2}, {1, 2, -1, 9, 1, 2, -1}}) {
            for (std::size_t n : {0, 1, 2, 3, 8})
                for (std::size_t drafts : {0, 1, 3, 7})
                    for (std::size_t scan : {0, 1, 3, 64}) check(tokens, n, drafts, scan);
        }
        std::mt19937 random(137);
        for (int trial = 0; trial < 400; ++trial) {
            std::vector<std::int32_t> tokens(random() % 80);
            for (auto& token : tokens) token = static_cast<std::int32_t>(random() % 5);
            check(tokens, 2 + random() % 9, random() % 8, random() % 60);
            // Same-length edits and truncation/restore cannot carry hidden cursor state.
            if (!tokens.empty()) tokens[random() % tokens.size()] = 97;
            check(tokens, 3, 7, 60);
            tokens.resize(tokens.size() / 2);
            check(tokens, 2, 3, 60);
        }
        // Repeated prefix with a mismatch late in a long ngram (bounded no-hit scan).
        std::vector<std::int32_t> repeated(1024, 1);
        repeated.back() = 2;
        check(repeated, 16, 7, 128);
        std::cout << "context lookup host checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
