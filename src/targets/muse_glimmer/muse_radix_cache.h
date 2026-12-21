#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace ninfer::targets::muse_glimmer {

// ---------------------------------------------------------------------------
// Content-Addressed Multimodal 64-Token Radix Prefix Tree + CoW Page Allocator
//   - Keys every complete 64-token page by chained hash of:
//       (parent_hash, tokens[0..63], per_position_image_hash[0..63])
//     guaranteeing ZERO cross-agent image cache collision even for identical-size images,
//     AND 100% multi-turn multi-image prefix reuse ([sys, imgA, t1] -> [sys, imgA, t1, imgB, t2])!
//   - Manages physical pages [0 .. pool_pages-1] with Copy-on-Write reference counting and
//     automatic LRU eviction of unpinned Radix leaves!
// ---------------------------------------------------------------------------
struct RadixBlockKey {
    std::uint64_t chain_hash = 0;
    std::uint64_t parent_hash = 0;
    std::array<std::int32_t, 64> tokens{};
    std::array<std::uint64_t, 64> img_hashes{};

    bool operator==(const RadixBlockKey& o) const noexcept {
        return chain_hash == o.chain_hash && parent_hash == o.parent_hash && tokens == o.tokens &&
               img_hashes == o.img_hashes;
    }
};

struct RadixBlockKeyHash {
    std::size_t operator()(const RadixBlockKey& k) const noexcept {
        return static_cast<std::size_t>(k.chain_hash);
    }
};

inline std::uint64_t radix_mix64(std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

inline RadixBlockKey make_radix_block_key(std::uint64_t parent_hash, const std::int32_t* toks64,
                                          const std::uint64_t* img_hashes64) noexcept {
    RadixBlockKey k;
    k.parent_hash = parent_hash;
    std::uint64_t h = radix_mix64(14695981039346656037ULL, parent_hash);
    for (int i = 0; i < 64; ++i) {
        k.tokens[i] = toks64[i];
        k.img_hashes[i] = img_hashes64 ? img_hashes64[i] : 0ULL;
        h = radix_mix64(h, static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.tokens[i])));
        if (k.img_hashes[i] != 0ULL) { h = radix_mix64(h, k.img_hashes[i]); }
    }
    if (h == 0ULL) { h = 1ULL; }
    k.chain_hash = h;
    return k;
}

// Compute per-token image hashes aligned 1-to-1 with `tokens`.
// Non-patch tokens get 0; each `<|patch|>` token gets a unique hash mixing its image's
// (content_hash, grid_h, grid_w, patch_index_within_image) so every 64-tok block is uniquely
// content-addressed even if an image spans multiple 64-tok pages!
template <typename ImageVec>
inline std::vector<std::uint64_t> compute_per_token_image_hashes(
    const std::vector<std::int32_t>& tokens, const ImageVec& images, std::int32_t patch_token_id) {
    std::vector<std::uint64_t> out(tokens.size(), 0ULL);
    if (images.empty()) { return out; }

    std::size_t img_idx = 0;
    int img_tok_rem     = 0;
    int img_tok_pos     = 0;
    std::uint64_t cur_h = 0;

    auto advance_image = [&]() -> bool {
        while (img_idx < images.size()) {
            const auto& im = images[img_idx++];
            const int nt   = (im.grid_h / 2) * (im.grid_w / 2);
            if (nt > 0) {
                cur_h = radix_mix64(im.content_hash,
                                    (static_cast<std::uint64_t>(im.grid_h) << 32) |
                                        static_cast<std::uint64_t>(im.grid_w));
                if (cur_h == 0ULL) { cur_h = 1ULL; }
                img_tok_rem = nt;
                img_tok_pos = 0;
                return true;
            }
        }
        return false;
    };

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == patch_token_id) {
            if (img_tok_rem <= 0 && !advance_image()) { break; }
            out[i] = radix_mix64(cur_h, static_cast<std::uint64_t>(img_tok_pos++));
            if (out[i] == 0ULL) { out[i] = 1ULL; }
            --img_tok_rem;
        }
    }
    return out;
}

class PagedRadixPool {
public:
    static constexpr int kPageTokens = 64;

    struct RadixEntry {
        int phys_page           = -1;
        int depth_pages         = 0; // 1-based page index (1 = tokens [0..63])
        std::uint64_t last_used = 0;
        int child_count         = 0;
        RadixBlockKey parent_key;
        bool has_parent         = false;
    };

    void init(int num_pages) {
        pool_pages_ = std::max(0, num_pages);
        active_refs_.assign(static_cast<std::size_t>(pool_pages_), 0);
        in_radix_.assign(static_cast<std::size_t>(pool_pages_), 0);
        free_pages_.clear();
        free_pages_.reserve(static_cast<std::size_t>(pool_pages_));
        for (int p = pool_pages_ - 1; p >= 0; --p) { free_pages_.push_back(p); }
        radix_.clear();
        tick_ = 0;
    }

    int pool_pages() const noexcept { return pool_pages_; }
    int free_page_count() const noexcept { return static_cast<int>(free_pages_.size()); }
    int radix_page_count() const noexcept { return static_cast<int>(radix_.size()); }

    int available_pages() const noexcept {
        int evictable = 0;
        for (const auto& [k, e] : radix_) {
            if (active_refs_[e.phys_page] == 0) { ++evictable; }
        }
        return static_cast<int>(free_pages_.size()) + evictable;
    }

    bool is_shared(int phys_page) const noexcept {
        if (phys_page < 0 || phys_page >= pool_pages_) { return false; }
        return active_refs_[phys_page] > 1 || in_radix_[phys_page] != 0;
    }

    int active_refs(int phys_page) const noexcept {
        if (phys_page < 0 || phys_page >= pool_pages_) { return 0; }
        return active_refs_[phys_page];
    }

    void pin(int phys_page) noexcept {
        if (phys_page >= 0 && phys_page < pool_pages_) { ++active_refs_[phys_page]; }
    }

    void unpin(int phys_page) {
        if (phys_page < 0 || phys_page >= pool_pages_) { return; }
        if (active_refs_[phys_page] > 0) { --active_refs_[phys_page]; }
        if (active_refs_[phys_page] == 0 && in_radix_[phys_page] == 0) {
            free_pages_.push_back(phys_page);
        }
    }

    // Allocates one exclusive (unshared, active_refs=1) physical page.
    // Evicts LRU unpinned Radix leaves automatically if `free_pages_` is empty.
    // Returns -1 only if every page in the pool is actively pinned by running slots.
    int allocate_page() {
        if (!free_pages_.empty()) {
            const int p = free_pages_.back();
            free_pages_.pop_back();
            active_refs_[p] = 1;
            return p;
        }
        // One O(entries) scan evicts a batch of LRU leaves: a full-pool long prefill would
        // otherwise rescan the whole tree for every single page it allocates.
        if (evict_lru_leaves(kEvictBatch) > 0 || evict_one_lru_leaf()) {
            const int p = free_pages_.back();
            free_pages_.pop_back();
            active_refs_[p] = 1;
            return p;
        }
        return -1;
    }

    // Match longest chain of complete 64-token pages in the Radix tree.
    // Appends matched physical page IDs to `out_pages` and pins each one (`active_refs++`).
    // Returns number of matched pages (matched tokens = returned_pages * 64).
    int match_and_pin_prefix(const std::vector<std::int32_t>& tokens,
                             const std::vector<std::uint64_t>& img_hashes,
                             std::vector<int>& out_pages,
                             std::vector<RadixBlockKey>* out_keys = nullptr) {
        out_pages.clear();
        if (out_keys) { out_keys->clear(); }
        const int full_pages = static_cast<int>(tokens.size()) / kPageTokens;
        std::uint64_t parent_h = 0ULL;
        const std::uint64_t now = ++tick_;
        for (int pg = 0; pg < full_pages; ++pg) {
            const int off = pg * kPageTokens;
            const RadixBlockKey key = make_radix_block_key(
                parent_h, tokens.data() + off,
                img_hashes.empty() ? nullptr : (img_hashes.data() + off));
            auto it = radix_.find(key);
            if (it == radix_.end()) { break; }
            it->second.last_used = now;
            const int phys       = it->second.phys_page;
            ++active_refs_[phys];
            out_pages.push_back(phys);
            if (out_keys) { out_keys->push_back(key); }
            parent_h = key.chain_hash;
        }
        return static_cast<int>(out_pages.size());
    }

    // Commit complete 64-token pages of a sequence into the Radix tree for CoW sharing!
    // If an identical key already exists in Radix, the caller's duplicate page can be left
    // un-inserted (it will return to free_pages_ when unpinned).
    // Commits the complete 64-token pages of `tokens` whose KV has been written: only the first
    // `written_tokens` positions are valid (a cancelled prefill leaves the rest unwritten).
    void commit_sequence_pages(const std::vector<std::int32_t>& tokens,
                               const std::vector<std::uint64_t>& img_hashes,
                               const std::vector<int>& slot_pages, int written_tokens) {
        const int full_pages =
            std::min({static_cast<int>(tokens.size()) / kPageTokens,
                      std::max(0, written_tokens) / kPageTokens,
                      static_cast<int>(slot_pages.size())});
        std::uint64_t parent_h = 0ULL;
        RadixBlockKey prev_key{};
        bool has_prev           = false;
        const std::uint64_t now = ++tick_;
        for (int pg = 0; pg < full_pages; ++pg) {
            const int off = pg * kPageTokens;
            const RadixBlockKey key = make_radix_block_key(
                parent_h, tokens.data() + off,
                img_hashes.empty() ? nullptr : (img_hashes.data() + off));
            auto it = radix_.find(key);
            if (it != radix_.end()) {
                it->second.last_used = now;
            } else {
                const int phys = slot_pages[pg];
                if (phys >= 0 && phys < pool_pages_ && in_radix_[phys] == 0) {
                    RadixEntry ent;
                    ent.phys_page   = phys;
                    ent.depth_pages = pg + 1;
                    ent.last_used   = now;
                    ent.child_count = 0;
                    ent.has_parent  = has_prev;
                    if (has_prev) {
                        ent.parent_key = prev_key;
                        auto pit       = radix_.find(prev_key);
                        if (pit != radix_.end()) { ++pit->second.child_count; }
                    }
                    radix_.emplace(key, std::move(ent));
                    in_radix_[phys] = 1;
                }
            }
            parent_h = key.chain_hash;
            prev_key = key;
            has_prev = true;
        }
    }

    // Clear all unpinned Radix entries (used by clear_prefix_cache()).
    void clear_unpinned_radix() {
        while (evict_one_lru_leaf()) {}
    }

private:
    static constexpr int kEvictBatch = 32;

    // Evicts up to `max_n` unpinned leaf entries, least recently used first (deeper first on ties),
    // with a single scan. Returns the number of pages returned to the free list.
    int evict_lru_leaves(int max_n) {
        struct Cand {
            std::uint64_t last_used;
            int depth;
            decltype(radix_.begin()) it;
        };
        std::vector<Cand> cands;
        for (auto it = radix_.begin(); it != radix_.end(); ++it) {
            const auto& e = it->second;
            if (active_refs_[e.phys_page] != 0 || e.child_count > 0) { continue; }
            cands.push_back({e.last_used, e.depth_pages, it});
        }
        if (cands.empty()) { return 0; }
        const int n = std::min(max_n, static_cast<int>(cands.size()));
        std::partial_sort(cands.begin(), cands.begin() + n, cands.end(),
                          [](const Cand& a, const Cand& b) {
                              return a.last_used < b.last_used ||
                                     (a.last_used == b.last_used && a.depth > b.depth);
                          });
        int freed = 0;
        for (int i = 0; i < n; ++i) {
            auto victim    = cands[static_cast<std::size_t>(i)].it;
            const int phys = victim->second.phys_page;
            if (victim->second.has_parent) {
                auto pit = radix_.find(victim->second.parent_key);
                if (pit != radix_.end() && pit->second.child_count > 0) {
                    --pit->second.child_count;
                }
            }
            radix_.erase(victim);
            in_radix_[phys] = 0;
            if (active_refs_[phys] == 0) {
                free_pages_.push_back(phys);
                ++freed;
            }
        }
        return freed;
    }

    bool evict_one_lru_leaf() {
        auto victim = radix_.end();
        for (auto it = radix_.begin(); it != radix_.end(); ++it) {
            const auto& e = it->second;
            if (active_refs_[e.phys_page] != 0) { continue; }
            if (e.child_count > 0) { continue; }
            if (victim == radix_.end() || e.last_used < victim->second.last_used ||
                (e.last_used == victim->second.last_used &&
                 e.depth_pages > victim->second.depth_pages)) {
                victim = it;
            }
        }
        // Fallback: if all unpinned entries have pinned/unpinned children, evict deepest LRU unpinned
        if (victim == radix_.end()) {
            for (auto it = radix_.begin(); it != radix_.end(); ++it) {
                const auto& e = it->second;
                if (active_refs_[e.phys_page] != 0) { continue; }
                if (victim == radix_.end() || e.depth_pages > victim->second.depth_pages ||
                    (e.depth_pages == victim->second.depth_pages &&
                     e.last_used < victim->second.last_used)) {
                    victim = it;
                }
            }
        }
        if (victim == radix_.end()) { return false; }

        const int phys = victim->second.phys_page;
        if (victim->second.has_parent) {
            auto pit = radix_.find(victim->second.parent_key);
            if (pit != radix_.end() && pit->second.child_count > 0) {
                --pit->second.child_count;
            }
        }
        radix_.erase(victim);
        in_radix_[phys] = 0;
        if (active_refs_[phys] == 0) { free_pages_.push_back(phys); }
        return true;
    }

    int pool_pages_ = 0;
    std::vector<int> active_refs_;
    std::vector<std::uint8_t> in_radix_;
    std::vector<int> free_pages_;
    std::unordered_map<RadixBlockKey, RadixEntry, RadixBlockKeyHash> radix_;
    std::uint64_t tick_ = 0;
};

} // namespace ninfer::targets::muse_glimmer
