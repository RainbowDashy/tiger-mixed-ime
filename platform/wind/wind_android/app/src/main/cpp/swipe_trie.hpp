// Compact frozen-CSR English/Latin trie implementing FUTO Swipe's C ABI ITrieVTable.
// Pure C++17 with zero external dependencies (compiled directly via NDK clang++).
//
// Memory footprint for 144k English words (~350k trie nodes): ~8.5 MiB RAM
// (vs ~95 MiB for naive fixed-64-child nodes), with O(1) child access and
// native surface-form preservation (e.g. "dont" -> "don't", "i" -> "I").

#ifndef TIGER_SWIPE_TRIE_HPP
#define TIGER_SWIPE_TRIE_HPP

#include "itrie.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tiger_swipe {

class CompactSwipeTrie {
public:
    static constexpr uint32_t NO_SURFACE = std::numeric_limits<uint32_t>::max();
    static constexpr size_t MAX_ALPHA_CHARS = 64;
    static constexpr size_t MAX_WORD_LEN = 255;

    struct FrozenNode {
        uint32_t edge_offset = 0;
        uint32_t surface_offset = NO_SURFACE;
        uint32_t parent = 0;
        float freq = 0.0f;  // Raw AOSP 1..255 log-frequency scale expected by swipe-library scoring.
        uint16_t depth = 0;
        uint8_t parent_char = 0;
        uint8_t flags = 0;  // bit 7 = is_word, bits 0..6 = child_count (<= 64)

        bool is_word() const { return (flags & 0x80u) != 0; }
        uint32_t child_count() const { return static_cast<uint32_t>(flags & 0x7Fu); }
    };

    explicit CompactSwipeTrie(std::string letters = "abcdefghijklmnopqrstuvwxyz")
        : letters_(std::move(letters)) {
        init_alphabet();
        itrie_.userdata = this;
        itrie_.vtable = &kVTable;
    }

    CompactSwipeTrie(const CompactSwipeTrie&) = delete;
    CompactSwipeTrie& operator=(const CompactSwipeTrie&) = delete;

    ITrie* itrie() { return &itrie_; }
    size_t word_count() const { return word_count_; }
    size_t node_count() const { return nodes_.size(); }
    int num_chars() const { return num_chars_; }

    // Load either:
    //   1) FUTO compact TSV format: `<alpha>\t<freq>[\t<surface>]`
    //      (e.g. `the\t222`, `dont\t185\tdon't`, `i\t196\tI`)
    //   2) AOSP combined wordlist format: ` word=<surface>,f=<freq>,...`
    bool load_from_file(const std::string& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) return false;
        const std::streamsize sz = in.tellg();
        if (sz <= 0) return false;
        in.seekg(0, std::ios::beg);
        std::string buf(static_cast<size_t>(sz), '\0');
        if (!in.read(buf.data(), sz)) return false;
        return load_from_buffer(buf);
    }

    bool load_from_buffer(std::string_view buf) {
        std::vector<BuilderNode> builder;
        builder.reserve(65536);
        builder.emplace_back();  // root node 0

        size_t pos = 0;
        const size_t n = buf.size();
        size_t inserted = 0;

        while (pos < n) {
            size_t eol = buf.find('\n', pos);
            if (eol == std::string_view::npos) eol = n;
            std::string_view line = buf.substr(pos, eol - pos);
            pos = (eol < n) ? (eol + 1) : n;

            if (!line.empty() && line.back() == '\r') {
                line.remove_suffix(1);
            }
            if (line.empty() || line.front() == '#') continue;

            // Trim leading spaces/tabs for AOSP .combined lines.
            size_t lead = 0;
            while (lead < line.size() && (line[lead] == ' ' || line[lead] == '\t')) ++lead;
            std::string_view trimmed = line.substr(lead);
            if (trimmed.empty()) continue;

            if (trimmed.size() > 5 && trimmed.substr(0, 5) == "word=") {
                if (parse_combined_line(trimmed, builder)) {
                    ++inserted;
                }
            } else {
                if (parse_tsv_line(line, builder)) {
                    ++inserted;
                }
            }
        }

        if (inserted == 0) {
            nodes_.clear();
            edges_.clear();
            surfaces_.clear();
            word_count_ = 0;
            return false;
        }

        freeze(builder);
        return word_count_ > 0;
    }

    bool contains(std::string_view alpha) const {
        if (nodes_.empty() || alpha.empty()) return false;
        uint32_t cur = 0;
        for (char raw : alpha) {
            int ci = ascii_char_idx(raw);
            if (ci < 0) return false;
            uint32_t next = find_child_frozen(cur, static_cast<uint8_t>(ci));
            if (next == 0) return false;
            cur = next;
        }
        return nodes_[cur].is_word();
    }

    // Lookup word by alpha key, returning surface form and frequency (for testing).
    bool lookup(std::string_view alpha, std::string& surface_out, float& freq_out) const {
        if (nodes_.empty() || alpha.empty()) return false;
        uint32_t cur = 0;
        for (char raw : alpha) {
            int ci = ascii_char_idx(raw);
            if (ci < 0) return false;
            uint32_t next = find_child_frozen(cur, static_cast<uint8_t>(ci));
            if (next == 0) return false;
            cur = next;
        }
        if (!nodes_[cur].is_word()) return false;
        freq_out = nodes_[cur].freq;
        surface_out = format_word(cur);
        return true;
    }

private:
    struct BuilderNode {
        std::vector<std::pair<uint8_t, uint32_t>> children;
        uint32_t parent = 0;
        float freq = 0.0f;
        uint16_t depth = 0;
        uint8_t parent_char = 0;
        bool is_word = false;
        std::string surface;  // empty means surface == reconstructed lowercase alpha
    };

    ITrie itrie_{};
    std::string letters_;
    int num_chars_ = 0;
    std::array<int8_t, 128> ascii_map_{};
    std::vector<FrozenNode> nodes_;
    std::vector<uint32_t> edges_;
    std::string surfaces_;
    size_t word_count_ = 0;
    mutable std::string word_buf_;

    // ASCII-only alphabet mapping (English/Latin a..z); locale-independent case folding.
    void init_alphabet() {
        ascii_map_.fill(-1);
        int idx = 0;
        for (unsigned char c : letters_) {
            if (idx >= static_cast<int>(MAX_ALPHA_CHARS)) break;
            if (c < 128) {
                unsigned char lo = (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c | 0x20u) : c;
                unsigned char hi = (lo >= 'a' && lo <= 'z') ? static_cast<unsigned char>(lo & ~0x20u) : lo;
                ascii_map_[lo] = static_cast<int8_t>(idx);
                ascii_map_[hi] = static_cast<int8_t>(idx);
                ++idx;
            }
        }
        num_chars_ = idx;
    }

    int ascii_char_idx(char c) const {
        unsigned char uc = static_cast<unsigned char>(c);
        if (uc >= 128) return -1;
        return static_cast<int>(ascii_map_[uc]);
    }

    static bool parse_float_prefix(std::string_view sv, float& out) {
        if (sv.empty()) return false;
        char buf[64];
        size_t len = std::min(sv.size(), sizeof(buf) - 1);
        std::memcpy(buf, sv.data(), len);
        buf[len] = '\0';
        char* endp = nullptr;
        float v = std::strtof(buf, &endp);
        if (endp == buf || !std::isfinite(v)) return false;
        out = v;
        return true;
    }

    static std::string normalize_apostrophes(std::string_view sv) {
        std::string out;
        out.reserve(sv.size());
        for (size_t i = 0; i < sv.size();) {
            unsigned char c = static_cast<unsigned char>(sv[i]);
            if (c == '`') {
                out.push_back('\'');
                ++i;
                continue;
            } else if (c == 0xE2 && i + 2 < sv.size()) {
                unsigned char c1 = static_cast<unsigned char>(sv[i + 1]);
                unsigned char c2 = static_cast<unsigned char>(sv[i + 2]);
                if (c1 == 0x80 && (c2 == 0x98 || c2 == 0x99)) {
                    out.push_back('\'');
                    i += 3;
                    continue;
                }
            } else if (c == 0xC2 && i + 1 < sv.size() &&
                       static_cast<unsigned char>(sv[i + 1]) == 0xB4) {
                out.push_back('\'');
                i += 2;
                continue;
            }
            out.push_back(static_cast<char>(c));
            ++i;
        }
        return out;
    }

    bool insert_builder(
        std::vector<BuilderNode>& builder,
        std::string_view alpha,
        float freq,
        std::string_view surface
    ) {
        if (alpha.empty() || alpha.size() > MAX_WORD_LEN || !std::isfinite(freq) || freq < 0.0f) return false;
        // Validate every alpha character before mutating trie so invalid words never leave dead branches.
        for (char c : alpha) {
            if (ascii_char_idx(c) < 0) return false;
        }

        uint32_t cur = 0;
        for (size_t i = 0; i < alpha.size(); ++i) {
            uint8_t ci = static_cast<uint8_t>(ascii_char_idx(alpha[i]));
            uint32_t next = 0;
            for (const auto& kv : builder[cur].children) {
                if (kv.first == ci) {
                    next = kv.second;
                    break;
                }
            }
            if (next == 0) {
                next = static_cast<uint32_t>(builder.size());
                builder.emplace_back();
                builder[next].parent = cur;
                builder[next].parent_char = ci;
                builder[next].depth = static_cast<uint16_t>(i + 1);
                builder[cur].children.emplace_back(ci, next);
            }
            cur = next;
        }

        auto& node = builder[cur];
        // Keep highest-frequency surface if duplicate alpha appears.
        if (!node.is_word || freq > node.freq) {
            node.is_word = true;
            node.freq = freq;
            if (!surface.empty() && surface != alpha) {
                node.surface = normalize_apostrophes(surface);
            } else {
                node.surface.clear();
            }
        }
        return true;
    }

    bool parse_tsv_line(std::string_view line, std::vector<BuilderNode>& builder) {
        size_t t1 = line.find('\t');
        if (t1 == std::string_view::npos || t1 == 0) return false;
        std::string_view alpha = line.substr(0, t1);
        size_t t2 = line.find('\t', t1 + 1);
        std::string_view freq_sv = (t2 == std::string_view::npos)
            ? line.substr(t1 + 1)
            : line.substr(t1 + 1, t2 - (t1 + 1));
        float freq = 0.0f;
        if (!parse_float_prefix(freq_sv, freq)) return false;

        std::string_view surface;
        if (t2 != std::string_view::npos && t2 + 1 < line.size()) {
            size_t t3 = line.find('\t', t2 + 1);
            surface = (t3 == std::string_view::npos)
                ? line.substr(t2 + 1)
                : line.substr(t2 + 1, t3 - (t2 + 1));
        }
        return insert_builder(builder, alpha, freq, surface);
    }

    bool parse_combined_line(std::string_view line, std::vector<BuilderNode>& builder) {
        // Format: word=<surface>,f=<freq>[,...]
        size_t comma = line.find(',', 5);
        if (comma == std::string_view::npos || comma <= 5) return false;
        std::string_view surface = line.substr(5, comma - 5);
        size_t fpos = line.find(",f=", comma);
        if (fpos == std::string_view::npos) return false;
        size_t fend = line.find(',', fpos + 3);
        std::string_view freq_sv = (fend == std::string_view::npos)
            ? line.substr(fpos + 3)
            : line.substr(fpos + 3, fend - (fpos + 3));
        float freq = 0.0f;
        if (!parse_float_prefix(freq_sv, freq)) return false;

        std::string alpha;
        alpha.reserve(surface.size());
        for (char c : surface) {
            unsigned char uc = static_cast<unsigned char>(c);
            if (uc < 128) {
                char lo = static_cast<char>(std::tolower(uc));
                if (ascii_map_[static_cast<unsigned char>(lo)] >= 0) {
                    alpha.push_back(lo);
                }
            }
        }
        if (alpha.empty()) return false;
        return insert_builder(builder, alpha, freq, surface);
    }

    void freeze(std::vector<BuilderNode>& builder) {
        nodes_.clear();
        edges_.clear();
        surfaces_.clear();
        word_count_ = 0;

        const size_t num_nodes = builder.size();
        nodes_.resize(num_nodes);
        edges_.reserve(num_nodes);
        surfaces_.reserve(65536);

        for (size_t i = 0; i < num_nodes; ++i) {
            auto& src = builder[i];
            auto& dst = nodes_[i];
            dst.parent = src.parent;
            dst.freq = src.freq;
            dst.depth = src.depth;
            dst.parent_char = src.parent_char;

            if (!src.children.empty()) {
                std::sort(src.children.begin(), src.children.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                dst.edge_offset = static_cast<uint32_t>(edges_.size());
                for (const auto& kv : src.children) {
                    edges_.push_back(kv.second);
                }
            } else {
                dst.edge_offset = 0;
            }

            uint8_t cc = static_cast<uint8_t>(std::min<size_t>(src.children.size(), 0x7Fu));
            dst.flags = cc | (src.is_word ? 0x80u : 0x00u);

            if (src.is_word) {
                ++word_count_;
                if (!src.surface.empty()) {
                    dst.surface_offset = static_cast<uint32_t>(surfaces_.size());
                    surfaces_.append(src.surface);
                    surfaces_.push_back('\0');
                } else {
                    dst.surface_offset = NO_SURFACE;
                }
            } else {
                dst.surface_offset = NO_SURFACE;
            }
        }
    }

    uint32_t find_child_frozen(uint32_t node_id, uint8_t char_idx) const {
        if (node_id >= nodes_.size()) return 0;
        const auto& n = nodes_[node_id];
        uint32_t count = n.child_count();
        uint32_t base = n.edge_offset;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t child = edges_[base + i];
            if (nodes_[child].parent_char == char_idx) return child;
        }
        return 0;
    }

    std::string format_word(uint32_t id) const {
        if (id == 0 || id >= nodes_.size()) return {};
        const auto& n = nodes_[id];
        if (n.surface_offset != NO_SURFACE && n.surface_offset < surfaces_.size()) {
            return std::string(surfaces_.c_str() + n.surface_offset);
        }
        std::string out(n.depth, '\0');
        uint32_t cur = id;
        for (int i = static_cast<int>(n.depth) - 1; i >= 0; --i) {
            uint8_t ci = nodes_[cur].parent_char;
            out[static_cast<size_t>(i)] =
                (ci < letters_.size()) ? letters_[ci] : '?';
            cur = nodes_[cur].parent;
        }
        return out;
    }

    // ── C ABI ITrieVTable callbacks ─────────────────────────────────────────

    static int cb_num_chars(void* self) {
        return static_cast<CompactSwipeTrie*>(self)->num_chars_;
    }

    static TrieId cb_root(void* /*self*/) {
        return 0;
    }

    static int cb_get_char_idx(void* self, TrieId id) {
        auto* t = static_cast<CompactSwipeTrie*>(self);
        if (id == 0 || id >= t->nodes_.size()) return -1;
        return static_cast<int>(t->nodes_[id].parent_char);
    }

    static uint32_t cb_get_child_count(void* self, TrieId id) {
        auto* t = static_cast<CompactSwipeTrie*>(self);
        if (id >= t->nodes_.size()) return 0;
        return t->nodes_[id].child_count();
    }

    static TrieId cb_get_child(void* self, TrieId id, uint32_t idx) {
        auto* t = static_cast<CompactSwipeTrie*>(self);
        if (id >= t->nodes_.size()) return 0;
        const auto& n = t->nodes_[id];
        if (idx >= n.child_count()) return 0;
        return t->edges_[n.edge_offset + idx];
    }

    static bool cb_is_word(void* self, TrieId id) {
        auto* t = static_cast<CompactSwipeTrie*>(self);
        if (id >= t->nodes_.size()) return false;
        return t->nodes_[id].is_word();
    }

    static float cb_get_log_frequency(void* self, TrieId id) {
        auto* t = static_cast<CompactSwipeTrie*>(self);
        if (id >= t->nodes_.size()) return 0.0f;
        return t->nodes_[id].freq;
    }

    static uint16_t cb_get_depth(void* self, TrieId id) {
        auto* t = static_cast<CompactSwipeTrie*>(self);
        if (id >= t->nodes_.size()) return 0;
        return t->nodes_[id].depth;
    }

    static const char* cb_get_word(void* self, TrieId id) {
        auto* t = static_cast<CompactSwipeTrie*>(self);
        if (id == 0 || id >= t->nodes_.size()) return "";
        const auto& n = t->nodes_[id];
        if (n.surface_offset != NO_SURFACE && n.surface_offset < t->surfaces_.size()) {
            return t->surfaces_.c_str() + n.surface_offset;
        }
        t->word_buf_.resize(n.depth);
        uint32_t cur = id;
        for (int i = static_cast<int>(n.depth) - 1; i >= 0; --i) {
            uint8_t ci = t->nodes_[cur].parent_char;
            t->word_buf_[static_cast<size_t>(i)] =
                (ci < t->letters_.size()) ? t->letters_[ci] : '?';
            cur = t->nodes_[cur].parent;
        }
        return t->word_buf_.c_str();
    }

    static void cb_end_search(void* /*self*/) {
        // Frozen trie holds no per-search temporary allocations.
    }

    static constexpr ITrieVTable kVTable = {
        &cb_num_chars,
        &cb_root,
        &cb_get_char_idx,
        &cb_get_child_count,
        &cb_get_child,
        &cb_is_word,
        &cb_get_log_frequency,
        &cb_get_depth,
        &cb_get_word,
        &cb_end_search,
    };
};

}  // namespace tiger_swipe

#endif  // TIGER_SWIPE_TRIE_HPP
