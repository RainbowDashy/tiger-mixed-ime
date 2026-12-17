// Host unit test for CompactSwipeTrie & ITrieVTable C ABI contract.
// Build & run:
//   g++ -std=c++17 -O2 -fsanitize=address,undefined -Wall -Wextra test_swipe_trie.cpp -o test_swipe_trie && ./test_swipe_trie [vocab_path]

#include "swipe_trie.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

static TrieId walk_itrie(ITrie* it, const char* word) {
    TrieId cur = it->vtable->root(it->userdata);
    for (const char* p = word; *p; ++p) {
        int want = *p - 'a';
        uint32_t cc = it->vtable->get_child_count(it->userdata, cur);
        TrieId next = 0;
        for (uint32_t i = 0; i < cc; ++i) {
            TrieId ch = it->vtable->get_child(it->userdata, cur, i);
            if (it->vtable->get_char_idx(it->userdata, ch) == want) {
                next = ch;
                break;
            }
        }
        if (next == 0) return 0;
        cur = next;
    }
    return cur;
}

int main(int argc, char** argv) {
    // 1. Synthetic TSV + surface + apostrophe + AOSP combined parsing test.
    {
        const std::string sample =
            "# comment line\n"
            "the\t222\n"
            "i\t196\tI\n"
            "dont\t185\tdon\xE2\x80\x99t\n"
            "im\t116\tI`m\n"
            "computer\t170\n"
            "github\t120\tGitHub\n"
            "badnan\tNaN\n"
            "badinf\tinf\n"
            + std::string(300, 'a') + "\t100\n"
            " word=can't,f=160,flags=\n"
            " word=hello,f=190,flags=\n"
            " word=hello,f=150,flags=\n";  // lower dup must not overwrite 190

        tiger_swipe::CompactSwipeTrie trie;
        assert(trie.load_from_buffer(sample));
        assert(trie.word_count() == 8);
        assert(walk_itrie(trie.itrie(), "badnan") == 0);
        assert(walk_itrie(trie.itrie(), "badinf") == 0);

        ITrie* it = trie.itrie();
        assert(it != nullptr && it->vtable != nullptr);
        assert(it->vtable->num_chars(it->userdata) == 26);

        // Verify surface forms, depths, and AOSP 1..255 frequencies via C vtable.
        auto check = [&](const char* alpha, const char* expected_surface, float expected_freq, uint16_t expected_depth) {
            TrieId id = walk_itrie(it, alpha);
            assert(id != 0);
            assert(it->vtable->is_word(it->userdata, id));
            assert(it->vtable->get_depth(it->userdata, id) == expected_depth);
            assert(std::fabs(it->vtable->get_log_frequency(it->userdata, id) - expected_freq) < 1e-4f);
            const char* w = it->vtable->get_word(it->userdata, id);
            assert(w != nullptr && std::strcmp(w, expected_surface) == 0);
        };

        check("the", "the", 222.0f, 3);
        check("i", "I", 196.0f, 1);
        check("dont", "don't", 185.0f, 4);
        check("im", "I'm", 116.0f, 2);
        check("computer", "computer", 170.0f, 8);
        check("github", "GitHub", 120.0f, 6);
        check("cant", "can't", 160.0f, 4);
        check("hello", "hello", 190.0f, 5);

        // Prefix "comp" is a valid trie node, not a word.
        TrieId comp = walk_itrie(it, "comp");
        assert(comp != 0);
        assert(!it->vtable->is_word(it->userdata, comp));
        assert(it->vtable->get_depth(it->userdata, comp) == 4);

        it->vtable->end_search(it->userdata);
        std::printf("[PASS] synthetic ITrie tests (%zu words, %zu nodes)\n",
                    trie.word_count(), trie.node_count());
    }

    // 2. Optional real 144k FUTO vocab_en.txt stress test.
    if (argc > 1) {
        tiger_swipe::CompactSwipeTrie trie;
        assert(trie.load_from_file(argv[1]));
        assert(trie.word_count() > 100000);
        ITrie* it = trie.itrie();

        std::string surf;
        float freq = 0.0f;
        assert(trie.lookup("the", surf, freq) && surf == "the" && freq >= 200.0f);
        assert(trie.lookup("dont", surf, freq) && surf == "don't" && freq >= 150.0f);
        assert(trie.lookup("i", surf, freq) && surf == "I" && freq >= 180.0f);
        assert(trie.lookup("computer", surf, freq) && surf == "computer");
        assert(trie.lookup("javascript", surf, freq) && surf == "JavaScript");
        assert(walk_itrie(it, "computer") != 0);
        it->vtable->end_search(it->userdata);

        std::printf("[PASS] full vocab_en stress test: %zu words, %zu nodes (~%.2f MiB)\n",
                    trie.word_count(), trie.node_count(),
                    (trie.node_count() * sizeof(tiger_swipe::CompactSwipeTrie::FrozenNode)) / (1024.0 * 1024.0));
    }

    return 0;
}
