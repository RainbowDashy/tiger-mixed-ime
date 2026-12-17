/**
 * Interface that allows the FUTO Swipe decoder to traverse an abstract trie.
 *
 * Exact C ABI definition from https://gitlab.futo.org/keyboard/swipe-library
 * (include/swipe_decoder/itrie.h), licensed under GNU GPL v3.
 */

#ifndef SWIPE_DECODER_ITRIE_H
#define SWIPE_DECODER_ITRIE_H

#include <stdbool.h>
#include <stdint.h>

#define TrieId uint32_t

#ifdef __cplusplus
extern "C" {
#endif

struct ITrieVTable {
    int (*num_chars)(void*);
    TrieId (*root)(void*);
    int (*get_char_idx)(void*, TrieId);
    uint32_t (*get_child_count)(void*, TrieId);
    TrieId (*get_child)(void*, TrieId, uint32_t);
    bool (*is_word)(void*, TrieId);
    float (*get_log_frequency)(void*, TrieId);
    uint16_t (*get_depth)(void*, TrieId);
    const char* (*get_word)(void*, TrieId);
    void (*end_search)(void*);
};

struct ITrie {
    void* userdata;
    const ITrieVTable* vtable;
};

#ifdef __cplusplus
}
#endif

#endif  // SWIPE_DECODER_ITRIE_H
