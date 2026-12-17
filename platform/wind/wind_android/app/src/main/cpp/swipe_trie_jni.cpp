// JNI wrapper exposing CompactSwipeTrie's C ABI ITrie* pointer to Kotlin so
// org.futo.ml.inference.SwipeDecoder.setMode(tries = longArrayOf(itriePtr))
// works with zero ExecuTorch build dependency.

#include "swipe_trie.hpp"

#include <jni.h>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>

#ifdef __ANDROID__
#include <android/log.h>
#define TLOGI(...) __android_log_print(ANDROID_LOG_INFO, "TigerSwipeTrie", __VA_ARGS__)
#define TLOGE(...) __android_log_print(ANDROID_LOG_ERROR, "TigerSwipeTrie", __VA_ARGS__)
#else
#define TLOGI(...) ((void)0)
#define TLOGE(...) ((void)0)
#endif

namespace {

struct TrieHandle {
    std::unique_ptr<tiger_swipe::CompactSwipeTrie> trie;
};

static bool jstr_to_string(JNIEnv* env, jstring s, std::string& out) {
    out.clear();
    if (!s) return true;
    const char* p = env->GetStringUTFChars(s, nullptr);
    if (!p) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return false;
    }
    out.assign(p);
    env->ReleaseStringUTFChars(s, p);
    return true;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_windinput_ime_swipe_NativeSwipeTrie_nativeLoadFromFile(
    JNIEnv* env, jclass /* clazz */, jstring pathStr, jstring lettersStr
) {
    try {
        std::string path;
        std::string letters;
        if (!jstr_to_string(env, pathStr, path)) return 0;
        if (!jstr_to_string(env, lettersStr, letters)) return 0;
        if (letters.empty()) letters = "abcdefghijklmnopqrstuvwxyz";
        if (path.empty()) return 0;

        auto trie = std::make_unique<tiger_swipe::CompactSwipeTrie>(std::move(letters));
        if (!trie->load_from_file(path)) {
            TLOGE("Failed to load swipe vocab trie from %s", path.c_str());
            return 0;
        }

        TLOGI("Loaded swipe trie from %s (%zu words, %zu nodes)",
              path.c_str(), trie->word_count(), trie->node_count());

        auto* handle = new TrieHandle{std::move(trie)};
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(handle));
    } catch (const std::exception& e) {
        TLOGE("nativeLoadFromFile exception: %s", e.what());
        return 0;
    } catch (...) {
        TLOGE("nativeLoadFromFile unknown exception");
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_windinput_ime_swipe_NativeSwipeTrie_nativeLoadFromBuffer(
    JNIEnv* env, jclass /* clazz */, jstring contentStr, jstring lettersStr
) {
    try {
        std::string content;
        std::string letters;
        if (!jstr_to_string(env, contentStr, content)) return 0;
        if (!jstr_to_string(env, lettersStr, letters)) return 0;
        if (letters.empty()) letters = "abcdefghijklmnopqrstuvwxyz";
        if (content.empty()) return 0;

        auto trie = std::make_unique<tiger_swipe::CompactSwipeTrie>(std::move(letters));
        if (!trie->load_from_buffer(content)) {
            TLOGE("Failed to load swipe vocab trie from memory buffer");
            return 0;
        }

        auto* handle = new TrieHandle{std::move(trie)};
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(handle));
    } catch (const std::exception& e) {
        TLOGE("nativeLoadFromBuffer exception: %s", e.what());
        return 0;
    } catch (...) {
        TLOGE("nativeLoadFromBuffer unknown exception");
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_windinput_ime_swipe_NativeSwipeTrie_nativeItriePointer(
    JNIEnv* /* env */, jclass /* clazz */, jlong handlePtr
) {
    auto* handle = reinterpret_cast<TrieHandle*>(static_cast<uintptr_t>(handlePtr));
    if (!handle || !handle->trie) return 0;
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(handle->trie->itrie()));
}

JNIEXPORT jint JNICALL
Java_com_windinput_ime_swipe_NativeSwipeTrie_nativeWordCount(
    JNIEnv* /* env */, jclass /* clazz */, jlong handlePtr
) {
    auto* handle = reinterpret_cast<TrieHandle*>(static_cast<uintptr_t>(handlePtr));
    if (!handle || !handle->trie) return 0;
    return static_cast<jint>(handle->trie->word_count());
}

JNIEXPORT void JNICALL
Java_com_windinput_ime_swipe_NativeSwipeTrie_nativeDestroy(
    JNIEnv* /* env */, jclass /* clazz */, jlong handlePtr
) {
    auto* handle = reinterpret_cast<TrieHandle*>(static_cast<uintptr_t>(handlePtr));
    delete handle;
}

}  // extern "C"
