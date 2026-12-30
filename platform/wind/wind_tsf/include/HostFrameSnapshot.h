#pragma once

// Lock-free seqlock snapshot reader for host-render SHM frames (pure C++17, unit-tested on Linux).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace wind::hostframe
{

template <class Header, class Rect>
struct FrameSnapshot
{
    Header header{};
    std::vector<uint8_t> pixels;
    std::vector<Rect> rects;
};

template <class Header>
uint32_t ReadSequence(const uint8_t* shm)
{
    const uint32_t* p = reinterpret_cast<const uint32_t*>(shm + offsetof(Header, sequence));
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
    const uint32_t seq = *reinterpret_cast<const volatile uint32_t*>(p);
    std::atomic_thread_fence(std::memory_order_acquire);
    return seq;
#endif
}

template <class Header, class Hook>
bool TryCopyHeader(const uint8_t* shm, Header& out, Hook afterSeq1)
{
    const uint32_t seq1 = ReadSequence<Header>(shm);
    if (seq1 == 0)
    {
        out = Header{};
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    afterSeq1();
    Header h{};
    std::memcpy(&h, shm, sizeof(h));
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t seq2 = ReadSequence<Header>(shm);
    if (h.sequence != seq1 || seq2 != seq1)
    {
        out = Header{};
        return false;
    }
    out = h;
    return true;
}

template <class Header>
bool TryCopyHeader(const uint8_t* shm, Header& out)
{
    return TryCopyHeader(shm, out, [] {});
}

template <class Header>
Header CopyHeader(const uint8_t* shm)
{
    Header h{};
    if (!TryCopyHeader(shm, h))
        h = Header{};
    return h;
}

template <class Header, class Rect, class Hook>
bool CopyPayload(const uint8_t* shm, uint32_t bufferSize, const Header& h, uint32_t maxRects,
                 FrameSnapshot<Header, Rect>& out, Hook afterCopy)
{
    if (h.sequence == 0)
        return false;
    if (static_cast<uint64_t>(h.width) * h.height * 4 != h.dataSize ||
        static_cast<uint64_t>(h.width) * 4 != h.stride)
        return false;
    if (static_cast<uint64_t>(sizeof(Header)) + h.dataSize > bufferSize)
        return false;

    out.header = h;
    out.pixels.assign(shm + sizeof(Header), shm + sizeof(Header) + h.dataSize);

    out.rects.clear();
    uint32_t count = h.rectCount < maxRects ? h.rectCount : maxRects;
    const uint64_t tableEnd =
        static_cast<uint64_t>(h.rectsOffset) + static_cast<uint64_t>(count) * sizeof(Rect);
    if (count > 0 && h.rectsOffset >= sizeof(Header) && tableEnd <= bufferSize)
    {
        out.rects.resize(count);
        std::memcpy(out.rects.data(), shm + h.rectsOffset, count * sizeof(Rect));
    }

    afterCopy();
    std::atomic_thread_fence(std::memory_order_acquire);
    return ReadSequence<Header>(shm) == h.sequence;
}

template <class Header, class Rect>
bool CopyPayload(const uint8_t* shm, uint32_t bufferSize, const Header& h, uint32_t maxRects,
                 FrameSnapshot<Header, Rect>& out)
{
    return CopyPayload(shm, bufferSize, h, maxRects, out, [] {});
}

template <class Header, class Rect>
void ReleaseBuffers(FrameSnapshot<Header, Rect>& out)
{
    out.pixels.clear();
    out.pixels.shrink_to_fit();
    out.rects.clear();
    out.rects.shrink_to_fit();
}

} // namespace wind::hostframe
