#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

// The host half of one verifier window. A group's keep counts are positional: two
// groups of the same width, or the same slots in another order, are not interchangeable.
template <int Capacity> struct WindowRows {
    struct Segment { int slot, first, length; int64_t pos; };
    std::array<Segment, Capacity> segments{};
    std::array<int32_t, Capacity> picks{};
    std::array<int32_t, Capacity> tokens{};   ///< the rows fed, kept for the later stage of a split
    int rows = 0, count = 0;

    bool append(int slot, int length, int64_t pos) {
        if (slot < 0 || length < 1 || length > Capacity - rows) return false;
        for (int i = 0; i < count; ++i) if (segments[i].slot == slot) return false;
        segments[count++] = {slot, rows, length, pos};
        rows += length;
        return true;
    }
    template <class At> bool accepts(int n, At at, const int* kept) const {
        if (n != count || n <= 0) return false;
        for (int i = 0; i < n; ++i) {
            const Segment got = at(i), &own = segments[i];
            if (got.slot != own.slot || got.pos != own.pos || got.first != own.first || got.length != own.length ||
                kept[i] < 1 || kept[i] > own.length) return false;
        }
        return true;
    }
};
}  // namespace basalt::models::qwen4exp::serve
