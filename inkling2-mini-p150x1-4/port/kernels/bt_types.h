// SPDX-License-Identifier: Apache-2.0
// ink2 S120 BiasT: key-tile classification shared by bt_reader / bt_writer (and BiasT.counts() on the host).
// Key tiles of a local visit: [ring 0..AT) | sink AT | chunk KO .. KO+MT | pad.
//   ring slot s = 32 kt: valid once filled (p0 >= WIN or s < p0); D0 = p0 - kp(s) (kp = the slot's newest token tile)
//   chunk tile t = kt - KO: D0 = -32 t (masked or partial by n: decided by the writer only)
// A key tile is a COMPUTED (Toeplitz) tile for query tile qt if its base distance D = D0 + 32 qt lies in [0, 32 * NDV)
// (NDV = the table's distances, D = 0 .. 32 (NDV - 1)); outside, every query-key distance is < 0 or >= WIN: masked.
#pragma once
#include <cstdint>

namespace bt {
constexpr uint32_t COMP = 0, MASK = 1, SINK = 2, ZERO = 3;

// S130: GLOB = a global visit: cache slots are positions (no ring), the band starts at slot tile BS0, and key tiles past
// the table (all distances >= 32 (NDV - 1)) have bias 0 (ZERO), not the mask.
template <uint32_t AT, uint32_t MT, uint32_t WIN, uint32_t NDV, uint32_t GLOB = 0, uint32_t BS0 = 0>
inline uint32_t kind(uint32_t kt, uint32_t qt, int32_t p0, int32_t& dv) {
    constexpr uint32_t KO = AT + 1;
    int32_t D0;
    if (kt < AT && GLOB) {
        D0 = p0 - static_cast<int32_t>((BS0 + kt) * 32);
    } else if (kt < AT) {
        const int32_t s = static_cast<int32_t>(kt * 32);
        if (p0 < static_cast<int32_t>(WIN) && s >= p0) return MASK;
        const int32_t kp = p0 - 1 - ((p0 - 1 - s) % static_cast<int32_t>(WIN));
        D0 = p0 - kp;
    } else if (kt == AT) {
        return SINK;
    } else if (kt - KO < MT) {
        D0 = -static_cast<int32_t>((kt - KO) * 32);
    } else {
        return MASK;
    }
    const int32_t D = D0 + static_cast<int32_t>(qt * 32);
    if (D < 0) return MASK;
    if (D >= static_cast<int32_t>(32 * NDV)) return GLOB ? ZERO : MASK;
    dv = D / 32;
    return COMP;
}
// ink2 S148: the same classification with the geometry as runtime values (FPA's reader: one compile per (M, dtype))
inline uint32_t kind_rt(uint32_t kt, uint32_t qt, int32_t p0, int32_t& dv, uint32_t AT, uint32_t MT, uint32_t WIN,
                        uint32_t NDV, uint32_t GLOB, uint32_t BS0) {
    const uint32_t KO = AT + 1;
    int32_t D0;
    if (kt < AT && GLOB) {
        D0 = p0 - static_cast<int32_t>((BS0 + kt) * 32);
    } else if (kt < AT) {
        const int32_t s = static_cast<int32_t>(kt * 32);
        if (p0 < static_cast<int32_t>(WIN) && s >= p0) return MASK;
        const int32_t kp = p0 - 1 - ((p0 - 1 - s) % static_cast<int32_t>(WIN));
        D0 = p0 - kp;
    } else if (kt == AT) {
        return SINK;
    } else if (kt - KO < MT) {
        D0 = -static_cast<int32_t>((kt - KO) * 32);
    } else {
        return MASK;
    }
    const int32_t D = D0 + static_cast<int32_t>(qt * 32);
    if (D < 0) return MASK;
    if (D >= static_cast<int32_t>(32 * NDV)) return GLOB ? ZERO : MASK;
    dv = D / 32;
    return COMP;
}
}  // namespace bt
