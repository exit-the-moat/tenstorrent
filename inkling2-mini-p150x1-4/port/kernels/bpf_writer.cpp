// SPDX-License-Identifier: Apache-2.0
// ink2 S114 BiasPF writer: per job (head h, query tile qt) the bias tiles of every key tile kt, from the job's tables
// Tab0 | Tab1 (2 x XT bf16 tiles, row i = query token qt*32 + i, column X = reversed distance d = XOFF - X;
// Tab1[X] = Tab0[X + 1]), by the relative shift:
//   Toeplitz key tile (base distance D = D0[kt] + qt*32): bias[i][j] = Tab0[i][XOFF - D - i + j];
//     (an odd start column reads Tab1 at X - 1, so every run is 32-bit aligned: word copies);
//   full mask: the mask value; sink tile: column 0 = Tab0[i][XS] (the sink logit), the other columns masked;
//   Toeplitz with a column limit (the chunk's last valid key tile): columns >= ncol masked.
// Written as tile (h, qt - qt0, kt) of the SDPA mask [1, NH, QT*32, NK*32] bf16 (DRAM), from 4 rotating staging tiles.
// S118 trace-safe: the key-tile words (type, base distance D0, column limit) are computed here from p0 and n of the
// chunk-params tensor (uint32 [1,1,1,16]: word 0 p0, 1 n), as BiasPF.tiles() does on the host; A (ring span) and M are
// shape-level compile args. Key tiles: [ring 0..AT) | sink AT | chunk KO .. KO+MT | pad.
// Runtime args: mask, qt0, QT, NK, mask value (bf16 bits), njobs, jobs (h << 8 | qt) x JMAX, cp.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_tab = 16, cb_stg = 3, cb_mk = 4;
constexpr uint32_t NSTG = 4;

void kernel_main() {
    constexpr uint32_t XT = get_compile_time_arg_val(0);
    constexpr int32_t XOFF = get_compile_time_arg_val(1);
    constexpr uint32_t XS = get_compile_time_arg_val(2);
    constexpr int32_t DMAX = get_compile_time_arg_val(3);   // largest base distance the table covers (WIN + 31)
    constexpr uint32_t AT = get_compile_time_arg_val(4);   // ring tiles (A / 32)
    constexpr uint32_t MT = get_compile_time_arg_val(5);   // chunk tiles (M / 32)
    constexpr uint32_t WIN = get_compile_time_arg_val(6);
    constexpr uint32_t KO = AT + 1;
    constexpr auto m_a = TensorAccessorArgs<7>();
    constexpr auto p_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    const auto mk = TensorAccessor(m_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t qt0 = get_arg_val<uint32_t>(1), QT = get_arg_val<uint32_t>(2), NK = get_arg_val<uint32_t>(3);
    const uint32_t MV = get_arg_val<uint32_t>(4) & 0xFFFF, MV2 = MV | (MV << 16);
    const uint32_t nj = get_arg_val<uint32_t>(5);
    constexpr uint32_t JMAX = 16;
    const auto cpa = TensorAccessor(p_a, get_arg_val<uint32_t>(6 + JMAX), 64);
    CircularBuffer ct(cb_tab), cs(cb_stg), cm(cb_mk);
    cs.reserve_back(1);
    cm.reserve_back(1);
    const uint32_t stg0 = cs.get_write_ptr(), mt = cm.get_write_ptr();
    noc_async_read(cpa.get_noc_addr(0, 0), stg0, 64);
    noc_async_read_barrier();
    const int32_t p0 = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg0)[0]);
    const int32_t n = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg0)[1]);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mt);
        for (uint32_t i = 0; i < 512; i++) p[i] = MV2;
    }
    uint32_t sidx = 0, inflight = 0;
    for (uint32_t ji = 0; ji < nj; ji++) {
        const uint32_t jb = get_arg_val<uint32_t>(6 + ji), h = jb >> 8, qt = jb & 0xFF;
        ct.wait_front(2 * XT);
        const uint32_t tab = ct.get_read_ptr();
        asm volatile("" ::: "memory");   // the table was packed by the compute core: no stale compiler-held values
        const uint16_t* T = reinterpret_cast<const uint16_t*>(tab);
        const uint32_t* T0w = reinterpret_cast<const uint32_t*>(tab);
        const uint32_t* T1w = reinterpret_cast<const uint32_t*>(tab + XT * 2048);
        for (uint32_t kt = 0; kt < NK; kt++) {
            uint32_t type = 1, ncol = 0;   // 0 Toeplitz, 1 masked, 2 sink, 3 Toeplitz with a column limit
            int32_t D0 = 0;
            if (kt < AT) {   // ring slots s = 32 kt ..: valid once filled (p0 >= WIN or s < p0); position kp(s)
                const int32_t sl = static_cast<int32_t>(kt * 32);
                if (!(p0 < static_cast<int32_t>(WIN) && sl >= p0)) {
                    const int32_t kp = p0 - 1 - ((p0 - 1 - sl) % static_cast<int32_t>(WIN));
                    type = 0;
                    D0 = p0 - kp;
                }
            } else if (kt == AT) {
                type = 2;
            } else if (kt - KO < MT) {
                const int32_t t = static_cast<int32_t>(kt - KO);
                if (t * 32 < n) {
                    D0 = -t * 32;
                    if (t * 32 + 32 > n) {
                        type = 3;
                        ncol = static_cast<uint32_t>(n - t * 32);
                    } else {
                        type = 0;
                    }
                }
            }
            const int32_t D = D0 + static_cast<int32_t>(qt * 32);
            const uint64_t dst = mk.get_noc_addr((h * QT + (qt - qt0)) * NK + kt, 0);
            if (type == 1 || ((type == 0 || type == 3) && (D < -31 || D > DMAX))) {
#ifndef BPF_NOWRITE
                noc_async_write(mt, dst, 2048);
#endif
                continue;
            }
            if (inflight == NSTG) {   // the staging tile about to be reused may still be on its way out
                noc_async_writes_flushed();
                inflight = 0;
            }
            const uint32_t stg = stg0 + sidx * 2048;
            sidx = (sidx + 1) % NSTG;
            inflight++;
#ifdef BPF_NOCOPY
            if (true) {
            } else
#endif
            if (type == 2) {   // sink tile
                volatile tt_l1_ptr uint16_t* B = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stg);
                volatile tt_l1_ptr uint32_t* Bw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
                for (uint32_t i = 0; i < 512; i++) Bw[i] = MV2;
                constexpr uint32_t c = XS & 31;
                for (uint32_t i = 0; i < 32; i++) {
                    const uint32_t sface = (i >= 16 ? 2 : 0) + (c >= 16 ? 1 : 0);
                    B[(i >= 16 ? 512 : 0) + (i & 15) * 16] = T[(XS >> 5) * 1024 + sface * 256 + (i & 15) * 16 + (c & 15)];
                }
            } else {
                uint32_t* Bw = reinterpret_cast<uint32_t*>(stg);
                const uint32_t lim = type == 3 ? ncol : 32;
                for (uint32_t i = 0; i < 32; i++) {
                    const int32_t x0 = XOFF - D - static_cast<int32_t>(i);
                    const bool odd = (x0 & 1) != 0;
                    const uint32_t* Sw = odd ? T1w : T0w;
                    const int32_t xb = odd ? x0 - 1 : x0;   // Tab1[X - 1] = Tab0[X]
                    const uint32_t ib = (i >= 16 ? 512 : 0) + (i & 15) * 16;   // row base (halfwords) in faces 0 / 2
                    uint32_t j = 0;
                    while (j < 32) {
                        const uint32_t X = static_cast<uint32_t>(xb + static_cast<int32_t>(j)), c = X & 31;
                        uint32_t run = 16 - (c & 15);
                        if (run > 16 - (j & 15)) run = 16 - (j & 15);
                        const uint32_t sb = ((X >> 5) * 1024 + (i >= 16 ? 512 : 0) + (c >= 16 ? 256 : 0) + (i & 15) * 16 + (c & 15)) >> 1;
                        const uint32_t db = (ib + (j >= 16 ? 256 : 0) + (j & 15)) >> 1;
                        if (run == 16 && j + 16 <= lim) {   // a whole face row: 8 words, loads first
                            const uint32_t* sp = Sw + sb;
                            uint32_t* dp = Bw + db;
                            const uint32_t a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3], a4 = sp[4], a5 = sp[5], a6 = sp[6], a7 = sp[7];
                            dp[0] = a0; dp[1] = a1; dp[2] = a2; dp[3] = a3; dp[4] = a4; dp[5] = a5; dp[6] = a6; dp[7] = a7;
                        } else if (j + run <= lim) {
                            for (uint32_t k = 0; k < run / 2; k++) Bw[db + k] = Sw[sb + k];
                        } else {
                            for (uint32_t k = 0; k < run / 2; k++) {
                                const uint32_t jj = j + 2 * k;
                                uint32_t v = Sw[sb + k];
                                if (jj >= lim) v = (v & 0xFFFF0000u) | MV;
                                if (jj + 1 >= lim) v = (v & 0xFFFFu) | (MV << 16);
                                Bw[db + k] = v;
                            }
                        }
                        j += run;
                    }
                }
            }
            asm volatile("fence" ::: "memory");
#ifndef BPF_NOWRITE
            noc_async_write(stg, dst, 2048);
#endif
        }
        noc_async_write_barrier();
        inflight = 0;
        ct.pop_front(2 * XT);
    }
}
