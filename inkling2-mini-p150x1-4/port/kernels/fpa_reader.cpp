// SPDX-License-Identifier: Apache-2.0
// ink2 S137 FPA (flash prefill attention), reader. Per job (query tile qt, kv group g; heads g*NG .. g*NG+NG-1):
//   q tiles (NG x DT) of qh [1, NH, M, HD]; per head 17 diag tiles (diag(r_c / scale), c < 16; c = 16 identity) and the
//   sink tile TRANSPOSED (row 0 = sink logit / scale of query i, the rest the mask value) from raug [1, M, 32, 32]
//   (raug already divided by the scale on the device); the job's key list (bt_types.h kinds; chunk tiles past n masked,
//   the partial one flagged) into the meta page; then per block of <= KB listed key tiles their K tiles (DT each), the
//   partial-mask tile (transposed: rows >= n - 32 t = mask) when the block holds it, and their V tiles.
//   per block the COMPUTED tiles' 17 transposed table tiles (streamed: the prefill leaves ~750 KB of L1 for CBs). Once: ones, E.
// Meta entry: kind (2 bits) | partial << 2 | dv << 8 | kt << 20.
// Runtime args: q, k, v, raug, tab, cp, ones, e, njobs, kcache, vcache, jobs (qt << 8 | g) x JMAX.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "bt_types.h"

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_tab = 3, cb_dg = 4, cb_sk = 5, cb_pm = 6, cb_meta = 7, cb_one = 8,
                   cb_e = 9, cb_stg = 10, cb_cp = 11;

inline uint32_t fidx(uint32_t r, uint32_t c) { return ((r >= 16 ? 2 : 0) + (c >= 16 ? 1 : 0)) * 256 + (r & 15) * 16 + (c & 15); }

void kernel_main() {
    const uint32_t AT = get_arg_val<uint32_t>(19);   // ink2 S148: geometry in runtime args 19..23 (AT, NK, BS0, NKB, CO)
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t WIN = get_compile_time_arg_val(2);
    constexpr uint32_t NDV = get_compile_time_arg_val(3);
    const uint32_t NK = get_arg_val<uint32_t>(20);     // key tiles of K / V (St / 32)
    constexpr uint32_t NG = get_compile_time_arg_val(5);
    constexpr uint32_t MV = get_compile_time_arg_val(6);     // mask value, bf16 bits
    constexpr uint32_t KT0 = get_compile_time_arg_val(7);
    constexpr uint32_t TPG = get_compile_time_arg_val(8);
    constexpr uint32_t GLOB = get_compile_time_arg_val(9);
    const uint32_t BS0 = get_arg_val<uint32_t>(21);
    constexpr uint32_t DT = get_compile_time_arg_val(11);
    constexpr uint32_t KB = get_compile_time_arg_val(12);
    constexpr uint32_t KPG = get_compile_time_arg_val(13);
    constexpr uint32_t QT = get_compile_time_arg_val(14);    // query tiles of qh (M / 32)
    const uint32_t NKB = get_arg_val<uint32_t>(22);   // global: key tiles >= NKB are the far keys (bias 0)
    constexpr uint32_t CSRC = get_compile_time_arg_val(16);  // S141: 1 = ring / band / far tiles straight from the cache
    constexpr uint32_t CST = get_compile_time_arg_val(17);   // cache slot tiles per head
    const uint32_t CO = get_arg_val<uint32_t>(23);    // the band's first cache tile (global: Bs / 32; local 0)
    constexpr uint32_t NSPL = get_compile_time_arg_val(19);  // S143: a job = part s of NSPL of the key list (partials)
    constexpr auto q_a = TensorAccessorArgs<20>();
    constexpr auto k_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    constexpr auto kc_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const auto qa = TensorAccessor(q_a, get_arg_val<uint32_t>(0), 2048);
    const auto ka = TensorAccessor(k_a, get_arg_val<uint32_t>(1), KPG);
    const auto va = TensorAccessor(v_a, get_arg_val<uint32_t>(2), KPG);
    const auto ra = TensorAccessor(r_a, get_arg_val<uint32_t>(3), 2048);
    const auto ta = TensorAccessor(t_a, get_arg_val<uint32_t>(4), TPG);
    const auto cpa = TensorAccessor(p_a, get_arg_val<uint32_t>(5), 64);
    const auto onea = TensorAccessor(o_a, get_arg_val<uint32_t>(6), 2048);
    const auto ea = TensorAccessor(o_a, get_arg_val<uint32_t>(7), 2048);
    const auto kca = TensorAccessor(kc_a, get_arg_val<uint32_t>(9), KPG);
    const auto vca = TensorAccessor(kc_a, get_arg_val<uint32_t>(10), KPG);
    const uint32_t nj = get_arg_val<uint32_t>(8);
    CircularBuffer cq(cb_q), ck(cb_k), cv(cb_v), ct(cb_tab), cd(cb_dg), cs(cb_sk), cm(cb_pm), cme(cb_meta), co(cb_one),
        ce(cb_e), cg(cb_stg), cc(cb_cp);
    cc.reserve_back(1);
    const uint32_t cpl = cc.get_write_ptr();
    noc_async_read(cpa.get_noc_addr(0, 0), cpl, 64);
    co.reserve_back(1);
    ce.reserve_back(1);
    noc_async_read(onea.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    noc_async_read(ea.get_noc_addr(0, 0), ce.get_write_ptr(), 2048);
    cd.reserve_back(NG * 17);
    const uint32_t dg0 = cd.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < NG * 17 * 2048; off += MEM_ZEROS_SIZE) noc_async_read(zeros, dg0 + off, MEM_ZEROS_SIZE);
    noc_async_read_barrier();
    co.push_back(1);
    ce.push_back(1);
    const int32_t p0 = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[0]);
    const int32_t n = static_cast<int32_t>(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[1]);
    for (uint32_t hh = 0; hh < NG; hh++) {
        volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dg0 + (hh * 17 + 16) * 2048);
        for (uint32_t i = 0; i < 32; i++) id[fidx(i, i)] = 0x3F80;
    }
    cg.reserve_back(1);
    const uint32_t stg = cg.get_write_ptr();
    // S141: key tile kt of the SDPA layout: ring / band tiles (kt < AT) and the global far tiles (kt >= NKB) straight
    // from the cache when CSRC (KVPF then skips copying them into kb); sink / chunk / pad from kb
    auto kaddr = [&](const auto& kbuf, const auto& cbuf, uint32_t g, uint32_t kt, uint32_t d) -> uint64_t {
        if constexpr (CSRC) {
            if (kt < AT) return cbuf.get_noc_addr((g * CST + CO + kt) * DT + d, 0);
            if (GLOB && kt >= NKB) return cbuf.get_noc_addr((g * CST + (kt - NKB)) * DT + d, 0);
        }
        return kbuf.get_noc_addr((g * NK + kt) * DT + d, 0);
    };
    const uint32_t KO = AT + 1;
    for (uint32_t j = 0; j < nj; j++) {
        const uint32_t jw = get_arg_val<uint32_t>(11 + j), qt = (jw >> 8) & 0xFFF, g = jw & 0xFF, sp = jw >> 20;
        cq.reserve_back(NG * DT);
        const uint32_t q0 = cq.get_write_ptr();
        for (uint32_t hh = 0; hh < NG; hh++)
            for (uint32_t d = 0; d < DT; d++)
                noc_async_read(qa.get_noc_addr(((g * NG + hh) * QT + qt) * DT + d, 0), q0 + (hh * DT + d) * 2048, 2048);
        for (uint32_t i = 0; i < 32; i++) noc_async_read(ra.get_noc_addr(qt * 32 + i, 0), stg + i * 2048, 2048);
        noc_async_read_barrier();
        cq.push_back(NG * DT);
        if (j > 0) cd.reserve_back(NG * 17);   // the previous job's diag tiles are consumed (same addresses)
        cs.reserve_back(NG);
        const uint32_t sk0 = cs.get_write_ptr();
        volatile tt_l1_ptr uint16_t* S = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stg);
        for (uint32_t hh = 0; hh < NG; hh++) {
            const uint32_t h = g * NG + hh;
            for (uint32_t c = 0; c < 16; c++) {
                volatile tt_l1_ptr uint16_t* D = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dg0 + (hh * 17 + c) * 2048);
                for (uint32_t i = 0; i < 32; i++) D[fidx(i, i)] = S[i * 1024 + fidx(h, c)];
            }
            volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sk0 + hh * 2048);
            for (uint32_t i = 0; i < 512; i++) s32[i] = MV | (MV << 16);
            volatile tt_l1_ptr uint16_t* sk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sk0 + hh * 2048);
            for (uint32_t i = 0; i < 32; i++) sk[fidx(0, i)] = S[i * 1024 + fidx(h, 16)];   // transposed: row 0
        }
        asm volatile("fence" ::: "memory");
        cd.push_back(NG * 17);
        cs.push_back(NG);
        cme.reserve_back(1);
        volatile tt_l1_ptr uint32_t* me = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cme.get_write_ptr());
        uint32_t nk = 0;
        for (uint32_t kt = KT0; kt < NK; kt++) {
            int32_t dv = 0;
            const uint32_t kd = (GLOB && kt >= NKB) ? bt::ZERO : bt::kind_rt(kt, qt, p0, dv, AT, MT, WIN, NDV, GLOB, BS0);
            if (kd == bt::MASK) continue;
            uint32_t part = 0;
            if (kt >= KO && kt - KO < MT && kt < NKB) {   // a chunk tile: masked past n, partial at n
                const int32_t t = static_cast<int32_t>(kt - KO);
                if (t * 32 >= n) continue;
                if (t * 32 + 32 > n) part = 1;
            }
            me[1 + nk] = kd | (part << 2) | (static_cast<uint32_t>(dv) << 8) | (kt << 20);
            nk++;
        }
        if constexpr (NSPL > 1) {   // S143: this job's part of the list [lo, hi)
            const uint32_t lo = sp * nk / NSPL, hi = (sp + 1) * nk / NSPL;
            for (uint32_t i = lo; i < hi; i++) me[1 + i - lo] = me[1 + i];
            nk = hi - lo;
        }
        me[0] = nk;
        cme.push_back(1);
        for (uint32_t b = 0; b < nk; b += KB) {
            const uint32_t nb = nk - b < KB ? nk - b : KB;
            ck.reserve_back(KB * DT);   // full blocks: no reserve straddles the ring end
            const uint32_t k0 = ck.get_write_ptr();
            for (uint32_t s = 0; s < nb; s++) {
                const uint32_t e = me[1 + b + s], kt = e >> 20;
                for (uint32_t d = 0; d < DT; d++) noc_async_read(kaddr(ka, kca, g, kt, d), k0 + (s * DT + d) * KPG, KPG);
                if (e & 4) {   // the partial chunk tile's mask, transposed: rows (keys) >= n - 32 t = MV
                    cm.reserve_back(1);
                    const uint32_t c0 = static_cast<uint32_t>(n - static_cast<int32_t>((kt - KO) * 32));
                    volatile tt_l1_ptr uint16_t* pm = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cm.get_write_ptr());
                    for (uint32_t r = 0; r < 32; r++)
                        for (uint32_t c_ = 0; c_ < 32; c_++) pm[fidx(r, c_)] = r >= c0 ? MV : 0;
                    asm volatile("fence" ::: "memory");
                    cm.push_back(1);
                }
            }
            ct.reserve_back(KB * 17);   // the COMPUTED tiles' 17 table tiles (slot s * 17; whole blocks)
            const uint32_t tb0 = ct.get_write_ptr();
            for (uint32_t s = 0; s < nb; s++) {
                const uint32_t e = me[1 + b + s];
                if ((e & 3) != 0) continue;
                const uint32_t dv = (e >> 8) & 0xFFF;
                const uint32_t nc = (dv == 0 || dv == NDV - 1) ? 17 : 16;   // S139: the mask tile is zero for dv 1 .. NDV-2
                for (uint32_t c = 0; c < nc; c++) noc_async_read(ta.get_noc_addr(dv * 17 + c, 0), tb0 + (s * 17 + c) * TPG, TPG);
            }
            noc_async_read_barrier();
            ck.push_back(KB * DT);
            ct.push_back(KB * 17);
            cv.reserve_back(KB * DT);
            const uint32_t v0 = cv.get_write_ptr();
            for (uint32_t s = 0; s < nb; s++) {
                const uint32_t kt = me[1 + b + s] >> 20;
                for (uint32_t d = 0; d < DT; d++) noc_async_read(kaddr(va, vca, g, kt, d), v0 + (s * DT + d) * KPG, KPG);
            }
            noc_async_read_barrier();
            cv.push_back(KB * DT);
        }
    }
}
