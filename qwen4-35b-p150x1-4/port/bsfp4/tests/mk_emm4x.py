"""Generate kernels/emm4x_dm.cpp and emm4x_compute.cpp: the ExpertMM4 kernels as templated phases, run twice in one
program (phase 1 = gate_up with the fused act, phase 2 = down), with a global barrier between (DM side)."""
import re
K = "/opt/ink2/model-bsfp4/kernels/"


def phaseify(src, keep0=False):
    a = src.index("void kernel_main() {")
    head, body = src[:a], src[a:]
    body = body.replace("void kernel_main() {", "template <uint32_t CT0, uint32_t RT0, uint32_t ACTP>\ninline void emm4_phase() {", 1)
    if keep0:   # ROLE stays global (index 0)
        body = body.replace("constexpr uint32_t ROLE = get_compile_time_arg_val(0);", "constexpr uint32_t ROLE = get_compile_time_arg_val(0);\n    //", 1)
    def ct(m):
        i = int(m.group(1))
        if keep0 and i == 0:
            return m.group(0)
        return f"get_compile_time_arg_val(CT0 + {i})"
    body = re.sub(r"get_compile_time_arg_val\((\d+)\)", ct, body)
    body = re.sub(r"TensorAccessorArgs<(\d+)>\(\)", lambda m: f"TensorAccessorArgs<CT0 + {m.group(1)}>()", body)
    body = re.sub(r"get_arg_val<uint32_t>\((\d+)\)", lambda m: f"get_arg_val<uint32_t>(RT0 + {m.group(1)})", body)
    return head, body


# ---------------- DM
s = open(K + "emm4_dm.cpp").read()
s = s.replace("""#ifdef BS_ACT
// fused capped SwiGLU: job jj of a slot = gate tile jj/2 (even) or up tile NT/2 + jj/2 (odd)
#define NTOF(job) ((((job) % NT) & 1) ? NT / 2 + ((job) % NT) / 2 : ((job) % NT) / 2)
#else
#define NTOF(job) ((job) % NT)
#endif
""", "// fused capped SwiGLU (ACTP): job jj of a slot = gate tile jj/2 (even) or up tile NT/2 + jj/2 (odd)\n"
     "#define NTOF(job) (ACTP ? ((((job) % NT) & 1) ? NT / 2 + ((job) % NT) / 2 : ((job) % NT) / 2) : ((job) % NT))\n")
s = s.replace("""#ifdef BS_ACT
        constexpr uint32_t OD = 2;   // one activation tile per (gate, up) job pair
#else
        constexpr uint32_t OD = 1;
#endif""", "        constexpr uint32_t OD = ACTP ? 2 : 1;   // one activation tile per (gate, up) job pair")
assert "BS_ACT" not in s, "dm BS_ACT left"
head, body = phaseify(s, keep0=True)
head = head + "constexpr uint32_t SEM_ARR = 0, SEM_REL = 1, SEM_ROW = 2, SEM_LREL = 3;\n\n#include \"tailp_dm.hpp\"\n\n"
head = head + "#ifdef BS_REUSEZ\nconstexpr bool REUSEZ = true;\n#else\nconstexpr bool REUSEZ = false;\n#endif\n"
head = head + """#if defined(BS_IN0SPLIT) && defined(BS_REUSEZ) && defined(BS_SLOTSYNC)
constexpr bool IN0SPLIT = true;
#else
constexpr bool IN0SPLIT = false;
#endif
"""
def _rep0(s, a, b):
    assert s.count(a) == 1, a[:60]
    return s.replace(a, b)
# phase 2 reader: wait for the global release before building A (the activations of phase 1)
body = body.replace("""                    const auto aa = TensorAccessor(a_a, a_addr, 2048);
                    CircularBuffer ca(cb_a);
                    ca.reserve_back(KT);
                    #ifndef BS_NO_IN0""", """                    const auto aa = TensorAccessor(a_a, a_addr, 2048);
                    CircularBuffer ca(cb_a);
                    if constexpr (WAITREL) {
                        if (!released) {   // phase 2: phase 1's outputs are A; wait for the global barrier
                            volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
                            noc_semaphore_wait(rel, 1);
                            noc_semaphore_set(rel, 0);
                            released = true;
                        }
                    }
                    ca.reserve_back(KT);
                    #ifndef BS_NO_IN0""", 1)
assert "WAITREL" in body
body = body.replace("template <uint32_t CT0, uint32_t RT0, uint32_t ACTP>\ninline void emm4_phase() {",
                    "template <uint32_t CT0, uint32_t RT0, uint32_t ACTP, uint32_t WAITREL>\ninline void emm4_phase() {\n    bool released = false;\n    bool first_build = true;", 1)
# bsfp4 BS_REUSEZ: phase 2's first activation build skips the zero fill (reuses phase 1's zeros, see emm4_dm.cpp)
body = body.replace("!(IN0_SKIPZ));}\n                    IN0_FIRST_DONE;", "!(REUSEZ && WAITREL && first_build));}\n                    first_build = false;", 1)
assert "first_build = false;" in body
# bsfp4 BS_IN0SPLIT: phase 2's first build (rows only) split between the RISCs (reader [0, KTA/2), writer [KTA/2, KTA))
body = _rep0(body, "!(REUSEZ && WAITREL && first_build));}", """!(REUSEZ && WAITREL && first_build), 0, (IN0SPLIT && WAITREL && first_build) ? KTA / 2 : KTA);
                    if (IN0SPLIT && WAITREL && first_build) {   // the writer's half
                        volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(13));
                        noc_semaphore_wait(fl, 1);
                        noc_semaphore_set(fl, 0);
                    }}""")
body = _rep0(body, """#ifndef BS_IN0R
            if constexpr (ROLE == 1 && SHARED) {""", """            if constexpr (ROLE == 1 && !ACTP && IN0SPLIT) {   // BS_IN0SPLIT: phase 2, first slot, the writer's rows
                if (q == 0 && i == 0) {
                    volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(14));
                    const uint64_t src = get_noc_addr(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_semaphore(SS_SEM0 + slot));
                    do {
                        noc_async_read(src, get_semaphore(14), 4);
                        noc_async_read_barrier();
                    } while (*scr < KTA);
                    const auto aw2 = TensorAccessor(a_a, a_addr, 2048);
                    {BZ("In0s");
                    build_in0<KT, KTA, A_L1>(aw2, slot * KTA, CircularBuffer(cb_a).get_write_ptr(), CircularBuffer(cb_stg).get_write_ptr(), false, KTA / 2, KTA);}
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(13)) = 1;
                }
            }
#ifndef BS_IN0R
            if constexpr (ROLE == 1 && SHARED) {""")
main = """

// phase boundary: a produced CB is waited empty (reserve of all its pages), then every local pointer goes back to the
// CB start, so phase 2 (other KT) starts its blocks at page 0 like a fresh program
inline void cb_rewind(uint32_t cb) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
}
inline void cb_drain(uint32_t cb) { CircularBuffer(cb).reserve_back(get_local_cb_interface(cb).fifo_num_pages); }

// global barrier, writer side (ROLE 1): arrival and release trees over the rows; the release lands in SEM_REL of every
// core, which that core's reader waits for
template <uint32_t NCORE, uint32_t ROWW>
inline void gbarrier() {
    {
        const uint32_t cx = get_arg_val<uint32_t>(0), cy = get_arg_val<uint32_t>(1), me = get_arg_val<uint32_t>(2);
        const uint32_t lead = me - me % ROWW;
        const uint32_t nrow = NCORE - lead < ROWW ? NCORE - lead : ROWW;
        auto at = [](uint32_t i, uint32_t sem) {
            return get_noc_addr(get_arg_val<uint32_t>(3 + 2 * i), get_arg_val<uint32_t>(4 + 2 * i), get_semaphore(sem));
        };
        if (me != lead) {
            noc_semaphore_inc(at(lead, SEM_ROW), 1);
            noc_async_atomic_barrier();
        } else {
            volatile tt_l1_ptr uint32_t* rw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW));
            noc_semaphore_wait(rw, nrow - 1);
            noc_semaphore_set(rw, 0);
            noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_ARR)), 1);
            noc_async_atomic_barrier();
            if (me == 0) {
                volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
                noc_semaphore_wait(arr, (NCORE + ROWW - 1) / ROWW);
                noc_semaphore_set(arr, 0);
                for (uint32_t i = 0; i < NCORE; i += ROWW) noc_semaphore_inc(at(i, SEM_LREL), 1);
                noc_async_atomic_barrier();
            }
            volatile tt_l1_ptr uint32_t* lr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LREL));
            noc_semaphore_wait(lr, 1);
            noc_semaphore_set(lr, 0);
            for (uint32_t i = lead; i < lead + nrow; i++) noc_semaphore_inc(at(i, SEM_REL), 1);
            noc_async_atomic_barrier();
        }
    }
}

inline void wait_release() {
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
    noc_semaphore_wait(rel, 1);
    noc_semaphore_set(rel, 0);
}

// one program, two ExpertMM4 phases (+ the MoE tail with TAIL). compile-time args: [ROLE, NCORE, P1, P2, ROWW, PTR, PTW,
// TAIL, phase-1 args, phase-2 args, tail reader args, tail writer args]; runtime args: [coordinator x, y, my index,
// NCORE (x, y) pairs, phase-1 (7), phase-2 (7), tail tiles n (0: no tail on this core), tail reader (12), tail writer (6)]
void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NCORE = get_compile_time_arg_val(1);
    constexpr uint32_t P1 = get_compile_time_arg_val(2);   // compile-time base of phase 1
    constexpr uint32_t P2 = get_compile_time_arg_val(3);   // compile-time base of phase 2
    constexpr uint32_t ROWW = get_compile_time_arg_val(4);  // cores per row (barrier tree)
    constexpr uint32_t PTR = get_compile_time_arg_val(5);
    constexpr uint32_t PTW = get_compile_time_arg_val(6);
    constexpr uint32_t TAIL = get_compile_time_arg_val(7);
    constexpr uint32_t R1 = 3 + 2 * NCORE, R2 = R1 + 7, RT = R2 + 7;
    emm4_phase<P1, R1, 1, 0>();
    if constexpr (ROLE == 0) {
        cb_drain(cb_w); cb_drain(cb_s); cb_drain(cb_g); cb_drain(cb_a);
        for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_g, cb_a, cb_ids, cb_stg}) cb_rewind(c);
    } else {
        cb_drain(cb_w2);
#ifndef BS_IN0R
        cb_drain(cb_a);   // BS_IN0W: phase 1's shared activation is produced by the writer
        for (uint32_t c : (const uint32_t[]){cb_w2, cb_out, cb_ids2, cb_a}) cb_rewind(c);
#else
        for (uint32_t c : (const uint32_t[]){cb_w2, cb_out, cb_ids2}) cb_rewind(c);
#endif
    }
    if constexpr (ROLE == 1) gbarrier<NCORE, ROWW>();   // phase 1 outputs written
    emm4_phase<P2, R2, 0, ROLE == 0 ? 1 : 0>();
    if constexpr (TAIL) {
        const uint32_t tn = get_arg_val<uint32_t>(RT);
        if constexpr (ROLE == 1) {
            gbarrier<NCORE, ROWW>();                        // phase 2 outputs (the slot rows) written everywhere
            if (tn) tail_writer_phase<PTW, RT + 13>();
        } else {
            wait_release();
            if (tn) tail_reader_phase<PTR, RT + 1>();
        }
    }
}
"""

# ---- ink-ep BS_SLOTSYNC (default off): phase 1 pairs strided over the cores, per-pair output writes counted per slot on
# the coordinator (semaphores SS_SEM0 + slot), phase 2 readers wait for their slot's count instead of the global barrier
head = head + "constexpr uint32_t SS_SEM0 = 4, SS_SCR = 12;   // BS_SLOTSYNC: per-slot pair counters (coordinator), poll scratch\n\n"
def _rep(s, a, b):
    assert s.count(a) == 1, a[:60]
    return s.replace(a, b)
body = _rep(body, "    uint32_t b = 0;\n", """#ifdef BS_SLOTSYNC
    // ink-ep BS_SLOTSYNC: phase 1 (ACTP) job q = pair j0 / 2 + NCORE * (q / 2), gate / up by q & 1; the writer writes each
    // activation tile as soon as the compute pushes it and counts it on the coordinator (semaphore SS_SEM0 + slot)
    constexpr uint32_t SS_NC = get_compile_time_arg_val(1);
    uint32_t ss_wr = 0;
    auto ss_drain = [&](bool block) {
        if constexpr (ROLE == 1 && ACTP) {
            CircularBuffer co(cb_out);
            const auto o = TensorAccessor(o_a, o_addr, 2048);
            while (ss_wr < nj / 2 && (block || co.pages_available_at_front(1))) {
                co.wait_front(1);
                const uint32_t pair = j0 / 2 + SS_NC * ss_wr;
                noc_async_write(co.get_read_ptr(), o.get_noc_addr(pair), 2048);
                noc_async_write_barrier();
                co.pop_front(1);
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_semaphore(SS_SEM0 + (2 * pair) / NT)), 1);
                noc_async_atomic_barrier();
                ss_wr++;
            }
        }
    };
#define JOBQ(q) (ACTP ? j0 + ((q) >> 1) * (2 * SS_NC) + ((q) & 1) : j0 + (q))
#else
#define JOBQ(q) (j0 + (q))
#endif
    uint32_t b = 0;
""")
body = _rep(body, "        const uint32_t job = j0 + q, slot = job / NT,", "        const uint32_t job = JOBQ(q), slot = job / NT,")
body = _rep(body, "                const uint32_t jn = job + 1;\n", "                const uint32_t jn = JOBQ(q + 1);\n")
body = _rep(body, "            if (i >= D - 1) {\n                // the plain barrier", "#ifdef BS_SLOTSYNC\n            ss_drain(false);\n#endif\n            if (i >= D - 1) {\n                // the plain barrier")
body = _rep(body, "    if constexpr (ROLE == 1) {\n        CircularBuffer co(cb_out);\n        const auto o = TensorAccessor(o_a, o_addr, 2048);\n        constexpr uint32_t OD",
            "#ifdef BS_SLOTSYNC\n    if constexpr (ROLE == 1 && ACTP) ss_drain(true);\n    else\n#endif\n    if constexpr (ROLE == 1) {\n        CircularBuffer co(cb_out);\n        const auto o = TensorAccessor(o_a, o_addr, 2048);\n        constexpr uint32_t OD")
body = _rep(body, """                    if constexpr (WAITREL) {
                        if (!released) {""", """                    if constexpr (WAITREL) {
#ifdef BS_SLOTSYNC
                        {   // slot ready when all its KTA pair outputs are counted on the coordinator
                            volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SS_SCR));
                            const uint64_t src = get_noc_addr(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_semaphore(SS_SEM0 + slot));
                            do {
                                noc_async_read(src, get_semaphore(SS_SCR), 4);
                                noc_async_read_barrier();
                            } while (*scr < KTA);
                        }
                        if (false)
#endif
                        if (!released) {""")
main = _rep(main, "    if constexpr (ROLE == 1) gbarrier<NCORE, ROWW>();   // phase 1 outputs written\n",
            "#ifndef BS_SLOTSYNC\n    if constexpr (ROLE == 1) gbarrier<NCORE, ROWW>();   // phase 1 outputs written\n#endif\n")
# bsfp4 S24 BS_Q0DEEP: job 0 of each phase issues all of the RISC's code blocks first, then (reader) its scale page,
# one barrier, the pushes, and only then the activation build / slot wait (an extra loop pass). Phase 2 keeps phase 1's
# routing ids in L1 (same tensor, the CB is only rewound). The writer's In0w held its half of the first gate_up job; in
# phase 2 the ids read, the scale barrier and the slot wait ran in series before the first down job's code reads.
head = head + "#ifdef BS_Q0DEEP\nconstexpr bool Q0DEEP = true;\n#else\nconstexpr bool Q0DEEP = false;\n#endif\n"
body = _rep(body, """    ci.reserve_back(1);
    noc_async_read(ids.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NSLOT);
    noc_async_read_barrier();
""", """    ci.reserve_back(1);
    if (ACTP || !Q0DEEP) {   // BS_Q0DEEP: phase 2 reuses phase 1's ids (same tensor, same CB start)
        noc_async_read(ids.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NSLOT);
        noc_async_read_barrier();
    }
""")
body = _rep(body, """        if constexpr (ROLE == 0) {
            CircularBuffer cs(cb_s), cg(cb_g);
#ifdef BS_NOPREF""", """        auto sstep = [&]() {   // the job's scale page / g block in, its zero padding, the pushes, the next job's prefetch
        if constexpr (ROLE == 0) {
            CircularBuffer cs(cb_s), cg(cb_g);
#ifdef BS_NOPREF""")
body = _rep(body, """                noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
            }
        }
        const uint32_t page0""", """                noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
            }
        }
        };
        const uint32_t page0""")
body = _rep(body, "        for (uint32_t i = 0; i < my + D - 1; i++) {\n",
            "        const bool deep = Q0DEEP && q == 0 && my != 0;\n"
            "        const bool late = deep || (Q0DEEP && !SHARED && my != 0 && slot != cur_slot);   // slot change: build after the pushes\n        const uint32_t DQ = deep ? my + 1 : D, I0B = deep ? my + DQ - 1 : 0, ainq = late ? my + DQ - 1 : ain;\n"
            "        if (!deep) sstep();\n"
            "        for (uint32_t i = 0; i < my + DQ - 1 + (late ? 1 : 0); i++) {\n"
            "            if (deep && i == my) sstep();   // after the code reads are issued; its barrier covers them\n")
body = _rep(body, "                cw.reserve_back(BT * D);\n", "                cw.reserve_back(BT * DQ);\n")
assert body.count("if (q == 0 && i == 0) {") == 2, body.count("if (q == 0 && i == 0) {")
body = body.replace("if (q == 0 && i == 0) {", "if (q == 0 && i == I0B) {")
body = _rep(body, "                if (i == ain && (SHARED ? q == 0 : slot != cur_slot)) {", "                if (i == ainq && (SHARED ? q == 0 : slot != cur_slot)) {")
body = _rep(body, "            if (i >= D - 1) {\n                // the plain barrier", "            if (i >= DQ - 1 && i < my + DQ - 1) {\n                // the plain barrier")
# bsfp4 S24 BS_TRIDQ: the block push waits only for that block's transaction id when a later read was issued after
# it (its command has then left the command buffer, so the NIU counts it: the per-id barrier bug of the TP4 down first
# call was a check right after the issue). Keeps D - 1 code blocks in flight per RISC instead of ~1 (the full barrier).
body = _rep(body, """            if (i >= DQ - 1 && i < my + DQ - 1) {
                // the plain barrier""", """            if (i >= DQ - 1 && i < my + DQ - 1) {
#ifdef BS_TRIDQ
                if (!deep && i - (DQ - 1) < (i < my ? i : my - 1)) {
                    noc_async_read_barrier_with_trid(1 + (b + i - (DQ - 1)) % D);
                    cw.push_back(BT);
                    continue;
                }
#endif
                // the plain barrier""")
body = body + "#undef JOBQ\n"
open(K + "emm4x_dm.cpp", "w").write(head.replace("one\n// for both RISCs", "one\n// for both RISCs") + body + main)

# ---------------- compute
s = open(K + "emm4_compute.cpp").read()
s = s.replace("""#ifdef BS_ACT
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
""", """#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
""")
a = s.index("#ifdef BS_ACT\n        if ((q & 1) == 0) {")
b = s.index("#else\n", a)
c = s.index("#endif", b)
act_part = s[a + len("#ifdef BS_ACT\n"):b]
plain = s[b + len("#else\n"):c]
s = s[:a] + "        if constexpr (ACTP) {\n" + act_part + "        } else {\n" + plain + "        }\n" + s[c + len("#endif"):]
assert "BS_ACT" not in s, "compute BS_ACT left"
head, body = phaseify(s)
head = head + "#include \"tailp_compute.hpp\"\n\n"
body = body.replace("template <uint32_t CT0, uint32_t RT0, uint32_t ACTP>", "template <uint32_t CT0, uint32_t RT0, uint32_t ACTP, uint32_t CBD>", 1)
body = re.sub(r"cb_dec", "CBD", body)   # each phase decodes into its own CB (sized KT of that phase)
main = """

// two phases (gate_up + act, down); compile-time args [phase-1 (5), phase-2 (5)], runtime [nj1, j01, nj2, j02]
inline void cb_rewind(uint32_t cb) {
#ifndef TRISC_MATH   // the math thread has no CB interface
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
#endif
}

#ifdef TRISC_PACK
inline void cb_drain4() {
    for (uint32_t c : (const uint32_t[]){24u, cb_sb, cb_out, cb_gt}) cb_reserve_back(c, get_local_cb_interface(c).fifo_num_pages);
}
#endif

void kernel_main() {
    emm4_phase<0, 0, 1, 24>();
    // produced CBs (packer) empty, then all pointers back to the CB starts (see emm4x_dm.cpp)
    PACK((cb_drain4()));
    for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_a, cb_g, cb_w2, cb_out, 24u, 27u, cb_sb, cb_gt}) cb_rewind(c);
    emm4_phase<5, 2, 0, 27>();
    if constexpr (get_compile_time_arg_val(10)) {   // TAIL
        const uint32_t tn = get_arg_val<uint32_t>(4);
        if (tn) tail_compute_phase(tn);
    }
}
"""
open(K + "emm4x_compute.cpp", "w").write(head + body + main)
print("ok")
