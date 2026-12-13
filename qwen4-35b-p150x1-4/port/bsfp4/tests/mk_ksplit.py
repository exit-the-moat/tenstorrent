"""bsfp4 S31: K-split of the emm4x jobs for few slots per card (EP=4: 2 slots = 72 pairs on 110 cores).
Post-pass over the generated kernels/emm4x_{dm,compute}.cpp (run by mk_emm4x.py). Everything is under
BS_KS1 / BS_KS2 (K parts per phase-1 pair / phase-2 job); without them the kernels are unchanged (KS = 1).

Tasks: unit u (phase 1: a (gate, up) pair, phase 2: a down job) x K part p (blocks [p NB / KS, (p+1) NB / KS)),
task index v = u KS + p, contiguous v ranges per core (per / extra as the host's divmod). The OWNER of a unit is the
core with its LAST part (v = u KS + KS - 1): every helper part has a lower v, so it is on the same core earlier or on
an earlier core (no circular waits). A helper packs its Z^T (fp32) into cb 29; its writer copies it into the owner's
cb 28 slot (owned sub-job index * (KS - 1) + p) and bumps the owner's semaphore 4 + slot; the owner's writer waits for
KS - 1 arrivals and pushes the KS - 1 tiles; the owner's compute adds them to its own Z^T (fp32 SFPU, part order) before
the column sums / act. Summation order differs from KS = 1 (sum of K-part partials)."""
K = "/opt/ink2/model-bsfp4/kernels/"
dm = open(K + "emm4x_dm.cpp").read()
cp = open(K + "emm4x_compute.cpp").read()
if "BS_KS1" in dm or "BS_KS1" in cp:
    raise SystemExit("already patched")


def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:90])
    return s.replace(a, b)


KSDEF = """#ifdef BS_KS1
    constexpr uint32_t KS = ACTP ? BS_KS1 : BS_KS2;   // bsfp4 S31: K parts per unit (see mk_ksplit.py)
#else
    constexpr uint32_t KS = 1;
#endif
    constexpr uint32_t SUBS = ACTP ? 2 : 1;            // sub-jobs per task (gate, up)
"""

# ---------------- data movement ----------------
dm = rep(dm, "constexpr uint32_t SS_SEM0 = 4, SS_SCR = 12;", "constexpr uint32_t SS_SEM0 = 4, SS_SCR = 12;\nconstexpr uint32_t cb_zr = 28, cb_zs = 29, SEMK0 = 4;   // bsfp4 S31 K-split (no SLOTSYNC)")
dm = rep(dm, "    constexpr uint32_t MY = ROLE == 0 ? (NB + 1) / 2 : NB / 2;\n",
         "    constexpr uint32_t MY = ROLE == 0 ? (NB + 1) / 2 : NB / 2;\n" + KSDEF +
         "    const uint32_t kper = get_arg_val<uint32_t>(RT0 + 7), kex = get_arg_val<uint32_t>(RT0 + 8), kjb = get_arg_val<uint32_t>(RT0 + 9);\n")
dm = rep(dm, "    for (uint32_t q = 0; q < nj; q++) {\n        if (q < 3) { BZ(\"Jst\"); }\n        const uint32_t job = JOBQ(q), slot",
         """    // KS > 1: round-robin tasks: sub-job q = task v = j0 + (q / SUBS) NC (j0 = core index; unit v / KS, part v % KS)
    constexpr uint32_t KNC = get_compile_time_arg_val(1);
    auto owned_before = [&](uint32_t c_, uint32_t t_) -> uint32_t {   // owned tasks of core c_ before its task t_
        uint32_t n_ = 0;
        for (uint32_t tt = 0; tt < t_; tt++) n_ += (c_ + KNC * tt) % KS == KS - 1;
        return n_;
    };
    auto jobof = [&](uint32_t qq) -> uint32_t {
        if constexpr (KS > 1) {
            const uint32_t ku_ = (j0 + (qq / SUBS) * KNC) / KS;
            return ACTP ? kjb + 2 * ku_ + (qq & 1) : kjb + ku_;
        } else {
            return JOBQ(qq);
        }
    };
#ifdef BS_KS1
    const uint32_t zr_base = get_local_cb_interface(cb_zr).fifo_limit - get_local_cb_interface(cb_zr).fifo_size;
#else
    const uint32_t zr_base = 0;
#endif
    (void)zr_base; (void)kper; (void)kex;
    // writer: the Z exchange of sub-job qq (done one iteration late, after the next sub-job's reads are issued)
    auto kx = [&](uint32_t qq) {
        if constexpr (ROLE == 1 && KS > 1) {
            const uint32_t kv = j0 + (qq / SUBS) * KNC, kp_ = kv % KS, ku_ = kv / KS;
            if (kp_ + 1 < KS) {   // helper: this core's Z^T -> the owner's slot, then its semaphore
                const uint32_t vo = ku_ * KS + KS - 1;
                const uint32_t co_ = vo % KNC;
                const uint32_t sl = owned_before(co_, vo / KNC) * SUBS + qq % SUBS;
                const uint32_t ox = get_arg_val<uint32_t>(3 + 2 * co_), oy = get_arg_val<uint32_t>(4 + 2 * co_);
                CircularBuffer czs(cb_zs);
                czs.wait_front(1);
                noc_async_write(czs.get_read_ptr(), get_noc_addr(ox, oy, zr_base + (sl * (KS - 1) + kp_) * 4096), 4096);
                noc_async_write_barrier();
                czs.pop_front(1);
                noc_semaphore_inc(get_noc_addr(ox, oy, get_semaphore(SEMK0 + sl)), 1);
                noc_async_atomic_barrier();
            } else {               // owner: wait for the KS - 1 helper tiles of this sub-job, push them in order
                const uint32_t sl = owned_before(j0, qq / SUBS) * SUBS + qq % SUBS;
                volatile tt_l1_ptr uint32_t* sk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMK0 + sl));
                noc_semaphore_wait(sk, KS - 1);
                noc_semaphore_set(sk, 0);
                CircularBuffer czr(cb_zr);
                czr.reserve_back(KS - 1);
                czr.push_back(KS - 1);
            }
        }
    };
    const uint32_t nq = KS > 1 ? nj * SUBS : nj;
    for (uint32_t q = 0; q < nq; q++) {
        if (q < 3) { BZ("Jst"); }
        const uint32_t job = jobof(q), slot""")
dm = rep(dm, "                const uint32_t jn = JOBQ(q + 1);\n", "                const uint32_t jn = jobof(q + 1);\n")
# the prologue's scale prefetch of the first sub-job: with KS > 1, j0 is a task index, not a job
dm = rep(dm, "        const uint32_t job = j0, e = id[job / NT];\n",
         """#ifdef BS_KS1
        constexpr uint32_t KS0 = ACTP ? BS_KS1 : BS_KS2;
        const uint32_t job = KS0 > 1 ? (ACTP ? get_arg_val<uint32_t>(RT0 + 9) + 2 * (j0 / KS0) : get_arg_val<uint32_t>(RT0 + 9) + j0 / KS0) : j0;
#else
        const uint32_t job = j0;
#endif
        const uint32_t e = id[job / NT];
""")
dm = rep(dm, "            if (q + 1 < nj) {\n#endif\n                const uint32_t jn", "            if (q + 1 < nq) {\n#endif\n                const uint32_t jn")
dm = rep(dm, "        const uint32_t my = MY;\n",
         """        const uint32_t kpq = KS > 1 ? (j0 + (q / SUBS) * KNC) % KS : 0;
        const uint32_t pb0 = KS > 1 ? kpq * NB / KS : 0, nbp = KS > 1 ? (kpq + 1) * NB / KS - pb0 : NB;
        const uint32_t my = KS > 1 ? (ROLE == 0 ? (nbp + 1) / 2 : nbp / 2) : MY;
""")
dm = rep(dm, "                const uint32_t gb = b + i, bb = ROLE == 0 ? i : (NB + 1) / 2 + i;",
         "                const uint32_t gb = b + i, bb = pb0 + (ROLE == 0 ? i : (nbp + 1) / 2 + i);")
dm = rep(dm, "        b += my;\n    }\n", "        b += my;\n        if (q > 0) kx(q - 1);\n    }\n    if (nq > 0) kx(nq - 1);\n")
# outputs (non-SLOTSYNC writer): only the owned units, page = first unit of the phase + unit
dm = rep(dm, """        co.wait_front(nj / OD);
        for (uint32_t q = 0; q < nj / OD; q++)
            noc_async_write(co.get_read_ptr() + q * 2048, o.get_noc_addr(j0 / OD + q), 2048);
        noc_async_write_barrier();
        co.pop_front(nj / OD);""", """        if constexpr (KS > 1) {   // owned tasks (v % KS == KS - 1) in task order, page = unit
            constexpr uint32_t KNC2 = get_compile_time_arg_val(1);
            uint32_t k_ = 0;
            for (uint32_t t = 0; t < nj; t++) {
                const uint32_t v = j0 + KNC2 * t;
                if (v % KS != KS - 1) continue;
                co.wait_front(k_ + 1);
                noc_async_write(co.get_read_ptr() + k_ * 2048, o.get_noc_addr(kjb / OD + v / KS), 2048);
                k_++;
            }
            noc_async_write_barrier();
            co.pop_front(k_);
        } else {
        co.wait_front(nj / OD);
        for (uint32_t q = 0; q < nj / OD; q++)
            noc_async_write(co.get_read_ptr() + q * 2048, o.get_noc_addr(j0 / OD + q), 2048);
        noc_async_write_barrier();
        co.pop_front(nj / OD);
        }""")
dm = rep(dm, "    constexpr uint32_t R1 = 3 + 2 * NCORE, R2 = R1 + 7, RT = R2 + 7;", "    constexpr uint32_t R1 = 3 + 2 * NCORE, R2 = R1 + 10, RT = R2 + 10;   // + per, extra, unit base (S31)")
dm = rep(dm, "        for (uint32_t c : (const uint32_t[]){cb_w2, cb_out, cb_ids2, cb_a}) cb_rewind(c);",
         "#ifdef BS_KS1\n        cb_drain(cb_zr);\n        cb_rewind(cb_zr);\n        cb_rewind(cb_zs);\n#endif\n        for (uint32_t c : (const uint32_t[]){cb_w2, cb_out, cb_ids2, cb_a}) cb_rewind(c);")

# ---------------- compute ----------------
cp = rep(cp, "constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_w2 = 4, cb_out = 16, cb_dec = 24, cb_sb = 25, cb_gt = 26;",
         "constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_w2 = 4, cb_out = 16, cb_dec = 24, cb_sb = 25, cb_gt = 26;\nconstexpr uint32_t cb_zr = 28, cb_zs = 29;   // bsfp4 S31 K-split")
cp = rep(cp, "inline void bs_sapply_rt(uint32_t tp) {", """inline void bs_zadd() {   // Z (tile 3) += tile 0 (a helper's partial, fp32), tile 0 = 0 (the output tile starts zero)
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::vFloat z = sfpi::dst_reg[96 + s];
        sfpi::vFloat h = sfpi::dst_reg[s];
        sfpi::dst_reg[96 + s] = z + h;
        sfpi::dst_reg[s] = 0.0f;
    }
}
inline void bs_sapply_rt(uint32_t tp) {""")
cp = rep(cp, "    const uint32_t nj = get_arg_val<uint32_t>(RT0 + 0);\n    const uint32_t j0 = get_arg_val<uint32_t>(RT0 + 1);\n",
         "    const uint32_t nj = get_arg_val<uint32_t>(RT0 + 0);\n    const uint32_t j0 = get_arg_val<uint32_t>(RT0 + 1);\n"
         "    const uint32_t kjb = get_arg_val<uint32_t>(RT0 + 2), kst = get_arg_val<uint32_t>(RT0 + 3);   // S31: unit base, task stride\n" + KSDEF)
cp = rep(cp, "    for (uint32_t q = 0; q < nj; q++) {\n        const uint32_t slot = (j0 + q) / NT;\n",
         """    for (uint32_t q = 0; q < (KS > 1 ? nj * SUBS : nj); q++) {
        const uint32_t kv = j0 + (q / SUBS) * kst, kp = KS > 1 ? kv % KS : 0, ku = kv / KS;
        const uint32_t slot = KS > 1 ? (ACTP ? kjb + 2 * ku + (q & 1) : kjb + ku) / NT : (j0 + q) / NT;
        const uint32_t pb0 = KS > 1 ? kp * (KT / BT) / KS : 0, nbp = KS > 1 ? (kp + 1) * (KT / BT) / KS - pb0 : KT / BT;
        const uint32_t pk0 = pb0 * BT, pk1 = (pb0 + nbp) * BT, pkn = pk1 - pk0;
""")
cp = rep(cp, "        for (uint32_t c0 = 0; c0 < KT; c0 += BT, blk++) {", "        for (uint32_t c0 = pk0; c0 < pk1; c0 += BT, blk++) {")
cp = rep(cp, "            const bool odd = blk >= (KT / BT + 1) / 2;   // first half of the job from the reader, second from the writer",
         "            const bool odd = blk >= (nbp + 1) / 2;   // first half of the job (part) from the reader, second from the writer")
cp = rep(cp, "        cd.wait_front(KT);\n", "        cd.wait_front(pkn);\n")
cp = rep(cp, "co.reserve_back(1); co.push_back(1); cd.pop_front(KT); csb.pop_front(NSO); cg.pop_front(1); continue;",
         "co.reserve_back(1); co.push_back(1); cd.pop_front(pkn); csb.pop_front(NSO); cg.pop_front(1); continue;")
cp = rep(cp, "                for (uint32_t k = 0; k < nk; k++) matmul_tiles(CBD, cb_a, k0 + k, k0 + k, tp);",
         "                for (uint32_t kk = (k0 > pk0 ? k0 : pk0); kk < (k0 + nk < pk1 ? k0 + nk : pk1); kk++) matmul_tiles(CBD, cb_a, kk - pk0, kk, tp);")
cp = rep(cp, "                for (uint32_t k = 0; k < nk; k++) matmul_tiles(cb_a, CBD, k0 + k, k0 + k, tp);",
         "                for (uint32_t kk = (k0 > pk0 ? k0 : pk0); kk < (k0 + nk < pk1 ? k0 + nk : pk1); kk++) matmul_tiles(cb_a, CBD, kk, kk - pk0, tp);")
cp = rep(cp, "        if constexpr (SWAP) {  // Z^T -> Z, then the column sums as before\n",
         """        if constexpr (KS > 1) {
            if (kp + 1 < KS) {   // helper: Z^T (fp32) -> cb_zs (the writer sends it to the owner); no sums / output
                CircularBuffer czs(cb_zs);
                tile_regs_commit();
                czs.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_zs);
                pack_tile(3, cb_zs);
                pack_reconfig_data_format(CBD);
                tile_regs_release();
                czs.push_back(1);
                cd.pop_front(pkn);
                csb.pop_front(NSO);
                cg.pop_front(1);
                continue;
            }
            CircularBuffer czr(cb_zr);   // owner: + the helpers' partials (part order), exact fp32 adds
            czr.wait_front(KS - 1);
            reconfig_data_format_srca(cb_zr);
            copy_init(cb_zr);
            for (uint32_t h = 0; h < KS - 1; h++) {
                copy_tile(cb_zr, h, 0);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zadd, 0, VectorMode::RC_custom)));
            }
            czr.pop_front(KS - 1);
            reconfig_data_format_srca(cb_g);
        }
        if constexpr (SWAP) {  // Z^T -> Z, then the column sums as before
""")
cp = rep(cp, "        cd.pop_front(KT);\n        csb.pop_front(NSO);\n        cg.pop_front(1);\n    }\n",
         "        cd.pop_front(pkn);\n        csb.pop_front(NSO);\n        cg.pop_front(1);\n    }\n")
cp = rep(cp, "    for (uint32_t c : (const uint32_t[]){24u, cb_sb, cb_out, cb_gt}) cb_reserve_back(c, get_local_cb_interface(c).fifo_num_pages);",
         "    for (uint32_t c : (const uint32_t[]){24u, cb_sb, cb_out, cb_gt}) cb_reserve_back(c, get_local_cb_interface(c).fifo_num_pages);\n#ifdef BS_KS1\n    cb_reserve_back(cb_zs, get_local_cb_interface(cb_zs).fifo_num_pages);\n#endif")
cp = rep(cp, "    for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_a, cb_g, cb_w2, cb_out, 24u, 27u, cb_sb, cb_gt}) cb_rewind(c);\n    emm4_phase<5, 2, 0, 27>();",
         "    for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_a, cb_g, cb_w2, cb_out, 24u, 27u, cb_sb, cb_gt}) cb_rewind(c);\n#ifdef BS_KS1\n    cb_rewind(cb_zr);\n    cb_rewind(cb_zs);\n#endif\n    emm4_phase<5, 4, 0, 27>();")
cp = rep(cp, "        const uint32_t tn = get_arg_val<uint32_t>(4);", "        const uint32_t tn = get_arg_val<uint32_t>(8);")
open(K + "emm4x_dm.cpp", "w").write(dm)
open(K + "emm4x_compute.cpp", "w").write(cp)
print("ksplit ok")
