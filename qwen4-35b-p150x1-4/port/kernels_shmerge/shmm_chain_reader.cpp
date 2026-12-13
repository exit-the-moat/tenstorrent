// shmm_chain_reader.cpp - b23 (9 Dec 2026): goal step 3 / D3, CHAIN-30 merge READER (k20).
// k19 (b22) with ONE fix: the A phase reads its na tiles in a LOOP. k19/k18 pushed a single
// page pair - correct for b21's 16 A cores x 1 tile (na always 1), WRONG for chain-30's
// split(16,10) where 6 cores get na=2: the compute kernel chunks na pages and its
// wait_front(2) on cb4/cb5 starved forever -> b22 V_guA deadlocked (V_mm passed: na=0).
// cb4/cb5 hold exactly 2 pages, so the per-tile push loop fits na<=2 with no overflow.
// Thresholds stay 20/10/20/1 (chain-30: 20 matmul cores x8-9 + 10 eltwise cores x10, the
// step-1 free region beside the routed MM's 80 cores x0-7). The semaphore ids STAY 0-3:
// ids are per-CORE slots (program.cpp validate_semaphore_id checks duplicates per core and
// caps ids at NUM_SEMAPHORES = 16; init_semaphores writes each core's own kernel-config
// region; the V4 merge_smoke ran the chain's sems 0-3 inside a merged dispatch beside 0-14
// declarations on x0-7 with exact chain output). Everything else verbatim: the five phases
// in program order, per-core runtime counts, Design S gates (noc_semaphore_wait_min, exact
// counts), per-tile reserve/read/barrier/push (the b10 lesson), the C-phase scalar fill
// (the proven shmm_elw_reader_fill2 pattern).
// CBs: 0 = gu-x / down-a (reused, FIFO-separated by the sem1 wait), 1 = gu-w / down-d,
//      4 = A gate, 5 = A up, 8 = B in, 10 = C o, 11 = C s (filled).
// Compile args: [0..6] = CB ids 0,1,4,5,8,10,11, then TensorAccessorArgs of
//   xg, fg, ybuf, abuf, fd, obuf, sbuf (7 accessors).
// Runtime args: [0] sgu [1] egu [2] na [3] atile [4] nb [5] sd [6] ed [7] nc [8] fc
//   [9] addr_xg [10] addr_fg [11] addr_y [12] addr_a [13] addr_d [14] addr_o [15] addr_s
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cbgx_id = get_compile_time_arg_val(0);
    constexpr uint32_t cbgw_id = get_compile_time_arg_val(1);
    constexpr uint32_t cbag_id = get_compile_time_arg_val(2);
    constexpr uint32_t cbau_id = get_compile_time_arg_val(3);
    constexpr uint32_t cbbs_id = get_compile_time_arg_val(4);
    constexpr uint32_t cbco_id = get_compile_time_arg_val(5);
    constexpr uint32_t cbcs_id = get_compile_time_arg_val(6);
    constexpr auto axg = TensorAccessorArgs<7>();
    constexpr auto afg = TensorAccessorArgs<axg.next_compile_time_args_offset()>();
    constexpr auto ay = TensorAccessorArgs<afg.next_compile_time_args_offset()>();
    constexpr auto aa = TensorAccessorArgs<ay.next_compile_time_args_offset()>();
    constexpr auto ad = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    constexpr auto ao = TensorAccessorArgs<ad.next_compile_time_args_offset()>();
    constexpr auto as = TensorAccessorArgs<ao.next_compile_time_args_offset()>();

    const uint32_t sgu = get_arg_val<uint32_t>(0);
    const uint32_t egu = get_arg_val<uint32_t>(1);
    const uint32_t na = get_arg_val<uint32_t>(2);
    const uint32_t atile = get_arg_val<uint32_t>(3);
    const uint32_t nb = get_arg_val<uint32_t>(4);
    const uint32_t sd = get_arg_val<uint32_t>(5);
    const uint32_t ed = get_arg_val<uint32_t>(6);
    const uint32_t nc = get_arg_val<uint32_t>(7);
    const uint32_t fc = get_arg_val<uint32_t>(8);
    const uint32_t addr_xg = get_arg_val<uint32_t>(9);
    const uint32_t addr_fg = get_arg_val<uint32_t>(10);
    const uint32_t addr_y = get_arg_val<uint32_t>(11);
    const uint32_t addr_a = get_arg_val<uint32_t>(12);
    const uint32_t addr_d = get_arg_val<uint32_t>(13);
    const uint32_t addr_o = get_arg_val<uint32_t>(14);
    const uint32_t addr_s = get_arg_val<uint32_t>(15);

    const uint32_t tb = get_tile_size(cbgx_id);
    const auto txg = TensorAccessor(axg, addr_xg, tb);
    const auto twg = TensorAccessor(afg, addr_fg, tb);
    const auto ty = TensorAccessor(ay, addr_y, tb);
    const auto ta = TensorAccessor(aa, addr_a, tb);
    const auto twd = TensorAccessor(ad, addr_d, tb);
    const auto to = TensorAccessor(ao, addr_o, tb);
    const auto ts = TensorAccessor(as, addr_s, tb);
    Noc noc;
    CircularBuffer cbgx(cbgx_id), cbgw(cbgw_id), cbag(cbag_id), cbau(cbau_id);
    CircularBuffer cbbs(cbbs_id), cbco(cbco_id), cbcs(cbcs_id);

    // ---- phase gu (the 20 mm cores): xg page k (kt=64), fg page k*33+nt -> cb0/cb1 ----
    for (uint32_t nt = sgu; nt < egu; nt++) {
        for (uint32_t k = 0; k < 64; k++) {
            cbgx.reserve_back(1);
            noc.async_read(txg, cbgx, tb, {.page_id = k}, {.offset_bytes = 0});
            cbgw.reserve_back(1);
            noc.async_read(twg, cbgw, tb, {.page_id = k * 33 + nt}, {.offset_bytes = 0});
            noc.async_read_barrier();
            cbgx.push_back(1);
            cbgw.push_back(1);
        }
    }

    // ---- phase A (the 10 elw cores): sem0 >= 20, then PER TILE ybuf[atile+i] + ybuf[16+atile+i]
    //      -> cb4/cb5 (the k20 fix: split(16,10) gives na up to 2 and the compute chunks
    //      wait_front(na); the k19 single-tile push starved the na=2 cores in b22 V_guA) ----
    if (na) {
        volatile tt_l1_ptr uint32_t *sg =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(0));
        noc_semaphore_wait_min(sg, 20);
        for (uint32_t i = 0; i < na; i++) {
            cbag.reserve_back(1);
            noc.async_read(ty, cbag, tb, {.page_id = atile + i}, {.offset_bytes = 0});
            cbau.reserve_back(1);
            noc.async_read(ty, cbau, tb, {.page_id = 16 + atile + i}, {.offset_bytes = 0});
            noc.async_read_barrier();
            cbag.push_back(1);
            cbau.push_back(1);
        }
    }

    // ---- phase B (elw core J_B): sem0 >= 20, then ybuf[32] -> cb8 ----
    if (nb) {
        volatile tt_l1_ptr uint32_t *sg =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(0));
        noc_semaphore_wait_min(sg, 20);
        cbbs.reserve_back(1);
        noc.async_read(ty, cbbs, tb, {.page_id = 32}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cbbs.push_back(1);
    }

    // ---- phase down (the 20 mm cores): sem1 >= 10, then abuf page k (kt=16),
    //      fd page k*64+nt -> cb0/cb1 (reused; the gu pages are long popped, the FIFO
    //      cannot interleave) ----
    if (ed > sd) {
        volatile tt_l1_ptr uint32_t *sa =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(1));
        noc_semaphore_wait_min(sa, 10);
        for (uint32_t nt = sd; nt < ed; nt++) {
            for (uint32_t k = 0; k < 16; k++) {
                cbgx.reserve_back(1);
                noc.async_read(ta, cbgx, tb, {.page_id = k}, {.offset_bytes = 0});
                cbgw.reserve_back(1);
                noc.async_read(twd, cbgw, tb, {.page_id = k * 64 + nt}, {.offset_bytes = 0});
                noc.async_read_barrier();
                cbgx.push_back(1);
                cbgw.push_back(1);
            }
        }
    }

    // ---- phase C (the 10 elw cores): sem2 >= 20 and sem3 >= 1, then obuf[fc+i] -> cb10
    //      and the sbuf[0] broadcast fill -> cb11 (fill2 pattern, one fill for the phase) ----
    if (nc) {
        volatile tt_l1_ptr uint32_t *so =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(2));
        noc_semaphore_wait_min(so, 20);
        volatile tt_l1_ptr uint32_t *ss =
            reinterpret_cast<volatile tt_l1_ptr uint32_t *>(get_semaphore(3));
        noc_semaphore_wait_min(ss, 1);
        for (uint32_t i = 0; i < nc; i++) {
            cbco.reserve_back(1);
            noc.async_read(to, cbco, tb, {.page_id = fc + i}, {.offset_bytes = 0});
            const bool first = (i == 0);
            if (first) {
                cbcs.reserve_back(1);
                noc.async_read(ts, cbcs, tb, {.page_id = 0}, {.offset_bytes = 0});
            }
            noc.async_read_barrier();
            if (first) {
                volatile tt_l1_ptr uint16_t *wptr =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t *>(cbcs.get_write_ptr());
                const uint16_t fe = wptr[0];
                const uint32_t packed = (static_cast<uint32_t>(fe) << 16) | static_cast<uint32_t>(fe);
                volatile tt_l1_ptr uint32_t *w32 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t *>(cbcs.get_write_ptr());
                for (uint32_t j = 0; j < tb / 4; j++) {   // 512 u32 writes for a 2048 B bf16 tile
                    w32[j] = packed;
                }
                cbcs.push_back(1);
            }
            cbco.push_back(1);
        }
    }
}