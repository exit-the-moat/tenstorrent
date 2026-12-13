// shmm_split_writer.cpp - b22 (9 Dec 2026): goal step 3 / D3, CHAIN-30 merge WRITER.
// k16's shmm_chain_writer.cpp layout (30 target pairs = 60 coords at RT 9..68, addr args
// 69..73) + the b21 n_gu/n_d guards. The chain-30 layout: 20 matmul cores x8-9 + 10
// eltwise cores x10 (the step-1 free region beside the routed MM's 80 cores x0-7).
// Posting cores inc ALL 30 targets, so each per-core counter equals the number of POSTING
// cores = the reader's wait_min thresholds (sem0 = 20 mm gu writers, sem1 = the 10 A-active
// elw cores, sem2 = 20 mm down writers, sem3 = the single B core). Non-waiting cores just
// hold the counter (Design S idiom). The semaphore ids STAY 0-3: ids are per-CORE slots
// (validate_semaphore_id checks duplicates per core; NUM_SEMAPHORES = 16 caps ids at 15);
// the captured A PD's 0-14 live on x0-7 only (V4 merge_smoke precedent).
// The sem0/sem2 post loops stay GUARDED by n_gu / n_d: the elw cores run with n_gu = n_d = 0
// and their post loops would otherwise fire immediately, inflating the counters before any
// mm writer finished (the b21 lesson).
// Everything else is verbatim: phase order gu -> sem0, A -> sem1, B -> sem3, down -> sem2,
// C (no post); the cb2 FIFO reuse; per-tile write/barrier/pop.
// CBs: 2 = gu-out / down-out (reused), 7 = A-out, 9 = B-out, 12 = C-out.
// Compile args: [0..3] = CB ids 2,7,9,12, then TensorAccessorArgs of ybuf, abuf, sbuf,
//   obuf, outbuf (5 accessors).
// Runtime args: [0] n_gu [1] f_gu [2] n_a [3] f_a [4] n_b [5] n_d [6] f_d [7] n_c [8] f_c
//   [9..68] 60 NOC coords (30 pairs nx,ny: the 20 mm cores then the 10 elw cores)
//   [69] addr_y [70] addr_a [71] addr_s [72] addr_o [73] addr_out
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t cb_gu = get_compile_time_arg_val(0);   // 2 (gu-out and down-out)
    constexpr uint32_t cb_a = get_compile_time_arg_val(1);    // 7
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);    // 9
    constexpr uint32_t cb_c = get_compile_time_arg_val(3);    // 12
    constexpr auto ay = TensorAccessorArgs<4>();
    constexpr auto aa = TensorAccessorArgs<ay.next_compile_time_args_offset()>();
    constexpr auto as = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    constexpr auto ao = TensorAccessorArgs<as.next_compile_time_args_offset()>();
    constexpr auto aout = TensorAccessorArgs<ao.next_compile_time_args_offset()>();

    const uint32_t n_gu = get_arg_val<uint32_t>(0);
    const uint32_t f_gu = get_arg_val<uint32_t>(1);
    const uint32_t n_a = get_arg_val<uint32_t>(2);
    const uint32_t f_a = get_arg_val<uint32_t>(3);
    const uint32_t n_b = get_arg_val<uint32_t>(4);
    const uint32_t n_d = get_arg_val<uint32_t>(5);
    const uint32_t f_d = get_arg_val<uint32_t>(6);
    const uint32_t n_c = get_arg_val<uint32_t>(7);
    const uint32_t f_c = get_arg_val<uint32_t>(8);
    const uint32_t addr_y = get_arg_val<uint32_t>(69);
    const uint32_t addr_a = get_arg_val<uint32_t>(70);
    const uint32_t addr_s = get_arg_val<uint32_t>(71);
    const uint32_t addr_o = get_arg_val<uint32_t>(72);
    const uint32_t addr_out = get_arg_val<uint32_t>(73);

    const uint32_t tb = get_tile_size(cb_gu);
    const auto ty = TensorAccessor(ay, addr_y, tb);
    const auto ta = TensorAccessor(aa, addr_a, tb);
    const auto ts = TensorAccessor(as, addr_s, tb);
    const auto to = TensorAccessor(ao, addr_o, tb);
    const auto tout = TensorAccessor(aout, addr_out, tb);
    Noc noc;
    CircularBuffer cgu(cb_gu), ca(cb_a), cb(cb_b), cc(cb_c);

    uint32_t coords[60];
    for (uint32_t j = 0; j < 60; j++) { coords[j] = get_arg_val<uint32_t>(9 + j); }

    // ---- gu writes -> ybuf pages f_gu.. ----
    for (uint32_t i = 0; i < n_gu; i++) {
        cgu.wait_front(1);
        noc.async_write(use<CircularBuffer::AddrSelector::READ_PTR>(cgu), ty, tb,
                        {.offset_bytes = 0}, {.page_id = f_gu + i});
        noc.async_write_barrier();
        cgu.pop_front(1);
    }
    if (n_gu) {
        for (uint32_t j = 0; j < 30; j++) {   // sem0 (GU done) to every chain core
            noc_semaphore_inc(get_noc_addr(coords[2 * j], coords[2 * j + 1], get_semaphore(0)), 1);
        }
    }

    // ---- A writes -> abuf pages f_a.. ----
    if (n_a) {
        for (uint32_t i = 0; i < n_a; i++) {
            ca.wait_front(1);
            noc.async_write(use<CircularBuffer::AddrSelector::READ_PTR>(ca), ta, tb,
                            {.offset_bytes = 0}, {.page_id = f_a + i});
            noc.async_write_barrier();
            ca.pop_front(1);
        }
        for (uint32_t j = 0; j < 30; j++) {   // sem1 (A done)
            noc_semaphore_inc(get_noc_addr(coords[2 * j], coords[2 * j + 1], get_semaphore(1)), 1);
        }
    }

    // ---- B writes -> sbuf page 0 ----
    if (n_b) {
        cb.wait_front(1);
        noc.async_write(use<CircularBuffer::AddrSelector::READ_PTR>(cb), ts, tb,
                        {.offset_bytes = 0}, {.page_id = 0});
        noc.async_write_barrier();
        cb.pop_front(1);
        for (uint32_t j = 0; j < 30; j++) {   // sem3 (S done)
            noc_semaphore_inc(get_noc_addr(coords[2 * j], coords[2 * j + 1], get_semaphore(3)), 1);
        }
    }

    // ---- down writes -> obuf pages f_d.. (cb2 FIFO: after every gu-out page) ----
    for (uint32_t i = 0; i < n_d; i++) {
        cgu.wait_front(1);
        noc.async_write(use<CircularBuffer::AddrSelector::READ_PTR>(cgu), to, tb,
                        {.offset_bytes = 0}, {.page_id = f_d + i});
        noc.async_write_barrier();
        cgu.pop_front(1);
    }
    if (n_d) {
        for (uint32_t j = 0; j < 30; j++) {   // sem2 (O done)
            noc_semaphore_inc(get_noc_addr(coords[2 * j], coords[2 * j + 1], get_semaphore(2)), 1);
        }
    }

    // ---- C writes -> outbuf pages f_c.. (no post: end of chain) ----
    for (uint32_t i = 0; i < n_c; i++) {
        cc.wait_front(1);
        noc.async_write(use<CircularBuffer::AddrSelector::READ_PTR>(cc), tout, tb,
                        {.offset_bytes = 0}, {.page_id = f_c + i});
        noc.async_write_barrier();
        cc.pop_front(1);
    }
}