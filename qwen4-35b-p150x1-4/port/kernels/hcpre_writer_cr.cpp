// pb17c variant of hcpre_writer.cpp (copied from tt-kernels qwen4/hck2 hcpre; library source untouched).
// Chunk-row variant (Q4_HCK2): besides the flat hn [1,1,M,4H] (kept for hcpost, mm_i and the other consumers), the
// writer also stores row 0 of every output tile in the chunk-row layout hnc [1,1,32,1024]: flat tile p = s*32 + Tc
// (s = chunk 0..7, Tc = 0..31) goes to tile Tc, row s. Row 0 of a bf16 tile is 32 B in face 0 (cols 0-15, offset 0)
// and 32 B in face 1 (cols 16-31, offset 512 B); row s < 16 sits at offset s*32 inside each face.
// Only the writes change: the gather / semaphore / flat write are those of hcpre_writer.cpp.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 7, cb_out = 16, cb_t = 27;
constexpr uint32_t SEM = 0;
constexpr uint32_t TPR = 32;  // tiles per chunk row (1024 / 32)

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NCH = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr auto o_a = TensorAccessorArgs<3>();
    constexpr auto c_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t j = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t hc_addr = get_arg_val<uint32_t>(3 + 2 * NCH);
    constexpr uint32_t tb = 2048, tf = 4096;
    const auto o = TensorAccessor(o_a, o_addr, tb);
    const auto hc = TensorAccessor(c_a, hc_addr, tb);
    CircularBuffer co(cb_out), cg(cb_g), ct(cb_t);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
    cg.reserve_back(NCH);
    const uint32_t g0 = cg.get_write_ptr();
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t k = 0; k < NCH; k++) {
            for (uint32_t q = 2048; q < 4096; q += 512) {
                noc_async_read(zeros, g0 + k * tf + q, 512);
            }
        }
    }
    ct.wait_front(1);
    const uint32_t t0 = ct.get_read_ptr();
    for (uint32_t k = 0; k < NCH; k++) {
        const uint32_t nx = get_arg_val<uint32_t>(3 + 2 * k), ny = get_arg_val<uint32_t>(4 + 2 * k);
        noc_async_write(t0, get_noc_addr(nx, ny, g0 + c * tf), 2048);
    }
    noc_async_write_barrier();
    for (uint32_t k = 0; k < NCH; k++) {
        const uint32_t nx = get_arg_val<uint32_t>(3 + 2 * k), ny = get_arg_val<uint32_t>(4 + 2 * k);
        noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM)), 1);
    }
    ct.pop_front(1);
    noc_async_read_barrier();  // the zero fill
    noc_semaphore_wait(sem, NCH);
    noc_semaphore_set(sem, 0);
    cg.push_back(NCH);
    co.wait_front(PER);
    const uint32_t po = co.get_read_ptr();
    const uint32_t p0 = j * NT + c * PER;
    for (uint32_t i = 0; i < PER; i++) {
        noc_async_write(po + i * tb, o.get_noc_addr(p0 + i, 0), tb);
    }
    // chunk-row copy: row 0 of flat tile p -> row s = p / TPR of tile p % TPR (faces 0 and 1, 32 B each)
    for (uint32_t i = 0; i < PER; i++) {
        const uint32_t p = p0 + i;
        const uint32_t s = p / TPR, tc = p % TPR;
        noc_async_write(po + i * tb, hc.get_noc_addr(tc, s * 32), 32);
        noc_async_write(po + i * tb + 512, hc.get_noc_addr(tc, 512 + s * 32), 32);
    }
    noc_async_write_barrier();
    co.pop_front(PER);
    noc_async_atomic_barrier();
}
