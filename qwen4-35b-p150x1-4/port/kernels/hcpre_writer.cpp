// flash2 (Flash-Next, fused HC mix): writer of the pre step on core (stream j, chunk c). Gathers the stream's partial
// row sums: rows 0-15 (faces 0 / 1, 2048 bytes of the fp32 tile) of every core's T tile go to slot c of cb_g on each
// of the NCH cores of the stream (faces 2 / 3 of every slot are zeroed locally; nobody else writes them), then a
// semaphore increment there. Then writes this core's PER output tiles to the flat hn [1, 1, M, 4H] (page j*NT + c*PER + i:
// for M <= 32 the [1, 4, M, H] -> [1, 1, M, 4H] permute is only this page numbering).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 7, cb_out = 16, cb_t = 27;
constexpr uint32_t SEM = 0;

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NCH = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr auto o_a = TensorAccessorArgs<3>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t j = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    constexpr uint32_t tb = 2048, tf = 4096;
    const auto o = TensorAccessor(o_a, o_addr, tb);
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
    noc_async_write_barrier();
    co.pop_front(PER);
    noc_async_atomic_barrier();
}
