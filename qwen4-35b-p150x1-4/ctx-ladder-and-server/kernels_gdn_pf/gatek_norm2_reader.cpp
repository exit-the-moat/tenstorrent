// gatek_norm2_reader.cpp: 110-core RMSNorm + sigmoid(z) gate + head-concat reader supporting o (fp32/bf16) and z (bf16/bf8_b).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_ones = 3;

void kernel_main() {
    constexpr uint32_t NV   = get_compile_time_arg_val(0); // 32
    constexpr uint32_t DT   = get_compile_time_arg_val(1); // 4
    constexpr uint32_t NQ   = get_compile_time_arg_val(2); // qkvzab col tiles
    constexpr uint32_t ZOFF = get_compile_time_arg_val(3); // first z col tile
    constexpr uint32_t TBO  = get_compile_time_arg_val(4); // 4096 (fp32) or 2048 (bf16)
    constexpr uint32_t TBZ  = get_compile_time_arg_val(5); // 2048 (bf16) or 1088 (bf8_b)
    constexpr auto o_a = TensorAccessorArgs<6>();
    constexpr auto z_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<z_a.next_compile_time_args_offset()>();

    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t z_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t u0     = get_arg_val<uint32_t>(0);
    const uint32_t u1     = get_arg_val<uint32_t>(1);
    const uint32_t NR     = get_arg_val<uint32_t>(2);

    constexpr uint32_t TB = 2048;
    const auto oo = TensorAccessor(o_a, o_addr, TBO);
    const auto zz = TensorAccessor(z_a, z_addr, TBZ);
    const auto ww = TensorAccessor(w_a, w_addr, TB);

    CircularBuffer co(cb_o), cz(cb_z), cw(cb_w), c1(cb_ones);

    c1.reserve_back(1);
    uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
    for (uint32_t i = 0; i < 512; i++) o32[i] = 0x3f803f80u;
    c1.push_back(1);

    cw.reserve_back(DT);
    const uint32_t wp = cw.get_write_ptr();
    for (uint32_t d = 0; d < DT; d++) {
        noc_async_read(ww.get_noc_addr(d), wp + d * TB, TB);
    }
    noc_async_read_barrier();
    cw.push_back(DT);

    const uint32_t head_stride = NR * DT;
    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u / NV;
        const uint32_t h = u - r * NV;
        const uint32_t o_base = h * head_stride + r * DT;
        const uint32_t z_base = r * NQ + ZOFF + h * DT;

        co.reserve_back(DT);
        cz.reserve_back(DT);
        const uint32_t po = co.get_write_ptr();
        const uint32_t pz = cz.get_write_ptr();
        for (uint32_t d = 0; d < DT; d++) {
            noc_async_read(oo.get_noc_addr(o_base + d), po + d * TBO, TBO);
            noc_async_read(zz.get_noc_addr(z_base + d), pz + d * TBZ, TBZ);
        }
        noc_async_read_barrier();
        co.push_back(DT);
        cz.push_back(DT);
    }
}
