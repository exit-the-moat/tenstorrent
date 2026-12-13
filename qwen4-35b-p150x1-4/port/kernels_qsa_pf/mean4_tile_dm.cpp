#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// mean4_tile_dm.cpp: Average every 4 consecutive rows of a TILE-layout bf16 tensor
//   in  [1, 1, S, D]   (S % 128 == 0, D % 32 == 0)
//   out [1, 1, S/4, D] (TILE bf16)
// Exact fp32 accumulation + round-to-nearest-even bf16 pack, zero RM conversion.
//
// Compile-time args:
//   0: Ct (D / 32)
//   1: TensorAccessorArgs(in)
//   next: TensorAccessorArgs(out)
// Runtime args per core:
//   0: in_addr
//   1: out_addr
//   2: t0 (first output tile linear index = ort * Ct + ct)
//   3: nt (number of output tiles assigned to this core)

FORCE_INLINE float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

FORCE_INLINE uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr auto in_a = TensorAccessorArgs<1>();
    constexpr auto out_a = TensorAccessorArgs<in_a.next_compile_time_args_offset()>();

    const uint32_t in_addr  = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0       = get_arg_val<uint32_t>(2);
    const uint32_t nt       = get_arg_val<uint32_t>(3);

    const auto in  = TensorAccessor(in_a, in_addr, 2048);
    const auto out = TensorAccessor(out_a, out_addr, 2048);

    // CB 0: 4 input tiles (8192 B), CB 1: 1 output tile (2048 B)
    const uint32_t in_base  = get_write_ptr(0);
    const uint32_t out_base = get_write_ptr(1);
    const volatile tt_l1_ptr uint16_t* in_u16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(in_base);
    volatile tt_l1_ptr uint16_t* out_u16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_base);

    for (uint32_t k = 0; k < nt; k++) {
        const uint32_t tid = t0 + k;
        const uint32_t ort = tid / Ct;
        const uint32_t ct  = tid - ort * Ct;
        const uint32_t irt0 = ort << 2;

        // Read 4 vertical input tiles at column ct
        for (uint32_t j = 0; j < 4; j++) {
            noc_async_read(in.get_noc_addr((irt0 + j) * Ct + ct), in_base + (j << 11), 2048);
        }
        noc_async_read_barrier();

        // Output tile has 32 rows; output row or_ averages rows (4*or_ .. 4*or_+3)
        // which lie in input tile j = or_ >> 3, local rows ir0 = (or_ & 7) << 2 .. +3.
        // Because ir0 is a multiple of 4, all 4 rows share the same 16-row face half fh = ir0 >> 4!
        for (uint32_t or_ = 0; or_ < 32; or_++) {
            const uint32_t j   = or_ >> 3;           // input tile 0..3
            const uint32_t ir0 = (or_ & 7u) << 2;    // 0, 4, 8, 12, 16, 20, 24, 28
            const uint32_t ifh = ir0 >> 4;           // 0 or 1
            const uint32_t ilr = ir0 & 15u;          // 0, 4, 8, or 12

            const uint32_t ofh = or_ >> 4;
            const uint32_t olr = or_ & 15u;

            for (uint32_t fc = 0; fc < 2; fc++) {
                const uint32_t in_face  = (j << 10) + ((ifh * 2 + fc) << 8) + (ilr << 4);
                const uint32_t out_face = ((ofh * 2 + fc) << 8) + (olr << 4);
                for (uint32_t lc = 0; lc < 16; lc++) {
                    const float s =
                        bf16_to_f32(in_u16[in_face + lc]) +
                        bf16_to_f32(in_u16[in_face + 16 + lc]) +
                        bf16_to_f32(in_u16[in_face + 32 + lc]) +
                        bf16_to_f32(in_u16[in_face + 48 + lc]);
                    out_u16[out_face + lc] = f32_to_bf16_rne(s * 0.25f);
                }
            }
        }

        noc_async_write(out_base, out.get_noc_addr(tid), 2048);
        noc_async_write_barrier();
    }
}
