// SPDX-License-Identifier: Apache-2.0
// ple_r8_fused_red_dm.cpp: R=8 stream reducer data movement (4 cores on (8,0)..(8,3), 1 per stream).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_r1 = 20;
constexpr uint32_t cb_r2 = 21;
constexpr uint32_t cb_ri1 = 0;
constexpr uint32_t cb_ro1 = 1;
constexpr uint32_t cb_ri2 = 2;
constexpr uint32_t cb_ro2 = 3;
constexpr uint32_t cb_ro  = 4;
constexpr uint32_t F32_PAGE = 4096;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    if constexpr (ROLE == 1) return;

    constexpr uint32_t INV_H      = get_compile_time_arg_val(1);
    constexpr uint32_t INV_SQRT_H = get_compile_time_arg_val(2);

    uint32_t wx[16], wy[16];
    for (uint32_t i = 0; i < 16; i++) {
        wx[i] = get_arg_val<uint32_t>(2 * i);
        wy[i] = get_arg_val<uint32_t>(2 * i + 1);
    }

    CircularBuffer cr1(cb_r1), cr2(cb_r2), cri1(cb_ri1), cro1(cb_ro1), cri2(cb_ri2), cro2(cb_ro2), cro(cb_ro);
    cr1.reserve_back(1);
    cr2.reserve_back(1);
    const uint32_t r1_base = cr1.get_write_ptr();
    const uint32_t r2_base = cr2.get_write_ptr();

    cro.reserve_back(1);
    const uint32_t pro = cro.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < F32_PAGE; z += 512) noc_async_read(zeros, pro + z, 512);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ro32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pro);
    for (uint32_t r = 0; r < 16; r++) {
        ro32[r * 16 + 0] = INV_H;
        ro32[r * 16 + 1] = INV_SQRT_H;
    }
    asm volatile("" ::: "memory");
    cro.push_back(1);

    // Stage 1: wait 16 workers x 128 B = 2048 B in r1_base; write rows 0..7 cols 0..15 into ri1 tiles 0..2
    cri1.reserve_back(3);
    const uint32_t pi1 = cri1.get_write_ptr();
    for (uint32_t z = 0; z < 3 * F32_PAGE; z += 512) noc_async_read(zeros, pi1 + z, 512);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    noc_semaphore_wait(sem0, 16);
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* in1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(r1_base);
    volatile tt_l1_ptr uint32_t* t0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pi1 + 0 * F32_PAGE);
    volatile tt_l1_ptr uint32_t* t1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pi1 + 1 * F32_PAGE);
    volatile tt_l1_ptr uint32_t* t2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pi1 + 2 * F32_PAGE);
    for (uint32_t c = 0; c < 16; c++) {
        for (uint32_t r = 0; r < 8; r++) {
            t0[r * 16u + c] = in1[c * 32u + r * 4u + 0u];
            t1[r * 16u + c] = in1[c * 32u + r * 4u + 1u];
            t2[r * 16u + c] = in1[c * 32u + r * 4u + 2u];
        }
    }
    asm volatile("" ::: "memory");
    cri1.push_back(3);

    cro1.wait_front(1);
    const uint32_t po1 = cro1.get_read_ptr();
    for (uint32_t i = 0; i < 16; i++) {
        noc_async_write(po1, get_noc_addr(wx[i], wy[i], r1_base), 256u);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 16; i++) {
        noc_semaphore_inc(get_noc_addr(wx[i], wy[i], get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    cro1.pop_front(1);

    // Stage 2: wait 16 workers x 32 B = 512 B in r2_base -> fill ri2 rows 0..7 cols 0..15
    cri2.reserve_back(1);
    const uint32_t pi2 = cri2.get_write_ptr();
    for (uint32_t z = 0; z < F32_PAGE; z += 512) noc_async_read(zeros, pi2 + z, 512);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    noc_semaphore_wait(sem2, 16);
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* in2 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(r2_base);
    volatile tt_l1_ptr uint32_t* td = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pi2);
    for (uint32_t c = 0; c < 16; c++) {
        for (uint32_t r = 0; r < 8; r++) {
            td[r * 16u + c] = in2[c * 8u + r];
        }
    }
    asm volatile("" ::: "memory");
    cri2.push_back(1);

    cro2.wait_front(1);
    const uint32_t po2 = cro2.get_read_ptr();
    for (uint32_t i = 0; i < 16; i++) {
        noc_async_write(po2, get_noc_addr(wx[i], wy[i], r2_base), 256u);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 16; i++) {
        noc_semaphore_inc(get_noc_addr(wx[i], wy[i], get_semaphore(3)), 1);
    }
    noc_async_atomic_barrier();
    cro2.pop_front(1);
}
