// shmm_split_mm_compute.cpp - b21 (9 Dec 2026): goal step 3, the CORE-SPLIT design.
// b20 root cause (read_llk.sh / read_llk2.sh, settled): the fp32-dest-acc mode is a
// COMPILE-TIME property. enable/disable_fp32_dest_acc() are two thin register setters
// (MATH llk_math_set_fp32_dest_acc + PACK llk_pack_set_fp32_dest_acc); they NEVER
// reconfigure the UNPACKER (llk_unpack_hw_configure<DST_ACCUM_MODE> stays at its startup
// value) and they do not replicate the other four mode-templated compute_kernel_hw_startup
// calls (math pack_sync_init / math hw_configure / pack hw_configure / pack dest_init).
// The tree contains ZERO callers of the toggles: b18/b20 were their first users and the
// "safe to call mid-kernel" doc is untested - b18 (race, fixed in b20) and b20 (drain
// points, still a=0/16, s0 wrong) are the evidence that a <True>-compiled kernel can never
// produce bit-exact bf16 eltwise (b19-L4: 463/512 at best) and a <False>-compiled kernel
// can never do fp32-acc matmul.
//
// b21 therefore SPLITS THE MODES ACROSS CORES (two compute kernels on one core are a
// TT_FATAL - Tensix has exactly 3 COMPUTE-class RISC-Vs, program.cpp add_kernel rejects
// same-class processor-set overlap):
//   - these 30 matmul cores (logical x8-10, y0-9) run gu + down in ONE <True> kernel
//     (ccf fp32_dest_acc_en=True, production CKC mode): bit-exact GEMVs, proven bodies.
//   - a mirrored 30 eltwise cores (x5-7, y0-9) run A+B+C in ONE <False> kernel
//     (shmm_split_elw_compute.cpp, probe11's bit-exact configuration).
// No toggles, no drain waits, no mode switching anywhere.
//
// This kernel: b20's gu body (kt=64) and down body (kt=16) VERBATIM minus the toggles and
// the drain-point pre-waits; the matmul_init before the down loop is KEPT (b20 form: if the
// state after the gu loop is already the init state it is a harmless no-op, if the pack /
// matmul cycle disturbed any unpacker register it restores it; NO copy_tile between init
// and matmul_tiles - the banned compute14z pattern). CBs: 0 = gu-x / down-a, 1 = gu-w /
// down-d, 2 = gu-out / down-out (the writer's cb2 FIFO separates the phases exactly as in
// b18-b20). Runtime args: [0] n_gu [1] n_d. No compile-time args.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/dataflow/circular_buffer.h"

using namespace ckernel;

constexpr uint32_t IN0 = 0;    // gu x tiles / down a tiles
constexpr uint32_t IN1 = 1;    // gu w tiles / down d tiles
constexpr uint32_t OUT = 2;    // gu out tiles / down out tiles

void kernel_main() {
    const uint32_t n_gu = get_arg_val<uint32_t>(0);
    const uint32_t n_d = get_arg_val<uint32_t>(1);
    CircularBuffer in0(IN0), in1(IN1), out(OUT);

    compute_kernel_hw_startup<SrcOrder::Reverse>(IN0, IN1, OUT);
    matmul_init(IN0, IN1);

    // ---- gu body (compute14 / b17 t2_gu verbatim, kt=64, CBs 0/1/2) ----
    for (uint32_t nt = 0; nt < n_gu; nt++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 64; k++) {
            in0.wait_front(1);
            in1.wait_front(1);
            matmul_tiles(IN0, IN1, 0, 0, 0);
            in0.pop_front(1);
            in1.pop_front(1);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(OUT);
        pack_tile(0, OUT);
        tile_regs_release();
        out.push_back(1);
    }

    // ---- down body (compute14 verbatim, kt=16, CBs 0/1/2 reused; the FIFO separates the
    //      phases: every gu-out page is popped by the writer before any down-out page is
    //      packed, because the down reader only starts after sem1 >= 16, which needs every
    //      gu write, which needs every gu-out page drained) ----
    matmul_init(IN0, IN1);
    for (uint32_t nt = 0; nt < n_d; nt++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 16; k++) {
            in0.wait_front(1);
            in1.wait_front(1);
            matmul_tiles(IN0, IN1, 0, 0, 0);
            in0.pop_front(1);
            in1.pop_front(1);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(OUT);
        pack_tile(0, OUT);
        tile_regs_release();
        out.push_back(1);
    }
}