// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdn_turbo_scan_compute2.cpp: Pure ultra-fast GDN scan_step compute (all fp32, 4 tiles/DST, ZERO reconfigs!).
// Outputs o [32, 128] to cb_out (fp32 or bf16) and final_state [128, 128] to cb_final (fp32).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#ifdef GDN_TURBO_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define TURBO_ZONE(name) DeviceZoneScopedN(name)
#else
#define TURBO_ZONE(name)
#endif

constexpr uint32_t cb_Tinv = 13, cb_vbeta = 14, cb_nkd = 18, cb_qdecay = 19;
constexpr uint32_t cb_intra = 20, cb_dl = 22, cb_kdec_t = 24;
constexpr uint32_t cb_S = 0, cb_s2 = 1, cb_s3 = 2, cb_eye = 3;
constexpr uint32_t cb_ointer = 4, cb_vnew = 5;
constexpr uint32_t cb_out = 16, cb_final = 17, cb_done = 25;

void kernel_main() {
    constexpr uint32_t KT     = get_compile_time_arg_val(0); // 4
    constexpr uint32_t VT     = get_compile_time_arg_val(1); // 4
    constexpr uint32_t O_BF16 = get_compile_time_arg_val(2); // 0=fp32, 1=bf16
    const uint32_t NC         = get_arg_val<uint32_t>(0);

    constexpr uint32_t KV = KT * VT; // 16

    compute_kernel_hw_startup(cb_nkd, cb_vbeta, cb_ointer);
    CircularBuffer ceye(cb_eye), cdone(cb_done);
    CircularBuffer cvb(cb_vbeta), ctinv(cb_Tinv), cnkd(cb_nkd), cintra(cb_intra);
    CircularBuffer cqd(cb_qdecay), ckdt(cb_kdec_t), cdl(cb_dl);
    CircularBuffer cointer(cb_ointer), cvnew(cb_vnew), cout(cb_out);

    ceye.wait_front(1);
    matmul_init(cb_nkd, cb_S, 0);

    for (uint32_t c = 0; c < NC; c++) {
        const uint32_t cur_S = (c == 0) ? cb_S : ((c & 1u) ? cb_s2 : cb_s3);
        const uint32_t nxt_S = (c & 1u) ? cb_s3 : cb_s2;
        const uint32_t dst_S = (c == NC - 1) ? cb_final : nxt_S;

        // 1a) ointer = nkd @ cur_S + I @ v_beta
        {
            TURBO_ZONE("ts_diff");
            cnkd.wait_front(KT);
            cvb.wait_front(VT);
            CircularBuffer(cur_S).wait_front(KV);
            cointer.reserve_back(VT);
            tile_regs_acquire();
            for (uint32_t j = 0; j < VT; j++) {
                for (uint32_t ki = 0; ki < KT; ki++) {
                    matmul_tiles(cb_nkd, cur_S, ki, ki * VT + j, j);
                }
                matmul_tiles(cb_eye, cb_vbeta, 0, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < VT; j++) pack_tile(j, cb_ointer, j);
            tile_regs_release();
            cointer.push_back(VT);
            cnkd.pop_front(KT);
            cvb.pop_front(VT);
        }

        // 1b) v_new = T_inv @ ointer
        {
            TURBO_ZONE("ts_vnew");
            cointer.wait_front(VT);
            ctinv.wait_front(1);
            cvnew.reserve_back(VT);
            tile_regs_acquire();
            for (uint32_t j = 0; j < VT; j++) {
                matmul_tiles(cb_Tinv, cb_ointer, 0, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < VT; j++) pack_tile(j, cb_vnew, j);
            tile_regs_release();
            cvnew.push_back(VT);
            ctinv.pop_front(1);
            cointer.pop_front(VT);
        }

        // 1c) o = q_decay @ cur_S + intra @ v_new -> cb_out
        {
            TURBO_ZONE("ts_o");
            cvnew.wait_front(VT);
            cqd.wait_front(KT);
            cintra.wait_front(1);
            cout.reserve_back(VT);
            if constexpr (O_BF16) {
                pack_reconfig_data_format(cb_out);
            }
            tile_regs_acquire();
            for (uint32_t j = 0; j < VT; j++) {
                for (uint32_t ki = 0; ki < KT; ki++) {
                    matmul_tiles(cb_qdecay, cur_S, ki, ki * VT + j, j);
                }
                matmul_tiles(cb_intra, cb_vnew, 0, j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < VT; j++) pack_tile(j, cb_out, j);
            tile_regs_release();
            cout.push_back(VT);
            cqd.pop_front(KT);
            cintra.pop_front(1);
            if constexpr (O_BF16) {
                pack_reconfig_data_format(cb_ointer); // restore fp32 packer
            }
        }

        // 1d) S_new = (dl*I) @ cur_S + k_dec_t @ v_new -> dst_S
        {
            TURBO_ZONE("ts_snew");
            ckdt.wait_front(KT);
            cdl.wait_front(1);
            CircularBuffer(dst_S).reserve_back(KV);
            for (uint32_t mi = 0; mi < KT; mi++) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < VT; j++) {
                    matmul_tiles(cb_dl, cur_S, 0, mi * VT + j, j);
                }
                for (uint32_t j = 0; j < VT; j++) {
                    matmul_tiles(cb_kdec_t, cb_vnew, mi, j, j);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < VT; j++) pack_tile(j, dst_S, mi * VT + j);
                tile_regs_release();
            }
            CircularBuffer(dst_S).push_back(KV);
            ckdt.pop_front(KT);
            cdl.pop_front(1);
            cvnew.pop_front(VT);
            CircularBuffer(cur_S).pop_front(KV);
        }

        cdone.reserve_back(1);
        cdone.push_back(1);
    }

    ceye.pop_front(1);
}
