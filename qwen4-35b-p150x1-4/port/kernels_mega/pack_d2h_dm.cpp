// 1-core L1-to-L1 raw-byte packer for Q4_DF2_PACK_D2H=1:
// Copies topk_ag (3584 B) + hproj_out rows 1..7 (3584 B, offset +512 B) on core (0,0)
// into 1 contiguous 7168 B L1 RM buffer [1, 1, 14, 256] uint16 for single PCIe D2H.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t tk_addr  = get_arg_val<uint32_t>(0);
    const uint32_t hp_addr  = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t tk_u32   = get_arg_val<uint32_t>(3); // 3584 / 4 = 896
    const uint32_t hp_off   = get_arg_val<uint32_t>(4); // 512 (skip row 0)
    const uint32_t hp_u32   = get_arg_val<uint32_t>(5); // 3584 / 4 = 896

    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_addr);
    const volatile tt_l1_ptr uint32_t* src_tk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tk_addr);
    const volatile tt_l1_ptr uint32_t* src_hp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(hp_addr + hp_off);

    for (uint32_t i = 0; i < tk_u32; ++i) dst[i] = src_tk[i];
    for (uint32_t i = 0; i < hp_u32; ++i) dst[tk_u32 + i] = src_hp[i];
}
