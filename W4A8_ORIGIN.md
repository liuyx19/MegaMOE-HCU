# W4A8 source provenance

`kernel/tiles.hpp` and `kernel/w4a8_intrinsics.h` adapt the W4A8 HIPC
implementation developed by Hygon Information Technology Co., Ltd. for HCU.
The development record identifies [`edf1862`](https://github.com/HYGON-AI/deepgemm-das/commit/edf18625ad609e2be8f9b8a91076e422ec223204).
The corresponding W4A8 implementation is published in
[HYGON-AI/deepgemm-das at `3910d3a`](https://github.com/HYGON-AI/deepgemm-das/tree/3910d3a89dcde925639e9997cb930370f00d2066):

- [`csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_contiguous_hipc.cu`](https://github.com/HYGON-AI/deepgemm-das/blob/3910d3a89dcde925639e9997cb930370f00d2066/csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_contiguous_hipc.cu)
- [`csrc/include/hipc_w4a8/w4a8_intrinsics.h`](https://github.com/HYGON-AI/deepgemm-das/blob/3910d3a89dcde925639e9997cb930370f00d2066/csrc/include/hipc_w4a8/w4a8_intrinsics.h)
- [`csrc/include/hipc_w4a8/w4a8_nwave_bm128_bn512.h`](https://github.com/HYGON-AI/deepgemm-das/blob/3910d3a89dcde925639e9997cb930370f00d2066/csrc/include/hipc_w4a8/w4a8_nwave_bm128_bn512.h)
- [`csrc/include/moe_marlin/intrinsic.h`](https://github.com/HYGON-AI/deepgemm-das/blob/3910d3a89dcde925639e9997cb930370f00d2066/csrc/include/moe_marlin/intrinsic.h)

The public sources include the HIPC tile, packed-weight handling and the
direct-to-LDS helpers used by this adaptation. The historical and public
revisions differ in compiler intrinsics, synchronization, target guards and
accumulator scaling. This repository preserves the tested adaptation and
records its source and binary hashes in `test/selected-build.json`.

DeepGEMM copyright (c) 2025 DeepSeek. HCU adaptations, modifications and
original contributions by Hygon Information Technology Co., Ltd. See the
[upstream license](https://github.com/HYGON-AI/deepgemm-das/blob/3910d3a89dcde925639e9997cb930370f00d2066/LICENSE)
and the [included MIT notice](LICENSES/DeepGEMM-das-MIT.txt) for the adapted portions.
