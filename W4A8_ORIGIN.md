# W4A8 source provenance

`kernel/tiles.hpp` and `kernel/w4a8_intrinsics.h` are adapted from
the HCU DeepGEMM source at commit `edf18625ad609e2be8f9b8a91076e422ec223204`.
The development record cites these upstream paths:

- `csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_contiguous_hipc.cu`
- `csrc/include/hipc_w4a8/w4a8_intrinsics.h`
- `csrc/include/hipc_w4a8/w4a8_nwave_bm128_bn512.h`
- `csrc/include/moe_marlin/intrinsic.h`

The original adaptation preserved the packed weight layout and W4A8 arithmetic.
The selected build's source and binary hashes are recorded in `test/selected-build.json`.
