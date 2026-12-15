# Changelog

## 1.7.0 - 2026-12-15

- **Zero-LDS pre-quantized plain-token experts (`IK2_TOK_PREQ=1`):** Hoisted int8 activation quantization out of the `72 x S` expert blocks into a single tiny `i8_quant_tok_rows_kernel` / `i8_quant_rows_kernel` launch into L1-cached global memory, removing ~14 KB LDS/block and 2 `__syncthreads()` per block. Plain decode (`p0`, RX 7900 XT): **112.3 -> 118.6 tok/s** (0.02 tok/s spread, 100% bit-for-bit identical MD5).
- **Fused verify-window `moe_combine_conv_block_kernel` (`IK2_FUSE_MC_BLK=1`):** Fused `moe_combine_f32` + MLP `conv_block` across all 48 verify-window layer passes, eliminating 48 kernel launches and 3.54 MB of `W.tmp` VRAM round-trips per verify window. DFlash2 codegen (`p_code`, RX 7900 XT): **164.2 -> 176.1 tok/s** peak (`168.4-176.1 tok/s`, 100% bit-for-bit identical MD5).
- **Multi-token `loop_gates` (`IK2_GATE_MULTI=1`, 72-block `loop_gate_apply_multi_kernel`):** Reads BF16 `D`, `F`, `G` loop-gate weights once across all `T <= 8` verify-window tokens instead of up to 8x redundantly, with 100% bit-exact parity.

## 1.6.0 - 2026-12-14

- **100%-SIMD-utilization sub-warp experts (`gi8q` verify window + plain-token `row_dot_i8`):** Replaced 32-lane-per-row reductions (which wasted 25-44% of lanes on the tail iteration for `C=2304 -> 72` sub-blocks and `F=1152 -> 36` sub-blocks) with **8 lanes/row (4 rows/warp, 9 exact iterations, 3 XOR shuffles)** for gate+up and **4 lanes/row (8 rows/warp, 9 exact iterations, 2 XOR shuffles)** for down, chunked `NC=4` with `__launch_bounds__`. Plain decode (`p0`, no drafter): RX 7900 XT **102.76 -> 112.70 tok/s (+9.7%)**, Radeon 8060S **44.98 -> 48.88 tok/s (+8.7%)**, identical token prefix. Toggleable via `IK2_TOK_SUBWARP=0`.
- **DFlash2 kernel fusion + HIP Graph capture (`IK2_DF_GRAPH=1`):** Fused `df_init_h_kernel`, `df_gemv_qkv_kernel`, `df_gemv_gu_silu_kernel`, and `df_conv_add_kernel`, and captured the full 5-layer drafter + LM head + top-k + greedy walk + D2H copy into pre-recorded HIP Graphs (`nk <= 256` single-block and `nk > 256` fixed `S=16` split attention), eliminating ~45 un-graphed Windows WDDM launches per verify window.
- **Type-specialized `mv_blocks_multi_t_kernel<TYPE, MT>` + dword/`uint2` `Q6_K` `row_dot_multi`:** Eliminated the runtime quant-type switch inside the multi-row LM-head kernel and upgraded `Q6_K` loads to 32-bit dwords + 64-bit `uint2` (`__half2`) / 128-bit `float4` activations.
- **Full block width + confidence policy (`IK2_DRAFT_WIDTH=8`, `IK2_DRAFT_POLICY=1`):** Wired into `run.ps1` and `serve.ps1` when `-Draft` is passed. GSQ-RCO + DFlash2: RX 7900 XT **171.10 tok/s** (`p_code`, 85.6% of 200 tok/s plain BW ceiling) and **153.83 tok/s** (`p0`, 255/255 bit-for-bit identical); Radeon 8060S **79.64-86.46 tok/s** (`p_code`, 128-139% of 62.3 tok/s plain ceiling) and **70.11-73.08 tok/s** (`p0`).

## 1.5.2 - 2026-12-02

- The output head's row dot (Q6_K, 201K rows) keeps three 256-value blocks' loads in flight (the block loop unrolled
  by 3; the sums in the same order, so the same tokens). RX 7900 XT, greedy, 256 tokens: UD 112.7 -> 113.2 tok/s and
  GSQ-RCO 100.4 -> 101.3 (medians of alternating runs); with the DFlash2 drafter, code 135.9 / 122.3 -> 140.0 / 135.6
  and prose 128.7 / 126.4 -> 130.8 / 129.4 (two runs each). Radeon 8060S: unchanged within run-to-run noise.
- New opt-in timing switches for developers (`IK2_ATTN_SPLITS`, `IK2_PIPE_ROUTE`); defaults unchanged.

## 1.5.1 - 2026-12-01

- UD-IQ4_XS: the experts of layers 20-23 (Q5_K / Q4_K gate and up, Q5_0 down) read their weights in 16-byte loads that
  do not wait on each other: a lane takes a 64-value pair of sub-blocks of a Q5_K / Q4_K row, and a Q5_0 block comes in
  as aligned dwords instead of two-byte loads. Those three layer visits: ~0.36 -> ~0.29 ms each on an RX 7900 XT.
  Decode (greedy, 256 tokens, 3 alternating rounds, medians): RX 7900 XT 110.1 -> 112.3 tok/s (prose) and 109.9 ->
  111.8 (code); Radeon 8060S 48.0 -> 49.0. The same tokens on every prompt; the llama.cpp reference check unchanged.
  `IK2_KPAIR=0` restores 1.5.0's kernels. The GSQ-RCO file has no such experts and is unchanged.

## 1.5.0 - 2026-11-30

- Speculative decoding with the DFlash2 drafter (`--draft <folder>`, `-Draft` in `run.ps1` / `serve.ps1`): the drafter's
  block of up to 7 tokens is checked by the model in one pass and only the model's own greedy tokens are kept. On the
  GSQ-RCO file: RX 7900 XT code ~100 -> 114-127 tok/s, prose ~102 -> 123-127; Radeon 8060S code ~43 -> 60-62, prose
  ~44 -> 56-57; edits about even (7900 XT) to +8-14% (8060S). The drafted output equals plain greedy decoding in every
  measured run. With the UD file drafting is about break-even.
- The check of a drafted window is exact and cheaper: each expert's weights are decoded once for all the window's
  tokens (int8 dots), its inputs quantized once a layer, the dense projections read once for all rows, attention a row
  at a time through the single-token kernels; ~36 -> ~20 ms a window on the RX 7900 XT.
- Drafting adapts: the window is cut at the first draft the drafter is less than 80% sure of (`IK2_DRAFT_CONF`), and the
  drafter's attention over its context is split over the keys.
- GSQ-RCO: the expert kernels use int8 dots by default (the window's checks use the same sums); plain decode within
  0.6% of 1.4.0, agreement with the llama.cpp reference unchanged within near ties. `IK2_TOK_I8=0` restores 1.4.0's
  float path. The UD file gives the same tokens and speed as 1.4.0.

## 1.4.0 - 2026-11-27

- ISTA-DASLab's `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` runs as well as Unsloth's UD-IQ4_XS file: its `inkling2_loop`
  metadata (the loop's layers and count, the sliding pattern per physical layer), its loop-gate and message-query tensor
  names, BF16 matrices, and the i-quant expert formats IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S with IQ4_NL or Q2_0
  down, on the single-token path and in the prompt's matrix-core expert tiles. The grids come from ggml's
  `ggml-common.h` (`third_party/ggml`, MIT).
- GSQ-RCO decode: the dense attention weights (Q4_K, Q5_K, Q6_K, BF16) are converted to Q8_0 at load (`IK2_REQ8`, on
  by default for this file), and the expert kernels have compiled versions for IQ3_XXS and IQ4_NL (`IK2_TOKTY`). RX 7900
  XT 65 -> 103 tok/s with a short prompt, Radeon 8060S 34 -> 43. The conversion changes the output slightly, with the
  same agreement with the llama.cpp reference within near ties; `IK2_REQ8=0` keeps the file's weights (77 tok/s on the
  RX 7900 XT). `scripts/reference-gsq.json` is the reference for that file.
- The UD-IQ4_XS file gives the same tokens and speed as 1.3.0.
- Tested on an RX 7800 XT 16 GB (`gfx1101`) with the GSQ file: 83 tok/s decode, 2,508 tok/s prompt at 4K. The UD
  file does not fit there with every expert in VRAM.

## 1.3.0 - 2026-11-26

- The looped layers' message gates compute their two down products and their mix in one kernel, reading the layer's
  input and message once instead of twice (`IK2_GATE_FUSE=16`, on in the scripts). Prompt reading, against 1.2.0 in the
  same alternating runs: RX 7900 XT 3,444 -> 3,556 tok/s at 4K tokens (+3.3%), 3,287 -> 3,348 at 32K (+1.9%); Radeon 8060S
  1,564 -> 1,672 at 4K (+6.9%), 1,268 -> 1,295 at 32K (+2.1%). Decode is unchanged. The sums run in another order, so
  some generated tokens differ from 1.2.0; the agreement with the llama.cpp reference is the same (188/188 and 192/192
  short, 93/94 and 95/96 long, on both GPUs). `-NoGateFuse` in `run.ps1` and `serve.ps1` gives 1.2.0's exact output.
- `IK2_GATE_DOWN=1`: only the two down products in one kernel (the mix stays separate), an intermediate step kept as an
  option.

## 1.2.0 - 2026-11-26

- Radeon 8060S: the prompt attention computes its relative-position bias itself instead of reading a precomputed table.
  Prompt reading 1,426 -> 1,621 tok/s at 4K tokens, 1,236 -> 1,368 at 32K. Same tokens as before. The RX 7900 XT keeps the
  table (faster there). `IK2_FLASH_INL1=0` / `1` forces either.

## 1.1.0 - 2026-11-26

- FP8 KV cache: single-token attention runs on the matrix cores (WMMA), as with the FP16 cache. Decode with `-Fp8Kv` on an
  RX 7900 XT: 94 -> 103 tok/s after 4K tokens, 90 -> 96 after 32K, 75 -> 81 after 95K. Radeon 8060S: 42 -> 44 and 38 -> 39.
  `IK2_ATTN_WMMA8=0` selects the earlier kernel. The FP16 cache is unchanged.

## 1.0.0 - 2026-11-26

First release.

- `maya-ik2` for HIP on Windows, built for `gfx1100`, `gfx1101` and `gfx1151`, with the weight formats of
  `Inkling-2-Mini-UD-IQ4_XS.gguf`.
- Matrix-core (WMMA) kernels for the prompt path: grouped experts, dense products, attention, loop gates.
- Single-token path with batched loads in its small kernels, matrix-core decode attention, and gate/up and down experts
  in one dispatch.
- Warm-up at load, a 4,096-token prompt chunk in the scripts, and an optional lane-per-query prompt attention
  (`IK2_FLASH2=4`).
- `build.ps1`, `run.ps1`, `serve.ps1`, the correctness gate and the benchmark script.

RX 7900 XT: 109 tok/s decode, 3,800 tok/s prompt at 4K tokens. Radeon 8060S: 47 tok/s decode, 1,485 tok/s prompt at 4K
tokens. Details in BENCHMARKS.md.
