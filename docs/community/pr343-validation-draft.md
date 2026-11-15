Thanks for the PR. We validated it on Linux with an RTX 4090 (24 GB, sm_89) as a second expert-tier peer. The branch head moved during our testing, so by revision: the community-preset A/B below was run at 41f38c20 (unconditional Ada build); the rebuild, boot check, greedy parity check and the --resident-budget-gib probe were run at the current head bb1867a4 with -DPEER_ADA=ON.

Setup: 2x RTX 5090 (550 W each, main + tier, PCIe 4.0 x8, P2P between the 5090 pair via patched open-driver build) + RTX 4090 (450 W) as peer on a chipset Gen3 x4 slot; Ryzen 9 5950X, 61 GiB DDR4; pack Qwen3.8-FN-UD-IQ4_XS, kv int8.

The 4090 joins as expected:

    gpus: RTX 5090 (nvidia-smi 1) main, RTX 5090 (nvidia-smi 2) expert tier, RTX 4090 (nvidia-smi 0) expert tier
    multi-gpu: 3 cards unlike; ms per window: expert tier 5.6, layer split 8.8, tensor parallel 7.5 (not built); picked expert tier
    peer access: 2 of 2 ordered pairs enabled   [the 5090 pair; the chipset-attached 4090 cannot take part in that]

Correctness check (bb1867a4): with adaptive swaps off (--adapt-swaps 0 --peer-adapt-swaps 0), greedy generation of 128 tokens for the same 22-token prompt produced identical output token ids on 2x 5090 and on 2x 5090 + 4090 peer — identical speculation stats too (53 rounds, 75/102 drafts, same window-size histogram); only timing lines differ. The 3-GPU run's log confirms the peer actually participated in decode: 10.78 GiB of experts loaded onto the 4090 ("2 peer tiers filled in 5.7 s; with the primary's 11002 that is 24576 of 24576 on the GPUs", R4 hit path on). Both community-preset runs completed without logged engine errors.

A/B community-preset numbers (41f38c20), same pack / machine, one cold pass per configuration — treat as observed configuration results, not a controlled regression (sampled outputs, token counts and draft acceptance differ between configurations; conv and prose sample at temperature 0.6):

| | 2x 5090 | 2x 5090 + 4090 peer |
|---|---|---|
| decode_tps | 580.5 | 481.6 (-17%) |
| prefill_16k | 4665.9 | 3435.2 (-26%) |
| prefill_64k | 8747.3 | 6245.4 (-29%) |

On this setup and pack, adding the 4090 reduced throughput. Possible contributors (not isolated by these runs):

- The two-GPU configuration already avoided file-backed blob accesses in the measured decode requests (startup: 24.4 GiB primary VRAM + 30.1 GiB 5090-tier VRAM; ~42.7 GiB expert RAM resident at runtime; decode cache hit 99.9/99.9/99.7% per fixture). The peer's capacity solves a problem this pack did not have.
- Expert placement shifts: the 5090 tier's allocation shrank from 30.1 to 21.5 GiB, with 10.31 GiB allocated on the 4090; the effect of this placement change was not isolated. Measured h2d: 14.5 GB/s per 5090 vs 2.8 GB/s on the 4090's chipset link (nominal bandwidths 1.8 vs 1.0 TB/s).
- Adding a third, unlike card disables prompt splitting in this configuration (gpus.md); the 2-GPU run used it for the 64k request. Relevant context for the 64k prefill delta, though not an explanation for the 16k one.
- Startup placement reported zero file-tier experts, but the three-GPU prefill runs subsequently recorded file-backed expert accesses: 2,560 blobs at 16k and 10,092 at 64k (page-cache effects unknown). We traced the mechanism: with the third tier active the RAM complement shrank from 42.58 to 36.07 GiB, and the engine logged "1451 of the prompt path's 5017 lendable slots keep their experts in RAM too (the others are read from the file when lent: not enough RAM for them)". We probed further: --resident-budget-gib 42 was refused ("more than the RAM has room for (39.44 GiB available minus 2 GiB reserve and the page tracking): 36.06 GiB"), and a rerun on a completely quiet machine (55 GiB free at boot) still capped the complement at 36.13 GiB with the same file accesses — so the limit is the three-tier configuration's own reserve/staging accounting, not environmental pressure. On this 61 GiB machine the third peer costs ~6.5 GiB of complement; packs whose experts fit two cards + RAM lose their full prompt-lend backing when it joins. Throughput was unchanged at the clamped budget (the page cache hides most of the cost here), but this interaction is worth knowing when sizing peer tiers relative to system RAM.

Where we would expect the peer to pay off instead: larger packs, or machines that would otherwise need file-backed experts. We have not tested that case yet.

One source-level observation (not runtime-validated): the PR text describes the peer kernels as "Q8_1/Q2_0 expert rows", but the sm_89 compile set includes the K-quant paths as well — mmq_q4_k/q5_k/q6_k instances for prefill and iq_kernels.cu's Q4_K/Q5_K/Q6_K row kernels for decode (dec_moe.cuh instantiates those type pairs in the peer kernel). So K-quant packs look peer-capable too; UD-Q4_K_XL remains untested here. If that reading is wrong, please correct it.

The build worked cleanly on Linux at both revisions (CUDA 13.1, gcc 15.2, no sm_89 compile issues, including through the new -DPEER_ADA=ON gate).
