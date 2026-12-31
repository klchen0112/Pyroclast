# NemoChonk MXFP4: matrix kernels that read ahead

One RX 7900 XTX (gfx1100), Ryzen 9 9950X, 96 GB RAM, Ubuntu 24.04, ROCm 10.2, on 0.7.1 (26b56d0). A second RX 7900 XTX in the PC was idle.

`gemm_ahead` (kernels/gemm.h) loads the next K step into registers while this one is multiplied, and spreads the token rows over the LDS
banks. The kernels named `*_ahead` are taken instead of their namesakes: `p_gemm`, `p_gemm_act`, `p_gate`, `p_expert2_wide`. RDNA 3 and
NemoChonk's MXFP4 files with Q8_0 matrices only. `PYROCLAST_AHEAD=0` turns them off.

## Reading

`bench --rounds 4` with the same text, launches in the order off, on, on, off (`bench-*.txt`). Mean tok/s of the four rounds:

| Prompt tokens | off | on | on | off | gain of the means |
|---:|---:|---:|---:|---:|---:|
| 15,000 | 4,988 | 5,274 | 5,245 | 4,956 | 5.8% |
| 4,096 | 2,308 | 2,294 | 2,323 | 2,217 | none that is clear |

At 4,096 tokens this PC mostly waits for the processor's share of the experts.

## Checks

- The kernels alone, old against new, random inputs, 1 to 2,048 tokens: the same bits in all 19 comparisons (`kernels-alone.txt`)
- Registers: no spills in the four new kernels on gfx1100 to 1103 and 1150 to 1153
- The other kernels in `nemochonk` have the same disassembly as before on gfx1030, 1100 to 1103, 1150 to 1153, 1200 and 1201, and those in
  `nemochonka` on gfx1100
- `cargo test --release`: 321 passed. `check`, `same --at 5000` and `tools/server_test.py` (`server_test.txt`) pass
- Not run on any other card than the RX 7900 XTX
