# NemoChonk prefill split uses measured CPU times, 2026-12-27

Machine: AMD Radeon RX 7900 XTX (24 GiB, 303 W cap), AMD Ryzen 7 3700X (8 cores, AVX2, no AVX-512), 64 GB DDR4 (user-reported 3600 MT/s; saved raw read `../2026-12-27-ram-3600-nemochonk/host-ram-bw-3600.txt`: median of 3 runs, 47.9 GB/s at 4 threads, 45.0 at 8), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). The model files are on `/dev/sdb2` (NTFS). One Pyroclast engine ran at a time.

Binary: local release build `target/release/pyroclast`, Pyroclast 0.6.1, sha256 `704cb94e2126a380813f597a55fea8035463f3fb98f08d36775a231128abe192` (build after the split change). Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (two shards) with its MTP head in the same folder.

```sh
M=/home/nicky/Desktop/LocalAI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf
PYROCLAST_PACE=1 ./target/release/pyroclast bench --model "$M" --ctx 16384 --reserve 3 --pp 4096 --tg 256 --rounds 3 --timeline 1 > bench-split.txt 2>&1
./target/release/pyroclast check --model "$M" --ctx 16384 --reserve 3 --at 1,60,1500,2040,2200,3000,5000 --n 12 > check-split.txt 2>&1
./target/release/pyroclast same --model "$M" --ctx 16384 --reserve 3 --at 900,5000 --n 200 > same-split.txt 2>&1
```

## Change

Before: `time_cpu` returned pace ratios against `TIMED`, and the prefill CPU/PCIe split multiplied `COST=(35 us, 1.6 us/token)` by those ratios. The per-token estimate was about 14 us on this PC while the measured 32-token expert time was about 1,183 us (about 37 us/token), so the CPU got too many experts.

Now: `time_cpu` returns the measured microseconds per expert with 1 token and with 32 tokens. `Engine::new` stores them in `Options::cpu_times`, and the split uses `read = one`, `per = many / 32`; `max(read, n * per)` matches both measured points. (For all current `TIMED` pairs, `many / 32` is below `one`, so the formula gives `one` at 1 token and `many` at 32 tokens.) `cpu_pace` remains for the printed pace and GPU RAM sharing. Passing `--prefill-cpu-cost*` still switches measurement off and uses `COST` scaled by `(1, 1)`, as the usage text says. Files changed: `src/engine.rs`, `src/run.rs`, `src/main.rs`, `AGENTS.md`.

## Bench: before and after

Both runs: 4,590 of 14,336 experts in VRAM, 46.2 GiB page-locked RAM, 3.00 GiB reserved; ready after 122.7 s; PCIe 128 us per expert. New run measured 93.45 us per expert with 1 token and 1,226.64 us with 32 (2.4x fetch, 9.2x calculate against a 9950X3D); the before run measured 90.92 and 1,183.22 us (2.4x, 8.9x). Cold round 1 improved from 2,283 to 3,293 tok/s (1.794 s to 1.244 s).

| Read round | Before | After | Change |
| --- | ---: | ---: | ---: |
| 1 (cold) | 1.794 s = 2,283 tok/s | 1.244 s = 3,293 tok/s | +44% |
| 2 (warm) | 1.209 s = 3,389 tok/s | 0.985 s = 4,157 tok/s | +23% |
| 3 (warm) | 1.202 s = 3,407 tok/s | 0.942 s = 4,347 tok/s | +28% |

Warm read time breakdown (waiting, planning, CPU, end): before round 2 `0.18, 0.02, 0.94, 0.04 s`; after `0.27, 0.02, 0.61, 0.04 s`. Before round 3 `0.17, 0.02, 0.94, 0.04 s`; after `0.23, 0.02, 0.62, 0.04 s`. CPU share fell by about 0.33 s; waiting rose by about 0.06–0.09 s.

**Caveat:** `bench` builds its prompt from this program's source files (`SAMPLE` in `src/main.rs`), so the source edit changed a small part of the 4,096-token prompt text. The runs are not a build-controlled A/B with identical text. The drop in the CPU field and the matching rise in read speed are much larger than the small text change.

Decode in the new run: 186.7, 176.0, 188.8 tok/s; 2.74, 2.45, 2.66 tokens per pass; 29.9, 33.2, 24.7 cold per token; CPU 1.99, 2.11, 1.54 ms per token; 718, 823, 735 swaps. Decode was not changed by this fix; prompt text and routing differ from the before run.

## Comparison with saved benchmark numbers

From `../../benchmarks/nemochonk.md` and `../v0.5.12/README.md`: Ryzen 9 9950X3D, 96 GB RAM, RX 7900 XTX, Windows 11, ROCm 10.2; BetterBench `--quick`. Writes: weighted average 205.0 tok/s (tasks 168.6–240.1). Reads: 4,094 (2K), 5,205 (8K), 5,397 (16K), 5,306 (32K) tok/s. First token: 163 ms weighted median. The model page also saves the benchmark PC's own benchmark before version 0.2.0 at a 4,096-token prompt: 3,974 tok/s read.

New warm read (4,157–4,347 tok/s) is above BetterBench 2K (4,094) and the pre-0.2.0 4K result (3,974), and 16–23% below BetterBench 8K–16K (5,205–5,397). Prompt lengths, text, version, and PC differ.

## Checks

- `cargo test --release --offline`: 194 passed, 0 failed, 13 ignored (`cargo-test.txt`).
- `check`: exit 0 (`check-split.txt`). Best token 11/12 at position 1 and 12/12 at the other six; mean KL at most 0.000818, worst 0.002548 at position 2040 (earlier check at 3600 MT/s with binary `47e555dc...` in `../2026-12-27-ram-3600-nemochonk/check-3600.txt`: mean at most 0.000735, worst 0.001853 at position 1); identical to the last bit by tokens per pass 2–8 at all positions; indexer matches a plain sort exactly at 2040, 2200, 3000 and 5000; drawing checks match.
- `same`: exit 0 (`same-split.txt`). 200/200 identical control and guessed text at each of the six prompt/temperature cases (900 and 5,000 tokens; temperatures 0, 0.7, 1). Mean guessed 132.7 tok/s, control 105.0 tok/s (prompt text differs from the earlier save).
- `tools/server_test.py`: all 45 checks passed, exit 0, with a server started as `serve --model "$M" --ctx 131072 --reserve 3 --port 8083,8082` (`server-test-ctx131072.txt`; ready after 123.3 s, 4,590 experts in VRAM, 131,072 context). A first run with `--ctx 16384` passed 38 checks and then stopped at the 5,000-line prompt (about 66,400 tokens; the server refused it because the context was 16,384), not because of the split change (`server-test-ctx16384.txt`).

## Fresh checks on upstream 0.6.24 (2026-12-27)

- Clean upstream v0.6.24 (`9b79d5a`), fresh checkout and target directory, binary sha256 `71cc831303b59e18d34695efa35a89a3dee4fe8b8a3c35d3e2b186cb690ca46e`: full NemoChonk `check --ctx 16384 --reserve 3 --at 1,60,1500,2040,2200,3000,5000 --n 12` exit 0; all seven positions pass and the drawing checks match (`upstream-0624-check.txt`). The short `--at 1 --n 1` check also exited 0 (`upstream-0624-small-check.txt`).
- This branch (source commit `836ccb7`, fresh checkout and target directory, binary sha256 `4a070137ceaba522e74251f2ec20fedc5bba15d5e108ec640e66cc8109d043ea`): the same full check exit 0; all seven positions pass and the drawing checks match (`branch-0624-check.txt`). The short `--at 1 --n 1` check also exited 0 (`branch-0624-small-check.txt`).
- An earlier run crashed in `verify_sampler` drawing with HIP illegal memory access (exit 134). That binary was built while two checkouts shared one Cargo target directory. Fresh builds of upstream v0.6.24 and of this branch do not crash, so the abort was not pre-existing and not caused by the prefill split.

## Result

The split now uses the measured CPU times directly. Warm read speed rose from 3,389–3,407 to 4,157–4,347 tok/s, while CPU share fell from 0.94 s to 0.61–0.62 s and waiting for the GPU/PCIe rose to 0.23–0.27 s. Prefill is still slower than the 8K–16K BetterBench reads; the remaining gap is in waiting and GPU/PCIe time, not CPU share alone.
