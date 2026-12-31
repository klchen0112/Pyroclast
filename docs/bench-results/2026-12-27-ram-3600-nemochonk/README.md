# NemoChonk Nano 95B at 3600 MT/s RAM, 2026-12-27

Measured on 2026-12-27. Machine: AMD Radeon RX 7900 XTX (24 GiB, 303 W cap), AMD Ryzen 7 3700X (8 cores), 64 GB DDR4 3600 MT/s (user-reported; raw read below), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). The model files are on `/dev/sdb2` (NTFS), mounted at `/run/media/nicky/5EF29FE2F29FBD29`. One Pyroclast engine ran at a time.

Binary: local release build `target/release/pyroclast`, Pyroclast 0.6.1, sha256 `47e555dc81b512a45a4c378034015489778c2a5f55a1dce2c496c7eefa8947d1` (`env-3600.txt`). Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (two shards) with its MTP head in the same folder.

The 2666 MT/s baseline logs from this PC are copied into this folder as `old-2666-check.txt`, `old-2666-same.txt` and `old-2666-host-ram-bw.txt` (from earlier local runs on this PC, not otherwise included in this PR). The old Pyroclast logs report version 0.6.1 but record no binary hash and no full command; the commands below match their printed settings and output. Generated text fingerprints differ in 5 of 6 `same` cases, so prompt text or cache state may differ between the old and new runs. Treat the old/new comparisons as observed across the logs, not as a build-controlled A/B.

Commands use:

```sh
M=/home/nicky/Desktop/LocalAI/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf
```

## RAM read test

Three saved runs on 2026-12-27, medians in GB/s (`host-ram-bw-3600.txt`; program in `host-ram-bw.c`, 8 GiB aligned buffer). An earlier run in this session gave 48.6 / 41.7 / 40.9 GB/s (4 / 8 / 16 threads). The 2666 MT/s values are from `old-2666-host-ram-bw.txt`; that log does not record its test program.

| Threads | 2666 MT/s | 3600 MT/s | Change |
| ---: | ---: | ---: | ---: |
| 4 | 31.9 | 47.9 | +50% |
| 8 | 31.6 | 45.0 | +42% |
| 16 | 27.7 | 42.3 | +53% |

The numbers show that the RAM is set faster. Because the two test programs differ, the percentage change is indicative, not a controlled hardware comparison.

## NemoChonk `same`

Command: `./target/release/pyroclast same --model "$M" --ctx 16384 --reserve 3 --at 900,5000 --n 200` (`same-3600.txt`; old log `old-2666-same.txt`). The MTP head is loaded from the model folder. Both runs exit 0: 200/200 identical control and guessed text at each temperature and prompt within each run. Values are tokens per second; "control" is the run without guesses.

| Prompt | Temp | 2666 guessed | 3600 guessed | 2666 control | 3600 control |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 900 | 0 | 94 | 106 | 91 | 97 |
| 900 | 0.7 | 115 | 124 | 97 | 105 |
| 900 | 1 | 108 | 94 | 94 | 97 |
| 5000 | 0 | 154 | 163 | 106 | 109 |
| 5000 | 0.7 | 143 | 152 | 106 | 108 |
| 5000 | 1 | 128 | 133 | 106 | 108 |
| **Mean** | | **123.7** | **128.7** | **100.0** | **104.0** |

Mean guessed rate is +4.0% and mean control rate is +4.0% (medians +5.8% and +4.9%). The text fingerprints differ in 5 of 6 cases (prompt 5000 at temperature 1 matches: `c4e7e93f`), so the sampled tokens and accepted guesses differ between the runs; treat the guessed rates and pass counts as noisy. The control runs use no guesses, so their rates do not depend on guess acceptance, though the different text still changes expert routing. In these two runs, writing is about 4% faster; the comparison is tentative because the old log has no binary hash.

## Load times and `check`

Command for `check`: `./target/release/pyroclast check --model "$M" --ctx 16384 --reserve 3 --at 1,60,1500,2040,2200,3000,5000 --n 12` (`check-3600.txt`; old log `old-2666-check.txt`). Both exit 0.

| Run | 46.2 GiB page-locked | Ready after |
| --- | ---: | ---: |
| 2666 `check` | 25.8 s | 128.4 s |
| 2666 `same` | 25.2 s | 127.6 s |
| 3600 `check` | 21.4 s | 123.5 s |
| 3600 `same` | 21.1 s | 123.1 s |
| 3600 `bench` | 22.0 s | 124.0 s |

All runs put 4590 of 14336 experts in VRAM and reserved 3.00 GiB; other programs held 1.5–2.0 GiB (old) and 1.6–1.8 GiB (new) of VRAM.

The 3600 `check` run passes: seven positions, mean KL ≤ 0.000735 and worst KL ≤ 0.001853 (at position 1), best token 11/12 at positions 1 and 2040 and 12/12 at the other five, identical by tokens per pass 2–8, indexer matches a plain sort exactly, and the drawing checks match. The old log had mean KL ≤ 0.000823, worst KL ≤ 0.001896, and best token 11/12 at position 1 only. The cause of the small KL difference was not established.

## NemoChonk `bench`

Command: `./target/release/pyroclast bench --model "$M" --ctx 16384 --reserve 3 --pp 4096 --tg 256 --rounds 3` (`bench-3600.txt`).

| Round | Read tok/s | Write tok/s | Tokens/pass | Experts in VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2,271 | 190.8 | 2.71 | 89.5% |
| 2 | 3,124 | 162.4 | 2.28 | 88.0% |
| 3 | 3,292 | 174.6 | 2.43 | 91.4% |

Round 1 is slower (read 1.803 s against 1.311 s and 1.244 s in rounds 2 and 3), including the cold start. No 2666 MT/s run of this `bench` command was found for this build on this PC, so there is no before value for prompt read or write speed.

## Result

- RAM read is 42–53% higher in the two tests; the test programs differ, so treat this as indicative.
- Observed in these two `same` runs: NemoChonk writing is about 4% faster on average (guessed 123.7 → 128.7 tok/s; control 100.0 → 104.0 tok/s), with median gains of 5–6%. This is tentative because the old log lacks a binary hash and the text differs.
- Observed across the logs: page-locking 46.2 GiB falls from about 25 s to about 21 s, and ready time from about 128 s to about 123 s.
- Current `bench`: 3,124 and 3,292 tok/s read in the warm rounds, 162–191 tok/s write (median 174.6). There is no controlled before value.
- The writing gain is much smaller than the raw memory gain; NemoChonk speed does not scale with RAM bandwidth alone.
