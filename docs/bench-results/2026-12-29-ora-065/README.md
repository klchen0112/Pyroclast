# `--model muse-ora` alias on 0.6.5

29 December 2026. Branch on upstream `ef7dcf3` (Pyroclast 0.6.5). Adds the `muse-ora` model alias in `src/main.rs`, the model chooser (`src/ui/models.rs`), `docs/MODELS.md` and `docs/USAGE.md`.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time. 275 W GPU cap.

- Base 0.6.5 binary SHA-256: `c61ed3946760bf71a114f7594013caca8999e0612b6a50e888efb6842ffeb7ab`.
- Branch binary SHA-256: `caa5199d9fa773124bff9b7b39b8a2296d52cc87c7c8a6c438ff4191caca214a`.

## Build and unit tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `cargo test --release --offline`: **263 passed, 0 failed, 19 ignored**. [cargo-test.txt](cargo-test.txt)

## Before and after

Command: `check --model muse-ora --ctx 16384 --reserve 3 --at 1 --n 1`.

- **Before (0.6.5):** exit 1, `muse-ora: No such file or directory (os error 2)`. [ora-065-before.txt](ora-065-before.txt)
- **After (branch):** exit 0. Weights loaded in 23.7 s (11.34 GiB VRAM), ready in 24.7 s with 12.04 GiB VRAM in all. Position 1: mean KL 0.000001, worst KL 0.000001, same best token 1/1; tokens per pass 2 to 16 identical to the last bit; chat to a file and back 16,383 tokens with 3 checkpoints (567.5 MiB), every bit the same. [ora-065-after.txt](ora-065-after.txt)
- `same --ctx 16384 --reserve 3 --at 5000 --n 150`: exit 0. **150/150 identical** control and guessed text at temperatures 0, 0.7 and 1 (texts `b60e2d26`, `a393b65a`, `c9608fe2`). [same5000.txt](same5000.txt)

The alias resolves to `models/Muse-Glimmer-1.5-30B-Ora-3.1bpw`; its draft model is found by name in that folder.
