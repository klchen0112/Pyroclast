# Muse Glimmer LoRA on 0.6.5: checks and speed

29 December 2026. Branch on upstream `ef7dcf3` (Pyroclast 0.6.5). Adds `--lora FILE` and `--lora-scale FACTOR` for Muse Glimmer, the rank-16 LoRA GGUF loader, the `m_lora_a` and `m_lora_b` kernels, and keeps adapter files out of model-folder discovery.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time. 275 W GPU cap.

- Base 0.6.5 binary SHA-256: `c61ed3946760bf71a114f7594013caca8999e0612b6a50e888efb6842ffeb7ab`.
- Branch binary SHA-256: `a1a7c7640f347d37ba5f39754f5c75b96388067047a3a219d530e5b3d9691827`.

## Build and unit tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `cargo test --release --offline`: **264 passed, 0 failed, 19 ignored**. [cargo-test.txt](cargo-test.txt)

## Model checks

Files: `models/Muse-Glimmer-1.5-30B-INT4/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, its `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` draft, and `Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA.gguf` (59.3 MiB, rank 16).

- `check --model ...INT4... --draft ... --lora ...rank16... --lora-scale 1 --ctx 16384 --reserve 3 --at 1 --n 1`: exit 0. Weights loaded in 32.7 s (15.90 GiB VRAM), LoRA rank 16 scale 1.00, ready in 33.7 s with 16.66 GiB VRAM in all. Position 1: mean KL 0.000001, worst KL 0.000001, same best token 1/1; tokens per pass 2 to 16 identical to the last bit; chat to a file and back 16,383 tokens with 3 checkpoints (567.5 MiB), every bit the same. [muse-check.txt](muse-check.txt)
- `same --model ...INT4... --draft ... --lora ...rank16... --lora-scale 1 --ctx 16384 --reserve 3 --at 900 --n 60`: exit 0. **60/60 identical** control and guessed text at temperatures 0, 0.7 and 1 (texts `54d2031d`, `60b90903`, `038803e8`). [muse-same.txt](muse-same.txt)
- `same --model ...INT4... --draft ... --lora ...rank16... --lora-scale 1 --ctx 16384 --reserve 3 --at 5000 --n 150`: exit 0. **150/150 identical** control and guessed text at temperatures 0, 0.7 and 1 (texts `36654da9`, `f7a65c81`, `558c4809`). [same5000.txt](same5000.txt)

## Speed before and after

Command: `bench --model ...INT4... --draft ... --ctx 16384 --reserve 3 --pp 8192 --tg 384 --rounds 3`. Base is 0.6.5; branch without `--lora` isolates the code; branch with `--lora ... --lora-scale 1` adds the adapter. Read speed is the mean of three 8,192-token rounds; pass time is per decoding pass.

| Build | Read tok/s | Pass ms (3 rounds) | Pass ms mean | Write tok/s (3 rounds) |
| --- | ---: | --- | ---: | --- |
| 0.6.5 base | 1,529.7 | 30.45 / 31.12 / 30.86 | 30.81 | 237.4 / 251.2 / 335.4 |
| Branch, no adapter | 1,525.0 | 30.45 / 31.10 / 30.94 | 30.83 | 237.3 / 251.3 / 334.6 |
| Branch, adapter scale 1 | 1,506.7 | 32.73 / 33.54 / 33.34 | 33.20 | 216.7 / 228.4 / 328.2 |

- Branch without adapter is flat against 0.6.5 (read −0.3%, pass +0.1%).
- Adapter enabled: read −1.5% and each decoding pass +2.39 ms (+7.8%) against base; write tok/s also depends on the sampled text and accepted guesses, so pass time is the clean signal. Adapter weights add 0.06 GiB of VRAM (16.66 against 16.60 GiB in all).
- Logs: [bench-base.txt](bench-base.txt), [bench-off.txt](bench-off.txt), [bench-on.txt](bench-on.txt).
