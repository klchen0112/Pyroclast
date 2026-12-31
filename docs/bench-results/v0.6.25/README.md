# BetterBench of Pyroclast 0.6.25

Made on 2026-12-28 with `python tools/version_bench.py`, to compare [0.6.3](../v0.6.3/README.md) with. That page has the numbers of both versions side by side.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Expect a few percent of difference between runs.

One run per file; for NemoChonk the middle one of three (210.8, 220.2, 220.5 tokens per second). `*-writing.json` and `*-reading.json` are BetterBench's results with every single pass.
