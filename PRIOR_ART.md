# What would justify a separate project?

[Hugging Face Kernels](https://github.com/huggingface/kernels/blob/main/docs/source/cli-benchmark.md)
already compares saved runs. [Asterion](https://github.com/lehendo/asterion/blob/main/docs/measurement.md)
uses randomized paired blocks and thresholds. [KAI-Pichu](https://github.com/accion-intelligence/KAI-Pichu)
combines GPU correctness checks, paired timing, and per-case decisions.
[Zenbench](https://github.com/imazen/zenbench) supports interleaved Rust benchmarks.
[Scrolls accelbench](https://github.com/ChaseHendrick/Scrolls/blob/main/docs/tools/accelbench.md)
also checks a deliberately perturbed output.

The question for this pilot is whether a reviewer can use an existing executable,
save a small directory and reproduce a decision offline with no benchmark SDK.
Before release, run the CUDA study on a quiet device, try identical binaries,
a known optimization and a deliberately bad output, then port the adapter to a
second native harness. If this takes more work than using an existing framework,
keep it as a study helper.
