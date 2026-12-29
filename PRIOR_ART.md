# Related work

[Hugging Face Kernels](https://github.com/huggingface/kernels/blob/main/docs/source/cli-benchmark.md)
already compares saved runs. [Asterion](https://github.com/lehendo/asterion/blob/main/docs/measurement.md)
uses randomized paired blocks and thresholds. [KAI-Pichu](https://github.com/accion-intelligence/KAI-Pichu)
combines GPU correctness checks, paired timing, and per-case decisions.
[Zenbench](https://github.com/imazen/zenbench) supports interleaved Rust benchmarks.
[Scrolls accelbench](https://github.com/ChaseHendrick/Scrolls/blob/main/docs/tools/accelbench.md)
also checks a deliberately perturbed output.

Jitternaut focuses on offline review. A contributor can collect randomized
blocks on a GPU host, then a reviewer can check the run on a laptop or in
CI. The second baseline makes drift visible. A replay checks the supplied
measurements and cannot authenticate the machine that produced them.

The [persistent CUDA adapter](adapters/PERSISTENT.md) targets one GEMM
harness. For another harness, [import blocks](GUIDE.md#import-timings-from-another-harness)
or use the [Hugging Face workflow](RERUN.md).
