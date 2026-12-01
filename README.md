# LLM Fine-Tuning Smoke Tests and QLoRA Cost Modeling

GPU-based smoke tests for LoRA, QLoRA and full fine-tuning, comparison of TRL and Unsloth, and estimated infrastructure costs for 7B QLoRA training.

## Technology Stack

| Component | TRL repeat environment | Unsloth environment |
|---|---|---|
| PyTorch | 2.14.1+cu130 | 2.10.0+cu126 |
| Transformers | 4.52.4 | 5.17.0 |
| TRL | 0.19.0 | 1.15.0 |
| PEFT | 0.15.2 | 0.22.0 |
| bitsandbytes | 0.49.0 | 0.50.2 |
| Accelerate | 1.7.0 | 1.16.0 |
| Datasets | 3.6.0 | 4.8.5 |
| Unsloth | Not used | 2026.11.10 |
| GPU | Tesla T4 | Tesla T4 |

PyTorch was supplied by the respective GPU environments.
The historical LoRA run did not retain a complete dependency lock.

## GPU Smoke Tests

Qwen2.5-0.5B-Instruct, 80 training samples and 20 steps.

| Method | Runtime | Peak allocated VRAM |
|---|---:|---:|
| Full fine-tuning | 30.03 s | 9.230 GiB |
| LoRA | 27.83 s | 1.040 GiB |
| QLoRA | 40.68 s | 1.050 GiB |
| Unsloth LoRA | 38.54 s | 0.992 GiB |

Additional LoRA and 4-bit QLoRA smoke tests were
completed using Qwen3-1.7B.

These single-run experiments validate training execution
and resource consumption, not production model quality.

## Model Evaluation

The Qwen3-1.7B LoRA evaluation used 100 synthetic held-out samples.

| Metric | Result |
|---|---:|
| Baseline exact match | 39% |
| LoRA-adapted exact match | 50% |
| Improvement | 11 percentage points |

Evaluation used greedy decoding and strict exact matching.

## Visual Evidence

### GPU Environment

![NVIDIA Tesla T4](evidence/gpu-environment.png)

*NVIDIA Tesla T4 GPU environment used for fine-tuning experiments in Google Colab. Captured while idle.*

A live GPU utilization screenshot was not captured during training. Subsequent GPU access was limited by Google Colab resource availability. The retained screenshot confirms the GPU environment, while the saved training logs and JSON metrics provide evidence of training execution, runtime and peak allocated GPU memory.

### Training Loss Curves

![Training loss curves](evidence/training-loss-curves.png)

*Recorded training loss across 20 steps for full fine-tuning, LoRA, QLoRA and Unsloth LoRA using Qwen2.5-0.5B-Instruct.*

Full fine-tuning showed the largest reduction in training loss, while the adapter-based methods showed more gradual reductions. These short runs do not establish model convergence.

### GPU Resource Comparison

![GPU resource comparison](evidence/gpu-resource-comparison.png)

*Measured peak allocated GPU memory and execution time across the four Qwen2.5-0.5B-Instruct smoke tests.*

Full fine-tuning consumed the most GPU memory. Unsloth LoRA recorded the lowest peak allocation, while TRL LoRA completed training fastest. This illustrates the resource and runtime trade-offs in the tested environment.

### Model Evaluation

![Model evaluation](evidence/model-evaluation.png)

*Qwen3-1.7B LoRA evaluation on 100 synthetic held-out samples: 39% baseline versus 50% adapted exact-match accuracy, an improvement of 11 percentage points.*

LoRA improved exact-match performance from 39 to 50 correct responses out of 100. This improvement is limited to synthetic evaluation samples and has not been validated on external benchmarks.

## Cost Modeling

- 30 estimated 7B QLoRA training cost scenarios across five GPUs.
- 11 independent infrastructure cost-saving recommendations.
- Documented throughput, pricing and runtime assumptions.

## Security Assessment

- TRL dependency audit: 44 findings across five packages,
  representing 37 distinct advisories.
- Unsloth environment (Google Colab): seven findings across
  three packages, representing five distinct advisories.
- PyTorch and Torchvision were excluded from the Unsloth audit.

Advisory identifiers, severity ratings and reported fixes
are documented in the technical report.

### Transformers Upgrade Test

An isolated upgrade from Transformers 4.52.4 to 5.10.0 reduced reported vulnerability findings from 24 to zero (17 unique CVEs before the upgrade). Installation, dependency consistency and basic import checks passed.

- [Before upgrade audit](results/transformers-audit-before.json)
- [After upgrade audit](results/transformers-audit-after.json)

## Limitations

- Training runs validate execution, not model convergence.
- Framework comparisons are constrained by differences in dependency versions and training optimizations.
- Non-finite gradient norms were observed in all four 0.5B training runs.
- Evaluation was limited to synthetic held-out samples.
- 7B QLoRA training costs are modeled estimates rather than measured expenses.
- The Transformers upgrade was tested in isolation. Original training dependencies remain unchanged, and training compatibility and other dependency vulnerabilities remain unaddressed.

## Validation

    python -m pip install -r requirements-dev.txt
    make check
    sha256sum -c results/SHA256SUMS

## Documentation

- [Technical report](docs/report.md)
- [Training configurations](configs/)
- [Experiment source](experiment-source/)
- [Experimental results](results/)
