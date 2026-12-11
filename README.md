# decision-demo

Demo project comparing **[laya-mlx](https://huggingface.co/aac6fef/laya-mlx)** (native MLX FP16 conversion of [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya)) and **[omlab/VLX-Decide-1.0-2B](https://huggingface.co/omlab/VLX-Decide-1.0-2B)** on Apple silicon.

This checkpoint uses **ModernBERT-large**, a **512-token total context**, and Laya's decision Transformer, scoring head, and action head. It supports `choice`, ordinal `score`, and boolean `noul` questions. All model computation runs in MLX; the runtime does not require PyTorch or Transformers.

## Installation

Run on an Apple silicon Mac with macOS 14+ and Python 3.11+:

```bash
uv sync
```

Or install with pip:

```bash
pip install laya-mlx
```

## Quick Start

You can run the demo directly with:

```bash
uv run laya-mlx-demo
```

### Additional Demos

Ported from Jev demo scenarios for local MLX execution:

- **Minimal boolean check**: `uv run python src/laya_mlx_demo/smallest_success.py`
- **Parallel multi-question evaluation**: `uv run python src/laya_mlx_demo/parallel_questions.py`
- **Policy signals extraction**: `uv run python src/laya_mlx_demo/policy_stage.py`
- **End-to-end policy ticket routing**: `uv run python src/laya_mlx_demo/ticket_workflow.py`

## VLX-Decide Demos (`omlab/VLX-Decide-1.0-2B`)

This repository also includes matching demos for **[omlab/VLX-Decide-1.0-2B](https://huggingface.co/omlab/VLX-Decide-1.0-2B)** under `src/vlx_decide_demo/`. Because no native MLX port exists yet for VLX-Decide's Qwen3.5 + Gated DeltaNet + Mixture of Readouts architecture, these demos run via PyTorch on **Apple Silicon MPS** by default with automatic fallback to **CPU** (override with `VLX_DEVICE=cpu`).

- **Quick start**: `uv run vlx-decide-demo`
- **Minimal boolean check**: `uv run python src/vlx_decide_demo/smallest_success.py`
- **Parallel multi-question evaluation**: `uv run python src/vlx_decide_demo/parallel_questions.py`
- **Policy signals extraction**: `uv run python src/vlx_decide_demo/policy_stage.py`
- **End-to-end policy ticket routing**: `uv run python src/vlx_decide_demo/ticket_workflow.py`

## Comparison: `laya_mlx_demo` vs `vlx_decide_demo`

### Architecture & Runtime

| Dimension | `laya_mlx_demo` (`aac6fef/laya-mlx`) | `vlx_decide_demo` (`omlab/VLX-Decide-1.0-2B`) |
| --- | --- | --- |
| Backbone | ModernBERT-large (encoder-only) | Qwen3.5 hybrid (noncausal full attention + Gated DeltaNet) + Mixture of Readouts |
| Size | ~0.4B parameters (FP16) | 2.21B parameters (~4.4 GB BF16) |
| Modalities | Text / JSON | Text, JSON, images, video (regions, points, trajectories, segments) |
| Context / Options | 512-token total context | No truncation; up to 255 options per question |
| macOS Runtime | Native **MLX** (no PyTorch/Transformers) | **PyTorch MPS** (fallback to CPU); CUDA-only kernels (`causal_conv1d`, `flash-linear-attention`) fall back to reference PyTorch |
| API Differences | `agent.predict(state, questions)` → `{"answers": {...}}`; `choice` criteria accepts `list` or `dict` | `model.decide({"state": ..., "questions": ...})` → `{...}` directly; `choice` criteria must be a `dict` |

### Side-by-Side Results (Apple M1 Max, macOS 27.0.1)

Measured locally on the same machine (cold single-call timings per process):

| Demo | `laya_mlx_demo` (MLX) | `vlx_decide_demo` (PyTorch MPS) |
| --- | --- | --- |
| **Quick start** (`main`) | `billing` (`0.9385`), `refund` (`0.8214`) — **2276 ms** (1st run) | `billing` (`0.9997`), `refund` (`0.9989`) — **1328 ms** |
| **smallest_success** | `is_billing_issue = 0.8120` — **225 ms** | `is_billing_issue = 0.9903` — **4129 ms** |
| **parallel_questions** (GDPR, 3 Qs) | `breach_72h = 0.7465`, `max_fine = TwentyM_or_4pct` (`0.8480`), `severity = 1.4845` (`Minor: 0.50, Severe: 0.49`) — **447 ms** | `breach_72h = 0.9311`, `max_fine = TwentyM_or_4pct` (`0.9975`), `severity = 1.9923` (`Severe: 0.995`) — **2162 ms** |
| **policy_stage** (JSON state, 3 Qs) | `billing = 0.8824`, `category = billing` (`0.9893`), `urgency = 1.8364` (conf `0.6175`) — **305 ms** | `billing = 0.9952`, `category = billing` (`0.9971`), `urgency = 0.5517` (conf `0.1431`) — **1613 ms** |
| **ticket_workflow** | `route = "review"` — **147 ms** | `route = "review"` — **1554 ms** |

### Key Takeaways

- **Latency on Apple Silicon:** `laya_mlx_demo` is **5–10x faster** locally (~150–450 ms vs. ~1.3–4.1 s) because it is much smaller and runs natively on MLX, whereas `VLX-Decide-1.0-2B` runs on PyTorch MPS without CUDA/Triton fused Gated DeltaNet kernels.
- **Calibration & Confidence:** `VLX-Decide-1.0-2B` produces sharper, higher-confidence predictions on clear-cut cases (e.g., GDPR `severity`: `1.99` / 99.5% Severe vs. Laya's `1.48` 50/50 split; `breach_72h`: `0.93` vs. `0.75`). On the ambiguous `urgency` prompt (no explicit time pressure stated), VLX-Decide conservatively scores `0.55` with low confidence (`0.14`), while Laya scores `1.84` (`0.62` conf) — both safely route to `"review"` under the policy thresholds.
- **When to choose which:** Use **`laya-mlx`** for ultra-fast, lightweight, text-only decisions on Apple Silicon under 512 tokens. Use **`VLX-Decide-1.0-2B`** when you need stronger reasoning/calibration, long contexts, up to 255 options, or multimodal (image/video/GUI/robotics) grounding.

### Python Example (`laya_mlx_demo`)

```python
import laya_mlx as laya

agent = laya.load("aac6fef/laya-mlx")
result = agent.predict(
    "I was billed twice. Please refund the duplicate today.",
    {
        "department": {
            "type": "choice",
            "instructions": "Which department should handle this request?",
            "criteria": ["billing", "technical", "sales"],
        },
        "refund": {
            "type": "noul",
            "instructions": "Does the customer ask for money back?",
        },
    },
)
print(result["answers"])
```

> **Tip:** Use `dtype="float32"` for closer agreement with upstream FP32 arithmetic. The source weights themselves are FP16. Question formatting, tokenizer behavior, calibration temperatures, and output schema are preserved.

## Validation & Benchmarks (`laya-mlx`)

Tested locally on Apple M3 Max, 40-core GPU, 128 GB unified memory, macOS 27.2, Python 3.12.13 and MLX 0.32.2.

- FP16 agrees with upstream PyTorch MPS FP32 on the argmax of **63/63** decision distributions across 16 cases.
- Maximum calibrated probability difference: **0.0054443**.
- **100 repeated calls** produced finite, deterministic public outputs; measured MLX active-memory growth after clearing caches was **0 bytes**.
- Every exported tensor was checked for exact equality with the corresponding source tensor cast to FP16.

For full performance details and raw timing samples, refer to the [performance report & benchmarks](https://github.com/mizorewww/laya-mlx/blob/main/BENCHMARKS.md).

## Provenance and Limits (`laya-mlx`)

- **Source checkpoint:** `convaiinnovations/laya` at `c5d78730f3493e4fe16d61507ef4b78eef7318cf`.
- **Upstream code:** [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya), commit `6a5819129eb220570792e417e49723d697efd76f`.
- **Conversion:** Changes parameter names for MLX and preserves FP16 weights without retraining or quantizing to fewer bits.
- **Port scope:** Independent port. Model quality, calibration, and language/task limitations remain those of the original checkpoint. Questions and options share the context budget with the input state.
- **Language support:** The typed-decisions checkpoint is specialized for upstream workflows; the multilingual checkpoint is the intended choice for non-English text.

## Provenance and Limits (`VLX-Decide-1.0-2B`)

- **Source checkpoint:** [omlab/VLX-Decide-1.0-2B](https://huggingface.co/omlab/VLX-Decide-1.0-2B) ([om-ai-lab/VLX-Decide](https://github.com/om-ai-lab/VLX-Decide), [arXiv:2612.11416](https://arxiv.org/abs/2612.11416)).
- **macOS limits:** Official benchmarks (97 ms median latency) target NVIDIA CUDA GPUs with fused `causal_conv1d` and `flash-linear-attention` kernels. On macOS, `vlx_decide_demo` runs via PyTorch MPS (or CPU fallback) using reference PyTorch implementations, which is functionally equivalent but slower.

## License

- **This repository & Laya:** Apache-2.0. Original Laya models and code are by Convai Innovations and contributors.
- **VLX-Decide-1.0-2B:** [OmAI Model License v1.0](https://huggingface.co/omlab/VLX-Decide-1.0-2B/blob/main/LICENSE) by OmAI Lab.
