# decision-demo

Demo project comparing three typed decision backends on the exact same scenarios:

1. **[laya-mlx](https://huggingface.co/aac6fef/laya-mlx)** (`src/laya_mlx_demo/`) — local native **MLX** FP16 conversion of [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) (ModernBERT-large, 512-token context).
2. **[omlab/VLX-Decide-1.0-2B](https://huggingface.co/omlab/VLX-Decide-1.0-2B)** (`src/vlx_decide_demo/`) — local **PyTorch MPS / CPU** multimodal decision model (Qwen3.5 + Gated DeltaNet + Mixture of Readouts).
3. **[TypeSafe Jev](https://docs.typesafe.ai/introduction)** (`src/typesafe_jev_demo/`) — hosted **System One API** via `typesafe-sdk` for typed `Noul`, `Choice`, and `Score` decisions.

## Interactive Presentation (< 3 min)

- **GitHub Pages:** [https://jerryshao2012.github.io/decision-demo/demo/decision-demo.html](https://jerryshao2012.github.io/decision-demo/demo/decision-demo.html)
- **Source:** [demo/decision-demo.html](demo/decision-demo.html)

Features a 6-slide (< 3 minute) overview with keyboard navigation (`←` / `→` / `Space`, `N` speaker notes, `F` fullscreen) and **[MediaPipe](https://github.com/google-ai-edge/mediapipe)** webcam hand-gesture controls (`👍` Next slide, `👎` Previous slide).

> **What is Google MediaPipe?** [MediaPipe](https://github.com/google-ai-edge/mediapipe) is Google's open-source on-device ML framework for real-time vision, audio, and text tasks. Here, the presentation loads MediaPipe's WebAssembly `GestureRecognizer` directly in the browser to detect hand gestures locally from your webcam—no video frames ever leave your device.

To preview locally with camera access enabled:

```bash
python3 -m http.server 8000
# Open http://localhost:8000/demo/decision-demo.html
```

## Installation

Run on an Apple silicon Mac with macOS 14+ and Python 3.13+:

```bash
uv sync
```

For `typesafe_jev_demo`, configure your TypeSafe API key in `.env` (gitignored) or your shell environment:

```bash
echo "TYPESAFE_API_KEY=your_key_here" >> .env
```

## Demos

All three backends implement the same five scenarios: Quick Start, Minimal Boolean (`smallest_success`), Parallel Multi-Question (`parallel_questions`), Policy Signals (`policy_stage`), and End-to-End Ticket Routing (`ticket_workflow` / `jev_ticket_workflow`).

### `laya_mlx_demo` (`aac6fef/laya-mlx`, Local MLX)

Runs natively on Apple Silicon via MLX (no PyTorch or Transformers required at runtime):

- **Quick start**: `uv run laya-mlx-demo`
- **Minimal boolean check**: `uv run python src/laya_mlx_demo/smallest_success.py`
- **Parallel multi-question evaluation**: `uv run python src/laya_mlx_demo/parallel_questions.py`
- **Policy signals extraction**: `uv run python src/laya_mlx_demo/policy_stage.py`
- **End-to-end policy ticket routing**: `uv run python src/laya_mlx_demo/ticket_workflow.py`

### `vlx_decide_demo` (`omlab/VLX-Decide-1.0-2B`, Local PyTorch MPS)

Runs via PyTorch on **Apple Silicon MPS** by default with automatic fallback to **CPU** (override with `VLX_DEVICE=cpu`):

- **Quick start**: `uv run vlx-decide-demo`
- **Minimal boolean check**: `uv run python src/vlx_decide_demo/smallest_success.py`
- **Parallel multi-question evaluation**: `uv run python src/vlx_decide_demo/parallel_questions.py`
- **Policy signals extraction**: `uv run python src/vlx_decide_demo/policy_stage.py`
- **End-to-end policy ticket routing**: `uv run python src/vlx_decide_demo/ticket_workflow.py`

### `typesafe_jev_demo` (TypeSafe Jev, Hosted API)

Calls TypeSafe's hosted `system_one` endpoint via `typesafe-sdk` (requires `TYPESAFE_API_KEY`):

- **Quick start**: `uv run typesafe-jev-demo`
- **Minimal boolean check**: `uv run python src/typesafe_jev_demo/smallest_success.py`
- **Parallel multi-question evaluation**: `uv run python src/typesafe_jev_demo/parallel_questions.py`
- **Policy signals extraction**: `uv run python src/typesafe_jev_demo/policy_stage.py`
- **End-to-end policy ticket routing**: `uv run python src/typesafe_jev_demo/jev_ticket_workflow.py`

## Comparison: `laya_mlx_demo` vs `vlx_decide_demo` vs `typesafe_jev_demo`

### Architecture & Runtime

| Dimension | `laya_mlx_demo` (`aac6fef/laya-mlx`) | `vlx_decide_demo` (`omlab/VLX-Decide-1.0-2B`) | `typesafe_jev_demo` (TypeSafe Jev) |
| --- | --- | --- | --- |
| Deployment | Local (offline) | Local (offline) | Hosted API (`TYPESAFE_API_KEY`) |
| Backbone | ModernBERT-large (encoder-only) | Qwen3.5 hybrid (noncausal full attention + Gated DeltaNet) + Mixture of Readouts | Proprietary hosted System One model |
| Size / Footprint | ~0.4B parameters (FP16) | 2.21B parameters (~4.4 GB BF16) | Zero local weight footprint |
| Modalities | Text / JSON | Text, JSON, images, video (regions, points, trajectories, segments) | Text / JSON / text arrays |
| Context / Options | 512-token total context | No truncation; up to 255 options per question | Managed server-side |
| macOS Runtime | Native **MLX** (no PyTorch/Transformers) | **PyTorch MPS** (fallback to CPU); CUDA-only kernels fall back to reference PyTorch | HTTPS client (`typesafe-sdk` + `httpx2`) |
| API Shape | `agent.predict(state, questions)` → `{"answers": {...}}`; `choice` accepts `list` or `dict` | `model.decide({"state": ..., "questions": ...})` → `{...}`; `choice` requires `dict` | `client.system_one(state=..., questions=...)` → typed `.nouls` / `.choices` / `.scores` / `.answers` |

### Side-by-Side Results (Apple M1 Max, macOS 27.0.1)

Measured on the same machine (cold single-call timings per process for local models; end-to-end HTTPS round-trip for TypeSafe Jev):

| Demo | `laya_mlx_demo` (Local MLX) | `vlx_decide_demo` (Local PyTorch MPS) | `typesafe_jev_demo` (Hosted API) |
| --- | --- | --- | --- |
| **Quick start** (`main`) | `billing` (`0.9385`), `refund` (`0.8214`) — **2276 ms** (1st run) | `billing` (`0.9997`), `refund` (`0.9989`) — **1328 ms** | `billing` (`1.0000`), `refund` (`0.98`) — **176 ms** |
| **smallest_success** | `is_billing_issue = 0.8120` — **225 ms** | `is_billing_issue = 0.9903` — **4129 ms** | `is_billing_issue = 0.97` — **107 ms** |
| **parallel_questions** (GDPR, 3 Qs) | `breach_72h = 0.7465`, `max_fine = TwentyM_or_4pct` (`0.8480`), `severity = 1.4845` (`Minor: 0.50, Severe: 0.49`) — **447 ms** | `breach_72h = 0.9311`, `max_fine = TwentyM_or_4pct` (`0.9975`), `severity = 1.9923` (`Severe: 0.995`) — **2162 ms** | `breach_72h = 0.69`, `max_fine = TwentyM_or_4pct` (`1.0000`), `severity = 2.0` (`Severe: 1.0`) — **209 ms** |
| **policy_stage** (JSON state, 3 Qs) | `billing = 0.8824`, `category = billing` (`0.9893`), `urgency = 1.8364` (conf `0.6175`) — **305 ms** | `billing = 0.9952`, `category = billing` (`0.9971`), `urgency = 0.5517` (conf `0.1431`) — **1613 ms** | `billing = 0.97`, `category = billing` (`1.0000`), `urgency = 0.92` (conf `0.0`) — **162 ms** |
| **ticket_workflow** | `route = "review"` — **147 ms** | `route = "review"` — **1554 ms** | `route = "review"` — **131 ms** |

### Key Takeaways

- **Latency on Apple Silicon:** `typesafe_jev_demo` is the fastest end-to-end (**107–209 ms** including network) with zero local RAM/GPU usage. Among local models, `laya_mlx_demo` (**147–447 ms** warm) is **5–10x faster** than `vlx_decide_demo` (**1.3–4.1 s**), which runs on PyTorch MPS without CUDA/Triton fused Gated DeltaNet kernels.
- **Calibration & Confidence:** Both `VLX-Decide-1.0-2B` and `TypeSafe Jev` produce sharp, decisive classifications on clear-cut cases (e.g., GDPR `severity`: `1.99` / `2.0` Severe vs. Laya's `1.48` 50/50 split). On the ambiguous `urgency` prompt (no explicit time pressure stated), both `VLX-Decide` (`0.55`, conf `0.14`) and `Jev` (`0.92`, conf `0.0`) signal low confidence, while `Laya` scores `1.84` (`0.62` conf) — all three safely route to `"review"` under the application-owned policy gate.
- **When to choose which:**
  - **`laya_mlx_demo`**: Ultra-fast, private, offline text decisions on Apple Silicon under 512 tokens.
  - **`vlx_decide_demo`**: Offline/self-hosted workloads needing stronger reasoning, long contexts, up to 255 options, or multimodal (image/video/GUI/robotics) grounding.
  - **`typesafe_jev_demo`**: Zero-infrastructure, low-latency hosted API with first-class typed Python SDK (`Noul`, `Choice`, `Score`) and built-in retries.

## Python Examples

### `laya_mlx_demo`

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

> **Tip:** Use `dtype="float32"` for closer agreement with upstream FP32 arithmetic. The source weights themselves are FP16.

### `vlx_decide_demo`

```python
from vlx_decide_demo.loader import load_model

model = load_model()
answers = model.decide(
    {
        "state": "I was billed twice. Please refund the duplicate today.",
        "questions": {
            "department": {
                "type": "choice",
                "instructions": "Which department should handle this request?",
                "criteria": {
                    "billing": "billing",
                    "technical": "technical",
                    "sales": "sales",
                },
            },
            "refund": {
                "type": "noul",
                "instructions": "Does the customer ask for money back?",
            },
        },
    }
)
print(answers)
```

### `typesafe_jev_demo`

```python
from dotenv import load_dotenv
from typesafe_sdk import Choice, Noul, TypeSafeClient

load_dotenv()
with TypeSafeClient() as client:
    response = client.system_one(
        state="I was billed twice. Please refund the duplicate today.",
        questions={
            "department": Choice(
                instructions="Which department should handle this request?",
                criteria={
                    "billing": "billing",
                    "technical": "technical",
                    "sales": "sales",
                },
            ),
            "refund": Noul(
                instructions="Does the customer ask for money back?",
            ),
        },
    )
print(response.answers)
```

## Validation & Benchmarks

### `laya-mlx`

Tested locally on Apple M3 Max, 40-core GPU, 128 GB unified memory, macOS 27.2, Python 3.12.13 and MLX 0.32.2:

- FP16 agrees with upstream PyTorch MPS FP32 on the argmax of **63/63** decision distributions across 16 cases (max calibrated probability diff: **0.0054443**).
- **100 repeated calls** produced finite, deterministic public outputs with **0 bytes** MLX active-memory growth.
- See the [laya-mlx performance report & benchmarks](https://github.com/mizorewww/laya-mlx/blob/main/BENCHMARKS.md) for raw timing samples.

### `VLX-Decide-1.0-2B`

- Official benchmarks report **97 ms** median latency on NVIDIA CUDA GPUs with fused `causal_conv1d` and `flash-linear-attention` kernels ([arXiv:2612.11416](https://arxiv.org/abs/2612.11416)).
- On macOS, `vlx_decide_demo` runs via PyTorch MPS (or CPU fallback) using reference PyTorch implementations (~1.3–4.1 s per call on M1 Max).

#### Official MADI₆ Benchmark (Self-Reported)

**MADI (Multimodal Agent Decision Index)** is a held-out benchmark of **4,400 image and video decision scenarios** introduced by OmAI Lab to evaluate grounded, single-pass decision models. **MADI₆** aggregates performance (out of 100) across six grounded capabilities:

1. Perception and counting
2. Referential grounding
3. Spatial understanding
4. Temporal understanding
5. Action and state understanding
6. Motion and trajectory selection

| Model | MADI₆ Score (/ 100) |
| --- | --- |
| **VLX-Decide-1.0-2B** | **80.4** |
| Gemini 3.8 Flash | 70.4 |
| Jev 1.14 | 64.8 |
| GPT-6 Luna Decisions | 47.4 |

> *Note: Self-reported from the official [VLX-Decide-1.0-2B model card](https://huggingface.co/omlab/VLX-Decide-1.0-2B) on 4,400 image/video decision tasks; compares MADI₆ only and does not represent all text-only tasks or deployment environments.*

![MADI6 Official Benchmark](assets/madi6-benchmark.png)

### `TypeSafe Jev`

- Measured end-to-end HTTPS latency from macOS: **107–209 ms** per `system_one` call (including network RTT), with zero local compute or memory overhead.
- Policy routing logic (`route_decision` in `jev_ticket_workflow.py`) is pure Python over typed dataclasses and can be unit-tested offline with zero API calls.

## Provenance and Limits

### `laya-mlx`

- **Source checkpoint:** `convaiinnovations/laya` at `c5d78730f3493e4fe16d61507ef4b78eef7318cf` ([NandhaKishorM/laya](https://github.com/NandhaKishorM/laya)).
- **Limits:** 512-token total context shared across input state, questions, and options; independent FP16 MLX port without retraining.

### `VLX-Decide-1.0-2B`

- **Source checkpoint:** [omlab/VLX-Decide-1.0-2B](https://huggingface.co/omlab/VLX-Decide-1.0-2B) ([om-ai-lab/VLX-Decide](https://github.com/om-ai-lab/VLX-Decide)).
- **Limits:** Requires ~4.4 GB memory in BF16; lacks fused CUDA/Triton kernels on macOS MPS.

### `TypeSafe Jev`

- **Service & SDK:** [TypeSafe Docs](https://docs.typesafe.ai/introduction), `typesafe-sdk`.
- **Limits:** Requires internet connectivity and a valid `TYPESAFE_API_KEY`; usage is subject to API rate limits and billing.

## License

- **This repository & Laya:** Apache-2.0. Original Laya models and code are by Convai Innovations and contributors.
- **VLX-Decide-1.0-2B:** [OmAI Model License v1.0](https://huggingface.co/omlab/VLX-Decide-1.0-2B/blob/main/LICENSE) by OmAI Lab.
- **TypeSafe Jev:** Proprietary hosted API; `typesafe-sdk` client subject to TypeSafe's terms of service.
