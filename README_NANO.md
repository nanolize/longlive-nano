<p>
  <img src="https://raw.githubusercontent.com/NVlabs/LongLive/949a935b34b19c0a6f6a88ddea62fd7ac3dff192/assets/LongLive-logo.png" alt="LongLive" width="460" />
</p>

# longlive-nano

[![nanolized by nanolize](https://img.shields.io/badge/nanolized_by-nanolize-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/)
[![Upstream](https://img.shields.io/badge/upstream-NVlabs%2FLongLive%40949a935b-050607?style=flat&labelColor=16181B)](https://github.com/NVlabs/LongLive/tree/949a935b34b19c0a6f6a88ddea62fd7ac3dff192)
[![Source Tokens](https://img.shields.io/badge/source_tokens-%E2%88%9272.3%25-76B900?style=flat&labelColor=050607)](#2-size--scope-breakdown)
[![Behavior Checks](https://img.shields.io/badge/behavior_checks-36%2F36_pass-76B900?style=flat&labelColor=050607)](#3-verification--benchmarks)
[![License](https://img.shields.io/badge/license-Apache--2.0-4C7614?style=flat&labelColor=050607)](LICENSE)
[![Verification Demo](https://img.shields.io/badge/demo-verification_report-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/results/longlive/)

A [*nanolize*](https://nvlabs.github.io/nanolize/) inference-only rewrite of [`NVlabs/LongLive`](https://github.com/NVlabs/LongLive/tree/949a935b34b19c0a6f6a88ddea62fd7ac3dff192) (`v1.0`, commit `949a935b`) — **72.3% fewer source tokens** (`53 → 29` Python files, `16,239 → 4,326` lines, **−73.4%**), keeping all **3 video generation inference modes** (Base, Interactive prompt switching, and Infinity long-video generation) and passing all **36 / 36 frozen behavior checks**.

> Size and verification results refer to the evaluated snapshot (`8bb62c40`). The public tests and contract scenarios now accept local checkpoint directories.

> The original upstream README is preserved in [`README.md`](README.md). To inspect the exact rewrite diff against the upstream snapshot, run `git diff 8a6b4309 8bb62c40` (the upstream snapshot and the rewrite, the first two commits of this repository).

---

## 1. Nanolization Summary

| Field | Value |
|---|---|
| **Upstream Repository** | [`NVlabs/LongLive`](https://github.com/NVlabs/LongLive) (`branch v1.0`) |
| **Base Commit** | [`949a935b34b19c0a6f6a88ddea62fd7ac3dff192`](https://github.com/NVlabs/LongLive/tree/949a935b34b19c0a6f6a88ddea62fd7ac3dff192) (`949a935b`) |
| **License** | Apache License 2.0 ([`LICENSE`](LICENSE)) |
| **Domain / Language** | Real-time interactive long video generation (LongLive-1.3B on Wan2.1-T2V-1.3B) · Python (PyTorch) |
| **Scope** | `selected` — **Inference-only** edition (Base, Interactive prompt switching, Infinity long-video, causal DiT/pipeline, FlashAttention, VAE, T5 text encoder, flow solvers, LoRA retained; training, `switch_causal_inference`, standalone Wan T2V/I2V with CLIP/XLM-RoBERTa, prompt extension, and `wan/distributed` omitted) |
| **Source Code Size** | **−72.3%** source tokens (combining rewrite & omitting unselected training modules) · `16,239 → 4,326` Python lines (**−73.4%**) · `53 → 29` Python files |
| **Kept Verbatim** | `10` config/example/script/license files (`.gitignore`, `LICENSE`, `configs/longlive_*.yaml`, `example/*`, `inference.sh`, `interactive_inference.sh`, `wan/modules/__init__.py`) |
| **Behavior Checks** | **36 / 36 passed** (`38` test & golden fixture files included under `tests/`: CPU unit tests, GPU end-to-end tests with `3` golden `.npz` baselines, and `33` contract/scenario/benchmark files under `tests/nanolize_contracts/`) |
| **Rewrite cost and wall time** | `$140.00` · `5h 59min` |
| **Interactive Demo** | [nvlabs.github.io/nanolize/results/longlive/](https://nvlabs.github.io/nanolize/results/longlive/) |

---

## 2. Size & Scope Breakdown

Measured across non-test source files (excluding `tests/`; tiktoken `cl100k_base`):

| Category | Files (Orig → Nano) | Lines (Orig → Nano) | Token Change |
|---|---:|---:|---:|
| **Python source code (excl. tests)** | 53 → 29 | 16,239 → 4,326 | **−72.3%** |
| **Preserved configs, examples & launch scripts** | 10 → 10 | — | 0.0% |

**What was kept & rewritten (inference core):**
- Entrypoints & launch scripts: `inference.py`, `interactive_inference.py`, `inference.sh`, `interactive_inference.sh`
- Causal inference pipelines: `pipeline/causal_inference.py`, `pipeline/interactive_causal_inference.py`
- Wan2.1 causal backbone, VAE, T5 text encoder, tokenizer, FlashAttention, and flow-matching solvers: `wan/modules/`, `wan/utils/`, `wan/configs/`
- Runtime utilities & LoRA: `utils/wan_wrapper.py`, `utils/lora_utils.py`, `utils/scheduler.py`, `utils/dataset.py`, `utils/memory.py`, `utils/distributed.py`, `utils/misc.py`

**What was omitted by choice (`scope=selected`):**
- Training scripts, trainers, model wrappers used only during training, `switch_causal_inference`, Wan standalone text-to-video / image-to-video pipelines (CLIP, XLM-RoBERTa), prompt extension, and `wan/distributed/`.

---

## 3. Verification & Benchmarks

### 3.1 Run Verification Summary (inference only)

| Verification Track | Result | Notes |
|---|---|---|
| **Frozen behavior checks** | **36 / 36 pass** | CPU unit tests (`tests/test_inference_units_cpu.py`), GPU end-to-end tests (`tests/test_inference_e2e_gpu.py` against `tests/golden/*.npz`), and `33` contract, scenario, and GPU benchmark files across 12 modules under `tests/nanolize_contracts/` |
| **GPU performance benchmark** | Included | `tests/nanolize_contracts/flash_attention_d45020a4/bench_flash_attention_gpu.py` |

### 3.2 Project-Page Demo Reference (H100 Video Equivalence & Speed)

The interactive project-page demo at [nvlabs.github.io/nanolize/results/longlive/](https://nvlabs.github.io/nanolize/results/longlive/) evaluates the code of this repository against the original at the same base branch (`NVlabs/LongLive` `v1.0`, `LongLive-1.3B` on `Wan2.1-T2V-1.3B`, single NVIDIA H100 in `bfloat16`).
- **Pre-encoder frame equivalence**: `5,730 / 5,730` frames bit-identical across all 3 modes (Base 30s / 477 frames, Interactive 60s / 957 frames with 5 prompt switches, Infinity 90s / 1,431 frames).
- **H100 speed**: Base `12.74 → 12.76 FPS` (`+0.2%`), Interactive `12.35 → 12.39 FPS` (`+0.4%`), Infinity `11.51 → 11.57 FPS` (`+0.6%`), single block generation `0.580 s → 0.582 s` (`+0.4%`); the original was run twice, and its two runs are `0.2%`–`0.3%` apart.
- Results for the published version (`−72.3%` source tokens, `36 / 36` frozen behavior checks).

---

## 4. Verification Scope & Known Gaps

*nanolize* reports verification outcomes and boundaries explicitly rather than claiming complete equivalence:

- **Scope (`selected`, inference-only)**: Training pipelines, dataset training code, `switch_causal_inference`, standalone Wan T2V/I2V (CLIP/XLM-RoBERTa), prompt extension, and `wan/distributed/` were intentionally omitted.
- **Hardware & weights**: GPU end-to-end and FlashAttention contract tests require an NVIDIA GPU (CUDA) and downloaded `LongLive-1.3B` / `Wan2.1-T2V-1.3B` model weights (not bundled in Git).
- **Golden baselines**: Pre-recorded compact reference tensors for Base, Interactive, and Infinity modes are included under `tests/golden/*.npz`.

---

## 5. Quick Start

### Installation

Requires Python 3.10+, PyTorch with CUDA, and FlashAttention.

```bash
git clone https://github.com/nanolize/longlive-nano.git
cd longlive-nano

python -m pip install -r requirements-inference.txt
```

### Basic Usage

After downloading `Wan2.1-T2V-1.3B` and `LongLive-1.3B` checkpoints per the upstream [`README.md`](README.md):

```bash
# Single-prompt long video generation (Base / Infinity)
bash inference.sh

# Interactive multi-prompt video generation
bash interactive_inference.sh
```

### Running Tests

Place the Wan checkpoint in `wan_models/Wan2.1-T2V-1.3B/` and the LongLive checkpoints in
`longlive_models/models/` under the repository root. To use other locations, set
`LONGLIVE_WAN_MODELS` to the parent of `Wan2.1-T2V-1.3B/` and `LONGLIVE_MODELS` to the parent
of `models/`. Put `longlive_base.pt` and `lora.pt` in `models/`. Standalone scenarios use the
same Wan path. Some CPU tests require the published weights.

```bash
# Run CPU unit tests and CPU contract tests
python -m pytest tests/test_inference_units_cpu.py tests/nanolize_contracts/lora_adapter_1fb4e530 tests/nanolize_contracts/fm_solvers_6e0f9cce

# Run full suite (requires NVIDIA GPU + checkpoints for GPU tests)
python -m pytest tests
```

---

## 6. Repository Layout & Differences from Upstream

### Layout

- `inference.py`, `interactive_inference.py`, `inference.sh`, `interactive_inference.sh` — Base, Infinity, and Interactive inference entrypoints
- `pipeline/` — Rewritten causal & interactive causal video generation pipelines
- `wan/` — Rewritten Wan2.1 causal DiT backbone, FlashAttention, VAE, T5 text encoder, tokenizer, and DPM/UniPC flow solvers
- `utils/` — Rewritten model wrapper, LoRA loader, scheduler, memory, dataset, and distributed helpers
- `configs/` & `example/` — Preserved inference YAML configs and example prompts
- `tests/` — CPU/GPU unit & end-to-end tests, `tests/golden/*.npz`, and `33` frozen contract/scenario/benchmark files under `tests/nanolize_contracts/`

### Key Differences from Upstream (`949a935b`)

- **Inference-only rewrite**: `53` upstream Python files distilled into `29` focused inference files (`16,239 → 4,326` lines, `−73.4%`; `−72.3%` source tokens) by rewriting inference modules from scratch and omitting training-only components.
- **Test & dependency scaffolding added**: `requirements-inference.txt`, `pytest.ini`, `tests/golden/*.npz`, and `tests/nanolize_contracts/` were added for reproducible verification.
- **Non-functional repo files trimmed**: `assets/`, training configs/scripts, and docs were removed during nanolization.
- **Preserved documentation**: Upstream [`README.md`](README.md) is kept at the repository root with a top notice linking here (with `assets/*` image links pointed at commit `949a935b`), and [`LICENSE`](LICENSE) is preserved verbatim.
- **Inspecting exact changes**: Commit 1 (`8a6b4309`) is the unmodified upstream snapshot at `949a935b`; Commit 2 (`8bb62c40`) applies the nanolized rewrite and documentation.

---

## 7. About *nanolize*, License & Citation

[*nanolize*](https://nvlabs.github.io/nanolize/) rewrites a repository from scratch into a nano one — cutting code tokens while preserving selected behaviors under frozen verification.

- **Project Page**: [nvlabs.github.io/nanolize/](https://nvlabs.github.io/nanolize/)
- **Documentation**: [ggeeyyi.github.io/nanolize-docs/](https://ggeeyyi.github.io/nanolize-docs/)
- **Organization**: [github.com/nanolize](https://github.com/nanolize)

### License & Attribution

This repository is a derivative work of [LongLive (`NVlabs/LongLive`)](https://github.com/NVlabs/LongLive) and remains licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). All original copyrights belong to NVIDIA Corporation and the LongLive authors.

### Citation

If you use this codebase, please cite the original **LongLive** paper (and optionally ***nanolize***):

```bibtex
@article{yang2025longlive,
  title         = {LongLive: Real-time Interactive Long Video Generation},
  author        = {Shuai Yang and Wei Huang and Ruihang Chu and Yicheng Xiao and Yuyang Zhao and Xianbang Wang and Muyang Li and Enze Xie and Yingcong Chen and Yao Lu and Song Han and Yukang Chen},
  year          = {2025},
  eprint        = {2509.22622},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}

@techreport{nanolize2026,
  title  = {nanolize Code with Agents},
  author = {{nanolize Contributors}},
  year   = {2026}
}
```
