<div align="center">

<h1>Head Forcing: Long Autoregressive Video Generation via Head Heterogeneity</h1>

<p>
  <a href="https://scholar.google.com/citations?user=dKA-qXUAAAAJ"><strong>Jiahao Tian</strong></a><sup>1</sup> &nbsp;&middot;&nbsp;
  <a href="https://wangywust.github.io/"><strong>Yiwei Wang</strong></a><sup>2</sup> &nbsp;&middot;&nbsp;
  <a href="https://wchengad.github.io/"><strong>Wei Cheng</strong></a><sup>3</sup> &nbsp;&middot;&nbsp;
  <a href="https://www.skicyyu.org/"><strong>Gang Yu</strong></a><sup>3</sup> &nbsp;&middot;&nbsp;
  <a href="https://icoz69.github.io/"><strong>Chi Zhang</strong></a><sup>1&#9993;</sup>
</p>

<p>
  <sup>1</sup>AGI Lab, Westlake University &nbsp;&nbsp;&nbsp;
  <sup>2</sup>University of California at Merced &nbsp;&nbsp;&nbsp;
  <sup>3</sup>StepFun
</p>

<p>
  <a href="https://arxiv.org/abs/2605.14487"><img src="https://img.shields.io/badge/AAAI-2027-4b44ce?style=flat-square" alt="AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2605.14487"><img src="https://img.shields.io/badge/arXiv-2605.14487-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://jiahaotian-sjtu.github.io/headforcing.github.io/"><img src="https://img.shields.io/badge/Project-Page-0097e6?style=flat-square&logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://github.com/JiahaoTian-sjtu/HeadForcing"><img src="https://img.shields.io/badge/Code-HeadForcing-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2ea44f?style=flat-square" alt="License"></a>
</p>

</div>

---

**Head Forcing** is a **training-free** KV-cache management framework for long autoregressive video diffusion models. By recognizing that attention heads naturally specialize into **local**, **anchor**, and **memory** roles, Head Forcing assigns tailored cache budgets to each head type, equips memory heads with a dynamically updated hierarchical (fast + episodic) memory, and applies head-wise temporal RoPE re-encoding. Without any additional training, it extends 5-second pretrained AR video DiTs to minute-level single-prompt and multi-prompt interactive video generation.

<p align="center">
  <img src="assets/pipeline.png" width="96%" alt="Head Forcing Overview">
</p>

## News
- **AAAI 2027**: *Head Forcing* has been accepted to **AAAI 2027**!
- **Project Page**: Video demos and qualitative comparisons are available on our [Project Page](https://jiahaotian-sjtu.github.io/headforcing.github.io/).
- **Code Release**: Official inference code, fused Triton kernels, and precomputed head profiles for **Self-Forcing** and **LongLive-1.3B** are now available.

## Highlights
- **Heterogeneous Head-wise KV Cache**: Prunes redundant history on *local* heads, pins initial structural frames on *anchor* heads, and concentrates long-range capacity on *memory* heads.
- **Hierarchical Fast & Episodic Memory**: Combines a short sliding *fast memory* with a scene-novelty-gated *episodic memory* and prompt-guided token compression upon overflow.
- **Head-wise RoPE & Fused Triton Kernels**: Caches spatially encoded keys, re-encodes contiguous per-head temporal RoPE on the fly, and packs all heads into a single variable-length FlashAttention call.

## Quick Start

### 1. Installation

```bash
git clone https://github.com/JiahaoTian-sjtu/HeadForcing.git
cd HeadForcing

conda create -n head-forcing python=3.10 -y
conda activate head-forcing
pip install -r requirements.txt
```

> Tested on Linux with NVIDIA GPUs, CUDA 12.x, PyTorch, Triton, and `flash-attn`. If `flash-attn` needs source compilation, run `pip install flash-attn --no-build-isolation` after installing `torch`.

### 2. Download Checkpoints

```bash
pip install "huggingface_hub[cli]"

# Base Wan2.1-T2V-1.3B (text encoder, VAE, config)
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B

# Self-Forcing DMD checkpoint
huggingface-cli download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir .

# (Optional) LongLive-1.3B checkpoint & LoRA
huggingface-cli download Efficient-Large-Model/LongLive-1.3B models/longlive_base.pt models/lora.pt --local-dir checkpoints/LongLive-1.3B
```

### 3. Inference

```bash
# Single-prompt 60s video generation (Self-Forcing + Head Forcing)
python inference.py --config configs/self_forcing.yaml

# Multi-prompt 60s interactive generation (Self-Forcing + Head Forcing)
python inference.py --config configs/self_forcing_interactive.yaml

# Multi-prompt 60s interactive generation (LongLive-1.3B + Head Forcing)
python inference.py --config configs/longlive_interactive.yaml
```

- Single-prompt (`.txt`) and multi-prompt interactive (`.jsonl`) modes are selected automatically from `data_path` (e.g., `prompts/demo.txt`, `prompts/demo.jsonl`, `prompts/interactive_benchmark.jsonl`).
- Low-VRAM offloading automatically activates when free GPU memory is below 40 GB.
- Multi-GPU batch inference:
  ```bash
  torchrun --nproc_per_node=4 inference.py --config configs/self_forcing_interactive.yaml --data_path prompts/interactive_benchmark.jsonl
  ```
- Core GPU unit tests:
  ```bash
  python -m unittest discover -s tests -p "test_*.py" -v
  ```

## Citation

If you find this work useful, please consider citing:

```bibtex
@inproceedings{tian2027headforcing,
  title     = {Head Forcing: Long Autoregressive Video Generation via Head Heterogeneity},
  author    = {Tian, Jiahao and Wang, Yiwei and Cheng, Wei and Yu, Gang and Zhang, Chi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## Acknowledgements

Built upon [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), [LongLive](https://github.com/NVlabs/LongLive), and [MemFlow](https://github.com/KlingTeam/MemFlow). We thank the authors for their open-source contributions.
