# Hebbian Fast Weights as Online Memory (Forward‑Pass Learning)

This project demonstrates **online learning without backprop** by attaching **Hebbian fast weights** to a frozen language model (e.g. DistilGPT‑2). The fast weights act like an **ephemeral memory** that updates on the **forward pass** only. You can teach the model new facts by *showing* them during inference, then query later with an empty prompt and still get the answer — until the fast weights decay or are reset.

## Highlights
- Forward‑only, three‑factor **Hebbian update** (pre, post, gate) with Oja stabilisation and decay
- Drop‑in wrapper for `nn.Linear` layers (`HebbWrappedLinear`)
- Two runnable experiments (sketches):
  - **Interactive Teach**: Q → wrong → teacher sentence → Q → right
  - **Nonce KV Binding**: invent countries & capitals, write them once, then query without context
- Clear **controls** to prove no backprop or KV‑cache tricks are involved

> This package is intentionally lightweight and illustrative. It may require minor fixes depending on your PyTorch/HF versions.

## Quick Start (sketch)
```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

# 1) Interactive teach demo (forward‑pass learning)
python hebbian_mem/run_interactive_teach.py

# 2) Nonce KV binding with A/B controls
python hebbian_mem/run_kv_binding.py --k 16 --lessons 2
```
If you use a GPU, set `CUDA_VISIBLE_DEVICES=...` as usual.

## Repo layout
```
hebbian_mem_pkg/
  README.md
  INSIGHTS.md
  requirements.txt
  hebbian_mem/
    __init__.py
    hebb_adapter.py
    wrap_gpt2.py
    utils.py
    tasks/
      kv_data.py
    run_interactive_teach.py
    run_kv_binding.py
```
