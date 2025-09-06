# Hebbian Fast Weights as Online Memory (Forward‑Pass Learning)

This project demonstrates **online learning without backprop** by attaching **Hebbian fast weights** to a frozen language model (e.g. DistilGPT‑2). The fast weights act like an **ephemeral memory** that updates on the **forward pass** only. You can teach the model new facts by *showing* them during inference, then query later with an empty prompt and still get the answer — until the fast weights decay or are reset.

## Highlights
- Forward‑only, three‑factor **Hebbian update** (pre, post, gate) with Oja stabilisation and decay
- Drop‑in wrapper for `nn.Linear` layers (`HebbWrappedLinear`)
- Runnable demos:
  - **Interactive Teach**: Q → wrong → teacher sentence → Q → right
  - **Nonce KV Binding**: invent countries & capitals, write them once, then query without context
  - **Object Location**: teach “The key is in the kitchen.” and re‑query later
  - **Chat with Hebb**: interactive REPL with forward‑pass learning and fast‑weight save/load
- Clear **controls** to prove no backprop or KV‑cache tricks are involved

> This package is intentionally lightweight and illustrative. It may require minor fixes depending on your PyTorch/HF versions.

## Quick Start
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run Demos
- Interactive teach (forward‑pass learning):
  ```bash
  python hebbian_mem/run_interactive_teach.py
  ```
- Nonce KV binding (A/B style):
  ```bash
  python hebbian_mem/run_kv_binding.py --k 16 --lessons 2
  ```
- Object location (two‑session validation):
  ```bash
  python hebbian_mem/run_object_location.py --model distilgpt2 --device cpu
  ```
- Chat with Hebbian fast weights (REPL):
  ```bash
  python hebbian_mem/run_chat_hebb.py --model distilgpt2 --device cpu --load
  # Commands in the REPL: :save, :reset, :quit
  ```

Tips
- GPU: install a CUDA build of PyTorch and pass `--device cuda`.
- Models: any HF `AutoModelForCausalLM` should work; defaults to `distilgpt2`.

## Repo Layout
```
hebbian_mem/
  __init__.py
  hebb_adapter.py
  wrap_gpt2.py
  utils.py
  persistence.py
  tasks/
    kv_data.py
    object_location.py
  run_interactive_teach.py
  run_kv_binding.py
  run_object_location.py
  run_chat_hebb.py
```
