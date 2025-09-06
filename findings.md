# Findings: Hebbian Fast-Weight Adapters

## What it does
- Wraps selected `nn.Linear` layers of a Hugging Face causal LM with a non‑trainable fast‑weight adapter (`HebbianAdapter`).
- Base weights are frozen; only a separate `W_fast` matrix updates online during the forward pass via a three‑factor Hebbian rule with Oja stabilisation and decay.
- Teaching is done by streaming a teacher sentence token‑by‑token and applying updates at each step; querying clears the KV cache so effects persist in fast weights, not attention cache.

## How it works (key pieces)
- `hebbian_mem/hebb_adapter.py`:
  - `HebbianAdapter.update()`: normalises pre/post activations, computes `ΔW ≈ η·(postᵀ·pre) − η·α·(post²)·W_fast`, adds multiplicative decay, elementwise clamps to ±cap.
  - `HebbWrappedLinear`: replaces `nn.Linear`, computes `y = (W_base + W_fast)·x + b`, caches `(x, y)` for the next `update()`.
- `hebbian_mem/wrap_gpt2.py`: finds a subset of `nn.Linear` modules (default: MLP projections like `c_fc`) and replaces them with `HebbWrappedLinear`. Helpers: set gate, update all, zero fast weights.
- `run_interactive_teach.py`, `run_kv_binding.py`: demos for one‑pair and K‑pair nonce country→capital binding; load model/tokenizer via `AutoModelForCausalLM`/`AutoTokenizer`.

## Does it make sense?
- Conceptually sound: forward‑only updates, cache clearing between steps, base weights frozen, per‑token updates with gating. Resetting `W_fast` returns to baseline as expected.
- Implementation details look correct: shape handling collapses batch×seq, Oja stabilisation plus cap prevents blow‑up, replacing modules via parent traversal is safe.

## Gaps / Risks (actionable)
- Sequence scoring: `utils.token_logprob` sums log‑probs for all tokens of the answer using the same final‑step logits. This overestimates multi‑token answers. Prefer scoring only the first token or stepwise teacher‑forcing.
- Top‑k EM check: `run_kv_binding` compares a full answer string against a single decoded token; multi‑token answers will be undercounted. Consider first‑token EM or full sequence EM.
- Architecture filter: default `name_filter` is GPT‑2‑centric (`c_fc`, `mlp`). LLaMA/Mistral use `gate_proj`, `up_proj`, `down_proj`; no layers may be wrapped. Pass a custom filter per model family or add presets.
- Device handling: scripts run on CPU; if moving model to CUDA, also move token IDs and adapters.
- Gating policy: constant gate works; consider surprise‑ or regex‑based gating for fact spans.

## Using Hugging Face models
- Already supported: `--model` (or `MODEL_NAME`) accepts any HF identifier or local path, e.g.:
  - `python -m hebbian_mem.run_kv_binding --model distilgpt2`
  - `python -m hebbian_mem.run_interactive_teach` (defaults to `distilgpt2`)
- For non‑GPT‑2 architectures, provide a `name_filter` suited to the model (e.g., match `up_proj|gate_proj|down_proj` for LLaMA) so adapters are actually inserted.

## Recommended next steps
- Fix sequence scoring; add a first‑token metric alongside full‑sequence teacher‑forced log‑prob.
- Add architecture presets for layer selection; CLI flag to choose them.
- Optional: log per‑layer ‖ΔW_fast‖ and add controls from `INSIGHTS.md` to validate learning.

## Two‑Session Validation (small, quick)
- Feasibility: Yes with current KV setup. Treat “key → kitchen” as a key–value pair; clearing the KV cache already happens on every `ask()`, so improvements reflect fast‑weight memory, not cache.
- Protocol:
  1) Session A — Baseline then teach: call `ask()` (cleared cache); teach by streaming the fact 1–2× (gate=1.0); call `ask()` again (cleared cache) and record EM/Δ log‑prob.
  2) Session B — Fresh query: later in the same run, call `ask()` again with cleared cache. Expect retention (fast weights persist until `zero_fast_all`). Restarting Python will reset memory (no serialization yet).
- Commands (CPU, quick):
  - `python -m hebbian_mem.run_interactive_teach` (uses `distilgpt2`, K=1). The second printed metric (“after_two_lessons”) is your Session‑B‑style re‑ask with cleared cache; it should remain elevated until reset.
  - `python -m hebbian_mem.run_kv_binding --model distilgpt2 --k 1 --lessons 2` for a batched variant (nonce pairs). You can repeat the final query block to simulate a second session within the same run.
- Keep answers single‑token for speed/clarity (e.g., “kitchen”). If you later template “Where is the key?”, use teacher: “The key is in the kitchen.” and score first token of the answer.
- Caveat: Cross‑process persistence (true “new session” after restart) would require saving/loading `W_fast` (not implemented yet). Current validation demonstrates persistence across cache clears and time within a run.

## Confirmation & Efficiency
- Code confirmation: The current implementation performs Hebbian updates on the forward pass only. Base weights are frozen; adapters (`W_fast`) update via a three‑factor rule with Oja stabilisation and decay. No backpropagation or optimisers are used.
- Speed benefits: Updating small fast‑weight matrices during forward steps is significantly faster and lighter than running standard training loops (no gradient graph, no optimizer steps), enabling rapid interactive learning and evaluation.
