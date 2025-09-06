"""Interactive chat with Hebbian fast-weight updates (no backprop).

Behavior:
- Loads a Hugging Face CausalLM and instruments a subset of MLP projections with Hebb adapters.
- On each user message, streams the text token-by-token with gate>0 and applies Hebbian updates.
- Generates a model reply without updates (no write during generation).
- Optionally saves fast weights to disk after each turn and can restore on start.

Commands during chat:
- :save              -> save fast weights now
- :reset             -> zero fast weights (forget)
- :quit / :exit      -> exit
"""
import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .wrap_gpt2 import instrument_model_with_hebb, set_gate_all, hebbian_update_all
from .persistence import save_fast_weights, load_fast_weights
from .utils import token_logprob, clear_kv_cache_kwargs


torch.set_grad_enabled(False)


def build_name_filter_for_model(model_type: str):
    mt = (model_type or "").lower()
    if mt in {"gpt2", "gpt_neo", "gptj"}:
        return None  # default matches GPT-2 MLPs
    targets = ("mlp", "gate_proj", "up_proj", "down_proj", "ff")

    def _f(name, module):
        import torch.nn as nn
        from transformers.pytorch_utils import Conv1D

        return isinstance(module, (nn.Linear, Conv1D)) and any(t in name.lower() for t in targets)

    return _f


@torch.no_grad()
def teach(model, tok, sentence: str, adapters, gate: float = 1.0):
    ids = tok(sentence, return_tensors="pt").input_ids.to(model.device)
    past = None
    for t in range(ids.shape[1]):
        out = model(input_ids=ids[:, : t + 1], use_cache=True, past_key_values=past)
        past = out.past_key_values
        set_gate_all(adapters, gate)
        hebbian_update_all(adapters)


@torch.no_grad()
def generate_reply(model, tok, history, use_chat_template: bool, max_new_tokens=64, stop_strings=None):
    # Encode prompt either via chat template or simple text prompt
    if use_chat_template and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        ids = tok.apply_chat_template(
            history,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
    else:
        # Fallback: plain text history
        parts = []
        for turn in history:
            role = turn.get("role", "User")
            content = turn.get("content", "")
            parts.append(f"{role}: {content}")
        parts.append("Assistant:")
        prompt = "\n".join(parts)
        ids = tok(prompt, return_tensors="pt").input_ids

    ids = ids.to(model.device)
    attn = torch.ones_like(ids, dtype=torch.long, device=ids.device)
    out = model.generate(
        input_ids=ids,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    gen = out[0, ids.shape[1]:]
    text = tok.decode(gen, skip_special_tokens=True)
    # Truncate when the model starts writing the next user turn
    if stop_strings is None:
        stop_strings = ["\nUser:", "\nyou>"]
    cut = len(text)
    for s in stop_strings:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gate", type=float, default=1.0)
    ap.add_argument("--max_wrap", type=int, default=6)
    ap.add_argument("--eta", type=float, default=8e-4)
    ap.add_argument("--decay", type=float, default=5e-3)
    ap.add_argument("--oja", type=float, default=0.1)
    ap.add_argument("--cap", type=float, default=1e-2)
    ap.add_argument("--save_path", default="hebb_state/fast_weights.pt")
    ap.add_argument("--no_chat_template", action="store_true", help="Disable auto chat-template formatting if the tokenizer provides one")
    ap.add_argument("--load", action="store_true", help="Load fast-weights state at start if available")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval().to(args.device)
    for p in model.parameters():
        p.requires_grad_(False)

    name_filter = build_name_filter_for_model(getattr(model.config, "model_type", None))
    adapters = instrument_model_with_hebb(
        model,
        name_filter=name_filter,
        max_wrap=args.max_wrap,
        eta=args.eta,
        decay=args.decay,
        oja=args.oja,
        cap=args.cap,
    )
    print({"wrapped_layers": len(adapters)})

    if args.load and os.path.exists(args.save_path):
        try:
            matched, total = load_fast_weights(adapters, args.save_path, strict=False)
            # Report a simple norm to show non-zero load
            total_norm = float(sum(a.adapter.W_fast.abs().sum().item() for a in adapters))
            print({"loaded_state": args.save_path, "matched": matched, "total": total, "sum_abs_W_fast": total_norm})
        except Exception as e:
            print({"load_error": str(e)})

    print("Type your message. Commands: :save, :reset, :quit")
    history = []  # list of {role, content}
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not msg:
            continue
        if msg in {":quit", ":exit"}:
            break
        if msg == ":reset":
            for a in adapters:
                a.zero_fast()
            print("[fast weights reset]")
            continue
        if msg == ":save":
            n = save_fast_weights(adapters, args.save_path)
            print(f"[saved {n} layers to {args.save_path}]")
            continue

        # Debug: probe token log-prob for a target answer
        if msg.startswith(":probe "):
            try:
                # Usage: :probe <question> || <answer>
                payload = msg[len(":probe "):]
                q, a = [s.strip() for s in payload.split("||", 1)]
                ids = tok(q, return_tensors="pt").input_ids.to(model.device)
                out = model(input_ids=ids, **clear_kv_cache_kwargs())
                lp = token_logprob(tok, out.logits[:, -1, :], a)
                print({"probe_logprob": float(lp), "answer": a})
            except Exception as e:
                print({"probe_error": str(e), "hint": "Use :probe <question> || <answer>"})
            continue

        if msg == ":stat":
            total = float(sum(a.adapter.W_fast.abs().sum().item() for a in adapters))
            mx = float(max(a.adapter.W_fast.abs().max().item() for a in adapters))
            print({"sum_abs_W_fast": total, "max_abs": mx})
            continue

        # Teach on user input (forward-only updates)
        teach(model, tok, msg, adapters, gate=args.gate)

        # Update structured history and use chat template if available
        history.append({"role": "user", "content": msg})
        use_template = (not args.no_chat_template) and hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None)

        # Generate a reply without updates; stop at user markers in fallback mode
        reply = generate_reply(
            model,
            tok,
            history[-4:],  # keep recent context short
            use_chat_template=bool(use_template),
            stop_strings=["\nUser:", "\nyou>", "\nUSER:"] if not use_template else None,
        )
        print(f"assistant> {reply}")
        history.append({"role": "assistant", "content": reply})

        # Save fast weights after each turn
        try:
            save_fast_weights(adapters, args.save_path)
        except Exception as e:
            print({"save_error": str(e)})


if __name__ == "__main__":
    main()
