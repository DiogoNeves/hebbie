"""KV Binding experiment:
- Create K nonce country→capital pairs
- Baseline: query all with empty prompt
- Teach: stream facts forward-only with Hebbian updates
- Re-query with empty prompt; compute EM and mean Δ log-prob
- Optional: inject distractors; conflicting overwrites; ablations
"""
import argparse, random, math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from hebbian_mem.wrap_gpt2 import instrument_model_with_hebb, set_gate_all, hebbian_update_all, zero_fast_all
from hebbian_mem.tasks.kv_data import make_pairs, make_lines
from hebbian_mem.utils import token_logprob, clear_kv_cache_kwargs

torch.set_grad_enabled(False)

def ask(model, tok, q):
    ids = tok(q, return_tensors="pt").input_ids
    out = model(input_ids=ids, **clear_kv_cache_kwargs())
    return out.logits[:, -1, :]

def teach_stream(model, tok, sentences, adapters, gate=1.0):
    for s in sentences:
        ids = tok(s, return_tensors="pt").input_ids
        past = None
        for t in range(ids.shape[1]):
            out = model(input_ids=ids[:, :t+1], use_cache=True, past_key_values=past)
            past = out.past_key_values
            set_gate_all(adapters, gate)
            hebbian_update_all(adapters)

def exact_match(answer: str, pred_topk: list):
    return answer in pred_topk

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--lessons", type=int, default=2)
    ap.add_argument("--gate", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()
    for p in model.parameters(): p.requires_grad_(False)

    adapters = instrument_model_with_hebb(model, max_wrap=6, eta=8e-4, decay=5e-3, oja=0.1, cap=1e-2)

    pairs = make_pairs(args.k)
    facts, queries, answers = make_lines(pairs)

    # Baseline
    lps0, tops0 = [], []
    for q, a in zip(queries, answers):
        logits = ask(model, tok, q)
        lps0.append(token_logprob(tok, logits, a))
        topk = torch.topk(torch.log_softmax(logits, dim=-1), k=args.topk, dim=-1).indices[0].tolist()
        tops0.append(tok.decode(topk))
    print({"baseline_mean_logprob": sum(lps0)/len(lps0)})

    # Teach (forward-only)
    for _ in range(args.lessons):
        teach_stream(model, tok, facts, adapters, gate=args.gate)

    # Re-query
    lps1, em = [], 0
    for q, a in zip(queries, answers):
        logits = ask(model, tok, q)
        lps1.append(token_logprob(tok, logits, a))
        pred_id = int(torch.argmax(logits, dim=-1)[0])
        pred_tok = tok.decode([pred_id])
        if a in pred_tok:
            em += 1
    mean_delta = (sum(lps1)/len(lps1)) - (sum(lps0)/len(lps0))
    print({"after_lessons_mean_logprob": sum(lps1)/len(lps1), "delta": mean_delta, "EM": em/len(answers)})

if __name__ == "__main__":
    main()
