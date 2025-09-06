import os
from typing import Iterable, Dict

import torch


def save_fast_weights(adapters: Iterable, path: str):
    """Save fast-weight matrices for all adapters to a single file.

    Each adapter is expected to have attribute `_wrapped_name` identifying its module path,
    and attribute `adapter.W_fast` as a Parameter (HebbianAdapter fast weight matrix).
    """
    state: Dict[str, torch.Tensor] = {}
    count = 0
    for a in adapters:
        name = getattr(a, "_wrapped_name", None)
        if not name:
            continue
        state[name] = a.adapter.W_fast.detach().cpu().clone()
        count += 1

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"type": "hebb_fast_weights", "tensors": state}, path)
    return count


def load_fast_weights(adapters: Iterable, path: str, strict: bool = False):
    """Load fast-weight matrices for adapters from file.

    Matches by `_wrapped_name`. If `strict`, raises on missing/mismatched shapes; otherwise skips.
    """
    blob = torch.load(path, map_location="cpu")
    if not isinstance(blob, dict) or blob.get("type") != "hebb_fast_weights":
        raise ValueError("Invalid fast-weights file format")

    tensors: Dict[str, torch.Tensor] = blob.get("tensors", {})
    name_to_adapter = {getattr(a, "_wrapped_name", f"{i}"): a for i, a in enumerate(adapters)}

    matched = 0
    for name, tensor in tensors.items():
        a = name_to_adapter.get(name)
        if a is None:
            if strict:
                raise KeyError(f"No adapter named {name}")
            continue
        if tuple(a.adapter.W_fast.shape) != tuple(tensor.shape):
            if strict:
                raise ValueError(
                    f"Shape mismatch for {name}: file {tuple(tensor.shape)} vs model {tuple(a.adapter.W_fast.shape)}"
                )
            continue
        a.adapter.W_fast.copy_(tensor.to(a.adapter.W_fast.device))
        matched += 1
    return matched, len(tensors)
