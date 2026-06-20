"""LoRA helpers for ALPM functional-effect merge experiments."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import re
from typing import Iterable, Iterator, Sequence

import torch


_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def parse_int_list(spec: str) -> tuple[int, ...]:
    values: list[int] = []
    for item in str(spec).split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise ValueError("empty integer list")
    return tuple(values)


def parse_name_list(spec: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in str(spec).split(",") if item.strip())
    if not values:
        raise ValueError("empty name list")
    return values


def layer_index_from_module_name(name: str) -> int | None:
    match = _LAYER_RE.search(str(name))
    return None if match is None else int(match.group(1))


def module_leaf_name(name: str) -> str:
    return str(name).rsplit(".", 1)[-1]


class MergeLoRALinear(torch.nn.Module):
    """A mergeable LoRA wrapper around an existing Linear module."""

    def __init__(self, base: torch.nn.Linear, *, rank: int, alpha: float) -> None:
        super().__init__()
        if not isinstance(base, torch.nn.Linear):
            raise TypeError("MergeLoRALinear only wraps torch.nn.Linear")
        self.base = base
        self.rank = int(rank)
        if self.rank <= 0:
            raise ValueError("rank must be positive")
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.enabled = True
        self.lora_down = torch.nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_up = torch.nn.Linear(self.rank, base.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.lora_down.weight, a=5**0.5)
        torch.nn.init.zeros_(self.lora_up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        delta = self.lora_up(self.lora_down(x.float())) * self.scale
        return base_out + delta.to(dtype=base_out.dtype, device=base_out.device)

    def merge_into_base(self) -> None:
        delta = (self.lora_up.weight.float() @ self.lora_down.weight.float()) * self.scale
        with torch.no_grad():
            self.base.weight.add_(delta.to(dtype=self.base.weight.dtype, device=self.base.weight.device))
        self.enabled = False


@dataclass(frozen=True)
class WrappedLoRA:
    name: str
    module: MergeLoRALinear


def _get_parent_module(root: torch.nn.Module, module_name: str) -> tuple[torch.nn.Module, str]:
    parent = root
    parts = module_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def install_lora_adapters(
    model: torch.nn.Module,
    *,
    layers: Sequence[int],
    target_modules: Sequence[str],
    rank: int,
    alpha: float,
) -> list[WrappedLoRA]:
    layer_set = {int(x) for x in layers}
    target_set = {str(x) for x in target_modules}
    candidates: list[str] = []
    for name, module in model.named_modules():
        layer = layer_index_from_module_name(name)
        if layer is None or layer not in layer_set:
            continue
        if module_leaf_name(name) not in target_set:
            continue
        if isinstance(module, torch.nn.Linear):
            candidates.append(name)
    wrapped: list[WrappedLoRA] = []
    for name in candidates:
        parent, child = _get_parent_module(model, name)
        current = getattr(parent, child)
        if isinstance(current, MergeLoRALinear):
            wrapped.append(WrappedLoRA(name=name, module=current))
            continue
        wrapper = MergeLoRALinear(current, rank=int(rank), alpha=float(alpha))
        wrapper.to(device=current.weight.device)
        setattr(parent, child, wrapper)
        wrapped.append(WrappedLoRA(name=name, module=wrapper))
    if not wrapped:
        raise ValueError(
            f"no Linear modules matched layers={sorted(layer_set)} target_modules={sorted(target_set)}"
        )
    return wrapped


def lora_parameters(wrapped: Iterable[WrappedLoRA]) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    for item in wrapped:
        params.extend([item.module.lora_down.weight, item.module.lora_up.weight])
    return params


def lora_state_dict(wrapped: Iterable[WrappedLoRA]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for item in wrapped:
        state[f"{item.name}.lora_down.weight"] = item.module.lora_down.weight.detach().cpu()
        state[f"{item.name}.lora_up.weight"] = item.module.lora_up.weight.detach().cpu()
    return state


def load_lora_state_dict(wrapped: Iterable[WrappedLoRA], state: dict[str, torch.Tensor]) -> None:
    missing: list[str] = []
    for item in wrapped:
        down_key = f"{item.name}.lora_down.weight"
        up_key = f"{item.name}.lora_up.weight"
        if down_key not in state or up_key not in state:
            missing.extend([key for key in (down_key, up_key) if key not in state])
            continue
        item.module.lora_down.weight.data.copy_(state[down_key].to(item.module.lora_down.weight.device))
        item.module.lora_up.weight.data.copy_(state[up_key].to(item.module.lora_up.weight.device))
    if missing:
        raise KeyError(f"missing LoRA state keys: {missing[:6]}")


def set_lora_enabled(wrapped: Iterable[WrappedLoRA], enabled: bool) -> None:
    for item in wrapped:
        item.module.enabled = bool(enabled)


@contextmanager
def lora_enabled(wrapped: Iterable[WrappedLoRA], enabled: bool) -> Iterator[None]:
    items = list(wrapped)
    previous = [item.module.enabled for item in items]
    set_lora_enabled(items, enabled)
    try:
        yield
    finally:
        for item, old in zip(items, previous, strict=True):
            item.module.enabled = old


def merge_lora_into_base(wrapped: Iterable[WrappedLoRA]) -> None:
    for item in wrapped:
        item.module.merge_into_base()
