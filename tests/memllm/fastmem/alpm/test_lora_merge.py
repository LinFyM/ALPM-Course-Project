from __future__ import annotations

import torch

from src.training.fastmem.alpm.lora_merge import (
    install_lora_adapters,
    load_lora_state_dict,
    lora_enabled,
    lora_state_dict,
    merge_lora_into_base,
)


class TinyAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)
        self.o_proj = torch.nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x))


class TinyLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = TinyAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.self_attn(x)


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyLayer(), TinyLayer()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


def test_lora_wrapper_is_initially_noop_and_can_be_disabled() -> None:
    torch.manual_seed(1)
    model = TinyModel()
    x = torch.randn(2, 3, 4)
    before = model(x)
    wrapped = install_lora_adapters(model, layers=(1,), target_modules=("q_proj", "o_proj"), rank=2, alpha=4.0)

    assert [item.name for item in wrapped] == [
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.o_proj",
    ]
    assert torch.allclose(model(x), before)

    with torch.no_grad():
        wrapped[0].module.lora_up.weight.fill_(0.25)
    changed = model(x)
    assert not torch.allclose(changed, before)

    with lora_enabled(wrapped, False):
        assert torch.allclose(model(x), before)
    assert torch.allclose(model(x), changed)


def test_lora_state_load_and_physical_merge_match_enabled_output() -> None:
    torch.manual_seed(2)
    model_a = TinyModel()
    model_b = TinyModel()
    model_b.load_state_dict(model_a.state_dict())
    x = torch.randn(1, 2, 4)
    wrapped_a = install_lora_adapters(model_a, layers=(0,), target_modules=("q_proj",), rank=2, alpha=2.0)
    with torch.no_grad():
        wrapped_a[0].module.lora_down.weight.fill_(0.1)
        wrapped_a[0].module.lora_up.weight.fill_(0.2)
    expected = model_a(x)

    state = lora_state_dict(wrapped_a)
    wrapped_b = install_lora_adapters(model_b, layers=(0,), target_modules=("q_proj",), rank=2, alpha=2.0)
    load_lora_state_dict(wrapped_b, state)
    assert torch.allclose(model_b(x), expected)

    merge_lora_into_base(wrapped_b)
    assert torch.allclose(model_b(x), expected, atol=1e-6)
