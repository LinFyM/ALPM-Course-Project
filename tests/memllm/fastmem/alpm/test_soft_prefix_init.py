from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch


def _load_soft_prefix_module():
    repo = Path(__file__).resolve().parents[4]
    path = repo / "scripts/training/fastmem/alpm/run_soft_prefix_alpm.py"
    spec = importlib.util.spec_from_file_location("run_soft_prefix_alpm_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Encoding:
    def __init__(self, input_ids: list[int]) -> None:
        self.input_ids = input_ids


class _Tokenizer:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def __call__(self, text: str, *, add_special_tokens: bool = False) -> _Encoding:
        assert add_special_tokens is False
        ids: list[int] = []
        for tok in text.split():
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab) + 1
            ids.append(self.vocab[tok])
        return _Encoding(ids)


class _ToyModel:
    def __init__(self, vocab_size: int = 64, hidden_size: int = 5) -> None:
        self.emb = torch.nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            values = torch.arange(vocab_size * hidden_size, dtype=torch.float32).reshape(vocab_size, hidden_size)
            self.emb.weight.copy_(values)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.emb


def test_source_cue_initialization_does_not_read_target_text() -> None:
    module = _load_soft_prefix_module()
    assert hasattr(module, "init_from_source_cues")

    tokenizer = _Tokenizer()
    model = _ToyModel()
    rows_a = [{"alpm_slot_index": 1, "value_prompt_text": "source alpha beta gamma", "target_text": "target one"}]
    rows_b = [{"alpm_slot_index": 1, "value_prompt_text": "source alpha beta gamma", "target_text": "target two changed"}]

    mem_a = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    mem_b = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    module.init_from_source_cues(mem_a, rows_a, tokenizer, model, noise=0.0)
    module.init_from_source_cues(mem_b, rows_b, tokenizer, model, noise=0.0)

    assert torch.allclose(mem_a.z[1], mem_b.z[1])
    assert torch.count_nonzero(mem_a.z[1]).item() > 0
    assert torch.count_nonzero(mem_a.z[0]).item() == 0


def test_writer_source_initialization_uses_unmasked_source_field() -> None:
    module = _load_soft_prefix_module()
    assert hasattr(module, "init_from_writer_sources")

    tokenizer = _Tokenizer()
    model = _ToyModel()
    rows_a = [
        {
            "alpm_slot_index": 1,
            "value_prompt_text": "masked cue [MASK]",
            "source_text_for_writer": "unmasked source contains answer",
            "target_text": "answer one",
        }
    ]
    rows_b = [
        {
            "alpm_slot_index": 1,
            "value_prompt_text": "masked cue [MASK]",
            "source_text_for_writer": "unmasked source contains answer",
            "target_text": "answer two changed",
        }
    ]
    rows_c = [
        {
            "alpm_slot_index": 1,
            "value_prompt_text": "masked cue [MASK]",
            "source_text_for_writer": "different source contains answer",
            "target_text": "answer one",
        }
    ]

    mem_a = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    mem_b = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    mem_c = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    module.init_from_writer_sources(mem_a, rows_a, tokenizer, model, noise=0.0)
    module.init_from_writer_sources(mem_b, rows_b, tokenizer, model, noise=0.0)
    module.init_from_writer_sources(mem_c, rows_c, tokenizer, model, noise=0.0)

    assert torch.allclose(mem_a.z[1], mem_b.z[1])
    assert not torch.allclose(mem_a.z[1], mem_c.z[1])


def test_writer_source_gap_initialization_uses_extracted_gap_field() -> None:
    module = _load_soft_prefix_module()
    assert hasattr(module, "init_from_writer_source_gaps")

    tokenizer = _Tokenizer()
    model = _ToyModel()
    rows_a = [
        {
            "alpm_slot_index": 1,
            "writer_source_gap_text": "gap answer",
            "source_text_for_writer": "source gap answer context",
            "target_text": "target one",
        }
    ]
    rows_b = [
        {
            "alpm_slot_index": 1,
            "writer_source_gap_text": "gap answer",
            "source_text_for_writer": "source gap answer context",
            "target_text": "target two changed",
        }
    ]
    rows_c = [
        {
            "alpm_slot_index": 1,
            "writer_source_gap_text": "different gap",
            "source_text_for_writer": "source gap answer context",
            "target_text": "target one",
        }
    ]

    mem_a = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    mem_b = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    mem_c = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    module.init_from_writer_source_gaps(mem_a, rows_a, tokenizer, model, noise=0.0)
    module.init_from_writer_source_gaps(mem_b, rows_b, tokenizer, model, noise=0.0)
    module.init_from_writer_source_gaps(mem_c, rows_c, tokenizer, model, noise=0.0)

    assert torch.allclose(mem_a.z[1], mem_b.z[1])
    assert not torch.allclose(mem_a.z[1], mem_c.z[1])


def test_writer_source_gap_token_initialization_matches_target_token_style_without_target_text() -> None:
    module = _load_soft_prefix_module()
    assert hasattr(module, "init_from_writer_source_gap_token_positions")

    tokenizer = _Tokenizer()
    model = _ToyModel()
    rows_gap = [
        {
            "alpm_slot_index": 1,
            "writer_source_gap_text": "gap answer token",
            "target_text": "unrelated target should not be read",
        }
    ]
    rows_same_gap_changed_target = [
        {
            "alpm_slot_index": 1,
            "writer_source_gap_text": "gap answer token",
            "target_text": "different target still ignored",
        }
    ]
    rows_target_equivalent = [{"alpm_slot_index": 1, "target_text": "gap answer token"}]

    mem_gap = module.SoftPrefixMemory(num_slots=3, prefix_tokens=4, hidden_size=5, scale=1.0)
    mem_gap_changed_target = module.SoftPrefixMemory(num_slots=3, prefix_tokens=4, hidden_size=5, scale=1.0)
    mem_target_equivalent = module.SoftPrefixMemory(num_slots=3, prefix_tokens=4, hidden_size=5, scale=1.0)
    module.init_from_writer_source_gap_token_positions(mem_gap, rows_gap, tokenizer, model, noise=0.0)
    module.init_from_writer_source_gap_token_positions(
        mem_gap_changed_target, rows_same_gap_changed_target, tokenizer, model, noise=0.0
    )
    module.init_from_targets(mem_target_equivalent, rows_target_equivalent, tokenizer, model, noise=0.0)

    assert torch.allclose(mem_gap.z[1], mem_gap_changed_target.z[1])
    assert torch.allclose(mem_gap.z[1], mem_target_equivalent.z[1])
    contract = module.init_contract("writer_source_gap_token_positions")
    assert contract["target_text_used_for_init"] is False
    assert contract["writer_source_gap_used_for_init"] is True


def test_target_token_initialization_changes_when_target_text_changes() -> None:
    module = _load_soft_prefix_module()

    tokenizer = _Tokenizer()
    model = _ToyModel()
    rows_a = [{"alpm_slot_index": 1, "value_prompt_text": "source alpha beta gamma", "target_text": "target one"}]
    rows_b = [{"alpm_slot_index": 1, "value_prompt_text": "source alpha beta gamma", "target_text": "target two changed"}]

    mem_a = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    mem_b = module.SoftPrefixMemory(num_slots=3, prefix_tokens=3, hidden_size=5, scale=1.0)
    module.init_from_targets(mem_a, rows_a, tokenizer, model, noise=0.0)
    module.init_from_targets(mem_b, rows_b, tokenizer, model, noise=0.0)

    assert not torch.allclose(mem_a.z[1], mem_b.z[1])


def test_train_hyperparameter_contract_records_core_knobs() -> None:
    module = _load_soft_prefix_module()
    assert hasattr(module, "train_hyperparameter_contract")

    args = SimpleNamespace(
        steps=80,
        batch_size=2,
        max_seq_len=192,
        lr=1e-5,
        margin=0.2,
        margin_weight=0.25,
        z_l2_weight=0.0,
        grad_clip=1.0,
        log_every=20,
        seed=1234,
    )

    assert module.train_hyperparameter_contract(args) == {
        "steps": 80,
        "batch_size": 2,
        "max_seq_len": 192,
        "lr": 1e-05,
        "margin": 0.2,
        "margin_weight": 0.25,
        "z_l2_weight": 0.0,
        "grad_clip": 1.0,
        "log_every": 20,
        "seed": 1234,
    }


def test_nonfinite_memory_guard_restores_last_finite_state(tmp_path: Path) -> None:
    module = _load_soft_prefix_module()
    assert hasattr(module, "memory_state_is_finite")
    assert hasattr(module, "clone_memory_state")
    assert hasattr(module, "restore_memory_state")

    memory = module.SoftPrefixMemory(num_slots=2, prefix_tokens=2, hidden_size=3, scale=1.0)
    with torch.no_grad():
        memory.z[1].fill_(0.25)

    last_finite = module.clone_memory_state(memory)
    assert module.memory_state_is_finite(memory) is True

    with torch.no_grad():
        memory.z[1, 0, 0] = float("nan")

    assert module.memory_state_is_finite(memory) is False
    module.restore_memory_state(memory, last_finite)
    assert module.memory_state_is_finite(memory) is True
    assert torch.allclose(memory.z[1], torch.full((2, 3), 0.25))

    with torch.no_grad():
        memory.z[1, 0, 0] = float("nan")

    try:
        module.save_state(tmp_path / "bad.pt", memory, {})
    except ValueError as exc:
        assert "nonfinite_memory_state" in str(exc)
    else:
        raise AssertionError("save_state accepted a non-finite memory state")
