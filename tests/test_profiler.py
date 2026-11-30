import pytest
import torch

from nano_infer.config import ModelConfig
from nano_infer.engine import Engine
from nano_infer.models import build_model
from nano_infer.profiler import CATEGORIES, MemoryProfiler
from nano_infer.tokenizer import Tokenizer

CONFIG = ModelConfig(
    model_type="llama",
    vocab_size=8,
    hidden_size=8,
    intermediate_size=16,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    max_position_embeddings=32,
)


@pytest.fixture
def engine(tokenizer: Tokenizer) -> Engine:
    tokenizer.eos_token_ids.clear()
    torch.manual_seed(4)
    return Engine(build_model(CONFIG).eval(), tokenizer, prefill_chunk_size=2)


def test_report_attributes_memory_without_changing_generation(engine: Engine) -> None:
    expected = list(engine.generate_tokens([1, 2, 3], max_new_tokens=5))
    with MemoryProfiler(engine) as profiler:
        assert list(engine.generate_tokens([1, 2, 3], max_new_tokens=5)) == expected
        # A second request reuses the memory of the first one's freed cache.
        assert list(engine.generate_tokens([1, 2, 3], max_new_tokens=5)) == expected
    report = profiler.report()

    storages = {id(t.untyped_storage()): t.nbytes for t in [*engine.model.parameters(), *engine.model.buffers()]}
    assert report.components["weights"]["peak"] == sum(storages.values())
    assert report.model_dtype == "float32"

    capacity = 3 + 5 - 1
    bytes_per_token = 2 * CONFIG.num_hidden_layers * CONFIG.num_key_value_heads * CONFIG.head_dim * 4
    assert report.kv_cache == {
        "peak_allocated_bytes": capacity * bytes_per_token,
        "capacity_tokens": capacity,
        "bytes_per_token": bytes_per_token,
        "peak_used_tokens": capacity,
        "peak_used_bytes": capacity * bytes_per_token,
    }
    assert report.components["kv_cache"]["allocated_total"] == 2 * capacity * bytes_per_token
    assert report.tokens == {"requests": 2, "prompt": 6, "generated": 10, "prefill_passes": 4, "decode_passes": 8}

    for category in ("activations", "temporaries", "logits", "sampling"):
        assert report.components[category]["peak"] > 0, category
    assert report.peak_bytes == sum(report.components[c]["at_peak"] for c in CATEGORIES)
    assert report.peak_bytes >= report.components["weights"]["peak"] + report.kv_cache["peak_allocated_bytes"]
    assert "Peak KV cache" in report.format() and report.to_dict()["tokens"]["generated"] == 10


def test_stop_restores_engine_even_after_a_rejected_request(engine: Engine) -> None:
    with pytest.raises(ValueError, match="context length"), MemoryProfiler(engine) as profiler:
        list(engine.generate_tokens([1], max_new_tokens=40))
    assert profiler.report().tokens["requests"] == 0
    assert not {"generate_tokens", "_prefill", "_decode"} & engine.__dict__.keys()
    assert "make_cache" not in engine.model.__dict__
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in engine.model.modules())
