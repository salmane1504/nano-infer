import pytest
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, pre_tokenizers

from nano_infer.tokenizer import Tokenizer


@pytest.fixture
def tokenizer() -> Tokenizer:
    vocab = {"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "<eos>": 5, "<eos2>": 6, "\ufffd": 7}
    backend = HFTokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens(["<eos>", "<eos2>"])
    return Tokenizer(backend, None, None, "<eos>", [5, 6])
