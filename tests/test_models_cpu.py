"""Runs the real sentence-transformers code paths with tiny random models built locally."""
import pytest

from src.storage.embeddings import Embedder, Reranker


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast
    root = tmp_path_factory.mktemp("m")
    (root / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *"abcdefghijklmnopqrstuvwxyz",
                                               *("##" + c for c in "abcdefghijklmnopqrstuvwxyz")]))
    tok = BertTokenizerFast(str(root / "vocab.txt"))
    cfg = dict(vocab_size=len(tok), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    for name, model in {"emb": BertModel(BertConfig(**cfg)),
                        "rank": BertForSequenceClassification(BertConfig(**cfg, num_labels=1))}.items():
        model.save_pretrained(root / name)
        tok.save_pretrained(root / name)
    return root


def test_embedder(tiny):
    e = Embedder(str(tiny / "emb"))
    vecs = e.embed(["hello world"] * 20)
    assert len(vecs) == 20 and len(vecs[0]) == 16 and abs(sum(x * x for x in vecs[0]) - 1) < 1e-2
    assert e.model.device.type == "cpu"


def test_reranker(tiny):
    r = Reranker(str(tiny / "rank"))
    assert len(r.score("a", ["b", "c"])) == 2 and r.score("a", []) == []
    assert next(r._model.model.parameters()).device.type == "cpu"
