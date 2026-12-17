import pytest
import torch

from resilientml.data.corpus import Vocabulary, Windows
from resilientml.models.transformer import GPT, Model


def test_alignment():
    v = Vocabulary(" abc")
    assert v.decode(v.encode("abc c")) == "abc c"
    data = Windows(torch.arange(12), 4)
    x, y, i = data[1]
    assert (len(data), i) == (2, 1) and x.tolist() == [4, 5, 6, 7] and y.tolist() == [5, 6, 7, 8]
    with pytest.raises(IndexError):
        data[2]


def test_decoder():
    m = GPT(Model(layers=1, dim=16), 6).eval()
    x = torch.randint(6, (2, 8))
    z, l = m(x, x)
    assert m.token.weight is m.head.weight and z.shape == (2, 8, 6)
    assert torch.allclose(l, torch.nn.functional.cross_entropy(z.transpose(1, 2), x))
    x[:, 5:] = 0
    assert torch.equal(z[:, :5], m(x)[0][:, :5])
    assert m.generate(x, 2, top_k=1).shape == (2, 10)


def test_splits(tmp_path):
    from resilientml.config import load
    from resilientml.data.corpus import corpus

    c = load("configs/cpu_smoke.yaml")
    path = tmp_path / "custom.txt"
    path.write_text("a" * 900 + "b" * 100)
    c.dataset.path = str(path)
    _v, train, val = corpus(c, tmp_path)
    assert train.tokens.sum() == 0 and val.tokens.sum() == 100
    path.write_text("z" * 1000)
    with pytest.raises(ValueError, match="checksum"):
        corpus(c)
