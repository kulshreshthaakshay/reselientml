"""Verified Tiny Shakespeare cache and disjoint next-token windows."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import torch
from torch.utils.data import Dataset

from resilientml.config import Config
from resilientml.records import atomic, write

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


@dataclass(frozen=True)
class Vocabulary:
    """Stable Unicode codepoint ordering."""

    chars: str
    version: int = 1

    def encode(self, text: str) -> list[int]:
        """Reject unknown characters."""
        ids = {c: i for i, c in enumerate(self.chars)}
        return [ids[c] for c in text]

    def decode(self, tokens: list[int]) -> str:
        """Reconstruct text from character indices."""
        return "".join(self.chars[i] for i in tokens)


class Windows(Dataset):
    """Adjacent examples share only their boundary token."""

    def __init__(self, tokens: torch.Tensor, context: int):
        self.tokens, self.context = tokens, context

    def __len__(self) -> int:
        return max(0, (len(self.tokens) - 1) // self.context)

    def __getitem__(self, i: int) -> tuple:
        if not 0 <= i < len(self):
            raise IndexError(i)
        j = i * self.context
        chunk = self.tokens[j : j + self.context + 1]
        return chunk[:-1], chunk[1:], i


def corpus(c: Config, root: Path | None = None) -> tuple[Vocabulary, Windows, Windows]:
    """Only the supervisor may populate the cache. Pin custom local corpora by digest."""
    path = Path(c.dataset.path).resolve()
    download = not path.exists()
    if download:
        if root is None or path != Path("data-cache/input.txt").resolve():
            raise FileNotFoundError(path)
        with urlopen(URL, timeout=20) as response:
            raw = response.read(2_000_000)
    else:
        raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if ((download or path == Path("data-cache/input.txt").resolve()) and digest != DIGEST) or (
        c.dataset.sha256 and c.dataset.sha256 != digest
    ):
        raise ValueError("Dataset checksum mismatch")
    text = raw.decode("utf8")
    vocab = Vocabulary("".join(sorted(set(text))))
    if len(vocab.chars) < 2 or "\x00" in text:
        raise ValueError("Invalid text corpus")
    tokens = torch.tensor(vocab.encode(text), dtype=torch.long)
    cut = len(tokens) * 9 // 10
    train, val = Windows(tokens[:cut], c.model.context), Windows(tokens[cut:], c.model.context)
    if len(train) < c.training.batch_size * c.distributed.world_size or not len(val):
        raise ValueError("Dataset too short for batch, context or validation")
    if root is not None:
        if download:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic(path, raw)
        c.dataset.path, c.dataset.sha256 = str(path), digest
        write(root / "tokenizer.json", asdict(vocab))
    return vocab, train, val
