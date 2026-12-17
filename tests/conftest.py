"""Keep CPU tests fast and deterministic on many-core hosts."""

import torch

torch.set_num_threads(1)
