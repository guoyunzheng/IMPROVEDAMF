"""Reproducible low-dimensional training, validation and checkpoint recovery."""

from contextlib import contextmanager
import random

import numpy as np
import torch


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


@contextmanager
def isolated_rng(seed):
    """Evaluation and validation must not consume the training random stream."""
    state = capture_rng()
    try:
        random.seed(seed)
        np.random.seed(seed)
        # Do not queue a CUDA seed change before CUDA has been initialized.
        # Such a lazy seed cannot be undone by restoring only the CPU RNG.
        torch.random.default_generator.manual_seed(seed)
        if state['cuda'] is not None:
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        restore_rng(state)


def epoch_batch_sizes(dataset_size, batch_size, drop_last=False, max_train_steps=None):
    """Actual batches consumed per epoch, including a partial final batch."""
    if dataset_size <= 0 or batch_size <= 0:
        raise ValueError("Training dataset and batch size must be positive")
    sizes = [batch_size] * (dataset_size // batch_size)
    if not drop_last and dataset_size % batch_size:
        sizes.append(dataset_size % batch_size)
    if max_train_steps is not None:
        if type(max_train_steps) is not int or max_train_steps <= 0:
            raise ValueError("max_train_steps must be a positive integer or null")
        sizes = sizes[:max_train_steps]
    if not sizes:
        raise ValueError("Training dataloader contains no batches")
    return sizes
