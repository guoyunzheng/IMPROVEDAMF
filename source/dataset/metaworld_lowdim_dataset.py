from typing import Dict
import torch
import numpy as np
import copy
from source.common.pytorch_util import dict_apply
from source.common.replay_buffer import ReplayBuffer
from source.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from source.model.common.normalizer import LinearNormalizer
from source.dataset.base_dataset import BaseLowdimDataset

class MetaworldLowdimDataset(BaseLowdimDataset):
    def __init__(self,
            task,
            horizon=1,
            pad_before=0,
            pad_after=0,
            obs_key='obs',
            action_key='action',
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            action_history_steps=0,
            ):
        super().__init__()
        if type(action_history_steps) is not int or not 0 <= action_history_steps < horizon:
            raise ValueError("action_history_steps must be an integer in [0, horizon)")
        self.action_history_steps = action_history_steps
        zarr_path = f"data/demos/metaworld/{task}/demo.zarr"
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=[obs_key, action_key])

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask,
            )
        self.obs_key = obs_key
        self.action_key = action_key
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=~self.train_mask,
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        # If pad mask is neede, we must augment replay buffer when creating normalization params
        data = self._sample_to_data(self.replay_buffer)

        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer[self.action_key])

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):

        data = {
            'obs': sample[self.obs_key], # T, D_o
            'action': sample[self.action_key], # T, D_a
        }

        return data

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)

        if self.action_history_steps:
            # Derive the current decision from the original episode indices.
            # sample_sequence repeats the first expert action for left padding;
            # those copies must never be used as previously issued commands.
            buffer_start, _, sample_start, _, _, episode = self.sampler.indices[idx]
            decision = int(buffer_start - sample_start + self.action_history_steps)
            episode_start = int(self.replay_buffer.episode_ends[episode - 1]) if episode else 0
            episode_end = int(self.replay_buffer.episode_ends[episode])
            if not episode_start <= decision < episode_end:
                raise ValueError("History sample has no valid current decision in its episode")
            history = np.zeros((self.action_history_steps, data['action'].shape[-1]),
                               dtype=data['action'].dtype)
            first = max(episode_start, decision - self.action_history_steps)
            count = decision - first
            if count:
                history[-count:] = self.replay_buffer[self.action_key][first:decision]
            data['past_action'] = history

        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data
