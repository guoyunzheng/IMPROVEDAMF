"""History-source AMF: causal data, real Transformer gradients and CPU training.

The rollout protocol test uses the production runner loop with a synthetic env;
it does not measure MetaWorld success rates or CUDA performance.
Run in the project environment: python -m unittest discover -s tests -p test_action_source.py
"""
import ast
import collections
import copy
import json
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch
import tqdm

from source.common.pytorch_util import dict_apply
from source.common.replay_buffer import ReplayBuffer
from source.common.trajectory_smoothness import aggregate_smoothness_stats
from source.dataset.metaworld_lowdim_dataset import MetaworldLowdimDataset
from source.env_runner.base_lowdim_runner import BaseLowdimRunner
from source.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from source.policy.adaptive_mean_flow_transformer_lowdim_policy import AdaptiveMeanFlowTransformerLowdimPolicy
from source.workspace.train_mean_flow_lowdim_workspace import TrainMeanFlowLowdimWorkspace


ROOT = Path(__file__).resolve().parents[1]


def policy(**kwargs):
    options = dict(action_dim=4, obs_dim=21, horizon=6, n_obs_steps=3,
                   n_action_steps=1, n_layer=1, n_head=2, n_emb=8,
                   p_drop_emb=0., p_drop_attn=0., time_cond='AdaLNZero',
                   action_source='history', t_start=.4, t_end=1.)
    options.update(kwargs)
    result = AdaptiveMeanFlowTransformerLowdimPolicy(**options)
    normalizer = LinearNormalizer()
    normalizer['action'] = SingleFieldLinearNormalizer.create_manual(
        scale=torch.tensor([2., 3., 4., 5.]), offset=torch.tensor([.5, 1., 1.5, 2.]),
        input_stats_dict={key: torch.ones(4) for key in ('min', 'max', 'mean', 'std')})
    normalizer['obs'] = SingleFieldLinearNormalizer.create_identity()
    result.set_normalizer(normalizer)
    return result


def replay():
    result = ReplayBuffer.create_empty_numpy()
    rng = np.random.default_rng(5)
    for episode in range(3):
        result.add_episode(dict(obs=rng.normal(size=(14, 21)).astype(np.float32),
                                action=(np.arange(56).reshape(14, 4) / 100 + episode).astype(np.float32)))
    return result


class SingleThreadTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)


class HistoryDataTests(SingleThreadTests):
    def test_history_is_strictly_causal_zero_padded_and_episode_local(self):
        buffer = replay()
        with patch.object(ReplayBuffer, 'copy_from_path', return_value=buffer):
            dataset = MetaworldLowdimDataset('reach', horizon=6, pad_before=2,
                                            action_history_steps=2, val_ratio=.34)
        for split in (dataset, dataset.get_validation_dataset()):
            for index, row in enumerate(split.sampler.indices):
                start, _, pad, _, _, episode = row
                decision = int(start - pad + 2)
                episode_start = int(buffer.episode_ends[episode - 1]) if episode else 0
                item = split[index]
                expected = np.zeros((2, 4), dtype=np.float32)
                for position, command_index in enumerate(range(decision - 2, decision)):
                    if command_index >= episode_start:
                        expected[position] = buffer['action'][command_index]
                np.testing.assert_array_equal(item['past_action'].numpy(), expected)
                # Changing the current/future labels must never change the source.
                saved = buffer['action'][decision:decision + 4].copy()
                buffer['action'][decision:decision + 4] = 12345.
                np.testing.assert_array_equal(split[index]['past_action'].numpy(), expected)
                buffer['action'][decision:decision + 4] = saved
                if decision == episode_start:
                    self.assertTrue(torch.equal(item['past_action'], torch.zeros(2, 4)))
                    self.assertFalse(torch.equal(item['action'][:2], item['past_action']))
        self.assertEqual(set(dataset.get_normalizer().params_dict.keys()), {'obs', 'action'})

    def test_default_dataset_contract_is_unchanged(self):
        with patch.object(ReplayBuffer, 'copy_from_path', return_value=replay()):
            dataset = MetaworldLowdimDataset('reach', horizon=6, pad_before=2)
        self.assertEqual(set(dataset[0]), {'obs', 'action'})


class ActionSourcePolicyTests(SingleThreadTests):
    def setUp(self):
        super().setUp()
        self.batch = dict(obs=torch.randn(4, 6, 21), action=torch.randn(4, 6, 4),
                          past_action=torch.randn(4, 2, 4))

    def test_source_preserves_prefix_and_holds_last_physical_command(self):
        model = policy()
        history = torch.tensor([[[1., 2., 3., 4.], [5., 6., 7., 8.]]])
        raw = torch.cat((history, history[:, -1:].expand(-1, 4, -1)), dim=1)
        torch.testing.assert_close(model.history_source(history), model.normalizer['action'].normalize(raw))
        # A neutral physical command is not generally zero after standardization.
        zero_source = model.history_source(torch.zeros_like(history))
        torch.testing.assert_close(zero_source, model.normalizer['action'].normalize(torch.zeros_like(raw)))
        self.assertTrue((zero_source != 0).all())

    def test_first_call_and_refresh_never_draw_gaussian_noise(self):
        model = policy(refresh_every=1).eval()
        obs = dict(obs=self.batch['obs'], past_action=self.batch['past_action'])
        captured = []
        def sample(trajectory, times, *args, **kwargs):
            captured.append((trajectory.clone(), times.clone()))
            return trajectory
        with patch.object(model, 'conditional_sample', side_effect=sample), patch(
                'torch.randn_like', side_effect=AssertionError('unexpected Gaussian source')):
            for _ in range(2):
                model.predict_action(obs)
        expected = model.history_source(obs['past_action'])
        for source, times in captured:
            torch.testing.assert_close(source, expected)
            torch.testing.assert_close(times, torch.ones_like(times))

    def test_warm_start_shifts_by_executed_chunk_and_mixes_new_source(self):
        model = policy(n_action_steps=2).eval()
        obs = dict(obs=self.batch['obs'], past_action=self.batch['past_action'])
        previous = torch.arange(96.).reshape(4, 6, 4)
        model.prev_action_pred = previous.clone()
        def sample(trajectory, times, *args, **kwargs):
            shifted = torch.cat((previous[:, 2:], previous[:, -1:].expand(-1, 2, -1)), dim=1)
            expected = times[..., None] * model.history_source(obs['past_action']) + (1-times[..., None]) * shifted
            torch.testing.assert_close(trajectory, expected)
            self.assertTrue((times < 1).any())
            return trajectory
        with patch.object(model, 'conditional_sample', side_effect=sample):
            output = model.predict_action(obs)
        self.assertEqual(output['action'].shape, (4, 2, 4))
        model.reset()
        self.assertIsNone(model.prev_action_pred)
        self.assertEqual(model.steps_since_refresh, 0)

    def test_multistep_sampler_integrates_each_interval_once(self):
        model = policy(num_inference_steps=3)
        source = torch.ones(2, 6, 4)
        initial_t = torch.linspace(.2, 1., 6).repeat(2, 1)
        times = []
        def velocity(z, t, r, cond):
            times.append((t.clone(), r.clone()))
            return torch.ones_like(z)
        with patch.object(model, 'model_call', side_effect=velocity):
            output = model.conditional_sample(source, initial_t, torch.zeros_like(source),
                                               torch.zeros_like(source, dtype=torch.bool))
        torch.testing.assert_close(output, source - initial_t[..., None])
        torch.testing.assert_close(times[0][0], initial_t)
        torch.testing.assert_close(times[-1][1], torch.zeros_like(initial_t))
        for before, after in zip(times, times[1:]):
            torch.testing.assert_close(before[1], after[0])

    def test_fm_training_path_uses_history_for_both_state_and_velocity(self):
        model = policy(flow_ratio=1.)
        source = model.history_source(self.batch['past_action'])
        target = model.normalizer['action'].normalize(self.batch['action'])
        def velocity(z, t, r, cond):
            torch.testing.assert_close(z, (1-t[..., None])*target + t[..., None]*source)
            return source - target
        with patch.object(model, 'model_call', side_effect=velocity), patch(
                'torch.randn_like', side_effect=AssertionError('unexpected Gaussian source')):
            self.assertEqual(model.compute_loss(self.batch).item(), 0.)

    def test_real_transformer_backward_for_fm_mf_and_both_kmf_targets(self):
        for target, ratio in [('meanflow', 1.), ('meanflow', .2),
                               ('kmf_midpoint', .2), ('kmf_learnable', .2)]:
            with self.subTest(target=target, ratio=ratio):
                model = policy(mf_target_type=target, flow_ratio=ratio)
                optimizer = model.get_optimizer(0., .001, (.9, .95))
                before = model.model.head.weight.detach().clone()
                loss = model.compute_loss(self.batch)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
                optimizer.step()
                self.assertFalse(torch.equal(before, model.model.head.weight))

    def test_gaussian_mode_ignores_extra_dataset_history(self):
        model = policy(action_source='gaussian')
        torch.manual_seed(7)
        np.random.seed(7)
        original = model.compute_loss({k: self.batch[k] for k in ('obs', 'action')})
        rng = torch.get_rng_state()
        torch.manual_seed(7)
        np.random.seed(7)
        extra = model.compute_loss(self.batch)
        torch.testing.assert_close(original, extra, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_explicit_history_contract_and_optional_perturbation(self):
        model = policy()
        with self.assertRaisesRegex(ValueError, 'past_action'):
            model.predict_action({'obs': self.batch['obs']})
        with self.assertRaisesRegex(ValueError, 'action_history_steps'):
            model.compute_loss({k: self.batch[k] for k in ('obs', 'action')})
        with self.assertRaises(ValueError):
            model.history_source(torch.zeros(4, 3, 4))
        model.history_source_noise_std = .05
        with patch('torch.randn_like', side_effect=lambda x: torch.ones_like(x)):
            noisy = model.history_source(self.batch['past_action'])
        model.history_source_noise_std = 0.
        torch.testing.assert_close(noisy, model.history_source(self.batch['past_action']) + .05)


class RunnerProtocolTests(SingleThreadTests):
    def test_real_runner_uses_only_issued_commands_and_resets_each_episode_batch(self):
        # Load the production run method without importing an absent simulator.
        path = ROOT / 'source/env_runner/metaworld_lowdim_runner.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == 'async_env_info_to_list']
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        nodes += [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run']
        namespace = dict(globals(), BaseLowdimPolicy=object)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        for chunk_size in (1, 2):
            histories = []
            class CommandPolicy:
                action_source = 'history'
                n_obs_steps, action_dim = 4, 4
                n_action_steps = chunk_size
                device, dtype = torch.device('cpu'), torch.float32
                def reset(self):
                    self.calls = 0
                def predict_action(self, obs):
                    histories.append(obs['past_action'].clone())
                    self.calls += 1
                    return dict(action=torch.full((1, chunk_size, 4), float(self.calls)),
                                action_pred=torch.full((1, 8, 4), 999.))
            class Env:
                def call_each(self, *args, **kwargs):
                    pass
                def reset(self):
                    self.steps = 0
                    return np.zeros((1, 4, 21), dtype=np.float32)
                def step(self, action):
                    self.steps += 1
                    return (np.zeros((1, 4, 21), dtype=np.float32), [0.],
                            [self.steps == 3], [{'time_step': [self.steps]}])
                def render(self):
                    return [None]
                def call(self, *args):
                    return [[0., 1.]]
            runner = SimpleNamespace(env=Env(), env_fns=[None], env_init_fn_dills=[b'a', b'b'],
                env_seeds=[0, 1], env_prefixs=['test/', 'test/'], n_latency_steps=0,
                n_obs_steps=4, n_action_steps=chunk_size, max_steps=6, tqdm_interval_sec=1e9,
                save_trajectories=False)
            namespace['run'](runner, CommandPolicy())
            expected = torch.zeros(1, 3, 4)
            for index in range(3):
                torch.testing.assert_close(histories[index], expected)
                torch.testing.assert_close(histories[index + 3], expected)
                expected = torch.cat((expected, torch.full((1, chunk_size, 4), float(index+1))), dim=1)[:, -3:]
            runner.n_latency_steps = 1
            with self.assertRaisesRegex(ValueError, 'n_latency_steps=0'):
                namespace['run'](runner, CommandPolicy())


class SyntheticRunner(BaseLowdimRunner):
    def run(self, model):
        model.reset()
        with torch.no_grad():
            result = model.predict_action(dict(obs=torch.zeros(2, 3, 21), past_action=torch.zeros(2, 2, 4)))
        assert torch.isfinite(result['action']).all()
        return {'test/mean_score': 0.}


class WorkspaceIntegrationTests(SingleThreadTests):
    def test_config_real_cpu_training_ema_validation_sampling_and_checkpoint(self):
        with hydra.initialize_config_dir(version_base=None, config_dir=str(ROOT / 'source/config')):
            cfg = hydra.compose(config_name='train_action_adaptive_mean_flow_transformer_lowdim_workspace',
                overrides=['horizon=6', 'n_obs_steps=3', 'policy.n_layer=1', 'policy.n_head=2',
                           'policy.n_emb=8', 'policy.p_drop_attn=0', 'training.device=cpu',
                           'training.num_epochs=2', 'training.max_train_steps=2', 'training.max_val_steps=1',
                           '++training.flow_ratio_schedule.fm_only_epochs=1',
                           'dataloader.batch_size=2', 'dataloader.num_workers=0', 'dataloader.persistent_workers=false',
                           'val_dataloader.batch_size=2', 'val_dataloader.num_workers=0',
                           'val_dataloader.persistent_workers=false', 'training.sample_every=1'])
        OmegaConf.resolve(cfg)
        self.assertEqual(cfg.task.dataset.action_history_steps, 2)
        self.assertEqual(cfg.task.name, 'pick-out-of-hole_lowdim')
        instantiate = hydra.utils.instantiate
        def create(config, **kwargs):
            if config.get('_target_', '').endswith('MetaworldLowdimRunner'):
                return SyntheticRunner(kwargs['output_dir'])
            return instantiate(config, **kwargs)
        parent = ROOT / 'data/test_action_source'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as output, patch.object(
                ReplayBuffer, 'copy_from_path', return_value=replay()), patch(
                'hydra.utils.instantiate', side_effect=create), patch(
                'source.workspace.train_mean_flow_lowdim_workspace.wandb',
                SimpleNamespace(init=lambda **kw: SimpleNamespace(log=lambda *a, **k: None),
                                config=SimpleNamespace(update=lambda *a, **k: None))):
            workspace = TrainMeanFlowLowdimWorkspace(cfg, output_dir=output)
            workspace.run()
            workspace._saving_thread.join()
            rows = [json.loads(line) for line in (Path(output) / 'logs.json.txt').read_text().splitlines()]
            self.assertEqual({row['fm_ratio'] for row in rows}, {1., .2})
            epochs = [row for row in rows if 'val_loss' in row]
            self.assertEqual(len(epochs), 2)
            for row in epochs:
                self.assertTrue(np.isfinite(row['train_loss']))
                self.assertTrue(np.isfinite(row['val_loss']))
                self.assertTrue(np.isfinite(row['train_action_mse_error']))
            restored = TrainMeanFlowLowdimWorkspace(cfg, output_dir=output)
            restored.load_checkpoint()
            self.assertEqual(restored.model.action_source, 'history')
            self.assertEqual(restored.epoch, 2)
            for name, value in workspace.ema_model.state_dict().items():
                torch.testing.assert_close(value, restored.ema_model.state_dict()[name])
            wrong_cfg = copy.deepcopy(cfg)
            wrong_cfg.policy.action_source = 'gaussian'
            incompatible = TrainMeanFlowLowdimWorkspace(wrong_cfg, output_dir=output)
            with self.assertRaisesRegex(ValueError, 'different action_source'):
                incompatible.load_checkpoint()


if __name__ == '__main__':
    unittest.main()
