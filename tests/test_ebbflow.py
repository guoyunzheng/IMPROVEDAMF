"""EbbFlow recipe, sampling and CPU training with synthetic demonstrations."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import hydra
import numpy as np
from omegaconf import OmegaConf
import torch

from scripts import train_metaworld_batch as launcher
from source.common.ebbflow import interval_horizon, left_anchored_times
from source.common.mean_flow_schedule import scheduled_flow_ratio
from source.common.replay_buffer import ReplayBuffer
from source.env_runner.base_lowdim_runner import BaseLowdimRunner
from source.policy.adaptive_mean_flow_transformer_lowdim_policy import AdaptiveMeanFlowTransformerLowdimPolicy
from source.workspace.train_mean_flow_lowdim_workspace import TrainMeanFlowLowdimWorkspace


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / 'batch_configs/metaworld_ebbflow.json'


def compose(recipe, output, extra=()):
    job = dict(task='reach', seed=42, output_dir=output)
    command = launcher.build_train_command(recipe, job)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(ROOT / 'source/config')):
        cfg = hydra.compose(config_name=recipe['config_name'], overrides=command[4:] + list(extra))
    OmegaConf.resolve(cfg)
    return cfg


class EbbFlowTests(unittest.TestCase):
    def test_resolved_experiment(self):
        recipe = launcher.load_config(RECIPE)
        self.assertEqual(len(set(recipe['tasks'])), 16)
        cfg = compose(recipe, 'example')
        self.assertEqual(cfg.training.interval_sampler, 'ebbflow')
        self.assertEqual(cfg.training.ebbflow_max_horizon, 1.)
        self.assertEqual(cfg.training.num_epochs, 300)
        self.assertEqual(cfg.dataloader.batch_size, 256)
        actual = [scheduled_flow_ratio(i, cfg.training.num_epochs, cfg.policy.flow_ratio,
                                       cfg.training.flow_ratio_schedule) for i in range(300)]
        self.assertEqual(actual, [1.] * 50 + [.5] * 250)
        self.assertEqual(cfg.task.env_runner.n_test, 50)

    def test_quadratic_schedule_and_controls(self):
        for step, expected in [(0, .2), (100000, .2), (225000, .4), (350000, 1.), (400000, 1.)]:
            self.assertAlmostEqual(interval_horizon('ebbflow', step, 400000), expected)
        self.assertAlmostEqual(interval_horizon('ebbflow', 1500, 3000), .328)
        self.assertEqual(interval_horizon('left_full', 1, 30), 1.)
        self.assertIsNone(interval_horizon('original', 1, 30))
        with self.assertRaises(ValueError):
            interval_horizon('invalid', 1, 30)
        with self.assertRaises(ValueError):
            left_anchored_times((10, 20), 1.1)

    def test_half_horizon_rescales_the_ramp_without_moving_the_endpoints(self):
        # Ten planned updates per epoch, including the initial 50 pure-FM epochs.
        for step, expected in [(500, .2), (750, .2), (1500, .248), (2000, .3333333333),
                               (2500, .4613333333), (2625, .5), (2999, .5)]:
            self.assertAlmostEqual(interval_horizon('ebbflow', step, 3000, max_horizon=.5), expected)
        for invalid in (.19, 1.1, True, float('nan')):
            with self.assertRaises(ValueError):
                interval_horizon('ebbflow', 0, 3000, max_horizon=invalid)
        for mode in ('original', 'left_full'):
            with self.assertRaises(ValueError):
                interval_horizon(mode, 0, 3000, max_horizon=.5)

    def test_left_anchored_coordinates(self):
        shape = (256, 20)
        for cap in (.2, .5, 1.):
            np.random.seed(42)
            t, r = left_anchored_times(shape, cap)
            a, b = 1. / (1. + np.exp(-np.random.RandomState(42).normal(-.4, 1., (2, *shape))))
            np.testing.assert_allclose(r, (1 - cap * a) * b, atol=1e-7)
            np.testing.assert_allclose(t - r, cap * a, atol=1e-7)
            self.assertTrue(((0 <= r) & (r < t) & (t <= 1) & (t - r <= cap)).all())
            self.assertGreater(t.max(), .9)

    def test_diagonal_times_are_unchanged_and_only_mf_is_capped(self):
        policy = AdaptiveMeanFlowTransformerLowdimPolicy(
            obs_dim=21, action_dim=4, horizon=20, n_obs_steps=10, n_action_steps=1,
            n_layer=1, n_head=2, n_emb=8, time_cond='AdaLNZero')
        for ratio, size in [(1., 256), (.5, 256), (.5, 5), (0., 4)]:
            policy.flow_ratio = ratio
            np.random.seed(123)
            old_t, old_r = policy.sample_t_r(size, 'cpu')
            stats = {}
            np.random.seed(123)
            t, r = policy.sample_t_r(size, 'cpu', interval_horizon=.2, interval_stats=stats)
            fm = (old_t == old_r).all(dim=1)
            self.assertEqual(fm.sum().item(), int(size * ratio))
            self.assertTrue(torch.equal(t[fm], old_t[fm]) and torch.equal(r[fm], t[fm]))
            if ratio < 1:
                h = (t - r)[~fm]
                self.assertTrue(((0 < h) & (h <= .2)).all())
                self.assertEqual(stats['fm_count'], int(size * ratio))
                self.assertEqual(stats['mf_count'], len(h))
                self.assertAlmostEqual(stats['mf_h_observed_max'], float(h.max()))
            else:
                self.assertEqual(stats, {})


class SyntheticRunner(BaseLowdimRunner):
    def run(self, model):
        model.reset()
        with torch.no_grad():
            result = model.predict_action({'obs': torch.zeros(2, model.n_obs_steps, 21)})
        assert torch.isfinite(result['action']).all()
        return {'test/mean_score': 0.}


class WorkspaceTests(unittest.TestCase):
    def test_cpu_training_switch_resume_and_held_out_evaluation(self):
        self.check_training(1.)

    def test_capped_training_and_resume(self):
        self.check_training(.5)

    def check_training(self, cap):
        recipe = launcher.load_config(RECIPE)
        if cap != 1.:
            recipe['ebbflow_max_horizon'] = cap
        recipe.update(num_epochs=4, mf_epochs=3, batch_size=4, gradient_accumulate_every=2)
        replay = ReplayBuffer.create_empty_numpy()
        rng = np.random.default_rng(5)
        for _ in range(3):
            replay.add_episode(dict(obs=rng.normal(size=(22, 21)).astype(np.float32),
                                    action=rng.normal(size=(22, 4)).astype(np.float32)))
        instantiate = hydra.utils.instantiate

        def create(config, **kwargs):
            if config.get('_target_', '').endswith('MetaworldLowdimRunner'):
                return SyntheticRunner(kwargs['output_dir'])
            return instantiate(config, **kwargs)

        with tempfile.TemporaryDirectory() as output, patch.object(
                ReplayBuffer, 'copy_from_path', return_value=replay), patch(
                'hydra.utils.instantiate', side_effect=create) as calls, patch(
                'source.workspace.train_mean_flow_lowdim_workspace.wandb'):
            cfg = compose(recipe, output, [
                'policy.n_layer=1', 'policy.n_emb=8', 'policy.n_head=2', 'training.device=cpu',
                'training.max_train_steps=3', 'training.max_val_steps=1', 'dataloader.num_workers=0',
                'dataloader.persistent_workers=false', 'val_dataloader.num_workers=0',
                'training.last_n_rollout_every.interval=1', 'training.lr_warmup_steps=1'])
            workspace = TrainMeanFlowLowdimWorkspace(cfg, output_dir=output)
            workspace.run()
            path = Path(output) / 'logs.json.txt'
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r['fm_ratio'] for r in rows], [1.] * 3 + [.5] * 9)
            self.assertTrue(all('mf_h_max' not in r for r in rows[:3]))
            for row, step in zip(rows[3:], [2, 2, 3, 4, 4, 5, 6, 6, 7]):
                self.assertAlmostEqual(row['mf_h_max'], interval_horizon('ebbflow', step, 8, max_horizon=cap))
                self.assertLessEqual(row['mf_h_observed_max'], row['mf_h_max'])
                self.assertEqual((row['fm_count'], row['mf_count']), (2, 2))
            self.assertTrue(all(np.isfinite(r['train_loss']) for r in rows))
            self.assertTrue(np.isfinite(rows[-1]['val_ema_loss']))
            self.assertEqual(workspace.optimizer_steps, 8)
            self.assertEqual(rows[-1]['mf_h_max'], cap)
            self.assertEqual(workspace.training_resume_state['ebbflow_max_horizon'], cap)
            # Resume midway, with stale rows on disk, and compare against continuous training.
            folder = Path(output) / 'checkpoints'
            latest = folder / 'latest.ckpt'
            shutil.copyfile(next(folder.glob('epoch=0001-*.ckpt')), latest)
            cfg.training.resume = True
            if cap == .5:
                cfg.training.ebbflow_max_horizon = 1.
                with self.assertRaisesRegex(ValueError, 'ebbflow_max_horizon'):
                    TrainMeanFlowLowdimWorkspace(cfg, output_dir=output).run()
                cfg.training.ebbflow_max_horizon = cap
            resumed = TrainMeanFlowLowdimWorkspace(cfg, output_dir=output)
            resumed.run()
            self.assertEqual(resumed.optimizer_steps, 8)
            self.assertEqual([json.loads(line)['mf_h_max'] for line in path.read_text().splitlines()[3:]],
                             [row['mf_h_max'] for row in rows[3:]])
            for name, value in workspace.ema_model.state_dict().items():
                torch.testing.assert_close(resumed.ema_model.state_dict()[name], value, rtol=0, atol=0)

            from click.testing import CliRunner
            from eval import main as evaluate
            held_out = Path(output) / 'held_out'
            command = launcher.evaluation_command(recipe, latest, held_out)
            command[command.index('cuda:0')] = 'cpu'
            result = CliRunner().invoke(evaluate, command[3:])
            if result.exception:
                raise result.exception
            self.assertEqual(calls.call_args.args[0].test_start_seed, 200000)
            self.assertEqual(json.loads((held_out / 'eval_log.json').read_text())['test_start_seed'], 200000)
