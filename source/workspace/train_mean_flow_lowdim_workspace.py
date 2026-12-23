import os
import time
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
from source.workspace.base_workspace import BaseWorkspace
from source.policy.mean_flow_transformer_lowdim_policy import MeanFlowTransformerLowdimPolicy
from source.policy.adaptive_mean_flow_transformer_lowdim_policy import AdaptiveMeanFlowTransformerLowdimPolicy
from source.dataset.base_dataset import BaseLowdimDataset
from source.env_runner.base_lowdim_runner import BaseLowdimRunner
from source.common.checkpoint_util import TopKCheckpointManager
from source.common.json_logger import JsonLogger, trim_incomplete_epochs
from source.common.mean_flow_schedule import scheduled_flow_ratio
from source.common.ebbflow import INTERVAL_MODES, interval_horizon
from source.common.training_state import epoch_batch_sizes, capture_rng, restore_rng, isolated_rng
from source.common.pytorch_util import dict_apply, optimizer_to
from source.model.diffusion.ema_model import EMAModel
from source.model.common.lr_scheduler import get_scheduler
from source.model.common.normalizer import SingleFieldLinearNormalizer

OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainMeanFlowLowdimWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch', 'training_resume_state']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        self.model: MeanFlowTransformerLowdimPolicy = hydra.utils.instantiate(cfg.policy)
        self.interval_sampler = cfg.training.get('interval_sampler', 'original')
        self.ebbflow_max_horizon = cfg.training.get('ebbflow_max_horizon', 1.0)
        if self.interval_sampler not in INTERVAL_MODES:
            raise ValueError(f"Unknown interval sampler: {self.interval_sampler}")
        if self.interval_sampler != 'original' and not isinstance(self.model, AdaptiveMeanFlowTransformerLowdimPolicy):
            raise ValueError("Interval sampling requires low-dimensional AMF")

        self.ema_model: MeanFlowTransformerLowdimPolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        # configure training state
        self.enable_amp = str(cfg.training.device).startswith('cuda') and torch.cuda.is_available()

        # Transformer
        self.optimizer = self.model.get_optimizer(**cfg.optimizer)
        # JVP computation is not supported by flash attention or efficient attention kernels
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.enable_amp)

        # configure training state
        self.global_step = 0
        self.epoch = 0
        self.training_resume_state = None

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        # New checkpoints explicitly record the NEXT training position. The
        # visible epoch/global_step still identify the completed evaluation row.
        if include_keys is not None:
            include_keys = list(dict.fromkeys([*include_keys, 'training_resume_state']))
        super().load_payload(payload, exclude_keys, include_keys, **kwargs)
        if self.training_resume_state is not None:
            self.epoch = self.training_resume_state['next_epoch']
            self.global_step = self.training_resume_state['next_global_step']

    def record_resume_state(self, lr_scheduler, topk_manager):
        self.training_resume_state = dict(
            next_epoch=self.epoch + 1, next_global_step=self.global_step + 1,
            optimizer_steps=self.optimizer_steps, total_updates=self.total_updates,
            interval_sampler=self.interval_sampler,
            ebbflow_max_horizon=self.ebbflow_max_horizon,
            topk={os.path.basename(k): v for k, v in topk_manager.path_value_map.items()},
            rng=capture_rng(), lr_scheduler=lr_scheduler.state_dict())

    def validate(self, model, loader, device, max_steps):
        """Keep the original validation sampler independent of the training horizon."""
        was_training = model.training
        total, samples = 0., 0
        model.eval()
        try:
            with isolated_rng(0), torch.no_grad():
                for index, batch in enumerate(loader):
                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                    size = len(batch['action'])
                    total += model.compute_loss(batch).item() * size
                    samples += size
                    if max_steps is not None and index + 1 >= max_steps:
                        break
        finally:
            model.train(was_training)
        return total / samples if samples else None

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # resume training
        if cfg.training.resume:
            latest_ckpt_path = self.get_checkpoint_path()
            if latest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {latest_ckpt_path}")
                self.load_checkpoint(path=latest_ckpt_path)

        # Resolve debug limits before constructing either schedule.
        if cfg.training.debug:
            cfg.training.num_epochs = 2
            flow_schedule = cfg.training.get('flow_ratio_schedule')
            if flow_schedule is not None and flow_schedule.get('fm_only_epochs') is not None:
                flow_schedule.fm_only_epochs = min(flow_schedule.fm_only_epochs, cfg.training.num_epochs)
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        # configure dataset
        dataset: BaseLowdimDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseLowdimDataset)
        loader_options = dict(cfg.dataloader)
        if loader_options.get('persistent_workers'):
            # A newly created worker pool draws a base seed even on resume.
            # Separate its generator from the restored shuffle and model RNG.
            loader_options['generator'] = torch.Generator().manual_seed(cfg.training.seed)
            if loader_options.pop('shuffle', False):
                loader_options['sampler'] = torch.utils.data.RandomSampler(dataset)
        train_dataloader = DataLoader(dataset, **loader_options)
        batch_sizes = epoch_batch_sizes(len(dataset), cfg.dataloader.batch_size,
                                       cfg.dataloader.get('drop_last', False),
                                       cfg.training.max_train_steps)
        accumulation = cfg.training.gradient_accumulate_every
        if type(accumulation) is not int or accumulation < 1:
            raise ValueError("gradient_accumulate_every must be a positive integer")
        updates_per_epoch = (len(batch_sizes) + accumulation - 1) // accumulation
        self.total_updates = updates_per_epoch * cfg.training.num_epochs
        resume = self.training_resume_state or {}
        self.optimizer_steps = resume.get('optimizer_steps', self.epoch * updates_per_epoch)
        if resume and (resume['total_updates'] != self.total_updates
                       or resume['interval_sampler'] != self.interval_sampler):
            raise ValueError("Resume requires the original update budget and interval sampler")
        # Checkpoints saved before this option always used the 1.0 endpoint.
        if resume and resume.get('ebbflow_max_horizon', 1.0) != self.ebbflow_max_horizon:
            raise ValueError("Resume requires the original ebbflow_max_horizon")
        normalizer = dataset.get_normalizer()

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        if isinstance(self.model, AdaptiveMeanFlowTransformerLowdimPolicy):
            # Change action normalization to use standardization
            actions = dataset.replay_buffer['action']
            normalizer['action'] = SingleFieldLinearNormalizer.create_fit(data=actions, mode='gaussian')

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=self.total_updates,
            last_epoch=self.optimizer_steps - 1
        )
        if self.training_resume_state is not None:
            lr_scheduler.load_state_dict(self.training_resume_state['lr_scheduler'])
            for group, lr in zip(self.optimizer.param_groups, lr_scheduler.get_last_lr()):
                group['lr'] = lr

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)
            ema.optimization_step = self.optimizer_steps

        # configure env
        env_runner: BaseLowdimRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, BaseLowdimRunner)

        # configure logging
        OmegaConf.save(OmegaConf.create(OmegaConf.to_container(cfg, resolve=True)),
                       os.path.join(self.output_dir, 'resolved_config.yaml'))
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        for name, value in resume.get('topk', {}).items():
            path = os.path.join(topk_manager.save_dir, os.path.basename(name))
            if os.path.isfile(path):
                topk_manager.path_value_map[path] = value

        # device transfer
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        # save batch for sampling
        train_sampling_batch = None

        if self.training_resume_state is not None:
            # Setup cannot consume the restored training RNG.
            restore_rng(self.training_resume_state['rng'])

        # training loop
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        if self.training_resume_state is not None:
            trim_incomplete_epochs(log_path, self.epoch)
        def after_optimizer_step(optimizer, args, kwargs):
            # GradScaler skips optimizer.step on overflow.
            self.optimizer_steps += 1

        step_hook = self.optimizer.register_step_post_hook(after_optimizer_step)
        self.optimizer.zero_grad()
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(self.epoch, cfg.training.num_epochs):
                is_final_epoch = self.epoch == cfg.training.num_epochs - 1
                # Use the restored absolute epoch, also for validation and EMA.
                flow_ratio = scheduled_flow_ratio(
                    self.epoch, cfg.training.num_epochs, cfg.policy.flow_ratio,
                    cfg.training.get('flow_ratio_schedule'))
                self.model.flow_ratio = flow_ratio
                if self.ema_model is not None:
                    self.ema_model.flow_ratio = flow_ratio
                step_log = dict()
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                train_start = time.perf_counter()
                # ========= train for this epoch ==========
                train_losses = list()
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}",
                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # device transfer
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))

                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        # compute loss
                        is_last_batch = batch_idx == len(batch_sizes) - 1
                        horizon = interval_horizon(
                            self.interval_sampler, self.optimizer_steps, self.total_updates,
                            max_horizon=self.ebbflow_max_horizon)
                        sampling = {}
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=self.enable_amp):
                            if horizon is None or flow_ratio == 1.0:
                                raw_loss = self.model.compute_loss(batch)
                            else:
                                raw_loss = self.model.compute_loss(
                                    batch, interval_horizon=horizon, interval_stats=sampling)
                            group = batch_idx // accumulation * accumulation
                            samples = sum(batch_sizes[group:group + accumulation])
                            loss = raw_loss * (batch_sizes[batch_idx] / samples)

                        self.scaler.scale(loss).backward()

                        # step optimizer
                        if (batch_idx + 1) % accumulation == 0 or is_last_batch:
                            previous = self.optimizer_steps
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            self.optimizer.zero_grad()
                            if self.optimizer_steps > previous:
                                lr_scheduler.step()
                                if ema is not None:
                                    ema.step(self.model)

                        # logging
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'optimizer_steps': self.optimizer_steps,
                            'epoch': self.epoch,
                            'fm_ratio': flow_ratio,
                            'mf_ratio': 1.0 - flow_ratio,
                            'lr': lr_scheduler.get_last_lr()[0]
                        }
                        step_log.update(sampling)

                        if not is_last_batch:
                            # log of last step is combined with validation and rollout
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and batch_idx >= (cfg.training.max_train_steps-1):
                            break

                # at the end of each epoch
                # replace train_loss with epoch average
                train_loss = np.average(train_losses, weights=batch_sizes)
                step_log['train_loss'] = train_loss
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    step_log['train_peak_mib'] = torch.cuda.max_memory_allocated(device) / 2**20
                step_log['train_seconds'] = time.perf_counter() - train_start

                # ========= eval for this epoch ==========
                policy = self.model
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()

                # run rollout
                rollout_this_epoch = is_final_epoch
                in_final_rollout_window = (
                    "last_n_rollout_every" in cfg.training
                    and self.epoch >= cfg.training.num_epochs - cfg.training.last_n_rollout_every.n)
                if in_final_rollout_window:
                    # Align to the end, including totals not divisible by 10.
                    epochs_until_end = cfg.training.num_epochs - 1 - self.epoch
                    if (epochs_until_end % cfg.training.last_n_rollout_every.interval) == 0:
                        rollout_this_epoch = True

                elif (self.epoch % cfg.training.rollout_every) == 0:
                    rollout_this_epoch = True

                if rollout_this_epoch:
                    started = time.perf_counter()
                    with isolated_rng(cfg.training.seed):
                        if cfg.inference_sweep.perform_inference_sweep:
                            runner_log = env_runner.sweep_run(policy, cfg.inference_sweep.sweep_param_dict)
                        else:
                            runner_log = env_runner.run(policy)
                    step_log['rollout_seconds'] = time.perf_counter() - started

                    if hasattr(policy, 'reset_history'):
                        policy.reset_history()
                    # log all
                    step_log.update(runner_log)

                # run validation
                if (self.epoch % cfg.training.val_every) == 0 or is_final_epoch:
                    started = time.perf_counter()
                    for prefix, model in (('val_', self.model), ('val_ema_', self.ema_model)):
                        if model is not None:
                            val_loss = self.validate(model, val_dataloader, device, cfg.training.max_val_steps)
                            if val_loss is not None:
                                step_log[prefix + 'loss'] = val_loss
                    step_log['validation_seconds'] = time.perf_counter() - started

                # run diffusion sampling on a training batch
                if (self.epoch % cfg.training.sample_every) == 0:
                    with isolated_rng(cfg.training.seed), torch.no_grad():
                        # sample trajectory from training set, and evaluate difference
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        obs_dict = {'obs': batch['obs']}
                        if hasattr(policy, 'reset_history'):
                            policy.reset_history()
                        gt_action = batch['action']
                        result = policy.predict_action(obs_dict)
                        if hasattr(policy, 'reset_history'):
                            policy.reset_history()
                        pred_action = result['action_pred']
                        mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                        step_log['train_action_mse_error'] = mse.item()
                        del batch
                        del obs_dict
                        del gt_action
                        del result
                        del pred_action
                        del mse

                self.model.train()
                # The last row must already exist when latest.ckpt becomes visible.
                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                # checkpoint
                # Keep densely evaluated final checkpoints eligible for top-k,
                # including the last three evaluations between regular saves.
                if ((self.epoch % cfg.training.checkpoint_every) == 0 or is_final_epoch or in_final_rollout_window) and rollout_this_epoch:
                    # sanitize metric names
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value

                    self.wait_for_checkpoint()
                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                    self.record_resume_state(lr_scheduler, topk_manager)
                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()
                self.global_step += 1
                self.epoch += 1
        step_hook.remove()
        self.wait_for_checkpoint()

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainMeanFlowLowdimWorkspace(cfg)
    workspace.run()
