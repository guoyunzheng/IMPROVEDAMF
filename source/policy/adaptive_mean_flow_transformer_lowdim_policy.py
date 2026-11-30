from typing import Dict, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from source.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from source.policy.base_lowdim_policy import BaseLowdimPolicy
from source.model.mean_flow.transformer_for_adaptive_mean_flow import TransformerForAdaptiveMeanFlow
from source.model.diffusion.mask_generator import LowdimMaskGenerator
from source.common.progressive_gap import gap_loss
from source.common.kinematic_mean_flow import (
    midpoint_target, configure_kmf, add_kmf_optimizer_group,
    learnable_target, finish_kmf_loss,
)

def adaptive_l2_loss(error, gamma=0.5, c=1e-3):
    """
    Adaptive L2 loss: sg(w) * ||Δ||_2^2, where w = 1 / (||Δ||^2 + c)^p, p = 1 - γ
    Args:
        error: Tensor of shape (B, C, W, H)
        gamma: Power used in original ||Δ||^{2γ} loss
        c: Small constant for stability
    Returns:
        Scalar loss
    """
    delta_sq = torch.mean(error ** 2, dim=(1, 2), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    loss = delta_sq  # ||Δ||^2
    return (w.detach() * loss).mean()


class AdaptiveMeanFlowTransformerLowdimPolicy(BaseLowdimPolicy):
    def __init__(self,
            action_dim,
            obs_dim,
            # task params
            horizon,
            n_action_steps,
            n_obs_steps,
            num_inference_steps=1,
            # arch
            n_layer=8,
            n_cond_layers=0,
            n_head=4,
            n_emb=256,
            p_drop_emb=0.0,
            p_drop_attn=0.3,
            causal_attn=True,
            time_cond="cat",
            time_dist=['lognorm', -0.4, 1.0],
            monotone_schedule_ratio = 0.5,
            t_start = 0.5,
            t_end = 0.01,
            p_curve = 1.0,
            refresh_every=None,
            flow_ratio=0.50,
            flow_matching_inference=False,
            mf_target_type="meanflow",
            kmf_alpha=0.1,
            kmf_gamma_max=0.5,
            action_source="gaussian",
            history_source_noise_std=0.0,
            # parameters passed to step
            **kwargs):
        super().__init__()

        if action_source not in ("gaussian", "history"):
            raise ValueError("action_source must be gaussian or history")
        if not math.isfinite(history_source_noise_std) or history_source_noise_std < 0:
            raise ValueError("history_source_noise_std must be finite and nonnegative")
        if action_source == "history" and not (2 <= n_obs_steps <= horizon):
            raise ValueError("History initialization requires 2 <= n_obs_steps <= horizon")
        if not 1 <= n_action_steps <= horizon - n_obs_steps + 1:
            raise ValueError("n_action_steps exceeds the available future action horizon")
        if not isinstance(num_inference_steps, int) or num_inference_steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        self.action_source = action_source
        self.history_source_noise_std = history_source_noise_std

        # create diffusion model
        input_dim = action_dim
        output_dim = input_dim
        cond_dim = obs_dim

        model = TransformerForAdaptiveMeanFlow(
            input_dim=input_dim,
            output_dim=output_dim,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            time_cond=time_cond,
            cond_dim=cond_dim,
            n_layer=n_layer,
            n_head=n_head,
            n_emb=n_emb,
            p_drop_emb=p_drop_emb,
            p_drop_attn=p_drop_attn,
            causal_attn=causal_attn,
            n_cond_layers=n_cond_layers
        )

        self.model = model
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.time_dist = time_dist
        self.monotone_schedule_ratio = monotone_schedule_ratio
        self.flow_ratio = flow_ratio
        configure_kmf(self, mf_target_type, kmf_alpha, kmf_gamma_max)
        self.flow_matching_inference = flow_matching_inference
        self.t_start = t_start
        self.t_end = t_end
        self.p_curve = p_curve
        self.refresh_every = refresh_every
        self.steps_since_refresh = 0
        self.kwargs = kwargs

        self.num_inference_steps = num_inference_steps

        self.prev_action_pred = None

    def model_call(self, trajectory, t, r, cond):
        return self.model(trajectory, t, r, cond)

    def history_source(self, past_action):
        """Causal command prefix followed by a hold of the most recent command.

        Inputs are physical (unnormalized) commands, oldest first, strictly
        before the current decision. Missing history is padded with physical
        zeros by the dataset/runner, never with the first expert command.
        """
        if (past_action.ndim != 3 or past_action.shape[1:] !=
                (self.n_obs_steps - 1, self.action_dim)):
            raise ValueError("past_action must have shape (B, n_obs_steps-1, action_dim)")
        history = self.normalizer['action'].normalize(past_action)
        source = torch.cat((history, history[:, -1:].expand(
            -1, self.horizon - history.shape[1], -1)), dim=1)
        if self.history_source_noise_std > 0:
            # Optional perturbations are measured in normalized action units.
            source = source + self.history_source_noise_std * torch.randn_like(source)
        return source


    def sample_t_r(self, batch_size, device, return_mask=False):

        T = self.horizon
        To = self.n_obs_steps

        n_regular = int(batch_size*(1-self.monotone_schedule_ratio))
        n_mon = batch_size - n_regular

        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(n_regular, T, 2).astype(np.float32)

        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(n_regular, T, 2).astype(np.float32) * sigma + mu
            samples = 1 / (1 + np.exp(-normal_samples))  # Apply sigmoid

        # Assign t = max, r = min, for each pair
        t_regular = np.maximum(samples[:, :, 0], samples[:, :, 1])
        r_regular = np.minimum(samples[:, :, 0], samples[:, :, 1])

        # Sample monotone schedule values
        p_min = 0.1
        p_max = 1.5
        ts_min = 0.2
        ts_max = 0.7
        te = 1.0

        p_vals = (np.random.rand(n_mon)*(p_max - p_min) + p_min)[:,None].astype(np.float32)
        ts_vals = (np.random.rand(n_mon)*(ts_max-ts_min) + ts_min)[:,None].astype(np.float32)
        t_trajs = (np.ones((n_mon,T))*ts_vals).astype(np.float32)
        t_curve = (np.arange(T-To+2)/(T-To+1))[None,:].repeat(n_mon,0).astype(np.float32)
        t_curve = ts_vals*(te/ts_vals)**(t_curve**p_vals)
        t_trajs[:,To-2:] = t_curve

        # Sample r values to use with monotone t values. Sample from lognorm with mean close to zero
        mu_r_traj = -1.5
        sigma_r_traj = 1.0
        normal_r_traj = (np.random.randn(n_mon,1).repeat(T,1).astype(np.float32) * sigma_r_traj + mu_r_traj)
        r_trajs = (1 / (1 + np.exp(-normal_r_traj)))*ts_vals

        t_np = np.concatenate((t_regular, t_trajs), axis=0)
        r_np = np.concatenate((r_regular, r_trajs), axis=0)

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        if return_mask:
            # Reuse the existing selection; never infer FM from a gap threshold.
            fm_mask = torch.zeros(batch_size, device=device, dtype=torch.bool)
            fm_mask[torch.as_tensor(indices, device=device)] = True
            return t, r, fm_mask
        return t, r

    # ========= inference  ============
    def conditional_sample(self, trajectory, t_traj,
            condition_data, condition_mask,
            cond=None, generator=None,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        # trajectory = torch.randn(
        #     size=condition_data.shape,
        #     dtype=condition_data.dtype,
        #     device=condition_data.device,
        #     generator=generator)

        B = trajectory.shape[0]

        # set step values
        #t_vals = torch.linspace(1.0, 0.0, self.num_inference_steps + 1, device=trajectory.device)
        initial_t = t_traj
        for i in range(self.num_inference_steps):
            # Integrate each action's interval once, including multi-step runs.
            t_traj = initial_t * (1 - i / self.num_inference_steps)
            r_traj = initial_t * (1 - (i + 1) / self.num_inference_steps)
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]
            # t = t_vals[[i]].expand(B)
            # r = t_vals[[i+1]].expand(B)
            t_ = rearrange(t_traj, 'B T -> B T 1').detach().clone()
            r_ = rearrange(r_traj, 'B T -> B T 1').detach().clone()

            # 2. predict model output
            if self.flow_matching_inference:
                v = self.model_call(trajectory, t_traj, t_traj, cond)
            else:
                v = self.model_call(trajectory, t_traj, r_traj, cond)
            trajectory = trajectory - (t_ - r_) * v


        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory


    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        history_source = getattr(self, 'action_source', 'gaussian') == 'history'
        if history_source and 'past_action' not in obs_dict:
            raise ValueError("History initialization requires past_action from the runner")
        if not history_source:
            assert 'past_action' not in obs_dict

        value = obs_dict['obs']
        B = value.shape[0]
        T = self.horizon
        Da = self.action_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        t_s = self.t_start
        t_e = self.t_end
        p = self.p_curve

        # Create initial t trajectory
        t_traj = torch.ones((B,T))*t_s
        t_curve = torch.arange(T-To+2)/(T-To+1)
        t_curve = t_s*(t_e/t_s)**(t_curve**p)
        t_traj[:,To-2:] = t_curve
        t_traj = t_traj.to(device=device, dtype=dtype)

        # handle different ways of passing observation
        cond = None
        cond_data = None
        cond_mask = None
        nobs_features = self.normalizer['obs'].normalize(obs_dict['obs'])

        # reshape back to B, To, Do
        cond = nobs_features[:,:To,:]
        shape = (B, T, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # A2A-style action source; the AMF trajectory/time representation stays
        # unchanged. Refreshes also use command history, never pure noise.
        if history_source:
            source = self.history_source(obs_dict['past_action'])
            if source.shape != cond_data.shape:
                raise ValueError("past_action and obs batch sizes disagree")
            refresh = (self.refresh_every is not None
                       and self.steps_since_refresh >= self.refresh_every)
            if self.prev_action_pred is None or refresh:
                trajectory = source
                t_traj = torch.ones_like(t_traj)
                self.steps_since_refresh = 0
            else:
                if self.prev_action_pred.shape != source.shape:
                    raise ValueError("Call reset() before changing the rollout batch size")
                # The runner executes n_action_steps commands between calls.
                shift = self.n_action_steps
                init_traj = torch.cat((self.prev_action_pred[:, shift:],
                    self.prev_action_pred[:, -1:].expand(-1, shift, -1)), dim=1)
                trajectory = t_traj.unsqueeze(-1) * source + (1 - t_traj.unsqueeze(-1)) * init_traj
        elif self.prev_action_pred is None:
            trajectory = torch.randn_like(cond_data)
            t_traj = torch.ones_like(t_traj)

        elif (self.refresh_every is not None) and (self.steps_since_refresh >= self.refresh_every):
            trajectory = torch.randn_like(cond_data)
            t_traj = torch.ones_like(t_traj)
            self.steps_since_refresh = 0

        else:
            init_traj = torch.roll(self.prev_action_pred, -1, 1)
            init_traj[:,-1] = init_traj[:,-2]
            noise = torch.randn_like(cond_data)
            t_traj_ = t_traj.unsqueeze(-1).repeat(1,1,Da)
            #t_traj_[:,:,-1] = 1.0
            trajectory = t_traj_*noise + (1-t_traj_)*init_traj


        # run sampling
        nsample = self.conditional_sample(
            trajectory,
            t_traj,
            cond_data,
            cond_mask,
            cond=cond,
            **self.kwargs)

        # unnormalize prediction
        naction_pred = nsample[...,:Da]

        action_pred = self.normalizer['action'].unnormalize(naction_pred)
        self.prev_action_pred = naction_pred.detach()
        self.steps_since_refresh += 1

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]

        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result

    def reset_history(self):
        self.prev_action_pred = None
        self.steps_since_refresh = 0

    def reset(self):
        # The runner calls reset() for each new batch of episodes.
        self.reset_history()

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def get_optimizer(
            self,
            transformer_weight_decay: float,
            learning_rate: float,
            betas: Tuple[float, float]
        ) -> torch.optim.Optimizer:
        optim_groups = self.model.get_optim_groups(
            weight_decay=transformer_weight_decay)
        add_kmf_optimizer_group(self, optim_groups)
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas
        )
        return optimizer

    def compute_loss(self, batch, gap_context=None, return_diagnostics=False):
        # normalize input
        assert 'valid_mask' not in batch
        # History commands share the action normalizer, not a separately fit
        # field that would assign a different scale to the source endpoint.
        nbatch = self.normalizer.normalize({key: batch[key] for key in ('obs', 'action')})
        obs = nbatch['obs']
        nactions = nbatch['action']
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]
        To = self.n_obs_steps

        # handle different ways of passing observation
        cond = None
        if getattr(self, 'action_source', 'gaussian') == 'history':
            if 'past_action' not in batch:
                raise ValueError("History training requires dataset.action_history_steps=n_obs_steps-1")
            e = self.history_source(batch['past_action'])
            if e.shape != nactions.shape:
                raise ValueError("History source and target action shapes disagree")
        else:
            e = torch.randn_like(nactions)
        if gap_context is not None or return_diagnostics:
            t, r, fm_mask = self.sample_t_r(batch_size, nactions.device, return_mask=True)
        else:
            t, r = self.sample_t_r(batch_size, nactions.device)
        t_ = rearrange(t, 'B T -> B T 1').detach().clone()
        r_ = rearrange(r, 'B T -> B T 1').detach().clone()

        z = (1-t_)*nactions + t_*e
        v = e - nactions

        # reshape back to B, T, Do
        cond = obs[:,:To,:]

        # Approximated marginal velocity for jvp input
        #v_pred = self.model(z, t, t, cond=cond)

        generator_loss = None
        self.kmf_diagnostics = {}
        if self.flow_ratio == 1.0:
            # With r=t the target is v; no Mean Flow derivative is needed.
            u = self.model_call(z, t, r, cond)
            u_tgt = v
        elif getattr(self, 'mf_target_type', 'meanflow') == 'kmf_midpoint':
            u = self.model_call(z, t, r, cond)
            u_tgt = midpoint_target(self.model_call, nactions, e, t, r, cond)
        elif getattr(self, 'mf_target_type', 'meanflow') == 'kmf_learnable':
            gamma = self.kmf_gamma_max * (2 * self.kmf_generator.progress - 1)
            u, u_tgt, generator_loss, self.kmf_diagnostics = learnable_target(
                self.model_call, nactions, e, t, r, cond, self.kmf_generator, gamma)
        else:
            jvp_args = (
                lambda z,t,r: self.model_call(z, t, r, cond),
                (z, t, r),
                (v, torch.ones_like(t), torch.zeros_like(r))
            )
            u, dudt = torch.autograd.functional.jvp(*jvp_args, create_graph=True)
            u_tgt = v - (t_ - r_)*dudt
        error = u - u_tgt.detach()


        if gap_context is not None and self.flow_ratio != 1.0:
            result = gap_loss(error, t, r, fm_mask, gap_context, return_diagnostics)
            if return_diagnostics:
                loss, details = result
                return finish_kmf_loss(self, loss, generator_loss), details
            return finish_kmf_loss(self, result, generator_loss)
        # The disabled and pure-FM paths retain the original numeric operations.
        loss = finish_kmf_loss(self, adaptive_l2_loss(error), generator_loss)
        if return_diagnostics:
            _, details = gap_loss(error, t, r, fm_mask, diagnostics=True)
            return loss, details
        return loss

# Testing
