"""
Usage:
python eval.py --checkpoint path/to/checkpoints/latest.ckpt -o data/pusht_eval_output
"""

import sys
import os
import pathlib
import click
import hydra
import torch
import dill
import wandb
import json
import numpy as np
from source.workspace.base_workspace import BaseWorkspace
from source.common.training_state import isolated_rng

@click.command()
@click.option('-c', '--checkpoint', required=True)
@click.option('-o', '--output_dir', required=True)
@click.option('-d', '--device', default='cuda:0')
@click.option('--test-start-seed', type=click.IntRange(min=0), default=None)
def main(checkpoint, output_dir, device, test_start_seed):
    if os.path.exists(output_dir):
        click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # load checkpoint
    with open(checkpoint, 'rb') as checkpoint_file:
        payload = torch.load(checkpoint_file, pickle_module=dill, map_location='cpu')
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=output_dir)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    # get policy from workspace
    policy = workspace.model
    if cfg.training.use_ema:
        policy = workspace.ema_model


    device = torch.device(device)
    policy.to(device)
    policy.eval()


    # run eval
    if test_start_seed is not None:
        cfg.task.env_runner.test_start_seed = test_start_seed
    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=output_dir)

    with isolated_rng(cfg.training.seed if test_start_seed is None else test_start_seed):
        runner_log = env_runner.run(policy)
    if test_start_seed is not None:
        runner_log['test_start_seed'] = test_start_seed

    # dump log to json
    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, wandb.Video):
            json_log[key] = value._path
        elif isinstance(value, np.generic):
            json_log[key] = value.item()
        else:
            json_log[key] = value
    out_path = os.path.join(output_dir, 'eval_log.json')
    with open(out_path, 'w') as output_file:
        json.dump(json_log, output_file, indent=2, sort_keys=True)


if __name__ == '__main__':
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    main()
