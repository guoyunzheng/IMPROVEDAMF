"""Run independent MetaWorld training jobs with bounded GPU concurrency.

Run from the repository root, in the amf environment:
    python scripts/train_metaworld_batch.py --dry-run
    python scripts/train_metaworld_batch.py
    python scripts/train_metaworld_batch.py --tasks reach push --jobs-per-gpu 1
    python scripts/train_metaworld_batch.py --num-epochs 800 --mf-epochs 400 --flow-ratio 0.2

Edit batch_configs/metaworld_amf.json to choose tasks, seeds and physical GPU
IDs. Missing demonstrations are generated sequentially before training. Existing
datasets must be complete; they are never overwritten. Each invocation creates
a new batch directory with manifest.json, summary.csv and one directory per
task/seed. Failures do not cancel unrelated jobs. Ctrl+C stops this launcher's
children, including their simulation workers. This is independent single-task
training, not a shared multi-task policy or distributed training.

Training defaults remain those in the README. The batch adds CPU thread limits,
explicit GPU assignment and independent output directories. It retains the top
three evaluated checkpoints by success rate, plus latest.ckpt. GPU capacity is
configured explicitly; the launcher does not reserve memory or detect other
users' workloads. MetaWorld still creates 50 simulation workers per training job.

--num-epochs counts actual epochs (logs start at epoch 0). --mf-epochs fixes
the length of the trailing mixed FM/MF phase; earlier epochs use pure FM.
--flow-ratio is the FM sample fraction within that trailing phase, not its
duration. Omit phase options to retain the training YAML's schedule.
--mf-target-type kmf_midpoint enables the fixed-midpoint Kinematic MeanFlow
training target. The meanflow option selects the original target.
--mf-target-type kmf_learnable learns the interval split from its time endpoints.
--kmf-alpha weights its auxiliary loss and --kmf-gamma-max bounds the scheduled
consistency weight, with YAML defaults of 0.1 and 0.5 respectively.
--batch-name sets the directory name under output_root, e.g.
KMFgudingmiddle_20261114. Omit it to use the default timestamp.
--gap-weighting progressive enables trajectory-level MF interval weighting:
beta = q**k + (1-q**k)*lambda*(1-mean(t-r)). q advances only over mixed-phase
training batches; FM keeps weight 1. --gap-k controls how long small intervals
are preferred; lambda is calibrated once unless --gap-lambda is supplied.
Use --gap-weighting off for the baseline, or constant_small_gap for q=0.
This feature currently supports AMF lowdim only. It changes loss weights, not
the sampled interval limits, FM/MF sample ratio, model or inference procedure.
Resolved calibration is saved in progressive_gap_config.yaml and checkpoints.
The AMF lowdim YAML evaluates every 10 epochs in the final 30 epochs, aligned
to the end of training. For N total epochs, the final three evaluations follow
N-20, N-10 and N completed epochs; their mean is last3_mean_score. Log indices
are zero-based (779, 789, 799 for N=800).
"""

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "batch_configs/metaworld_amf.json"
CONFIG_KEYS = {
    "tasks", "seeds", "gpus", "jobs_per_gpu", "config_name", "num_epochs",
    "num_demos", "generate_missing_demos", "cpu_threads_per_job",
    "checkpoint_top_k", "output_root",
}
GAP_CONFIG_KEYS = {"gap_weighting", "gap_k", "gap_lambda", "gap_calibration_batches", "gap_calibration_seed"}
KMF_CONFIG_KEYS = {"kmf_alpha", "kmf_gamma_max"}
OPTIONAL_CONFIG_KEYS = {"mf_epochs", "flow_ratio", "mf_target_type"} | GAP_CONFIG_KEYS | KMF_CONFIG_KEYS
MEAN_FLOW_CONFIGS = {
    "train_adaptive_mean_flow_transformer_lowdim_workspace",
    "train_action_adaptive_mean_flow_transformer_lowdim_workspace",
    "train_mean_flow_transformer_lowdim_workspace",
}
SUMMARY_FIELDS = [
    "task", "seed", "status", "gpu", "return_code", "last_epoch",
    "last_score", "best_score", "best_epoch", "last3_mean_score",
    "train_loss", "val_loss", "output_dir", "error",
]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def interrupt_batch(signum, frame):
    raise KeyboardInterrupt


def load_config(path, args=None):
    with Path(path).open(encoding="utf-8-sig") as stream:
        cfg = json.load(stream)
    if (not isinstance(cfg, dict) or not CONFIG_KEYS <= set(cfg)
            or set(cfg) - CONFIG_KEYS - OPTIONAL_CONFIG_KEYS):
        raise ValueError("Batch config requires: " + ", ".join(sorted(CONFIG_KEYS))
                         + "; optional: " + ", ".join(sorted(OPTIONAL_CONFIG_KEYS)))
    if args is not None:
        for key in ("tasks", "seeds", "gpus", "jobs_per_gpu", "num_epochs", "mf_epochs", "flow_ratio",
                    "mf_target_type", *sorted(GAP_CONFIG_KEYS), *sorted(KMF_CONFIG_KEYS)):
            value = getattr(args, key, None)
            if value is not None:
                cfg[key] = value
    for key in ("tasks", "seeds", "gpus"):
        values = cfg[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key} must be a nonempty list")
    if any(not isinstance(task, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", task)
           or task.endswith("-v3") for task in cfg["tasks"]):
        raise ValueError("Use task names such as pick-place, without the -v3 suffix")
    if any(type(seed) is not int or seed < 0 for seed in cfg["seeds"]):
        raise ValueError("seeds must be nonnegative integers")
    if any(not isinstance(gpu, str) or not re.fullmatch(r"\d+", gpu) for gpu in cfg["gpus"]):
        raise ValueError('gpus must contain physical GPU indices as strings, e.g. ["0"]')
    cfg["gpus"] = [str(int(gpu)) for gpu in cfg["gpus"]]
    for key in ("tasks", "seeds", "gpus"):
        if len(set(cfg[key])) != len(cfg[key]):
            raise ValueError(f"{key} contains duplicates")
    for key in ("jobs_per_gpu", "num_epochs", "num_demos", "cpu_threads_per_job", "checkpoint_top_k"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["generate_missing_demos"]) is not bool:
        raise ValueError("generate_missing_demos must be true or false")
    if not isinstance(cfg["config_name"], str) or not re.fullmatch(r"train_[a-z_]+_lowdim_workspace", cfg["config_name"]):
        raise ValueError("config_name must name a lowdim training config")
    if not (REPO_ROOT / "source/config" / (cfg["config_name"] + ".yaml")).is_file():
        raise ValueError(f"Unknown training config: {cfg['config_name']}")
    mf_epochs = cfg.get("mf_epochs")
    if mf_epochs is not None and (type(mf_epochs) is not int or not 0 <= mf_epochs <= cfg["num_epochs"]):
        raise ValueError("mf_epochs must be an integer between 0 and num_epochs")
    flow_ratio = cfg.get("flow_ratio")
    if flow_ratio is not None and (type(flow_ratio) not in (int, float) or not 0 <= flow_ratio <= 1):
        raise ValueError("flow_ratio must be a number in [0, 1] (FM sample fraction)")
    if (mf_epochs is not None or flow_ratio is not None) and cfg["config_name"] not in MEAN_FLOW_CONFIGS:
        raise ValueError("mf_epochs and flow_ratio require a Mean Flow lowdim training config")
    if "mf_target_type" in cfg:
        if cfg["config_name"] not in MEAN_FLOW_CONFIGS:
            raise ValueError("mf_target_type requires a Mean Flow lowdim training config")
        if cfg["mf_target_type"] not in ("meanflow", "kmf_midpoint", "kmf_learnable"):
            raise ValueError("mf_target_type must be meanflow, kmf_midpoint or kmf_learnable")
    if KMF_CONFIG_KEYS & cfg.keys():
        if cfg["config_name"] not in MEAN_FLOW_CONFIGS:
            raise ValueError("K-MF parameters require a Mean Flow lowdim training config")
        for key in KMF_CONFIG_KEYS & cfg.keys():
            value = cfg[key]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if cfg.get("kmf_gamma_max", 0.5) > 1:
            raise ValueError("kmf_gamma_max must lie in [0, 1]")
    if GAP_CONFIG_KEYS & cfg.keys():
        if cfg["config_name"] not in (
                "train_adaptive_mean_flow_transformer_lowdim_workspace",
                "train_action_adaptive_mean_flow_transformer_lowdim_workspace"):
            raise ValueError("Gap weighting currently requires AMF lowdim")
        if cfg.get("gap_weighting", "off") not in ("off", "progressive", "constant_small_gap"):
            raise ValueError("gap_weighting must be off, progressive or constant_small_gap")
        if GAP_CONFIG_KEYS.intersection(cfg) - {"gap_weighting"} and cfg.get("gap_weighting", "off") == "off":
            raise ValueError("Set gap_weighting before specifying its parameters")
        for key in ("gap_k", "gap_lambda"):
            if key in cfg and (type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]) or cfg[key] <= 0):
                raise ValueError(f"{key} must be finite and positive")
        for key, minimum in (("gap_calibration_batches", 1), ("gap_calibration_seed", 0)):
            if key in cfg and (type(cfg[key]) is not int or cfg[key] < minimum):
                raise ValueError(f"Invalid {key}")
        if cfg.get("gap_calibration_seed", 0) >= 2**32:
            raise ValueError("gap_calibration_seed must be below 2**32")
    if not isinstance(cfg["output_root"], str) or not cfg["output_root"].strip():
        raise ValueError("output_root must be a nonempty path")
    return cfg


def child_environment(cfg, gpu=None):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(cfg["cpu_threads_per_job"])
    env["PYTHONUNBUFFERED"] = "1"
    env["WANDB_MODE"] = "offline"
    env["HYDRA_FULL_ERROR"] = "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def build_train_command(cfg, job):
    # JSON quoting protects spaces and Hydra grammar characters in the path.
    run_dir = json.dumps(Path(job["output_dir"]).as_posix(), ensure_ascii=False)
    command = [
        sys.executable, "-u", str(REPO_ROOT / "train.py"),
        "--config-name=" + cfg["config_name"],
        "task=metaworld/metaworld_lowdim", "task.task=" + job["task"],
        f"training.seed={job['seed']}", "training.device=cuda:0",
        f"training.num_epochs={cfg['num_epochs']}", "training.resume=false",
        "logging.mode=offline", "checkpoint.topk.monitor_key=test_mean_score",
        "checkpoint.topk.mode=max", f"checkpoint.topk.k={cfg['checkpoint_top_k']}",
        "checkpoint.save_last_ckpt=true", "hydra.run.dir=" + run_dir,
    ]
    if cfg.get("mf_epochs") is not None:
        command.extend([
            "training.flow_ratio_schedule.enabled=true",
            f"++training.flow_ratio_schedule.fm_only_epochs={cfg['num_epochs'] - cfg['mf_epochs']}",
        ])
    if cfg.get("flow_ratio") is not None:
        command.append(f"flow_ratio={cfg['flow_ratio']}")
    if "mf_target_type" in cfg:
        command.append(f"policy.mf_target_type={cfg['mf_target_type']}")
    for key in sorted(KMF_CONFIG_KEYS):
        if key in cfg:
            command.append(f"policy.{key}={cfg[key]}")
    prefix = "training.progressive_gap_weighting."
    if "gap_weighting" in cfg:
        mode = cfg["gap_weighting"]
        command.append(prefix + "enabled=" + str(mode != "off").lower())
        if mode != "off":
            command.append(prefix + "mode=" + mode)
    for key, field in (("gap_k", "k"), ("gap_lambda", "lambda_value"),
                       ("gap_calibration_batches", "calibration_batches"),
                       ("gap_calibration_seed", "calibration_seed")):
        if key in cfg:
            command.append(f"{prefix}{field}={cfg[key]}")
    return command


def demo_command(cfg, task):
    return [sys.executable, "-u", str(REPO_ROOT / "scripts/generate_metaworld_demos.py"),
            "--task", task, "--num-demos", str(cfg["num_demos"])]


def validate_dataset(path, task, num_demos):
    import zarr
    root = zarr.open_group(str(path), mode="r")
    ends = root["meta/episode_ends"][:]
    obs = root["data/obs"]
    action = root["data/action"]
    valid = (
        root.attrs.get("complete") is True and root.attrs.get("task") == task
        and root.attrs.get("num_demos") == num_demos and len(ends) == num_demos
        and obs.shape == (int(ends[-1]), 21) and action.shape == (int(ends[-1]), 4)
        and int(ends[0]) > 0 and all(int(b) > int(a) for a, b in zip(ends, ends[1:]))
    )
    if not valid:
        raise ValueError(f"Incomplete or incompatible dataset: {path}. Expected {num_demos} successful {task} demos; existing data will not be overwritten.")


def read_metrics(path):
    metrics = {}
    scores = {}
    if not Path(path).is_file():
        return metrics
    with Path(path).open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            for source, target in (("epoch", "last_epoch"), ("train_loss", "train_loss"), ("val_loss", "val_loss")):
                value = row.get(source)
                if type(value) in (int, float) and math.isfinite(value):
                    metrics[target] = value
            score, epoch = row.get("test/mean_score"), row.get("epoch")
            if type(epoch) in (int, float) and math.isfinite(epoch) and type(score) in (int, float) and math.isfinite(score):
                scores[epoch] = score
    if scores:
        epochs = sorted(scores)
        best_epoch = max(epochs, key=lambda epoch: scores[epoch])
        last_three = [scores[epoch] for epoch in epochs[-3:]]
        metrics.update(last_score=scores[epochs[-1]], best_score=scores[best_epoch],
                       best_epoch=best_epoch, last3_mean_score=sum(last_three) / len(last_three))
    return metrics


def stop_processes(processes, grace_seconds=10):
    """Stop only process groups started by this launcher, never other jobs."""
    for proc in processes:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
            elif proc.poll() is None:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_seconds
    while any(proc.poll() is None for proc in processes) and time.monotonic() < deadline:
        time.sleep(0.1)
    for proc in processes:
        try:
            if os.name == "posix":
                # The leader may exit before its simulation workers.
                os.killpg(proc.pid, signal.SIGKILL)
            elif proc.poll() is None:
                proc.kill()
        except ProcessLookupError:
            pass
        proc.wait()


class BatchRunner:
    def __init__(self, cfg, batch_dir):
        self.cfg = cfg
        self.batch_dir = Path(batch_dir).resolve()
        self.jobs = [dict(task=task, seed=seed, status="pending", gpu=None,
                          return_code=None, output_dir=str(self.batch_dir / f"{task}_seed{seed}"), error="")
                     for task in cfg["tasks"] for seed in cfg["seeds"]]
        self.data = {task: {"status": "pending"} for task in cfg["tasks"]}
        self.state = dict(config=cfg, started_at=now(), status="preparing_data", datasets=self.data, jobs=self.jobs)
        self.active = []

    def persist(self):
        self.state["updated_at"] = now()
        temp = self.batch_dir / "manifest.json.tmp"
        temp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(self.batch_dir / "manifest.json")
        temp = self.batch_dir / "summary.csv.tmp"
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for job in self.jobs:
                writer.writerow({**job, **read_metrics(Path(job["output_dir"]) / "logs.json.txt")})
        temp.replace(self.batch_dir / "summary.csv")

    def start(self, record, command, log_path, gpu=None):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("w", encoding="utf-8")
        kwargs = {"start_new_session": True} if os.name == "posix" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        record.update(command=command, log_path=str(log_path))
        try:
            proc = subprocess.Popen(command, cwd=REPO_ROOT, env=child_environment(self.cfg, gpu),
                                    stdout=stream, stderr=subprocess.STDOUT, **kwargs)
        except BaseException:
            stream.close()
            raise
        entry = (proc, stream, record)
        self.active.append(entry)
        record.update(status="running", pid=proc.pid, started_at=now())
        self.persist()
        return entry

    def finish(self, entry):
        proc, stream, record = entry
        code = proc.wait()
        if code != 0:
            # A crashed training process can leave simulation workers behind.
            stop_processes([proc])
        stream.close()
        self.active.remove(entry)
        record.update(return_code=code, ended_at=now(), status="succeeded" if code == 0 else "failed")
        if code != 0:
            record["error"] = f"Process exited with code {code}; see {record['log_path']}"
        self.persist()
        return code

    def prepare_data(self):
        for task in self.cfg["tasks"]:
            record = self.data[task]
            path = REPO_ROOT / "data/demos/metaworld" / task / "demo.zarr"
            record["path"] = str(path)
            try:
                if not path.exists():
                    if not self.cfg["generate_missing_demos"]:
                        raise ValueError(f"Dataset missing: {path}")
                    print(f"[DATA] Generating {task}; log: {self.batch_dir / 'data_logs' / (task + '.log')}", flush=True)
                    entry = self.start(record, demo_command(self.cfg, task), self.batch_dir / "data_logs" / (task + ".log"))
                    if self.finish(entry) != 0:
                        raise RuntimeError(record["error"])
                validate_dataset(path, task, self.cfg["num_demos"])
                record["status"] = "ready"
                print(f"[DATA READY] {task}", flush=True)
            except Exception as exc:
                record.update(status="failed", error=str(exc))
                print(f"[DATA FAILED] {task}: {exc}", flush=True)
                for job in self.jobs:
                    if job["task"] == task:
                        job.update(status="blocked", error=str(exc))
            self.persist()

    def build_command(self, job):
        return build_train_command(self.cfg, job)

    def train(self):
        self.state["status"] = "training"
        pending = [job for job in self.jobs if job["status"] == "pending"]
        while pending or self.active:
            for gpu in self.cfg["gpus"]:
                count = sum(record.get("gpu") == gpu for _, _, record in self.active)
                while pending and count < self.cfg["jobs_per_gpu"]:
                    job = pending.pop(0)
                    job["gpu"] = gpu
                    try:
                        self.start(job, self.build_command(job), Path(job["output_dir"]) / "console.log", gpu)
                        count += 1
                        print(f"[START] {job['task']} seed={job['seed']} GPU={gpu}; {job['output_dir']}", flush=True)
                    except OSError as exc:
                        job.update(status="failed", error=str(exc))
                        self.persist()
            for entry in list(self.active):
                if entry[0].poll() is not None:
                    record = entry[2]
                    self.finish(entry)
                    print(f"[{record['status'].upper()}] {record['task']} seed={record['seed']}", flush=True)
            if pending or self.active:
                time.sleep(0.2)

    def run(self):
        # Fail rather than merge into an existing experiment directory.
        self.batch_dir.mkdir(parents=True, exist_ok=False)
        self.persist()
        exit_code = 1
        try:
            self.prepare_data()
            self.train()
            exit_code = 0 if all(job["status"] == "succeeded" for job in self.jobs) else 1
            self.state["status"] = "succeeded" if exit_code == 0 else "completed_with_errors"
        except KeyboardInterrupt:
            print("\nStopping this batch's child processes...", flush=True)
            self.state["status"] = "interrupted"
            exit_code = 130
        except Exception as exc:
            self.state.update(status="failed", error=str(exc))
            print(f"[BATCH FAILED] {exc}", file=sys.stderr, flush=True)
        finally:
            if self.active:
                stop_processes([entry[0] for entry in self.active])
                for proc, stream, record in self.active:
                    stream.close()
                    record.update(status="interrupted", return_code=proc.returncode, ended_at=now())
                self.active.clear()
            for record in [*self.jobs, *self.data.values()]:
                if record["status"] == "pending":
                    record["status"] = "cancelled"
            self.state["ended_at"] = now()
            self.persist()
        print(f"Batch status: {self.state['status']}\nResults: {self.batch_dir / 'summary.csv'}", flush=True)
        return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--batch-name", help="Batch directory name under output_root; defaults to a timestamp")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--gpus", nargs="+", help="Physical GPU indices, e.g. --gpus 0 1")
    parser.add_argument("--jobs-per-gpu", type=int)
    parser.add_argument("--num-epochs", type=int, help="Total actual training epochs; log indices run from 0 to N-1")
    parser.add_argument("--mf-epochs", type=int, help="Trailing mixed FM/MF epochs; preceding epochs use pure FM")
    parser.add_argument("--flow-ratio", type=float, help="FM sample fraction in the mixed phase (e.g. 0.2 means 20%% FM, 80%% MF)")
    parser.add_argument("--mf-target-type", choices=("meanflow", "kmf_midpoint", "kmf_learnable"),
                        help="Mean Flow training target; K-MF uses fixed-midpoint or learned sub-intervals")
    parser.add_argument("--kmf-alpha", type=float, help="Finite nonnegative weight of the learned-split auxiliary loss")
    parser.add_argument("--kmf-gamma-max", type=float, help="Consistency schedule bound in [0, 1]; gamma advances from -max to +max")
    parser.add_argument("--gap-weighting", choices=("off", "progressive", "constant_small_gap"),
                        help="AMF lowdim MF interval weighting; omitted preserves the YAML default (off)")
    parser.add_argument("--gap-k", type=float, help="Progress exponent; >1 retains small-gap preference longer")
    parser.add_argument("--gap-lambda", type=float, help="Fixed calibrated lambda; omit to estimate from this run's sampler")
    parser.add_argument("--gap-calibration-batches", type=int)
    parser.add_argument("--gap-calibration-seed", type=int)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without importing ML packages, creating files or starting jobs")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args)
        if args.batch_name is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.batch_name):
            raise ValueError("batch-name must start with a letter or digit and contain only letters, digits, dots, underscores or hyphens")
        root = Path(cfg["output_root"])
        if not root.is_absolute():
            root = REPO_ROOT / root
        batch_name = args.batch_name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        runner = BatchRunner(cfg, root / batch_name)
        capacity = len(cfg["gpus"]) * cfg["jobs_per_gpu"]
        print(f"Tasks: {', '.join(cfg['tasks'])}; seeds: {cfg['seeds']}\nGPUs: {cfg['gpus']}; maximum concurrent training jobs: {capacity}\nEpochs per job: {cfg['num_epochs']}; simulation workers per job: 50\nBatch directory: {runner.batch_dir}", flush=True)
        if cfg.get("mf_epochs") is not None:
            fm_epochs = cfg["num_epochs"] - cfg["mf_epochs"]
            print(f"Phase lengths: pure FM={fm_epochs}, mixed FM/MF={cfg['mf_epochs']}; "
                  f"final epoch index={cfg['num_epochs'] - 1}", flush=True)
        if cfg.get("flow_ratio") is not None:
            print(f"Mixed-phase samples: FM={cfg['flow_ratio']:.0%}, MF={1 - cfg['flow_ratio']:.0%}", flush=True)
        if "mf_target_type" in cfg:
            print(f"MF target: {cfg['mf_target_type']}", flush=True)
        if KMF_CONFIG_KEYS & cfg.keys():
            print(f"K-MF generator: alpha={cfg.get('kmf_alpha', 'training YAML default')}; "
                  f"gamma_max={cfg.get('kmf_gamma_max', 'training YAML default')}", flush=True)
        if "gap_weighting" in cfg:
            print(f"MF gap weighting: {cfg['gap_weighting']}; k={cfg.get('gap_k', 1.0)}; "
                  f"lambda={cfg.get('gap_lambda', 'calibrate once')}", flush=True)
        if args.dry_run:
            for task in cfg["tasks"]:
                print("Reuse complete data, otherwise generate: " + shlex.join(demo_command(cfg, task)))
            for i, job in enumerate(runner.jobs):
                # Assignment during execution uses whichever GPU slot is free.
                gpu = cfg["gpus"][(i // cfg["jobs_per_gpu"]) % len(cfg["gpus"])]
                print(f"CUDA_VISIBLE_DEVICES={gpu} " + shlex.join(build_train_command(cfg, job)))
            return 0
        missing = [name for name in ("torch", "hydra", "zarr", "mujoco", "gymnasium", "metaworld")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise ValueError("Missing packages: " + ", ".join(missing) + ". Activate the prepared amf environment.")
        previous_handler = signal.signal(signal.SIGTERM, interrupt_batch)
        try:
            return runner.run()
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
