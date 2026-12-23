"""Run independent MetaWorld training jobs with bounded GPU concurrency.

Run from the repository root, in the amf environment:
    python scripts/train_metaworld_batch.py --dry-run
    python scripts/train_metaworld_batch.py
    python scripts/train_metaworld_batch.py --tasks reach push --jobs-per-gpu 1
    python scripts/train_metaworld_batch.py --num-epochs 800 --mf-epochs 400 --flow-ratio 0.2
    python scripts/train_metaworld_batch.py --config batch_configs/metaworld_ebbflow.json

Edit batch_configs/metaworld_amf.json to choose tasks, seeds and physical GPU
IDs. Missing demonstrations are generated sequentially before training. Existing
datasets must be complete; they are never overwritten. Unless --resume is given, each invocation creates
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
--interval-sampler ebbflow samples left-anchored MF intervals with a quadratic
horizon. Use left_full for the fixed-horizon control, original for vanilla AMF.
--ebbflow-max-horizon sets the endpoint of the ramp from 0.2 (default 1.0).
--resume --batch-name NAME continues unfinished stages from the same configuration.
--reevaluate tests best and last checkpoints separately on the same new seeds.
--batch-name sets the directory name under output_root, e.g.
AMF_EbbFlow_50_250_seed42. Omit it to use the default timestamp.
The AMF lowdim YAML evaluates every 10 epochs in the final 30 epochs, aligned
to the end of training. For N total epochs, the final three evaluations follow
N-20, N-10 and N completed epochs; their mean is last3_mean_score. Log indices
are zero-based (779, 789, 799 for N=800).
"""

import argparse
from contextlib import contextmanager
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
INTERVAL_SAMPLERS = ("original", "ebbflow", "left_full")
OPTIONAL_CONFIG_KEYS = {"mf_epochs", "flow_ratio", "interval_sampler", "ebbflow_max_horizon", "batch_size",
                        "gradient_accumulate_every", "max_retries", "reevaluate", "eval_start_seed"}
MEAN_FLOW_CONFIGS = {
    "train_adaptive_mean_flow_transformer_lowdim_workspace",
    "train_mean_flow_transformer_lowdim_workspace",
}
SUMMARY_FIELDS = [
    "task", "seed", "status", "gpu", "return_code", "last_epoch",
    "last_score", "best_score", "best_epoch", "last3_mean_score",
    "train_loss", "val_loss", "output_dir", "error",
    "last_score_epoch", "val_ema_loss", "optimizer_steps", "mf_h_max",
    "train_seconds", "validation_seconds", "rollout_seconds", "fm_train_seconds",
    "mixed_train_seconds", "fm_peak_mib", "mixed_peak_mib", "mean_prediction_time",
    "stage", "train_attempts", "best_eval_score", "last_eval_score", "eval_start_seed",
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
        for key in ("tasks", "seeds", "gpus", "jobs_per_gpu", "num_epochs", *sorted(OPTIONAL_CONFIG_KEYS)):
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
    if "reevaluate" in cfg and type(cfg["reevaluate"]) is not bool:
        raise ValueError("reevaluate must be boolean")
    for key in ("batch_size", "gradient_accumulate_every", "max_retries", "eval_start_seed"):
        minimum = 0 if key in ("max_retries", "eval_start_seed") else 1
        if key in cfg and (type(cfg[key]) is not int or cfg[key] < minimum):
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if "interval_sampler" in cfg:
        if cfg["config_name"] != "train_adaptive_mean_flow_transformer_lowdim_workspace":
            raise ValueError("interval_sampler requires low-dimensional AMF")
        if cfg["interval_sampler"] not in INTERVAL_SAMPLERS:
            raise ValueError(f"interval_sampler must be one of {INTERVAL_SAMPLERS}")
    if "ebbflow_max_horizon" in cfg:
        if cfg.get("interval_sampler") != "ebbflow":
            raise ValueError("ebbflow_max_horizon requires interval_sampler=ebbflow")
        cap = cfg["ebbflow_max_horizon"]
        if type(cap) not in (int, float) or not 0.2 <= cap <= 1.0:
            raise ValueError("ebbflow_max_horizon must be a number in [0.2, 1.0]")
    if cfg.get("reevaluate"):
        start = cfg.get("eval_start_seed", 200000)
        if start > 2**32 - 50 or 99950 < start < 100050:
            raise ValueError("Use 50 new test seeds outside the training evaluation range 100000..100049")
    mf_epochs = cfg.get("mf_epochs")
    if mf_epochs is not None and (type(mf_epochs) is not int or not 0 <= mf_epochs <= cfg["num_epochs"]):
        raise ValueError("mf_epochs must be an integer between 0 and num_epochs")
    flow_ratio = cfg.get("flow_ratio")
    if flow_ratio is not None and (type(flow_ratio) not in (int, float) or not 0 <= flow_ratio <= 1):
        raise ValueError("flow_ratio must be a number in [0, 1] (FM sample fraction)")
    if (mf_epochs is not None or flow_ratio is not None) and cfg["config_name"] not in MEAN_FLOW_CONFIGS:
        raise ValueError("mf_epochs and flow_ratio require a Mean Flow lowdim training config")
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
        f"training.num_epochs={cfg['num_epochs']}", "training.resume=" + str(job.get("resume", False)).lower(),
        "logging.mode=offline", "checkpoint.topk.monitor_key=test_mean_score",
        "checkpoint.topk.mode=max", f"checkpoint.topk.k={cfg['checkpoint_top_k']}",
        "checkpoint.save_last_ckpt=true", "hydra.run.dir=" + run_dir,
    ]
    if "interval_sampler" in cfg:
        command.append("training.interval_sampler=" + cfg["interval_sampler"])
    if "ebbflow_max_horizon" in cfg:
        command.append(f"training.ebbflow_max_horizon={cfg['ebbflow_max_horizon']}")
    if "batch_size" in cfg:
        command.extend([f"{loader}.batch_size={cfg['batch_size']}" for loader in ("dataloader", "val_dataloader")])
    if "gradient_accumulate_every" in cfg:
        command.append(f"training.gradient_accumulate_every={cfg['gradient_accumulate_every']}")
    if cfg.get("mf_epochs") is not None:
        command.extend([
            "training.flow_ratio_schedule.enabled=true",
            f"++training.flow_ratio_schedule.fm_only_epochs={cfg['num_epochs'] - cfg['mf_epochs']}",
        ])
    if cfg.get("flow_ratio") is not None:
        command.append(f"flow_ratio={cfg['flow_ratio']}")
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
            for source in ("epoch", "train_loss", "val_loss", "val_ema_loss", "mf_h_max",
                           "optimizer_steps", "mean_prediction_time"):
                value = row.get(source)
                if type(value) in (int, float) and math.isfinite(value):
                    metrics["last_epoch" if source == "epoch" else source] = value
            phase = "fm" if row.get("fm_ratio") == 1 else "mixed"
            for key in ("train_seconds", "validation_seconds", "rollout_seconds"):
                if key in row:
                    metrics[key] = metrics.get(key, 0.) + row[key]
                    if key == "train_seconds":
                        name = phase + "_" + key
                        metrics[name] = metrics.get(name, 0.) + row[key]
            if "train_peak_mib" in row:
                name = phase + "_peak_mib"
                metrics[name] = max(metrics.get(name, 0.), row["train_peak_mib"])
            score, epoch = row.get("test/mean_score"), row.get("epoch")
            if type(epoch) in (int, float) and math.isfinite(epoch) and type(score) in (int, float) and math.isfinite(score):
                scores[epoch] = score
    if scores:
        epochs = sorted(scores)
        best_epoch = max(epochs, key=lambda epoch: scores[epoch])
        last_three = [scores[epoch] for epoch in epochs[-3:]]
        metrics.update(last_score=scores[epochs[-1]], last_score_epoch=epochs[-1], best_score=scores[best_epoch],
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


@contextmanager
def batch_lock(directory):
    # OS locks are released automatically after a launcher crash.
    with (directory / ".launcher.lock").open("a+b") as handle:
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ValueError(f"Batch is already locked: {directory}") from exc
        yield handle


def git_version():
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=REPO_ROOT,
                                           stderr=subprocess.DEVNULL, text=True).strip()
        return {"commit": git("rev-parse", "HEAD"), "tracked_changes": bool(git("status", "--porcelain", "-uno"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None}


def evaluation_command(job, checkpoint, destination):
    return [sys.executable, "-u", str(REPO_ROOT / "eval.py"), "--checkpoint", str(checkpoint),
            "--output_dir", str(destination), "--device", "cuda:0",
            "--test-start-seed", str(job["eval_start_seed"])]


class BatchRunner:
    def __init__(self, cfg, batch_dir):
        self.cfg = cfg
        self.batch_dir = Path(batch_dir).resolve()
        self.jobs = [dict(task=task, seed=seed, status="pending", gpu=None, stage="train",
                          return_code=None, output_dir=str(self.batch_dir / f"{task}_seed{seed}"), error="")
                     for task in cfg["tasks"] for seed in cfg["seeds"]]
        self.data = {task: {"status": "pending"} for task in cfg["tasks"]}
        self.state = dict(config=cfg, started_at=now(), status="preparing_data", datasets=self.data, jobs=self.jobs)
        self.active = []
        self._metrics_cache = {}
        self._lock = None

    def restore(self):
        previous = json.loads((self.batch_dir / "manifest.json").read_text(encoding="utf-8"))
        mutable = {"gpus", "jobs_per_gpu", "max_retries", "cpu_threads_per_job"}
        def signature(cfg):
            return {k: v for k, v in cfg.items() if k not in mutable}
        if signature(previous["config"]) != signature(self.cfg):
            raise ValueError("Resume requires the original tasks, seeds and training/evaluation settings")
        records = {(j["task"], j["seed"]): j for j in previous["jobs"]}
        for job in self.jobs:
            saved = records.get((job["task"], job["seed"]))
            if not saved or saved.get("stage", "train") not in ("train", "best", "last"):
                raise ValueError("Missing or invalid job in manifest")
            output = job["output_dir"]
            job.update(saved, output_dir=output, retries=0)
            if job["status"] != "succeeded":
                job.update(status="pending", error="")
                if job.pop("best_error", None) and "best_eval_score" not in job:
                    job["stage"] = "best"
        self.state.update(started_at=previous["started_at"], resumed_at=now(),
                          versions=previous.get("versions", []))

    def metrics(self, job):
        path = Path(job["output_dir"]) / "logs.json.txt"
        if not path.is_file():
            return {}
        stat = path.stat()
        stamp = stat.st_mtime_ns, stat.st_size
        if self._metrics_cache.get(path, (None,))[0] != stamp:
            self._metrics_cache[path] = (stamp, read_metrics(path))
        return self._metrics_cache[path][1]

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
                writer.writerow({**job, **self.metrics(job)})
        temp.replace(self.batch_dir / "summary.csv")

    def start(self, record, command, log_path, gpu=None):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("a", encoding="utf-8")
        kwargs = {"start_new_session": True} if os.name == "posix" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "posix" and self._lock is not None:
            # Orphaned workers must not race a second launcher after a hard kill.
            kwargs["pass_fds"] = (self._lock.fileno(),)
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
        if "stage" not in record:
            self.persist()
        return code

    def prepare_data(self):
        for task in self.cfg["tasks"]:
            if not any(j["task"] == task and j["status"] == "pending"
                       and j["stage"] == "train" for j in self.jobs):
                self.data[task]["status"] = "skipped"
                continue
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
                    if job["task"] == task and job["status"] == "pending" and job["stage"] == "train":
                        job.update(status="blocked", error=str(exc))
            self.persist()

    def start_stage(self, job, gpu):
        output, stage = Path(job["output_dir"]), job["stage"]
        checkpoint_dir = output / "checkpoints"
        latest = checkpoint_dir / "latest.ckpt"
        job.update(gpu=gpu, error="", return_code=None, command=None, log_path=None)
        key = stage + "_attempts"
        job[key] = job.get(key, 0) + 1
        if stage == "train":
            job["resume"] = latest.is_file()
            log = output / "logs.json.txt"
            if not job["resume"] and log.exists():
                log.rename(output / f"logs.incomplete.{time.time_ns()}.json.txt")
            command = build_train_command(self.cfg, job)
            name = "console" if job[key] == 1 else f"console.{job[key]}"
            job["train_command"] = command
        else:
            metrics = self.metrics(job)
            if metrics.get("last_score_epoch") != self.cfg["num_epochs"] - 1:
                raise ValueError("Training has no final evaluation row")
            checkpoint = latest
            if stage == "best":
                checkpoint = checkpoint_dir / (
                    f"epoch={metrics['best_epoch']:04d}-test_mean_score={metrics['best_score']:.3f}.ckpt")
            if not checkpoint.is_file():
                raise ValueError(f"Missing {stage} checkpoint: {checkpoint}")
            name = f"eval_{stage}.{job[key]}"
            destination = output / name
            job["eval_start_seed"] = self.cfg.get("eval_start_seed", 200000)
            job[stage + "_eval_dir"] = str(destination)
            command = evaluation_command(job, checkpoint, destination)
        self.start(job, command, output / (name + ".log"), gpu)
        print(f"[START] {job['task']} seed={job['seed']} GPU={gpu} stage={stage} attempt={job[key]}", flush=True)

    def advance(self, job, pending):
        stage = job["stage"]
        if job["status"] == "succeeded" and stage != "train":
            try:
                path = Path(job[stage + "_eval_dir"]) / "eval_log.json"
                score = json.loads(path.read_text(encoding="utf-8"))["test/mean_score"]
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError("Invalid evaluation score")
                job[stage + "_eval_score"] = score
            except (OSError, KeyError, ValueError, TypeError) as exc:
                job.update(status="failed", error=str(exc))
        job.setdefault("attempt_history", []).append({
            k: job.get(k) for k in ("stage", "status", "return_code", "log_path", "error", "command")})
        if job["status"] == "failed":
            if job.get("retries", 0) < self.cfg.get("max_retries", 0):
                job.update(retries=job.get("retries", 0) + 1, status="pending")
                pending.append(job)
                print(f"[RETRY] {job['task']} stage={stage} retry={job['retries']}", flush=True)
            elif stage == "best" and "last_eval_score" not in job:
                # Failure of the best checkpoint need not block the independent last evaluation.
                job.update(best_error=job["error"], stage="last", status="pending", retries=0)
                pending.insert(0, job)
        elif stage == "last" and "best_eval_score" not in job:
            job.update(stage="best", status="failed", error=job.get("best_error", "Missing best evaluation"))
        elif stage == "best" and "last_eval_score" in job:
            job.pop("best_error", None)
        elif self.cfg.get("reevaluate") and stage != "last":
            job.update(stage="best" if stage == "train" else "last", status="pending", retries=0)
            pending.insert(0, job)
        if job["status"] != "pending":
            print(f"[{job['status'].upper()}] {job['task']} seed={job['seed']} {job['error']}", flush=True)
        self.persist()

    def train(self):
        self.state["status"] = "training"
        pending = [job for job in self.jobs if job["status"] == "pending"]
        while pending or self.active:
            for gpu in self.cfg["gpus"]:
                count = sum(record.get("gpu") == gpu for _, _, record in self.active)
                while pending and count < self.cfg["jobs_per_gpu"]:
                    job = pending.pop(0)
                    try:
                        self.start_stage(job, gpu)
                        count += 1
                    except (OSError, ValueError) as exc:
                        if any(entry[2] is job for entry in self.active):
                            raise
                        job.update(status="failed", error=str(exc))
                        self.advance(job, pending)
            for entry in list(self.active):
                if entry[0].poll() is not None:
                    record = entry[2]
                    self.finish(entry)
                    self.advance(record, pending)
            if pending or self.active:
                time.sleep(0.2)

    def run(self, resume=False):
        if not resume:
            self.batch_dir.mkdir(parents=True, exist_ok=False)
        with batch_lock(self.batch_dir) as lock:
            self._lock = lock
            if resume:
                self.restore()
            self.state.setdefault("versions", []).append(dict(time=now(), **git_version()))
            return self._run_locked()

    def _run_locked(self):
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
    parser.add_argument("--resume", action="store_true", help="Continue an existing named batch")
    parser.add_argument("--max-retries", type=int, help="Extra attempts per failed stage per invocation")
    parser.add_argument("--reevaluate", action=argparse.BooleanOptionalAction)
    parser.add_argument("--eval-start-seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulate-every", type=int)
    parser.add_argument("--num-epochs", type=int, help="Total actual training epochs; log indices run from 0 to N-1")
    parser.add_argument("--mf-epochs", type=int, help="Trailing mixed FM/MF epochs; preceding epochs use pure FM")
    parser.add_argument("--flow-ratio", type=float, help="FM sample fraction in the mixed phase (e.g. 0.2 means 20%% FM, 80%% MF)")
    parser.add_argument("--interval-sampler", choices=INTERVAL_SAMPLERS)
    parser.add_argument("--ebbflow-max-horizon", type=float,
                        help="Final EbbFlow MF interval cap in [0.2, 1.0] (default 1.0)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without importing ML packages, creating files or starting jobs")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, args)
        if args.resume and not args.batch_name:
            raise ValueError("--resume requires --batch-name")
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
        if "interval_sampler" in cfg:
            print(f"MF interval sampler: {cfg['interval_sampler']}", flush=True)
        if cfg.get("interval_sampler") == "ebbflow":
            print(f"EbbFlow horizon: 0.2 -> {cfg.get('ebbflow_max_horizon', 1.0)} "
                  "(quadratic, 25% to 87.5% of all updates)", flush=True)
        if cfg.get("reevaluate"):
            print(f"Reevaluate best and last checkpoints with test_start_seed={cfg.get('eval_start_seed', 200000)}", flush=True)
        if args.dry_run:
            if args.resume:
                runner.restore()
            for task in cfg["tasks"]:
                print("Reuse complete data, otherwise generate: " + shlex.join(demo_command(cfg, task)))
            for i, job in enumerate(runner.jobs):
                if job["status"] == "succeeded":
                    print(f"Skip completed job: {job['task']} seed={job['seed']}")
                    continue
                if job["stage"] != "train":
                    print(f"Resume {job['stage']} evaluation: {job['task']} seed={job['seed']}")
                    continue
                if args.resume:
                    job["resume"] = (Path(job["output_dir"]) / "checkpoints/latest.ckpt").is_file()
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
            return runner.run(resume=args.resume)
        finally:
            signal.signal(signal.SIGTERM, previous_handler)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
