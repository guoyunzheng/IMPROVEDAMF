from typing import Optional
import os
import pathlib
import hydra
import copy
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
import dill
import torch
import threading


class BaseWorkspace:
    include_keys = tuple()
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir: Optional[str]=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None
        self._saving_error = None

    def wait_for_checkpoint(self):
        if self._saving_thread is not None:
            self._saving_thread.join()
        if self._saving_error is not None:
            raise RuntimeError("Checkpoint write failed") from self._saving_error

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def run(self):
        """
        Create any resource shouldn't be serialized as local variables
        """
        pass

    def save_model(self, model, exclude_obs_encoder=False):
        """
        Return a (possibly filtered) state_dict.

        Rules:
        - If exclude_obs_encoder is False: return full state_dict.
        - If exclude_obs_encoder is True:
            * drop all keys starting with "obs_encoder."
            * BUT keep keys starting with "obs_encoder.learnable." (if present)
        """
        sd = model.state_dict()

        if not exclude_obs_encoder:
            return sd

        obs_prefix = "obs_encoder."
        keep_prefix = "obs_encoder.learnable."

        filtered = {
            k: v
            for k, v in sd.items()
            if (not k.startswith(obs_prefix)) or k.startswith(keep_prefix)
        }
        return filtered


    def save_checkpoint(self, path=None, tag='latest',
            exclude_keys=None,
            include_keys=None,
            use_thread=True,
            exclude_obs_encoder=False):
        self.wait_for_checkpoint()
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)

        path.parent.mkdir(parents=False, exist_ok=True)
        payload = {
            'cfg': self.cfg,
            'state_dicts': dict(),
            'pickles': dict()
        }

        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                # modules, optimizers and samplers etc
                # special save procedure for model objects
                if (key == 'model') or (key == 'ema_model'):
                    if use_thread:
                        payload['state_dicts'][key] = _copy_to_cpu(self.save_model(value, exclude_obs_encoder=False))
                    else:
                        payload['state_dicts'][key] = self.save_model(value, exclude_obs_encoder=False)
                elif key not in exclude_keys:
                    if use_thread:
                        payload['state_dicts'][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload['state_dicts'][key] = value.state_dict()
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        def write_payload():
            temporary = path.with_suffix(path.suffix + '.tmp')
            try:
                with temporary.open('wb') as stream:
                    torch.save(payload, stream, pickle_module=dill)
                os.replace(temporary, path)
            except Exception as exc:
                temporary.unlink(missing_ok=True)
                if not use_thread:
                    raise
                self._saving_error = exc

        if use_thread:
            self._saving_thread = threading.Thread(target=write_payload)
            self._saving_thread.start()
        else:
            write_payload()
        return str(path.absolute())

    def get_checkpoint_path(self, tag='latest'):
        return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload['pickles'].keys()

        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload['pickles']:
                self.__dict__[key] = dill.loads(payload['pickles'][key])

    def load_checkpoint(self, path=None, tag='latest',
            exclude_keys=None,
            include_keys=None,
            **kwargs):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        with path.open('rb') as stream:
            payload = torch.load(stream, pickle_module=dill, **kwargs)
        self.load_payload(payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys)
        return payload

    @classmethod
    def create_from_checkpoint(cls, path,
            exclude_keys=None,
            include_keys=None,
            **kwargs):
        payload = torch.load(open(path, 'rb'), pickle_module=dill)
        instance = cls(payload['cfg'])
        instance.load_payload(
            payload=payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs)
        return instance

    def save_snapshot(self, tag='latest'):
        """
        Quick loading and saving for reserach, saves full state of the workspace.

        However, loading a snapshot assumes the code stays exactly the same.
        Use save_checkpoint for long-term storage.
        """
        path = pathlib.Path(self.output_dir).joinpath('snapshots', f'{tag}.pkl')
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open('wb'), pickle_module=dill)
        return str(path.absolute())

    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, 'rb'), pickle_module=dill)


def _copy_to_cpu(x):
    if isinstance(x, torch.Tensor):
        # CPU training otherwise shares storage with an asynchronous writer.
        return x.detach().to('cpu', copy=True)
    elif isinstance(x, dict):
        result = dict()
        for k, v in x.items():
            result[k] = _copy_to_cpu(v)
        return result
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)
