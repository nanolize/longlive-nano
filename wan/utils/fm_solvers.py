import inspect
import math
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import (KarrasDiffusionSchedulers,
                                                   SchedulerMixin,
                                                   SchedulerOutput)
from diffusers.utils import deprecate
from diffusers.utils.torch_utils import randn_tensor

_COMPATIBLES = [e.name for e in KarrasDiffusionSchedulers]
_NO_STEPS = "Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler"
_MISSING = "missing `{}` as a required keyward argument"
_MISSING_TIGHT = " missing`{}` as a required keyward argument"
_IGNORED = "Passing `{}` is deprecated and has no effect as model output conversion is now handled via an internal counter `self.step_index`"


def _shifted(sigmas, shift):
    return shift * sigmas / (1 + (shift - 1) * sigmas)


def get_sampling_sigmas(sampling_steps, shift):
    return _shifted(np.linspace(1, 0, sampling_steps + 1)[:sampling_steps], shift)


def retrieve_timesteps(
    scheduler,
    num_inference_steps=None,
    device=None,
    timesteps=None,
    sigmas=None,
    **kwargs,
):
    if timesteps is not None and sigmas is not None:
        raise ValueError(
            "Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values"
        )
    if timesteps is None and sigmas is None:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        return scheduler.timesteps, num_inference_steps
    name, kind, custom = ("sigmas", "sigmas", sigmas) if timesteps is None else ("timesteps", "timestep", timesteps)
    if name not in inspect.signature(scheduler.set_timesteps).parameters:
        raise ValueError(
            f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
            f" {kind} schedules. Please check whether you are using the correct scheduler."
        )
    scheduler.set_timesteps(device=device, **{name: custom}, **kwargs)
    return scheduler.timesteps, len(scheduler.timesteps)


def _legacy_args(args, kwargs, ignored, missing, **required):
    """Resolve the old positional calling convention of the public update methods.

    `ignored` names the leading positionals (or keywords) that only draw a deprecation warning;
    `required` maps the arguments that may follow them positionally to their keyword values, and
    their resolved values are returned in that order. `missing` is the error text, formatted with
    the absent name. Call it from the public method itself so the warning points at that method.
    """
    values = []
    for position, (name, value) in enumerate(required.items(), len(ignored)):
        if value is None:
            if len(args) <= position:
                raise ValueError(missing.format(name))
            value = args[position]
        values.append(value)
    for position, name in enumerate(ignored):
        if (args[position] if len(args) > position else kwargs.pop(name, None)) is not None:
            label = "timesteps" if name == "timestep" else name
            deprecate(label, "1.0.0", _IGNORED.format(label), stacklevel=3)
    return values


def _log_snr(sigma):
    return torch.log(1 - sigma) - torch.log(sigma)


def _init_schedule(self, num_train_timesteps, shift, use_dynamic_shifting, solver_order):
    self.num_inference_steps = None
    sigmas = 1.0 - np.linspace(1, 1 / num_train_timesteps, num_train_timesteps)[::-1].copy()
    sigmas = torch.from_numpy(sigmas).to(dtype=torch.float32)
    if not use_dynamic_shifting:
        sigmas = _shifted(sigmas, shift)
    self.sigmas = sigmas
    self.timesteps = sigmas * num_train_timesteps
    self.sigma_min = sigmas[-1].item()
    self.sigma_max = sigmas[0].item()
    _reset(self, solver_order)


def _reset(self, solver_order):
    self.model_outputs = [None] * solver_order
    self.lower_order_nums = 0
    self._step_index = None
    self._begin_index = None


def _set_timesteps(self, num_inference_steps, device, sigmas, mu, shift):
    config = self.config
    if config.use_dynamic_shifting and mu is None:
        raise ValueError(
            " you have to pass a value for `mu` when `use_dynamic_shifting` is set to be `True`"
        )
    if sigmas is None:
        sigmas = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
    if config.use_dynamic_shifting:
        sigmas = self.time_shift(mu, 1.0, sigmas)
    else:
        sigmas = _shifted(sigmas, config.shift if shift is None else shift)

    if config.final_sigmas_type == "sigma_min":
        # Neither scheduler defines alphas_cumprod; this mode works only if the caller sets it.
        sigma_last = ((1 - self.alphas_cumprod[0]) / self.alphas_cumprod[0])**0.5
    elif config.final_sigmas_type == "zero":
        sigma_last = 0
    else:
        raise ValueError(
            f"`final_sigmas_type` must be one of 'zero', or 'sigma_min', but got {config.final_sigmas_type}"
        )

    timesteps = sigmas * config.num_train_timesteps
    self.sigmas = torch.from_numpy(np.concatenate([sigmas, [sigma_last]]).astype(np.float32))
    self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.int64)
    self.num_inference_steps = len(timesteps)
    _reset(self, config.solver_order)


def _time_shift(mu, sigma, t):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1)**sigma)


def _threshold(self, sample):
    dtype = sample.dtype
    batch, channels, *rest = sample.shape
    if dtype not in (torch.float32, torch.float64):
        sample = sample.float()
    flat = sample.reshape(batch, channels * np.prod(rest))
    s = torch.quantile(flat.abs(), self.config.dynamic_thresholding_ratio, dim=1)
    s = torch.clamp(s, min=1, max=self.config.sample_max_value).unsqueeze(1)
    return (torch.clamp(flat, -s, s) / s).reshape(batch, channels, *rest).to(dtype)


def _convert(self, model_output, sample, predict_x0, expected):
    """Turn a flow prediction into the x0 estimate (`predict_x0`) or the noise estimate."""
    if self.config.prediction_type != "flow_prediction":
        raise ValueError(
            f"prediction_type given as {self.config.prediction_type} must be one of `epsilon`, `sample`,"
            f" `v_prediction`{expected}"
        )
    sigma = self.sigmas[self.step_index]
    if predict_x0 or self.config.thresholding:
        x0 = sample - sigma * model_output
        if self.config.thresholding:
            x0 = _threshold(self, x0)
        return x0 if predict_x0 else model_output + x0
    return sample - (1 - sigma) * model_output


def _index_for_timestep(self, timestep, schedule_timesteps):
    if schedule_timesteps is None:
        schedule_timesteps = self.timesteps
    matches = (schedule_timesteps == timestep).nonzero()
    # With duplicates the second match is taken, so a run started mid-schedule skips no sigma.
    return matches[1 if len(matches) > 1 else 0].item()


def _begin_step(self, timestep):
    if self.num_inference_steps is None:
        raise ValueError(_NO_STEPS)
    if self.step_index is not None:
        return
    if self.begin_index is None:
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.to(self.timesteps.device)
        self._step_index = self.index_for_timestep(timestep)
    else:
        self._step_index = self._begin_index


def _end_step(self, prev_sample, return_dict):
    if self.lower_order_nums < self.config.solver_order:
        self.lower_order_nums += 1
    self._step_index += 1
    return SchedulerOutput(prev_sample=prev_sample) if return_dict else (prev_sample,)


def _add_noise(self, original_samples, noise, timesteps):
    device = original_samples.device
    sigmas = self.sigmas.to(device=device, dtype=original_samples.dtype)
    # mps has no float64, so float timesteps are compared in float32 there.
    cast = {"dtype": torch.float32} if device.type == "mps" and torch.is_floating_point(timesteps) else {}
    schedule_timesteps = self.timesteps.to(device, **cast)
    timesteps = timesteps.to(device, **cast)

    if self.begin_index is None:
        indices = [self.index_for_timestep(t, schedule_timesteps) for t in timesteps]
    else:
        # After the first step the running index applies, before it the begin index.
        index = self.begin_index if self.step_index is None else self.step_index
        indices = [index] * timesteps.shape[0]

    sigma = sigmas[indices].flatten()
    sigma = sigma.reshape(-1, *[1] * (original_samples.ndim - 1))
    return (1 - sigma) * original_samples + sigma * noise


class FlowDPMSolverMultistepScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = _COMPATIBLES
    order = 1

    @register_to_config
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        prediction_type: str = "flow_prediction",
        shift: Optional[float] = 1.0,
        use_dynamic_shifting=False,
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        sample_max_value: float = 1.0,
        algorithm_type: str = "dpmsolver++",
        solver_type: str = "midpoint",
        lower_order_final: bool = True,
        euler_at_final: bool = False,
        final_sigmas_type: Optional[str] = "zero",
        lambda_min_clipped: float = -float("inf"),
        variance_type: Optional[str] = None,
        invert_sigmas: bool = False,
    ):
        if algorithm_type in ("dpmsolver", "sde-dpmsolver"):
            deprecate(
                "algorithm_types dpmsolver and sde-dpmsolver", "1.0.0",
                f"algorithm_type {algorithm_type} is deprecated and will be removed in a future version. Choose from `dpmsolver++` or `sde-dpmsolver++` instead"
            )
        elif algorithm_type == "deis":
            self.register_to_config(algorithm_type="dpmsolver++")
        elif algorithm_type not in ("dpmsolver++", "sde-dpmsolver++"):
            raise NotImplementedError(f"{algorithm_type} is not implemented for {self.__class__}")

        if solver_type in ("logrho", "bh1", "bh2"):
            self.register_to_config(solver_type="midpoint")
        elif solver_type not in ("midpoint", "heun"):
            raise NotImplementedError(f"{solver_type} is not implemented for {self.__class__}")

        # Tested on the argument, not the config: `deis`, remapped above, still fails this check.
        if algorithm_type not in ("dpmsolver++", "sde-dpmsolver++") and final_sigmas_type == "zero":
            raise ValueError(
                f"`final_sigmas_type` {final_sigmas_type} is not supported for `algorithm_type` {algorithm_type}. Please choose `sigma_min` instead."
            )

        _init_schedule(self, num_train_timesteps, shift, use_dynamic_shifting, solver_order)

    @property
    def step_index(self):
        return self._step_index

    @property
    def begin_index(self):
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0):
        self._begin_index = begin_index

    def set_timesteps(
        self,
        num_inference_steps: Union[int, None] = None,
        device: Union[str, torch.device] = None,
        sigmas: Optional[List[float]] = None,
        mu: Optional[Union[float, None]] = None,
        shift: Optional[Union[float, None]] = None,
    ):
        _set_timesteps(self, num_inference_steps, device, sigmas, mu, shift)

    def time_shift(self, mu: float, sigma: float, t: torch.Tensor):
        return _time_shift(mu, sigma, t)

    def convert_model_output(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        sample, = _legacy_args(args, kwargs, ("timestep",), _MISSING, sample=sample)
        predict_x0 = self.config.algorithm_type in ("dpmsolver++", "sde-dpmsolver++")
        return _convert(self, model_output, sample, predict_x0,
                        f"{',' if predict_x0 else ''} or `flow_prediction` for the FlowDPMSolverMultistepScheduler.")

    def _update(self, outputs, sample, noise, order):
        """One multistep update of the given order; `outputs` ends with the newest converted output."""
        i = self.step_index
        sigma_t, sigma_s = self.sigmas[i + 1], self.sigmas[i]
        alpha_t, alpha_s = 1 - sigma_t, 1 - sigma_s
        lambda_s = _log_snr(sigma_s)
        h = _log_snr(sigma_t) - lambda_s
        d0 = outputs[-1]
        if order > 1:
            lambda_s1 = _log_snr(self.sigmas[i - 1])
            r0 = (lambda_s - lambda_s1) / h
            d1 = (1.0 / r0) * (d0 - outputs[-2])
        if order > 2:
            r1 = (lambda_s1 - _log_snr(self.sigmas[i - 2])) / h
            bend = d1 - (1.0 / r1) * (outputs[-2] - outputs[-3])
            d1, d2 = d1 + (r0 / (r0 + r1)) * bend, (1.0 / (r0 + r1)) * bend

        algorithm = self.config.algorithm_type
        # Applies to the second derivative term; the third-order update always takes this form.
        heun = order > 2 or self.config.solver_type == "heun"
        # The third-order update exists for the ODE variants only; with an SDE variant no branch
        # binds x_t and the return raises UnboundLocalError.
        if algorithm == "dpmsolver++":
            e = torch.exp(-h) - 1.0
            x_t = (sigma_t / sigma_s) * sample - (alpha_t * e) * d0
            if order > 1:
                x_t = x_t + (alpha_t * (e / h + 1.0)) * d1 if heun else x_t - 0.5 * (alpha_t * e) * d1
            if order > 2:
                x_t = x_t - (alpha_t * ((e + h) / h**2 - 0.5)) * d2
        elif algorithm == "dpmsolver":
            e = torch.exp(h) - 1.0
            x_t = (alpha_t / alpha_s) * sample - (sigma_t * e) * d0
            if order > 1:
                x_t = x_t - (sigma_t * (e / h - 1.0) if heun else 0.5 * (sigma_t * e)) * d1
            if order > 2:
                x_t = x_t - (sigma_t * ((e - h) / h**2 - 0.5)) * d2
        elif algorithm == "sde-dpmsolver++" and order < 3:
            assert noise is not None
            e = 1 - torch.exp(-2.0 * h)
            x_t = (sigma_t / sigma_s * torch.exp(-h)) * sample + (alpha_t * e) * d0
            if order > 1:
                x_t = x_t + (alpha_t * (e / (-2.0 * h) + 1.0) if heun else 0.5 * (alpha_t * e)) * d1
            x_t = x_t + sigma_t * torch.sqrt(e) * noise
        elif algorithm == "sde-dpmsolver" and order < 3:
            assert noise is not None
            e = torch.exp(h) - 1.0
            x_t = (alpha_t / alpha_s) * sample - 2.0 * (sigma_t * e) * d0
            if order > 1:
                x_t = x_t - (2.0 * (sigma_t * (e / h - 1.0)) if heun else sigma_t * e) * d1
            x_t = x_t + sigma_t * torch.sqrt(torch.exp(2 * h) - 1.0) * noise
        return x_t

    def dpm_solver_first_order_update(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        noise: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        sample, = _legacy_args(args, kwargs, ("timestep", "prev_timestep"), " " + _MISSING, sample=sample)
        return self._update([model_output], sample, noise, 1)

    def multistep_dpm_solver_second_order_update(
        self,
        model_output_list: List[torch.Tensor],
        *args,
        sample: torch.Tensor = None,
        noise: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        sample, = _legacy_args(args, kwargs, ("timestep_list", "prev_timestep"), " " + _MISSING, sample=sample)
        return self._update(model_output_list, sample, noise, 2)

    def multistep_dpm_solver_third_order_update(
        self,
        model_output_list: List[torch.Tensor],
        *args,
        sample: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        sample, = _legacy_args(args, kwargs, ("timestep_list", "prev_timestep"), _MISSING_TIGHT, sample=sample)
        return self._update(model_output_list, sample, None, 3)

    def index_for_timestep(self, timestep, schedule_timesteps=None):
        return _index_for_timestep(self, timestep, schedule_timesteps)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[int, torch.Tensor],
        sample: torch.Tensor,
        generator=None,
        variance_noise: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Union[SchedulerOutput, Tuple]:
        _begin_step(self, timestep)
        config = self.config
        remaining = len(self.timesteps) - self.step_index
        few_steps = config.lower_order_final and len(self.timesteps) < 15
        first_order_final = remaining == 1 and (
            config.euler_at_final or few_steps or config.final_sigmas_type == "zero")

        model_output = self.convert_model_output(model_output, sample=sample)
        self.model_outputs.append(model_output)
        del self.model_outputs[0]

        sample = sample.to(torch.float32)
        noise = None
        if config.algorithm_type in ("sde-dpmsolver", "sde-dpmsolver++"):
            if variance_noise is None:
                noise = randn_tensor(
                    model_output.shape, generator=generator, device=model_output.device, dtype=torch.float32)
            else:
                noise = variance_noise.to(device=model_output.device, dtype=torch.float32)

        if config.solver_order == 1 or self.lower_order_nums < 1 or first_order_final:
            prev_sample = self.dpm_solver_first_order_update(model_output, sample=sample, noise=noise)
        elif config.solver_order == 2 or self.lower_order_nums < 2 or remaining == 2 and few_steps:
            prev_sample = self.multistep_dpm_solver_second_order_update(
                self.model_outputs, sample=sample, noise=noise)
        else:
            prev_sample = self.multistep_dpm_solver_third_order_update(self.model_outputs, sample=sample)

        return _end_step(self, prev_sample.to(model_output.dtype), return_dict)

    def scale_model_input(self, sample: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return sample

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        return _add_noise(self, original_samples, noise, timesteps)

    def __len__(self):
        return self.config.num_train_timesteps
