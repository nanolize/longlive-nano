from typing import List, Optional, Tuple, Union

import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin, SchedulerOutput

from .fm_solvers import (_COMPATIBLES, _MISSING, _MISSING_TIGHT, _add_noise,
                         _begin_step, _convert, _end_step, _index_for_timestep,
                         _init_schedule, _legacy_args, _log_snr,
                         _set_timesteps, _time_shift)


class FlowUniPCMultistepScheduler(SchedulerMixin, ConfigMixin):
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
        predict_x0: bool = True,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: List[int] = [],
        solver_p: SchedulerMixin = None,
        timestep_spacing: str = "linspace",
        steps_offset: int = 0,
        final_sigmas_type: Optional[str] = "zero",
    ):
        if solver_type in ("midpoint", "heun", "logrho"):
            self.register_to_config(solver_type="bh2")
        elif solver_type not in ("bh1", "bh2"):
            raise NotImplementedError(f"{solver_type} is not implemented for {self.__class__}")

        self.predict_x0 = predict_x0
        self.timestep_list = [None] * solver_order
        self.disable_corrector = disable_corrector
        self.solver_p = solver_p
        self.last_sample = None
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
        self.last_sample = None
        if self.solver_p:
            self.solver_p.set_timesteps(self.num_inference_steps, device=device)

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
        return _convert(self, model_output, sample, self.predict_x0,
                        " or `flow_prediction` for the UniPCMultistepScheduler.")

    def _bh_update(self, x, start, order, device, model_t=None):
        """B(h) update of `x` from sigma index `start` to `start + 1`, using the stored outputs.

        Without `model_t` this is the predictor; with it (the converted output at the target
        sigma) the corrector, which has one more unknown and so one more equation.
        """
        m0 = self.model_outputs[-1]
        sigma_t, sigma_s0 = self.sigmas[start + 1], self.sigmas[start]
        lambda_s0 = _log_snr(sigma_s0)
        h = _log_snr(sigma_t) - lambda_s0

        rks, d1s = [], []
        for k in range(1, order):
            rk = (_log_snr(self.sigmas[start - k]) - lambda_s0) / h
            rks.append(rk)
            d1s.append((self.model_outputs[-(k + 1)] - m0) / rk)
        rks = torch.tensor(rks + [1.0], device=device)

        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        if self.config.solver_type == "bh1":
            b_h = hh
        elif self.config.solver_type == "bh2":
            b_h = h_phi_1
        else:
            raise NotImplementedError()

        rows, b = [], []
        h_phi_k, factorial = h_phi_1 / hh - 1, 1
        for k in range(1, order + 1):
            rows.append(torch.pow(rks, k - 1))
            b.append(h_phi_k * factorial / b_h)
            factorial *= k + 1
            h_phi_k = h_phi_k / hh - 1 / factorial
        b = torch.tensor(b, device=device)

        unknowns = order - (model_t is None)
        if unknowns == 1:
            rhos = torch.tensor([0.5], dtype=x.dtype, device=device)
        elif unknowns:
            rhos = torch.linalg.solve(torch.stack(rows)[:unknowns, :unknowns], b[:unknowns]).to(device).to(x.dtype)

        residual = torch.einsum("k,bkc...->bc...", rhos[:order - 1], torch.stack(d1s, dim=1)) if d1s else 0
        if model_t is not None:
            residual = residual + rhos[-1] * (model_t - m0)
        if self.predict_x0:
            x_t = sigma_t / sigma_s0 * x - (1 - sigma_t) * h_phi_1 * m0 - (1 - sigma_t) * b_h * residual
        else:
            x_t = (1 - sigma_t) / (1 - sigma_s0) * x - sigma_t * h_phi_1 * m0 - sigma_t * b_h * residual
        return x_t.to(x.dtype)

    def multistep_uni_p_bh_update(
        self,
        model_output: torch.Tensor,
        *args,
        sample: torch.Tensor = None,
        order: int = None,
        **kwargs,
    ) -> torch.Tensor:
        sample, order = _legacy_args(args, kwargs, ("prev_timestep",), " " + _MISSING, sample=sample, order=order)
        if self.solver_p:
            return self.solver_p.step(model_output, self.timestep_list[-1], sample).prev_sample
        return self._bh_update(sample, self.step_index, order, sample.device)

    def multistep_uni_c_bh_update(
        self,
        this_model_output: torch.Tensor,
        *args,
        last_sample: torch.Tensor = None,
        this_sample: torch.Tensor = None,
        order: int = None,
        **kwargs,
    ) -> torch.Tensor:
        last_sample, this_sample, order = _legacy_args(
            args, kwargs, ("this_timestep",), _MISSING_TIGHT,
            last_sample=last_sample, this_sample=this_sample, order=order)
        # this_sample only supplies the device: the correction restarts from last_sample.
        return self._bh_update(last_sample, self.step_index - 1, order, this_sample.device, this_model_output)

    def index_for_timestep(self, timestep, schedule_timesteps=None):
        return _index_for_timestep(self, timestep, schedule_timesteps)

    def step(self,
             model_output: torch.Tensor,
             timestep: Union[int, torch.Tensor],
             sample: torch.Tensor,
             return_dict: bool = True,
             generator=None) -> Union[SchedulerOutput, Tuple]:
        _begin_step(self, timestep)
        converted = self.convert_model_output(model_output, sample=sample)
        if (self.step_index > 0 and self.step_index - 1 not in self.disable_corrector
                and self.last_sample is not None):
            sample = self.multistep_uni_c_bh_update(
                this_model_output=converted,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
            )

        for history, newest in ((self.model_outputs, converted), (self.timestep_list, timestep)):
            history.append(newest)
            del history[0]

        order = self.config.solver_order
        if self.config.lower_order_final:
            order = min(order, len(self.timesteps) - self.step_index)
        # Order used by this predictor and by the next step's corrector; grows during warm-up.
        self.this_order = min(order, self.lower_order_nums + 1)
        assert self.this_order > 0

        self.last_sample = sample
        # The raw output is passed on because solver_p, when set, converts it itself.
        prev_sample = self.multistep_uni_p_bh_update(
            model_output=model_output, sample=sample, order=self.this_order)
        return _end_step(self, prev_sample, return_dict)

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
