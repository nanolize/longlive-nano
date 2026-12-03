from abc import ABC, abstractmethod

import torch


def _double_with_alpha(scheduler, pred, xt, timestep):
    # float64 on pred's device; returns pred, xt, sqrt(alpha_t), sqrt(1 - alpha_t)
    alpha = scheduler.alphas_cumprod.double().to(pred.device)[timestep].reshape(-1, 1, 1, 1)
    return pred.double(), xt.double().to(pred.device), alpha ** 0.5, (1 - alpha) ** 0.5


class SchedulerInterface(ABC):
    alphas_cumprod: torch.Tensor  # [T]

    @abstractmethod
    def add_noise(self, clean_latent: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor):
        pass

    def convert_x0_to_noise(self, x0: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        x0_d, xt_d, sqrt_alpha, sqrt_beta = _double_with_alpha(self, x0, xt, timestep)
        return ((xt_d - sqrt_alpha * x0_d) / sqrt_beta).to(x0.dtype)

    def convert_noise_to_x0(self, noise: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        noise_d, xt_d, sqrt_alpha, sqrt_beta = _double_with_alpha(self, noise, xt, timestep)
        return ((xt_d - sqrt_beta * noise_d) / sqrt_alpha).to(noise.dtype)

    def convert_velocity_to_x0(self, velocity: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        velocity_d, xt_d, sqrt_alpha, sqrt_beta = _double_with_alpha(self, velocity, xt, timestep)
        return (sqrt_alpha * xt_d - sqrt_beta * velocity_d).to(velocity.dtype)


class FlowMatchScheduler():

    def __init__(self, num_inference_steps=100, num_train_timesteps=1000, shift=3.0, sigma_max=1.0, sigma_min=0.003 / 1.002, inverse_timesteps=False, extra_one_step=False, reverse_sigmas=False):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.sigma_max = sigma_max
        self.sigma_min = sigma_min
        self.inverse_timesteps = inverse_timesteps
        self.extra_one_step = extra_one_step
        self.reverse_sigmas = reverse_sigmas
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self, num_inference_steps=100, denoising_strength=1.0, training=False):
        start = self.sigma_min + (self.sigma_max - self.sigma_min) * denoising_strength
        extra = int(self.extra_one_step)
        sigmas = torch.linspace(start, self.sigma_min, num_inference_steps + extra)[:num_inference_steps]
        if self.inverse_timesteps:
            sigmas = sigmas.flip(0)
        sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)
        if self.reverse_sigmas:
            sigmas = 1 - sigmas
        self.sigmas = sigmas
        self.timesteps = sigmas * self.num_train_timesteps
        if training:
            bell = torch.exp(-2 * ((self.timesteps - num_inference_steps / 2) / num_inference_steps) ** 2)
            bell = bell - bell.min()
            self.linear_timesteps_weights = bell * (num_inference_steps / bell.sum())

    def _nearest_index(self, timestep, device):
        # timestep: [B] or [B, T]; index of the closest schedule timestep for each entry.
        # Moves the schedule to `device`, so read self.sigmas only after this call.
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        self.sigmas = self.sigmas.to(device)
        self.timesteps = self.timesteps.to(device)
        return (self.timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs().argmin(dim=1)

    def step(self, model_output, timestep, sample, to_final=False):
        index = self._nearest_index(timestep, model_output.device)
        sigma = self.sigmas[index].reshape(-1, 1, 1, 1)
        if to_final or (index + 1 >= len(self.timesteps)).any():
            next_sigma = 1 if (self.inverse_timesteps or self.reverse_sigmas) else 0
        else:
            next_sigma = self.sigmas[index + 1].reshape(-1, 1, 1, 1)
        return sample + model_output * (next_sigma - sigma)

    def add_noise(self, original_samples, noise, timestep):
        index = self._nearest_index(timestep, noise.device)
        sigma = self.sigmas[index].reshape(-1, 1, 1, 1)
        return ((1 - sigma) * original_samples + sigma * noise).type_as(noise)

    def training_target(self, sample, noise, timestep):
        return noise - sample

    def training_weight(self, timestep):
        if timestep.ndim == 2:
            timestep = timestep.flatten(0, 1)
        self.linear_timesteps_weights = self.linear_timesteps_weights.to(timestep.device)
        # the schedule stays on its device here
        index = (self.timesteps.unsqueeze(1) - timestep.unsqueeze(0)).abs().argmin(dim=0)
        return self.linear_timesteps_weights[index]
