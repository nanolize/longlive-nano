"""Inputs to the Wan flow-matching solvers whose results are recorded on the original."""
import numpy as np
import torch

from wan.utils import (FlowDPMSolverMultistepScheduler,
                       FlowUniPCMultistepScheduler, get_sampling_sigmas,
                       retrieve_timesteps)


def rounded(values, digits=4):
    return [round(float(v), digits) + 0.0 for v in values]


def model(x, t):
    return 0.25 * x + float(t) / 2000.0


def loop(scheduler, count, shift):
    scheduler.set_timesteps(count, device="cpu", shift=shift)
    x = torch.tensor([[[0.5, -1.0, 2.0]]])
    trace = []
    for t in scheduler.timesteps:
        x = scheduler.step(model(x, t), t, x).prev_sample
        trace.append(rounded(x.flatten().tolist(), 3))
    return [scheduler.timesteps.tolist(), trace, scheduler.step_index]


def scenario_sampling_sigmas_ten_steps_shift_five():
    return rounded(get_sampling_sigmas(10, 5.0), 6)


def scenario_sampling_sigmas_shift_below_one():
    return rounded(get_sampling_sigmas(6, 0.25), 6)


def scenario_dpm_timesteps_eight_steps_shift_eight():
    timesteps, steps = retrieve_timesteps(FlowDPMSolverMultistepScheduler(), 8, device="cpu", shift=8.0)
    return [timesteps.tolist(), steps]


def scenario_unipc_timesteps_from_sampling_sigmas_shift_five():
    timesteps, steps = retrieve_timesteps(
        FlowUniPCMultistepScheduler(), device="cpu", sigmas=get_sampling_sigmas(7, 5.0))
    return [timesteps.tolist(), steps]


def scenario_unipc_timesteps_hundred_train_steps():
    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=100, shift=2.0)
    scheduler.set_timesteps(5, device="cpu")
    return [scheduler.timesteps.tolist(), len(scheduler)]


def scenario_dpm_dynamic_shifting_mu_one():
    scheduler = FlowDPMSolverMultistepScheduler(use_dynamic_shifting=True)
    scheduler.set_timesteps(6, device="cpu", mu=1.0)
    return scheduler.timesteps.tolist()


def scenario_set_timesteps_with_a_plain_list_of_sigmas():
    FlowDPMSolverMultistepScheduler().set_timesteps(sigmas=[0.8, 0.4], device="cpu")


def scenario_dpm_five_step_loop_shift_three():
    return loop(FlowDPMSolverMultistepScheduler(), 5, 3.0)


def scenario_dpm_third_order_seven_step_loop():
    return loop(FlowDPMSolverMultistepScheduler(solver_order=3), 7, 5.0)


def scenario_dpm_heun_six_step_loop():
    return loop(FlowDPMSolverMultistepScheduler(solver_type="heun"), 6, 2.0)


def scenario_unipc_five_step_loop_shift_three():
    return loop(FlowUniPCMultistepScheduler(), 5, 3.0)


def scenario_unipc_third_order_seven_step_loop():
    return loop(FlowUniPCMultistepScheduler(solver_order=3), 7, 5.0)


def scenario_unipc_corrector_disabled_at_first_two_steps():
    return loop(FlowUniPCMultistepScheduler(disable_corrector=[0, 1]), 5, 3.0)


def scenario_unipc_step_past_the_last_timestep():
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(2, device="cpu")
    x = torch.tensor([[[0.5, -1.0, 2.0]]])
    for t in scheduler.timesteps:
        x = scheduler.step(model(x, t), t, x).prev_sample
    scheduler.step(model(x, 499), 499, x)


def scenario_dpm_step_past_the_last_timestep():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(2, device="cpu")
    x = torch.tensor([[[0.5, -1.0, 2.0]]])
    for t in scheduler.timesteps:
        x = scheduler.step(model(x, t), t, x).prev_sample
    try:
        scheduler.step(model(x, 499), 499, x)
    except IndexError:
        return ["IndexError", scheduler.step_index]
    return ["no error", scheduler.step_index]


def scenario_dpm_step_with_timestep_not_in_schedule():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(4, device="cpu")
    x = torch.tensor([[[0.5, -1.0, 2.0]]])
    try:
        scheduler.step(model(x, 123), 123, x)
    except IndexError:
        return ["IndexError", scheduler.step_index]
    return ["no error", scheduler.step_index]


def scenario_add_noise_before_set_timesteps_batch_of_three():
    scheduler = FlowUniPCMultistepScheduler(shift=3.0)
    out = scheduler.add_noise(
        torch.tensor([[1.0], [2.0], [3.0]]), torch.tensor([[-1.0], [0.5], [4.0]]),
        scheduler.timesteps[[0, 500, 999]])
    return [list(out.shape), rounded(out.flatten().tolist(), 4)]


def scenario_set_timesteps_again_after_two_steps():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(4, device="cpu")
    scheduler.set_begin_index(1)
    x = torch.tensor([[[0.5, -1.0, 2.0]]])
    for t in scheduler.timesteps[1:3]:
        x = scheduler.step(model(x, t), t, x).prev_sample
    before = [scheduler.step_index, scheduler.begin_index]
    scheduler.set_timesteps(3, device="cpu")
    after = [scheduler.step_index, scheduler.begin_index, scheduler.timesteps.tolist()]
    first = scheduler.step(model(x, 999), 999, x).prev_sample
    return [before, after, rounded(first.flatten().tolist(), 3), scheduler.step_index]
