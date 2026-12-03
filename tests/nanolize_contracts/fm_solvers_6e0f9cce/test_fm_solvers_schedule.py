"""Schedules of the Wan flow-matching solvers: sampling sigmas, timesteps, indices, noise levels."""
import numpy as np
import pytest
import torch

from wan.utils import (FlowDPMSolverMultistepScheduler,
                       FlowUniPCMultistepScheduler, get_sampling_sigmas,
                       retrieve_timesteps)

SCHEDULERS = [FlowDPMSolverMultistepScheduler, FlowUniPCMultistepScheduler]


def noise_levels(scheduler, timesteps):
    """The sigma the scheduler holds for each timestep: add_noise(0, 1, t) is sigma_t."""
    count = len(timesteps)
    out = scheduler.add_noise(
        torch.zeros(count, 1), torch.ones(count, 1), torch.tensor(timesteps))
    assert list(out.shape) == [count, 1]
    return out.flatten().tolist()


def test_get_sampling_sigmas_without_shift_is_linear():
    sigmas = get_sampling_sigmas(4, 1.0)
    assert isinstance(sigmas, np.ndarray)
    assert sigmas.shape == (4,)
    assert sigmas.tolist() == pytest.approx([1.0, 0.75, 0.5, 0.25], abs=1e-12)


def test_get_sampling_sigmas_applies_shift():
    assert get_sampling_sigmas(4, 3.0).tolist() == pytest.approx(
        [1.0, 0.9, 0.75, 0.5], abs=1e-12)
    assert get_sampling_sigmas(5, 0.5).tolist() == pytest.approx(
        [1.0, 2.0 / 3.0, 3.0 / 7.0, 0.25, 1.0 / 9.0], abs=1e-12)


def test_get_sampling_sigmas_single_and_zero_steps():
    assert get_sampling_sigmas(1, 5.0).tolist() == pytest.approx([1.0])
    empty = get_sampling_sigmas(0, 3.0)
    assert empty.shape == (0,)
    assert empty.tolist() == []


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_len_is_number_of_train_timesteps(cls):
    assert len(cls()) == 1000
    assert len(cls(num_train_timesteps=10)) == 10


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_new_scheduler_has_training_schedule_and_no_indices(cls):
    scheduler = cls(num_train_timesteps=10)
    assert scheduler.step_index is None
    assert scheduler.begin_index is None
    assert scheduler.timesteps.tolist() == pytest.approx(
        [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0], abs=1e-4)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_new_scheduler_applies_shift_to_training_schedule(cls):
    scheduler = cls(num_train_timesteps=4, shift=3.0)
    # sigmas 0.75, 0.5, 0.25, 0 shifted by 3 s / (1 + 2 s), times 4
    assert scheduler.timesteps.tolist() == pytest.approx(
        [3.6, 3.0, 2.0, 0.0], abs=1e-4)
    dynamic = cls(num_train_timesteps=4, shift=3.0, use_dynamic_shifting=True)
    assert dynamic.timesteps.tolist() == pytest.approx(
        [3.0, 2.0, 1.0, 0.0], abs=1e-4)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_set_timesteps_default_schedule(cls):
    scheduler = cls()
    scheduler.set_timesteps(4, device="cpu")
    assert scheduler.timesteps.dtype == torch.int64
    assert scheduler.timesteps.tolist() == [999, 749, 499, 249]
    assert noise_levels(scheduler, [999, 749, 499, 249]) == pytest.approx(
        [0.999, 0.74925, 0.4995, 0.24975], abs=1e-6)
    assert scheduler.step_index is None
    assert scheduler.begin_index is None


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_set_timesteps_shift_argument_overrides_config(cls):
    scheduler = cls()
    scheduler.set_timesteps(4, device="cpu", shift=3.0)
    assert scheduler.timesteps.tolist() == [999, 899, 749, 499]
    assert noise_levels(scheduler, [999, 899, 749, 499]) == pytest.approx(
        [0.99966645, 0.89963979, 0.74962479, 0.49966657], abs=1e-6)
    scheduler.set_timesteps(4, device="cpu", shift=5.0)
    assert scheduler.timesteps.tolist() == [999, 937, 833, 624]
    # without the argument the configured shift (1.0) is used again
    scheduler.set_timesteps(4, device="cpu")
    assert scheduler.timesteps.tolist() == [999, 749, 499, 249]


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_set_timesteps_uses_configured_shift(cls):
    scheduler = cls(shift=3.0)
    scheduler.set_timesteps(4, device="cpu")
    assert scheduler.timesteps.tolist() == [999, 899, 749, 499]
    assert noise_levels(scheduler, [999, 899, 749, 499]) == pytest.approx(
        [0.99988878, 0.89987987, 0.74987489, 0.49988878], abs=1e-6)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_set_timesteps_one_step_and_zero_steps(cls):
    scheduler = cls(num_train_timesteps=10)
    scheduler.set_timesteps(1, device="cpu")
    assert scheduler.timesteps.tolist() == [8]
    assert noise_levels(scheduler, [8]) == pytest.approx([0.9], abs=1e-6)
    scheduler.set_timesteps(0, device="cpu")
    assert scheduler.timesteps.tolist() == []
    assert scheduler.timesteps.dtype == torch.int64


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_set_timesteps_custom_sigmas(cls):
    scheduler = cls()
    scheduler.set_timesteps(sigmas=np.array([0.8, 0.6, 0.4, 0.2]), device="cpu")
    assert scheduler.timesteps.tolist() == [800, 600, 400, 200]
    assert noise_levels(scheduler, [800, 600, 400, 200]) == pytest.approx(
        [0.8, 0.6, 0.4, 0.2], abs=1e-6)
    scheduler.set_timesteps(
        sigmas=np.array([1.0, 0.75, 0.5, 0.25]), device="cpu", shift=3.0)
    assert scheduler.timesteps.tolist() == [1000, 900, 750, 500]
    assert noise_levels(scheduler, [1000, 900, 750, 500]) == pytest.approx(
        [1.0, 0.9, 0.75, 0.5], abs=1e-6)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_dynamic_shifting_needs_mu(cls):
    scheduler = cls(use_dynamic_shifting=True)
    with pytest.raises(ValueError) as info:
        scheduler.set_timesteps(4, device="cpu")
    assert str(info.value) == (
        " you have to pass a value for `mu` when `use_dynamic_shifting` is set to be `True`"
    )


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_dynamic_shifting_with_mu(cls):
    scheduler = cls(use_dynamic_shifting=True)
    scheduler.set_timesteps(4, device="cpu", mu=0.5)
    assert scheduler.timesteps.tolist() == [999, 831, 621, 354]
    assert noise_levels(scheduler, [999, 831, 621, 354]) == pytest.approx(
        [0.99939322, 0.83126462, 0.62198919, 0.35435605], abs=1e-6)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_unknown_final_sigmas_type_is_rejected_by_set_timesteps(cls):
    scheduler = cls(final_sigmas_type="other")
    with pytest.raises(ValueError) as info:
        scheduler.set_timesteps(3, device="cpu")
    assert str(info.value) == (
        "`final_sigmas_type` must be one of 'zero', or 'sigma_min', but got other"
    )


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_time_shift(cls):
    scheduler = cls()
    shifted = scheduler.time_shift(0.5, 1.0, torch.tensor([0.25, 0.5, 1.0]))
    assert shifted.tolist() == pytest.approx(
        [0.35466126, 0.62245935, 1.0], abs=1e-6)
    assert scheduler.time_shift(0.0, 1.0, 0.5) == pytest.approx(0.5)
    squared = scheduler.time_shift(1.0, 2.0, np.array([0.5, 0.25]))
    assert squared.tolist() == pytest.approx(
        [0.7310585786300049, 0.2319693166121843], abs=1e-9)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_index_for_timestep(cls):
    scheduler = cls()
    scheduler.set_timesteps(4, device="cpu")
    assert scheduler.index_for_timestep(999) == 0
    assert scheduler.index_for_timestep(749) == 1
    assert scheduler.index_for_timestep(torch.tensor(249)) == 3
    # a timestep that occurs more than once resolves to its second position
    duplicated = torch.tensor([5, 7, 5, 5])
    assert scheduler.index_for_timestep(5, duplicated) == 2
    assert scheduler.index_for_timestep(7, duplicated) == 1
    with pytest.raises(IndexError):
        scheduler.index_for_timestep(123)


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_begin_index_is_set_and_cleared_by_set_timesteps(cls):
    scheduler = cls()
    scheduler.set_timesteps(4, device="cpu")
    scheduler.set_begin_index()
    assert scheduler.begin_index == 0
    scheduler.set_begin_index(2)
    assert scheduler.begin_index == 2
    assert scheduler.step_index is None
    scheduler.set_timesteps(4, device="cpu")
    assert scheduler.begin_index is None


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_retrieve_timesteps_by_number_of_steps(cls):
    scheduler = cls()
    timesteps, steps = retrieve_timesteps(scheduler, 5, device="cpu", shift=2.0)
    assert steps == 5
    assert timesteps.tolist() == [999, 888, 749, 571, 333]
    assert scheduler.timesteps.tolist() == [999, 888, 749, 571, 333]


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_retrieve_timesteps_by_sigmas_counts_the_steps(cls):
    scheduler = cls()
    timesteps, steps = retrieve_timesteps(
        scheduler, device="cpu", sigmas=get_sampling_sigmas(4, 3.0))
    assert steps == 4
    assert timesteps.tolist() == [1000, 900, 750, 500]
    # the shift keyword is handed on to the scheduler
    timesteps, steps = retrieve_timesteps(
        scheduler, num_inference_steps=50, device="cpu",
        sigmas=get_sampling_sigmas(3, 1.0), shift=2.0)
    assert steps == 3
    assert timesteps.tolist() == [1000, 800, 500]


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_retrieve_timesteps_rejects_timesteps_and_sigmas_together(cls):
    with pytest.raises(ValueError) as info:
        retrieve_timesteps(cls(), timesteps=[1], sigmas=[1.0])
    assert str(info.value) == (
        "Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values"
    )


@pytest.mark.parametrize("cls", SCHEDULERS)
def test_retrieve_timesteps_rejects_custom_timesteps_for_flow_solvers(cls):
    scheduler = cls()
    scheduler.set_timesteps(4, device="cpu")
    with pytest.raises(ValueError) as info:
        retrieve_timesteps(scheduler, timesteps=[999, 500])
    assert str(info.value).endswith(
        "`set_timesteps` does not support custom timestep schedules."
        " Please check whether you are using the correct scheduler.")
    # the refused call leaves the schedule as it was
    assert scheduler.timesteps.tolist() == [999, 749, 499, 249]


class TimestepsOnlyScheduler:
    """A scheduler of the caller's own that takes custom timesteps and no sigmas."""

    def __init__(self):
        self.timesteps = None
        self.calls = []

    def set_timesteps(self, num_inference_steps=None, device=None, timesteps=None, scale=1):
        self.calls.append((num_inference_steps, device, timesteps, scale))
        if timesteps is None:
            timesteps = list(range(num_inference_steps - 1, -1, -1))
        self.timesteps = [t * scale for t in timesteps]


def test_retrieve_timesteps_with_custom_timesteps_on_a_scheduler_that_takes_them():
    scheduler = TimestepsOnlyScheduler()
    timesteps, steps = retrieve_timesteps(
        scheduler, num_inference_steps=9, device="cpu", timesteps=[30, 20, 10], scale=2)
    assert timesteps == [60, 40, 20]
    assert steps == 3
    assert scheduler.calls == [(None, "cpu", [30, 20, 10], 2)]


def test_retrieve_timesteps_number_of_steps_is_returned_as_given():
    scheduler = TimestepsOnlyScheduler()
    timesteps, steps = retrieve_timesteps(scheduler, 4, device="cpu")
    assert timesteps == [3, 2, 1, 0]
    assert steps == 4
    assert scheduler.calls == [(4, "cpu", None, 1)]


def test_retrieve_timesteps_rejects_sigmas_for_a_scheduler_without_them():
    scheduler = TimestepsOnlyScheduler()
    with pytest.raises(ValueError) as info:
        retrieve_timesteps(scheduler, sigmas=[1.0, 0.5])
    assert str(info.value).endswith(
        "`set_timesteps` does not support custom sigmas schedules."
        " Please check whether you are using the correct scheduler.")
    assert scheduler.calls == []


def test_dpm_solver_rejects_unknown_solver_and_algorithm():
    with pytest.raises(NotImplementedError) as info:
        FlowDPMSolverMultistepScheduler(solver_type="nope")
    assert str(info.value).startswith("nope is not implemented for ")
    with pytest.raises(NotImplementedError) as info:
        FlowDPMSolverMultistepScheduler(algorithm_type="nope")
    assert str(info.value).startswith("nope is not implemented for ")


def test_dpm_solver_rejects_zero_final_sigma_for_deis():
    with pytest.raises(ValueError) as info:
        FlowDPMSolverMultistepScheduler(algorithm_type="deis")
    assert str(info.value) == (
        "`final_sigmas_type` zero is not supported for `algorithm_type` deis."
        " Please choose `sigma_min` instead.")


def test_unipc_rejects_unknown_solver():
    with pytest.raises(NotImplementedError) as info:
        FlowUniPCMultistepScheduler(solver_type="nope")
    assert str(info.value).startswith("nope is not implemented for ")


def test_solver_type_of_the_other_family_falls_back_in_config():
    assert FlowDPMSolverMultistepScheduler().config.solver_type == "midpoint"
    assert FlowDPMSolverMultistepScheduler(solver_type="heun").config.solver_type == "heun"
    for name in ("logrho", "bh1", "bh2"):
        assert FlowDPMSolverMultistepScheduler(solver_type=name).config.solver_type == "midpoint"
    assert FlowUniPCMultistepScheduler().config.solver_type == "bh2"
    assert FlowUniPCMultistepScheduler(solver_type="bh1").config.solver_type == "bh1"
    for name in ("midpoint", "heun", "logrho"):
        assert FlowUniPCMultistepScheduler(solver_type=name).config.solver_type == "bh2"
