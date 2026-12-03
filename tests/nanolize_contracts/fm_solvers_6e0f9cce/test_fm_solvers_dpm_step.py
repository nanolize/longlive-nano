"""Sampling with FlowDPMSolverMultistepScheduler: steps, updates, noise, values seen on the original."""
import numpy as np
import pytest
import torch

from wan.utils import FlowDPMSolverMultistepScheduler

SIG4 = [0.8, 0.6, 0.4, 0.2]
SIG5 = [0.9, 0.7, 0.5, 0.3, 0.1]
TOL = 1e-4


def start():
    return torch.tensor([[[1.0, -2.0], [0.5, 3.0]]])


def tensor_a():
    return torch.tensor([[[0.2, -0.4], [1.0, 0.5]]])


def tensor_b():
    return torch.tensor([[[-1.0, 0.3], [0.6, 2.0]]])


def tensor_c():
    return torch.tensor([[[0.7, 0.1], [-0.5, 1.5]]])


def model(x, t):
    return 0.5 * x - float(t) / 1000.0


def flat(t):
    assert list(t.shape) == [1, 2, 2]
    return t.flatten().tolist()


def run(scheduler, sigmas, steps=None, **step_kwargs):
    scheduler.set_timesteps(sigmas=np.array(sigmas), device="cpu")
    x = start()
    trace = []
    for t in scheduler.timesteps[:steps]:
        x = scheduler.step(model(x, t), t, x, **step_kwargs).prev_sample
        trace.append(flat(x))
    return trace


def check(trace, expected):
    assert len(trace) == len(expected)
    for got, want in zip(trace, expected):
        assert got == pytest.approx(want, abs=TOL)


def test_first_order_loop_matches_closed_form():
    scheduler = FlowDPMSolverMultistepScheduler(solver_order=1)
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    assert scheduler.timesteps.tolist() == [800, 600, 400, 200]
    x = start()
    ref = flat(x)
    sig = SIG4 + [0.0]
    for i, t in enumerate(scheduler.timesteps):
        assert scheduler.step_index == (None if i == 0 else i)
        x = scheduler.step(model(x, t), t, x).prev_sample
        s_s, s_t = sig[i], sig[i + 1]
        x0 = [v - s_s * (0.5 * v - s_s) for v in ref]
        ref = [(s_t / s_s) * v + ((1 - s_t) - s_t * (1 - s_s) / s_s) * p
               for v, p in zip(ref, x0)]
        assert flat(x) == pytest.approx(ref, abs=TOL)
        assert scheduler.step_index == i + 1
    assert flat(x) == pytest.approx([0.98194, -0.98636, 0.65389, 2.29414], abs=TOL)


def test_second_order_midpoint_loop():
    check(run(FlowDPMSolverMultistepScheduler(), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.054984, -1.387418, 0.647917, 2.683252],
        [0.999849, -1.217641, 0.630267, 2.478175],
        [0.939864, -1.055877, 0.60724, 2.270358],
    ])


def test_second_order_heun_loop():
    check(run(FlowDPMSolverMultistepScheduler(solver_type="heun"), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.052442, -1.391618, 0.645098, 2.681815],
        [0.992078, -1.23048, 0.621651, 2.473783],
        [0.93287, -1.067432, 0.599486, 2.266405],
    ])


def test_unipc_solver_type_runs_as_midpoint():
    check(run(FlowDPMSolverMultistepScheduler(solver_type="bh2"), SIG4),
          run(FlowDPMSolverMultistepScheduler(solver_type="midpoint"), SIG4))
    check(run(FlowDPMSolverMultistepScheduler(solver_type="bh2"), SIG4)[1:2],
          [[1.054984, -1.387418, 0.647917, 2.683252]])


def test_third_order_loop_lowers_order_at_the_end():
    check(run(FlowDPMSolverMultistepScheduler(solver_order=3), SIG5), [
        [1.08, -1.62, 0.63, 2.88],
        [1.096936, -1.342479, 0.690367, 2.723213],
        [1.058403, -1.155095, 0.689487, 2.534068],
        [0.968452, -1.051265, 0.631833, 2.31493],
        [0.93003, -0.988701, 0.610241, 2.209184],
    ])


def test_third_order_with_and_without_lower_order_final():
    # four steps: with lower_order_final the next-to-last step is second order
    check(run(FlowDPMSolverMultistepScheduler(solver_order=3), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.054984, -1.387418, 0.647917, 2.683252],
        [0.999849, -1.217641, 0.630267, 2.478175],
        [0.939864, -1.055877, 0.60724, 2.270358],
    ])
    check(run(FlowDPMSolverMultistepScheduler(solver_order=3, lower_order_final=False), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.054984, -1.387418, 0.647917, 2.683252],
        [0.998744, -1.219467, 0.629042, 2.477551],
        [0.938869, -1.05752, 0.606138, 2.269796],
    ])


def test_default_schedule_loop_and_configured_shift():
    check(run_default(FlowDPMSolverMultistepScheduler(), 4), [
        [1.124625, -1.50075, 0.687063, 2.874875],
        [1.163892, -1.138053, 0.780235, 2.698522],
        [1.107623, -0.928189, 0.768321, 2.464832],
        [1.031497, -0.750094, 0.734565, 2.219224],
    ])
    check(run_default(FlowDPMSolverMultistepScheduler(shift=3.0), 3), [
        [1.071291, -1.714406, 0.607009, 2.928423],
        [1.149596, -1.280553, 0.744571, 2.769697],
        [1.164115, -0.537136, 0.880573, 2.298282],
    ])


def run_default(scheduler, count):
    scheduler.set_timesteps(count, device="cpu")
    x = start()
    trace = []
    for t in scheduler.timesteps:
        x = scheduler.step(model(x, t), t, x).prev_sample
        trace.append(flat(x))
    return trace


@pytest.mark.parametrize("kwargs", [
    {}, {"solver_order": 1}, {"solver_order": 3}, {"solver_type": "heun"},
    {"solver_order": 3, "lower_order_final": False},
])
def test_exact_velocity_follows_the_flow_and_recovers_the_data(kwargs):
    x0 = torch.tensor([[[0.3, -1.2], [2.0, 0.0]]])
    noise = torch.tensor([[[1.0, 0.5], [-0.7, 0.25]]])
    scheduler = FlowDPMSolverMultistepScheduler(**kwargs)
    scheduler.set_timesteps(6, device="cpu", shift=3.0)
    assert scheduler.timesteps.tolist() == [999, 937, 856, 749, 599, 374]
    x = scheduler.add_noise(x0, noise, scheduler.timesteps[:1])
    sig = [0.99966645, 0.93721652, 0.85682803, 0.74962479, 0.59959984, 0.37462485, 0.0]
    assert flat(x) == pytest.approx(
        flat((1 - sig[0]) * x0 + sig[0] * noise), abs=TOL)
    for i, t in enumerate(scheduler.timesteps):
        x = scheduler.step(noise - x0, t, x).prev_sample
        assert flat(x) == pytest.approx(
            flat((1 - sig[i + 1]) * x0 + sig[i + 1] * noise), abs=5e-4)
    assert flat(x) == pytest.approx([0.3, -1.2, 2.0, 0.0], abs=5e-4)
    assert scheduler.step_index == 6


def test_step_before_set_timesteps_is_refused():
    scheduler = FlowDPMSolverMultistepScheduler()
    with pytest.raises(ValueError) as info:
        scheduler.step(torch.zeros(1, 1, 2), 999, torch.zeros(1, 1, 2))
    assert str(info.value) == (
        "Number of inference steps is 'None', you need to run 'set_timesteps'"
        " after creating the scheduler")
    assert scheduler.step_index is None


def test_step_return_forms_and_timestep_forms_agree():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    x = start()
    as_tuple = scheduler.step(model(x, 800), 800, x, return_dict=False)
    assert isinstance(as_tuple, tuple)
    assert len(as_tuple) == 1
    assert flat(as_tuple[0]) == pytest.approx([1.06, -1.64, 0.61, 2.86], abs=TOL)
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    assert scheduler.step_index is None
    as_output = scheduler.step(model(x, 800), torch.tensor(800), x)
    assert flat(as_output.prev_sample) == pytest.approx(flat(as_tuple[0]), abs=1e-6)


def test_step_keeps_the_dtype_of_the_model_output():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    x = start().double()
    out = scheduler.step(model(x, 800), 800, x).prev_sample
    assert out.dtype == torch.float64
    assert flat(out) == pytest.approx([1.06, -1.64, 0.61, 2.86], abs=TOL)
    x = out.float()
    out = scheduler.step(model(x, 600), 600, x).prev_sample
    assert out.dtype == torch.float32


def test_begin_index_decides_where_stepping_starts():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    scheduler.set_begin_index(3)
    x = start()
    # the timestep argument is not looked up: the last step returns the data prediction
    out = scheduler.step(model(x, 200), 800, x).prev_sample
    assert flat(out) == pytest.approx(flat(x - 0.2 * model(x, 200)), abs=TOL)
    assert scheduler.step_index == 4
    assert scheduler.begin_index == 3


def test_duplicate_timestep_starts_at_its_second_position():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array([0.8, 0.8, 0.4]), device="cpu")
    assert scheduler.timesteps.tolist() == [800, 800, 400]
    x = start()
    out = scheduler.step(model(x, 800), 800, x).prev_sample
    assert scheduler.step_index == 2
    assert flat(out) == pytest.approx([1.12, -1.28, 0.72, 2.72], abs=TOL)


def test_one_step_schedule_returns_the_data_prediction():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array([0.5]), device="cpu")
    x = start()
    out = scheduler.step(tensor_a(), 500, x).prev_sample
    assert flat(out) == pytest.approx([0.9, -1.8, 0.0, 2.75], abs=TOL)
    assert scheduler.step_index == 1


def test_thresholding_clips_the_data_prediction():
    x = torch.tensor([[[3.0, -4.0], [0.5, 0.25]]])
    scheduler = FlowDPMSolverMultistepScheduler(thresholding=True)
    scheduler.set_timesteps(sigmas=np.array([0.5]), device="cpu")
    out = scheduler.step(torch.zeros_like(x), 500, x).prev_sample
    assert flat(out) == pytest.approx([1.0, -1.0, 0.5, 0.25], abs=TOL)
    scheduler = FlowDPMSolverMultistepScheduler(thresholding=True, sample_max_value=2.0)
    scheduler.set_timesteps(sigmas=np.array([0.5]), device="cpu")
    out = scheduler.step(torch.zeros_like(x), 500, x).prev_sample
    assert flat(out) == pytest.approx([1.0, -1.0, 0.25, 0.125], abs=TOL)
    scheduler.set_timesteps(sigmas=np.array([0.5]), device="cpu")
    out = scheduler.step(torch.ones_like(x), 500, x).prev_sample
    assert flat(out) == pytest.approx([1.0, -1.0, 0.0, -0.125], abs=TOL)


def test_unsupported_prediction_type_is_refused_when_stepping():
    scheduler = FlowDPMSolverMultistepScheduler(prediction_type="epsilon")
    scheduler.set_timesteps(2, device="cpu")
    with pytest.raises(ValueError) as info:
        scheduler.step(start(), 999, start())
    assert str(info.value) == (
        "prediction_type given as epsilon must be one of `epsilon`, `sample`, `v_prediction`,"
        " or `flow_prediction` for the FlowDPMSolverMultistepScheduler.")


def test_sde_loop_with_given_variance_noise():
    noise = tensor_c() * 0 + torch.tensor([[[0.5, -0.5], [1.0, 0.0]]])
    check(run(FlowDPMSolverMultistepScheduler(algorithm_type="sde-dpmsolver++"), SIG4,
              variance_noise=noise), [
        [0.985608, -1.033108, 1.019965, 1.6825],
        [0.93888, -0.620953, 1.2043, 1.059333],
        [0.837409, -0.429674, 1.204142, 0.670782],
        [0.793668, -0.346707, 1.123728, 0.643704],
    ])
    check(run(FlowDPMSolverMultistepScheduler(algorithm_type="sde-dpmsolver++", solver_type="heun"),
              SIG4, variance_noise=noise), [
        [0.985608, -1.033108, 1.019965, 1.6825],
        [0.929076, -0.610801, 1.211211, 1.012793],
        [0.808152, -0.414391, 1.218574, 0.548369],
        [0.767337, -0.332952, 1.136716, 0.533532],
    ])


def test_sde_step_draws_its_noise_from_the_generator():
    x = start()
    scheduler = FlowDPMSolverMultistepScheduler(algorithm_type="sde-dpmsolver++")
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    drawn = scheduler.step(
        model(x, 800), 800, x, generator=torch.Generator().manual_seed(0)).prev_sample
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    again = scheduler.step(
        model(x, 800), 800, x, generator=torch.Generator().manual_seed(0)).prev_sample
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(0))
    given = scheduler.step(model(x, 800), 800, x, variance_noise=noise).prev_sample
    assert flat(drawn) == pytest.approx(flat(again), abs=1e-6)
    assert flat(drawn) == pytest.approx(flat(given), abs=1e-5)
    # 0.28125 x + 0.34375 x0 + 0.6 sqrt(1 - 0.375 ** 2) noise
    x0 = x - 0.8 * model(x, 800)
    expected = 0.28125 * x + 0.34375 * x0 + 0.6 * (1 - 0.140625) ** 0.5 * noise
    assert flat(given) == pytest.approx(flat(expected), abs=TOL)


def test_convert_model_output_uses_the_current_sigma():
    scheduler = FlowDPMSolverMultistepScheduler(solver_order=3)
    run(scheduler, SIG5, steps=2)
    assert scheduler.step_index == 2
    # x - 0.5 * model_output
    assert flat(scheduler.convert_model_output(tensor_a(), sample=start())) == pytest.approx(
        [0.9, -1.8, 0.0, 2.75], abs=TOL)
    assert flat(scheduler.convert_model_output(tensor_a(), None, start())) == pytest.approx(
        [0.9, -1.8, 0.0, 2.75], abs=TOL)
    with pytest.raises(ValueError) as info:
        scheduler.convert_model_output(tensor_a())
    assert str(info.value) == "missing `sample` as a required keyward argument"


def test_first_order_update_after_two_steps():
    scheduler = FlowDPMSolverMultistepScheduler(solver_order=3)
    run(scheduler, SIG5, steps=2)
    # sigma 0.5 -> 0.3: 0.6 x + 0.4 x0
    assert flat(scheduler.dpm_solver_first_order_update(tensor_a(), sample=start())) == pytest.approx(
        flat(0.6 * start() + 0.4 * tensor_a()), abs=TOL)
    assert flat(scheduler.dpm_solver_first_order_update(tensor_a(), None, None, start())) == pytest.approx(
        [0.68, -1.36, 0.7, 2.0], abs=TOL)
    with pytest.raises(ValueError) as info:
        scheduler.dpm_solver_first_order_update(tensor_a())
    assert str(info.value) == " missing `sample` as a required keyward argument"


def test_second_order_update_midpoint_and_heun():
    scheduler = FlowDPMSolverMultistepScheduler()
    run(scheduler, SIG4, steps=1)
    outputs = [tensor_a(), tensor_b()]
    assert flat(scheduler.multistep_dpm_solver_second_order_update(outputs, sample=start())) == pytest.approx(
        [0.167977, -1.136876, 0.478215, 2.873362], abs=TOL)
    assert flat(scheduler.multistep_dpm_solver_second_order_update(outputs, None, None, start())) == pytest.approx(
        [0.167977, -1.136876, 0.478215, 2.873362], abs=TOL)
    with pytest.raises(ValueError) as info:
        scheduler.multistep_dpm_solver_second_order_update(outputs)
    assert str(info.value) == " missing `sample` as a required keyward argument"
    heun = FlowDPMSolverMultistepScheduler(solver_type="heun")
    run(heun, SIG4, steps=1)
    assert flat(heun.multistep_dpm_solver_second_order_update(outputs, sample=start())) == pytest.approx(
        [0.14587, -1.123979, 0.470845, 2.900996], abs=TOL)


def test_second_order_update_with_equal_outputs_is_first_order():
    scheduler = FlowDPMSolverMultistepScheduler()
    run(scheduler, SIG4, steps=1)
    out = scheduler.multistep_dpm_solver_second_order_update([tensor_a(), tensor_a()], sample=start())
    # sigma 0.6 -> 0.4: (2/3) x + (1/3) x0
    assert flat(out) == pytest.approx(flat(start() * 2 / 3 + tensor_a() / 3), abs=TOL)
    assert flat(out) == pytest.approx(
        flat(scheduler.dpm_solver_first_order_update(tensor_a(), sample=start())), abs=1e-5)


def test_sde_updates_with_noise():
    for solver_type, expected in (("midpoint", [-0.173207, -0.272988, 0.17826, 2.687895]),
                                  ("heun", [-0.235106, -0.23688, 0.157627, 2.765269])):
        scheduler = FlowDPMSolverMultistepScheduler(
            algorithm_type="sde-dpmsolver++", solver_type=solver_type)
        run(scheduler, SIG4, steps=1, variance_noise=tensor_c())
        out = scheduler.multistep_dpm_solver_second_order_update(
            [tensor_a(), tensor_b()], sample=start(), noise=tensor_c())
        assert flat(out) == pytest.approx(expected, abs=TOL)
        first = scheduler.dpm_solver_first_order_update(tensor_a(), sample=start(), noise=tensor_c())
        assert flat(first) == pytest.approx([0.643418, -0.749353, 0.450468, 1.667113], abs=TOL)


def test_third_order_update():
    scheduler = FlowDPMSolverMultistepScheduler(solver_order=3)
    run(scheduler, SIG5, steps=2)
    outputs = [tensor_c(), tensor_a(), tensor_b()]
    assert flat(scheduler.multistep_dpm_solver_third_order_update(outputs, sample=start())) == pytest.approx(
        [-0.179061, -0.799686, 0.289026, 3.195332], abs=TOL)
    same = [tensor_a(), tensor_a(), tensor_a()]
    assert flat(scheduler.multistep_dpm_solver_third_order_update(same, sample=start())) == pytest.approx(
        [0.68, -1.36, 0.7, 2.0], abs=TOL)
    with pytest.raises(ValueError) as info:
        scheduler.multistep_dpm_solver_third_order_update(outputs)
    assert str(info.value) == " missing`sample` as a required keyward argument"


def test_scale_model_input_returns_the_sample_unchanged():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(4, device="cpu")
    out = scheduler.scale_model_input(start(), 999)
    assert out.dtype == torch.float32
    assert flat(out) == [1.0, -2.0, 0.5, 3.0]


def test_add_noise_looks_up_each_timestep():
    scheduler = FlowDPMSolverMultistepScheduler()
    out = scheduler.add_noise(torch.zeros(2, 1, 2), torch.ones(2, 1, 2), torch.tensor([500.0, 999.0]))
    assert list(out.shape) == [2, 1, 2]
    assert out.flatten().tolist() == pytest.approx([0.5, 0.5, 0.999, 0.999], abs=1e-5)
    scheduler.set_timesteps(4, device="cpu")
    out = scheduler.add_noise(
        torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, -1.0]]), torch.tensor([749]))
    assert list(out.shape) == [1, 2]
    # 0.25075 * x + 0.74925 * noise
    assert out.flatten().tolist() == pytest.approx([2.4985, -0.24775], abs=1e-5)
    with pytest.raises(IndexError):
        scheduler.add_noise(torch.zeros(1, 2), torch.ones(1, 2), torch.tensor([123]))


def test_add_noise_follows_begin_index_then_step_index():
    scheduler = FlowDPMSolverMultistepScheduler()
    scheduler.set_timesteps(4, device="cpu")
    scheduler.set_begin_index(1)
    zeros, ones = torch.zeros(1, 2), torch.ones(1, 2)
    out = scheduler.add_noise(zeros, ones, torch.tensor([999]))
    assert out.flatten().tolist() == pytest.approx([0.74925, 0.74925], abs=1e-5)
    x = start()
    scheduler.step(model(x, 749), 749, x)
    assert scheduler.step_index == 2
    out = scheduler.add_noise(zeros, ones, torch.tensor([999]))
    assert out.flatten().tolist() == pytest.approx([0.4995, 0.4995], abs=1e-5)
