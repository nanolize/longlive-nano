"""Sampling with FlowUniPCMultistepScheduler: steps, predictor and corrector, values seen on the original."""
import numpy as np
import pytest
import torch

from wan.utils import FlowUniPCMultistepScheduler

SIG4 = [0.8, 0.6, 0.4, 0.2]
SIG5 = [0.9, 0.7, 0.5, 0.3, 0.1]
TOL = 1e-4


def start():
    return torch.tensor([[[1.0, -2.0], [0.5, 3.0]]])


def tensor_a():
    return torch.tensor([[[0.2, -0.4], [1.0, 0.5]]])


def tensor_b():
    return torch.tensor([[[-1.0, 0.3], [0.6, 2.0]]])


def model(x, t):
    return 0.5 * x - float(t) / 1000.0


def flat(t):
    assert list(t.shape) == [1, 2, 2]
    return t.flatten().tolist()


def run(scheduler, sigmas, steps=None):
    scheduler.set_timesteps(sigmas=np.array(sigmas), device="cpu")
    x = start()
    trace = []
    for t in scheduler.timesteps[:steps]:
        x = scheduler.step(model(x, t), t, x).prev_sample
        trace.append(flat(x))
    return trace


def check(trace, expected):
    assert len(trace) == len(expected)
    for got, want in zip(trace, expected):
        assert got == pytest.approx(want, abs=TOL)


def test_second_order_loop_counts_its_steps():
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    assert scheduler.timesteps.tolist() == [800, 600, 400, 200]
    expected = [
        [1.06, -1.64, 0.61, 2.86],
        [1.043484, -1.406417, 0.635167, 2.676752],
        [0.98601, -1.240505, 0.614925, 2.470354],
        [0.927409, -1.076454, 0.593432, 2.263318],
    ]
    x = start()
    for i, t in enumerate(scheduler.timesteps):
        assert scheduler.step_index == (None if i == 0 else i)
        x = scheduler.step(model(x, t), t, x).prev_sample
        assert flat(x) == pytest.approx(expected[i], abs=TOL)
        assert scheduler.step_index == i + 1
    # a new schedule starts the solver over
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    assert scheduler.step_index is None
    x = start()
    assert flat(scheduler.step(model(x, 800), 800, x).prev_sample) == pytest.approx(
        expected[0], abs=TOL)


def test_first_order_loop():
    check(run(FlowUniPCMultistepScheduler(solver_order=1), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.0625, -1.375, 0.65625, 2.6875],
        [1.028583, -1.170166, 0.662125, 2.494417],
        [0.965725, -1.01315, 0.635912, 2.284975],
    ])


def test_third_order_loop():
    check(run(FlowUniPCMultistepScheduler(solver_order=3), SIG5), [
        [1.08, -1.62, 0.63, 2.88],
        [1.083603, -1.364146, 0.675645, 2.715435],
        [1.038856, -1.186858, 0.667904, 2.522666],
        [0.950844, -1.079878, 0.612391, 2.304659],
        [0.913302, -1.015884, 0.591771, 2.199426],
    ])


def test_disable_corrector():
    check(run(FlowUniPCMultistepScheduler(disable_corrector=[0]), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.054984, -1.387418, 0.647917, 2.683252],
        [0.999897, -1.217561, 0.630321, 2.478203],
        [0.939907, -1.055805, 0.607289, 2.270383],
    ])
    check(run(FlowUniPCMultistepScheduler(disable_corrector=[0, 1, 2]), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.054984, -1.387418, 0.647917, 2.683252],
        [0.999849, -1.217641, 0.630267, 2.478175],
        [0.939864, -1.055877, 0.60724, 2.270358],
    ])


def test_dpm_solver_type_runs_as_bh2():
    check(run(FlowUniPCMultistepScheduler(solver_type="heun"), SIG4), [
        [1.06, -1.64, 0.61, 2.86],
        [1.043484, -1.406417, 0.635167, 2.676752],
        [0.98601, -1.240505, 0.614925, 2.470354],
        [0.927409, -1.076454, 0.593432, 2.263318],
    ])


def test_bh1_steps_before_the_last():
    check(run(FlowUniPCMultistepScheduler(solver_type="bh1"), SIG4, steps=3), [
        [1.06, -1.64, 0.61, 2.86],
        [1.028196, -1.431677, 0.618217, 2.66811],
        [0.951357, -1.297758, 0.576505, 2.450767],
    ])
    check(run(FlowUniPCMultistepScheduler(solver_order=3, solver_type="bh1"), SIG5, steps=4), [
        [1.08, -1.62, 0.63, 2.88],
        [1.065365, -1.393782, 0.655507, 2.704796],
        [1.020444, -1.216778, 0.647574, 2.511926],
        [0.894541, -1.17137, 0.550223, 2.271816],
    ])


def test_noise_prediction_steps_before_the_last():
    check(run(FlowUniPCMultistepScheduler(predict_x0=False), SIG4, steps=3), [
        [0.94, -2.36, 0.39, 3.14],
        [0.979055, -2.708347, 0.364488, 3.437323],
        [1.010389, -3.057601, 0.33239, 3.722382],
    ])


def test_default_schedule_loop_and_configured_shift():
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(4, device="cpu")
    x = start()
    trace = []
    for t in scheduler.timesteps:
        x = scheduler.step(model(x, t), t, x).prev_sample
        trace.append(flat(x))
    check(trace, [
        [1.124625, -1.50075, 0.687063, 2.874875],
        [1.144392, -1.169248, 0.758785, 2.686819],
        [1.075667, -0.979313, 0.73317, 2.445652],
        [1.003531, -0.794833, 0.703803, 2.202439],
    ])
    scheduler = FlowUniPCMultistepScheduler(shift=3.0)
    scheduler.set_timesteps(3, device="cpu")
    x = start()
    trace = []
    for t in scheduler.timesteps:
        x = scheduler.step(model(x, t), t, x).prev_sample
        trace.append(flat(x))
    check(trace, [
        [1.071291, -1.714406, 0.607009, 2.928423],
        [1.141983, -1.292759, 0.736193, 2.765145],
        [1.158785, -0.545681, 0.874707, 2.295095],
    ])


@pytest.mark.parametrize("kwargs", [{}, {"solver_order": 1}, {"solver_order": 3}])
def test_exact_velocity_follows_the_flow_and_recovers_the_data(kwargs):
    x0 = torch.tensor([[[0.3, -1.2], [2.0, 0.0]]])
    noise = torch.tensor([[[1.0, 0.5], [-0.7, 0.25]]])
    scheduler = FlowUniPCMultistepScheduler(**kwargs)
    scheduler.set_timesteps(6, device="cpu", shift=3.0)
    assert scheduler.timesteps.tolist() == [999, 937, 856, 749, 599, 374]
    sig = [0.99966645, 0.93721652, 0.85682803, 0.74962479, 0.59959984, 0.37462485, 0.0]
    x = scheduler.add_noise(x0, noise, scheduler.timesteps[:1])
    assert flat(x) == pytest.approx(flat((1 - sig[0]) * x0 + sig[0] * noise), abs=TOL)
    for i, t in enumerate(scheduler.timesteps):
        x = scheduler.step(noise - x0, t, x).prev_sample
        assert flat(x) == pytest.approx(
            flat((1 - sig[i + 1]) * x0 + sig[i + 1] * noise), abs=5e-4)
    assert flat(x) == pytest.approx([0.3, -1.2, 2.0, 0.0], abs=5e-4)
    assert scheduler.step_index == 6


def test_step_before_set_timesteps_is_refused():
    scheduler = FlowUniPCMultistepScheduler()
    with pytest.raises(ValueError) as info:
        scheduler.step(torch.zeros(1, 1, 2), 999, torch.zeros(1, 1, 2))
    assert str(info.value) == (
        "Number of inference steps is 'None', you need to run 'set_timesteps'"
        " after creating the scheduler")
    assert scheduler.step_index is None


def test_step_return_forms_and_timestep_forms_agree():
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    x = start()
    as_tuple = scheduler.step(model(x, 800), 800, x, return_dict=False)
    assert isinstance(as_tuple, tuple)
    assert len(as_tuple) == 1
    assert flat(as_tuple[0]) == pytest.approx([1.06, -1.64, 0.61, 2.86], abs=TOL)
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    as_output = scheduler.step(model(x, 800), torch.tensor(800), x)
    assert flat(as_output.prev_sample) == pytest.approx(flat(as_tuple[0]), abs=1e-6)


def test_begin_index_decides_where_stepping_starts():
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array(SIG4), device="cpu")
    scheduler.set_begin_index(3)
    x = start()
    out = scheduler.step(model(x, 200), 800, x).prev_sample
    assert flat(out) == pytest.approx(flat(x - 0.2 * model(x, 200)), abs=TOL)
    assert scheduler.step_index == 4
    assert scheduler.begin_index == 3


def test_duplicate_timestep_starts_at_its_second_position():
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(sigmas=np.array([0.8, 0.8, 0.4]), device="cpu")
    x = start()
    out = scheduler.step(model(x, 800), 800, x).prev_sample
    assert scheduler.step_index == 2
    assert flat(out) == pytest.approx([1.12, -1.28, 0.72, 2.72], abs=TOL)


def test_thresholding_clips_the_data_prediction():
    x = torch.tensor([[[3.0, -4.0], [0.5, 0.25]]])
    scheduler = FlowUniPCMultistepScheduler(thresholding=True)
    scheduler.set_timesteps(sigmas=np.array([0.5]), device="cpu")
    out = scheduler.step(torch.zeros_like(x), 500, x).prev_sample
    assert flat(out) == pytest.approx([1.0, -1.0, 0.5, 0.25], abs=TOL)
    scheduler = FlowUniPCMultistepScheduler(thresholding=True, sample_max_value=2.0)
    scheduler.set_timesteps(sigmas=np.array([0.5]), device="cpu")
    out = scheduler.step(torch.ones_like(x), 500, x).prev_sample
    assert flat(out) == pytest.approx([1.0, -1.0, 0.0, -0.125], abs=TOL)


def test_unsupported_prediction_type_is_refused_when_stepping():
    scheduler = FlowUniPCMultistepScheduler(prediction_type="epsilon")
    scheduler.set_timesteps(2, device="cpu")
    with pytest.raises(ValueError) as info:
        scheduler.step(start(), 999, start())
    assert str(info.value) == (
        "prediction_type given as epsilon must be one of `epsilon`, `sample`, `v_prediction`"
        " or `flow_prediction` for the UniPCMultistepScheduler.")


def test_convert_model_output_uses_the_current_sigma():
    scheduler = FlowUniPCMultistepScheduler()
    run(scheduler, SIG4, steps=1)
    # x - 0.6 * model_output
    assert flat(scheduler.convert_model_output(tensor_a(), sample=start())) == pytest.approx(
        [0.88, -1.76, -0.1, 2.7], abs=TOL)
    assert flat(scheduler.convert_model_output(tensor_a(), None, start())) == pytest.approx(
        [0.88, -1.76, -0.1, 2.7], abs=TOL)
    with pytest.raises(ValueError) as info:
        scheduler.convert_model_output(tensor_a())
    assert str(info.value) == "missing `sample` as a required keyward argument"
    eps = FlowUniPCMultistepScheduler(predict_x0=False)
    run(eps, SIG4, steps=1)
    # x - (1 - 0.6) * model_output
    assert flat(eps.convert_model_output(tensor_a(), sample=start())) == pytest.approx(
        [0.92, -1.84, 0.1, 2.8], abs=TOL)


def test_first_order_predictor_and_corrector_after_one_step():
    scheduler = FlowUniPCMultistepScheduler()
    run(scheduler, SIG4, steps=1)
    x = start()
    kept = x - 0.8 * model(x, 800)  # the data prediction of the step taken
    # sigma 0.6 -> 0.4: (2/3) x + (1/3) kept; the model output handed in is not used
    predicted = scheduler.multistep_uni_p_bh_update(tensor_a(), sample=x, order=1)
    assert flat(predicted) == pytest.approx(flat(x * 2 / 3 + kept / 3), abs=TOL)
    assert flat(scheduler.multistep_uni_p_bh_update(tensor_b(), None, x, 1)) == pytest.approx(
        [1.08, -1.52, 0.646667, 2.813334], abs=TOL)
    # sigma 0.8 -> 0.6: 0.75 x + 0.25 * mean(kept, this model output)
    corrected = scheduler.multistep_uni_c_bh_update(
        tensor_a(), last_sample=x, this_sample=tensor_b(), order=1)
    assert flat(corrected) == pytest.approx(
        flat(0.75 * x + 0.25 * (kept + tensor_a()) / 2), abs=TOL)
    assert flat(scheduler.multistep_uni_c_bh_update(tensor_a(), None, x, tensor_b(), 1)) == pytest.approx(
        [0.93, -1.62, 0.6175, 2.6175], abs=TOL)
    assert scheduler.step_index == 1


def test_higher_order_predictor_and_corrector():
    scheduler = FlowUniPCMultistepScheduler(solver_order=3)
    run(scheduler, SIG5, steps=2)
    x = start()
    assert flat(scheduler.multistep_uni_p_bh_update(tensor_a(), sample=x, order=2)) == pytest.approx(
        [1.0432, -1.4798, 0.6227, 2.7252], abs=TOL)
    assert flat(scheduler.multistep_uni_c_bh_update(
        tensor_a(), last_sample=x, this_sample=tensor_b(), order=2)) == pytest.approx(
        [0.909454, -1.568961, 0.626567, 2.547266], abs=TOL)
    assert flat(scheduler.multistep_uni_c_bh_update(
        tensor_a(), last_sample=x, this_sample=tensor_b(), order=1)) == pytest.approx(
        [0.913143, -1.566143, 0.6285, 2.551714], abs=TOL)
    run(scheduler, SIG5, steps=3)
    assert scheduler.step_index == 3
    assert flat(scheduler.multistep_uni_p_bh_update(tensor_a(), sample=x, order=3)) == pytest.approx(
        [0.985308, -1.273874, 0.608778, 2.49143], abs=TOL)
    assert flat(scheduler.multistep_uni_c_bh_update(
        tensor_a(), last_sample=x, this_sample=tensor_b(), order=3)) == pytest.approx(
        [0.862729, -1.452088, 0.639675, 2.387858], abs=TOL)


def test_bh1_and_noise_prediction_updates():
    x = start()
    bh1 = FlowUniPCMultistepScheduler(solver_type="bh1")
    run(bh1, SIG4, steps=1)
    assert flat(bh1.multistep_uni_p_bh_update(tensor_a(), sample=x, order=1)) == pytest.approx(
        [1.08, -1.52, 0.646667, 2.813334], abs=TOL)
    assert flat(bh1.multistep_uni_c_bh_update(
        tensor_a(), last_sample=x, this_sample=tensor_b(), order=1)) == pytest.approx(
        [0.855987, -1.608613, 0.62177, 2.479438], abs=TOL)
    eps = FlowUniPCMultistepScheduler(predict_x0=False)
    run(eps, SIG4, steps=1)
    assert flat(eps.multistep_uni_p_bh_update(tensor_a(), sample=x, order=1)) == pytest.approx(
        [0.97, -2.18, 0.445, 3.07], abs=TOL)
    assert flat(eps.multistep_uni_c_bh_update(
        tensor_a(), last_sample=x, this_sample=tensor_b(), order=1)) == pytest.approx(
        [1.37, -2.98, 0.195, 4.32], abs=TOL)


def test_updates_name_the_argument_that_is_missing():
    scheduler = FlowUniPCMultistepScheduler()
    run(scheduler, SIG4, steps=1)
    x = start()
    cases = [
        (lambda: scheduler.multistep_uni_p_bh_update(tensor_a(), order=1),
         " missing `sample` as a required keyward argument"),
        (lambda: scheduler.multistep_uni_p_bh_update(tensor_a(), sample=x),
         " missing `order` as a required keyward argument"),
        (lambda: scheduler.multistep_uni_c_bh_update(tensor_a(), this_sample=x, order=1),
         " missing`last_sample` as a required keyward argument"),
        (lambda: scheduler.multistep_uni_c_bh_update(tensor_a(), last_sample=x, order=1),
         " missing`this_sample` as a required keyward argument"),
        (lambda: scheduler.multistep_uni_c_bh_update(tensor_a(), last_sample=x, this_sample=x),
         " missing`order` as a required keyward argument"),
    ]
    for call, message in cases:
        with pytest.raises(ValueError) as info:
            call()
        assert str(info.value) == message


def test_scale_model_input_returns_the_sample_unchanged():
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(4, device="cpu")
    out = scheduler.scale_model_input(start(), 999)
    assert out.dtype == torch.float32
    assert flat(out) == [1.0, -2.0, 0.5, 3.0]


def test_add_noise_looks_up_each_timestep():
    scheduler = FlowUniPCMultistepScheduler()
    out = scheduler.add_noise(torch.zeros(2, 1, 2), torch.ones(2, 1, 2), torch.tensor([500.0, 999.0]))
    assert list(out.shape) == [2, 1, 2]
    assert out.flatten().tolist() == pytest.approx([0.5, 0.5, 0.999, 0.999], abs=1e-5)
    scheduler.set_timesteps(4, device="cpu")
    out = scheduler.add_noise(
        torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, -1.0]]), torch.tensor([749]))
    assert list(out.shape) == [1, 2]
    assert out.flatten().tolist() == pytest.approx([2.4985, -0.24775], abs=1e-5)
    with pytest.raises(IndexError):
        scheduler.add_noise(torch.zeros(1, 2), torch.ones(1, 2), torch.tensor([123]))


def test_add_noise_follows_begin_index_then_step_index():
    scheduler = FlowUniPCMultistepScheduler()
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
