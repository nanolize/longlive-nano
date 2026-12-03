"""Tiny T5 encoder / decoder / model, computed on the processor with fixed weights."""
import pytest
import torch
from torch import nn

from wan.modules import T5Decoder, T5Encoder, T5Model
from wan.modules.t5 import T5Decoder as T5DecoderDirect
from wan.modules.t5 import T5Encoder as T5EncoderDirect
from wan.modules.t5 import T5Model as T5ModelDirect

VOCAB, DIM, DIM_ATTN, DIM_FFN, HEADS, BUCKETS = 11, 8, 8, 16, 2, 8


def fill(module):
    """Give every tensor of the state dict a fixed value derived from its name."""
    state = {}
    for name, value in module.state_dict().items():
        phase = sum((i + 1) * ord(c) for i, c in enumerate(name)) % 1000
        vals = torch.sin(torch.arange(value.numel(), dtype=torch.float64) * 0.618 + phase) * 0.3
        if value.ndim == 1:
            vals = vals + 1.0
        state[name] = vals.reshape(value.shape).to(torch.float32)
    module.load_state_dict(state)
    return module.eval()


def encoder(shared_pos=True, layers=2, **kwargs):
    return fill(T5Encoder(VOCAB, DIM, DIM_ATTN, DIM_FFN, HEADS, layers, BUCKETS, shared_pos=shared_pos, **kwargs))


def decoder(shared_pos=True, layers=2, **kwargs):
    return fill(T5Decoder(VOCAB, DIM, DIM_ATTN, DIM_FFN, HEADS, layers, BUCKETS, shared_pos=shared_pos, **kwargs))


def sample_ids():
    return (torch.arange(24).reshape(2, 12) * 7 + 3) % VOCAB


def sample_mask():
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 8:] = 0
    return mask


def sample_states():
    return torch.sin(torch.arange(2 * 5 * 8, dtype=torch.float64) * 0.37).reshape(2, 5, 8).float()


def close(actual, expected, tol=2e-4):
    expected = torch.tensor(expected, dtype=torch.float32)
    return actual.shape == expected.shape and bool(torch.allclose(actual, expected, atol=tol, rtol=0))


def attn_names(prefix, names):
    return [f"{prefix}.{n}.{w}.weight" for n in names for w in "qkvo"]


def encoder_keys(layers, shared_pos, prefix=""):
    keys = [prefix + "token_embedding.weight"]
    if shared_pos:
        keys.append(prefix + "pos_embedding.embedding.weight")
    for i in range(layers):
        b = f"{prefix}blocks.{i}"
        keys += [f"{b}.norm1.weight"] + attn_names(b, ["attn"]) + [
            f"{b}.norm2.weight", f"{b}.ffn.gate.0.weight", f"{b}.ffn.fc1.weight", f"{b}.ffn.fc2.weight"]
        if not shared_pos:
            keys.append(f"{b}.pos_embedding.embedding.weight")
    return keys + [prefix + "norm.weight"]


def decoder_keys(layers, shared_pos, prefix=""):
    keys = [prefix + "token_embedding.weight"]
    if shared_pos:
        keys.append(prefix + "pos_embedding.embedding.weight")
    for i in range(layers):
        b = f"{prefix}blocks.{i}"
        keys += [f"{b}.norm1.weight"] + attn_names(b, ["self_attn"]) + [f"{b}.norm2.weight"]
        keys += attn_names(b, ["cross_attn"]) + [
            f"{b}.norm3.weight", f"{b}.ffn.gate.0.weight", f"{b}.ffn.fc1.weight", f"{b}.ffn.fc2.weight"]
        if not shared_pos:
            keys.append(f"{b}.pos_embedding.embedding.weight")
    return keys + [prefix + "norm.weight"]


# ------------------------------------------------------------------ encoder

def test_package_and_module_export_the_same_classes():
    for cls, direct in ((T5Encoder, T5EncoderDirect), (T5Decoder, T5DecoderDirect), (T5Model, T5ModelDirect)):
        assert cls == direct
        assert issubclass(cls, nn.Module)
    assert isinstance(encoder(layers=1), nn.Module)


@pytest.mark.parametrize("shared_pos", [True, False])
def test_encoder_state_dict_names_and_shapes(shared_pos):
    enc = T5Encoder(VOCAB, DIM, 4, DIM_FFN, HEADS, 2, BUCKETS, shared_pos=shared_pos)
    state = enc.state_dict()
    assert sorted(state) == sorted(encoder_keys(2, shared_pos))
    assert tuple(state["token_embedding.weight"].shape) == (VOCAB, DIM)
    assert tuple(state["blocks.1.attn.q.weight"].shape) == (4, DIM)
    assert tuple(state["blocks.1.attn.k.weight"].shape) == (4, DIM)
    assert tuple(state["blocks.1.attn.v.weight"].shape) == (4, DIM)
    assert tuple(state["blocks.1.attn.o.weight"].shape) == (DIM, 4)
    assert tuple(state["blocks.0.ffn.gate.0.weight"].shape) == (DIM_FFN, DIM)
    assert tuple(state["blocks.0.ffn.fc1.weight"].shape) == (DIM_FFN, DIM)
    assert tuple(state["blocks.0.ffn.fc2.weight"].shape) == (DIM, DIM_FFN)
    pos = "pos_embedding.embedding.weight" if shared_pos else "blocks.1.pos_embedding.embedding.weight"
    assert tuple(state[pos].shape) == (BUCKETS, HEADS)
    for name in ("norm.weight", "blocks.0.norm1.weight", "blocks.1.norm2.weight"):
        assert state[name].tolist() == [1.0] * DIM


def test_encoder_forward_values_shared_positions():
    enc = encoder(shared_pos=True)
    with torch.no_grad():
        out = enc(sample_ids())
        masked = enc(sample_ids(), sample_mask())
    assert tuple(out.shape) == (2, 12, DIM)
    assert out.dtype == torch.float32
    assert close(out[0, [0, 5, 11], :4], [[1.98938, 0.45539, 0.99566, -0.13281],
                                          [-0.76216, -1.72527, 0.02126, 1.34199],
                                          [1.94879, 0.4133, 0.99355, -0.08911]])
    assert close(masked[1, [0, 7, 11], :4], [[-0.74091, -1.88851, -0.02529, 1.06281],
                                             [0.48841, -0.33266, -0.00236, 1.1324],
                                             [-0.71384, -1.90446, -0.05507, 1.06177]])
    assert out.abs().mean().item() == pytest.approx(0.76463, abs=2e-4)
    assert masked.abs().mean().item() == pytest.approx(0.76141, abs=2e-4)


def test_encoder_forward_values_per_block_positions():
    enc = encoder(shared_pos=False)
    with torch.no_grad():
        out = enc(sample_ids())
        masked = enc(sample_ids(), sample_mask())
    assert close(out[0, [0, 5, 11], :4], [[1.90578, 0.39818, 1.0236, -0.08094],
                                          [-0.60596, -1.71423, -0.06269, 1.3085],
                                          [1.92433, 0.41008, 1.0149, -0.08921]])
    assert close(masked[1, [0, 7, 11], :4], [[-0.70565, -1.9012, -0.05253, 1.05812],
                                             [0.537, -0.28203, -0.03614, 1.10434],
                                             [-0.73416, -1.89725, -0.0385, 1.06468]])
    assert out.abs().mean().item() == pytest.approx(0.76619, abs=2e-4)
    assert masked.abs().mean().item() == pytest.approx(0.76767, abs=2e-4)


def test_encoder_without_blocks_is_embedding_times_rms_norm():
    enc = encoder(layers=0)
    state = enc.state_dict()
    ids = torch.tensor([[0, 3, 10]])
    with torch.no_grad():
        out = enc(ids)
    emb = state["token_embedding.weight"][ids]
    expected = state["norm.weight"] * emb * torch.rsqrt(emb.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert tuple(out.shape) == (1, 3, DIM)
    assert torch.allclose(out, expected, atol=1e-5, rtol=0)


def test_encoder_mask_hides_padded_positions():
    enc = encoder()
    ids, mask = sample_ids(), sample_mask()
    changed = ids.clone()
    changed[1, 8:] = (changed[1, 8:] + 1) % VOCAB
    with torch.no_grad():
        a, b = enc(ids, mask), enc(changed, mask)
        free_a, free_b = enc(ids), enc(changed)
    # kept positions of the masked row and the whole other row do not see the padded ids
    assert torch.allclose(a[1, :8], b[1, :8], atol=1e-6, rtol=0)
    assert torch.allclose(a[0], b[0], atol=1e-6, rtol=0)
    # without a mask the same change reaches the earlier positions
    assert (free_a[1, :8] - free_b[1, :8]).abs().max().item() > 1e-3
    assert torch.allclose(free_a[0], free_b[0], atol=1e-6, rtol=0)


def test_encoder_mask_forms_agree():
    enc = encoder()
    ids, mask = sample_ids(), sample_mask()
    with torch.no_grad():
        none = enc(ids)
        ones = enc(ids, torch.ones(2, 12, dtype=torch.long))
        two_d = enc(ids, mask)
        three_d = enc(ids, mask.unsqueeze(1).expand(2, 12, 12))
    assert torch.allclose(none, ones, atol=1e-6, rtol=0)
    assert torch.allclose(two_d, three_d, atol=1e-6, rtol=0)
    assert (none[1] - two_d[1]).abs().max().item() > 1e-3


def test_encoder_single_token_and_repeat_calls():
    enc = encoder()
    ids = torch.tensor([[4]])
    with torch.no_grad():
        first = enc(ids)
        second = enc(ids)
        batch = enc(torch.tensor([[4], [4], [9]]))
    assert tuple(first.shape) == (1, 1, DIM)
    assert torch.equal(first, second)
    assert torch.allclose(batch[0], first[0], atol=1e-6, rtol=0)
    assert torch.allclose(batch[1], first[0], atol=1e-6, rtol=0)
    assert (batch[2] - first[0]).abs().max().item() > 1e-3


def test_encoder_dropout_only_in_training_mode():
    ids = sample_ids()
    enc = encoder(dropout=0.5)
    with torch.no_grad():
        reference = enc(ids)
        assert torch.equal(enc(ids), reference)
        enc.train()
        torch.manual_seed(0)
        dropped = enc(ids)
        assert tuple(dropped.shape) == (2, 12, DIM)
        assert not torch.allclose(dropped, reference, atol=1e-3, rtol=0)
        assert (dropped == 0).any().item()
        enc.eval()
        assert torch.equal(enc(ids), reference)
    plain = encoder(dropout=0.0)
    with torch.no_grad():
        expected = plain(ids)
        plain.train()
        assert torch.allclose(plain(ids), expected, atol=1e-6, rtol=0)
    assert torch.allclose(expected, reference, atol=1e-6, rtol=0)


def test_encoder_uses_a_given_embedding():
    emb = nn.Embedding(VOCAB, DIM)
    with torch.no_grad():
        emb.weight.copy_(torch.cos(torch.arange(VOCAB * DIM, dtype=torch.float32)).reshape(VOCAB, DIM))
    before = emb.weight.detach().clone()
    enc = T5Encoder(emb, DIM, DIM_ATTN, DIM_FFN, HEADS, 1, BUCKETS).eval()
    # the embedding that was handed in keeps its weights and is the one the encoder reads
    assert torch.equal(enc.state_dict()["token_embedding.weight"], before)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        first = enc(ids)
        emb.weight.mul_(-1.0)
        second = enc(ids)
    assert torch.equal(enc.state_dict()["token_embedding.weight"], -before)
    assert (first - second).abs().max().item() > 1e-3


def test_rejected_inputs():
    with pytest.raises(AssertionError):
        T5Encoder(VOCAB, DIM, 6, DIM_FFN, 4, 1, BUCKETS)
    with pytest.raises(AssertionError):
        T5Decoder(VOCAB, DIM, 6, DIM_FFN, 4, 1, BUCKETS)
    with pytest.raises(AssertionError):
        T5Model(VOCAB, DIM, 6, DIM_FFN, 4, 1, 1, BUCKETS)
    # without a block no attention is built, so the same sizes are accepted
    assert tuple(T5Encoder(VOCAB, DIM, 6, DIM_FFN, 4, 0, BUCKETS).eval()(torch.tensor([[1, 2]])).shape) == (1, 2, DIM)
    enc = encoder(layers=1)
    with pytest.raises(IndexError):
        enc(torch.tensor([[VOCAB]]))
    with pytest.raises(AssertionError):
        enc(torch.tensor([[1, 2]]), torch.ones(1, 1, 2, 2))
    with pytest.raises(ValueError):
        decoder(layers=1)(torch.tensor([1, 2, 3]))


# ------------------------------------------------------------------ decoder

@pytest.mark.parametrize("shared_pos", [True, False])
def test_decoder_state_dict_names_and_shapes(shared_pos):
    dec = T5Decoder(VOCAB, DIM, 4, DIM_FFN, HEADS, 2, BUCKETS, shared_pos=shared_pos)
    state = dec.state_dict()
    assert sorted(state) == sorted(decoder_keys(2, shared_pos))
    assert tuple(state["blocks.0.self_attn.q.weight"].shape) == (4, DIM)
    assert tuple(state["blocks.1.cross_attn.o.weight"].shape) == (DIM, 4)
    pos = "pos_embedding.embedding.weight" if shared_pos else "blocks.0.pos_embedding.embedding.weight"
    assert tuple(state[pos].shape) == (BUCKETS, HEADS)
    assert state["blocks.1.norm3.weight"].tolist() == [1.0] * DIM


def test_decoder_forward_values_shared_positions():
    dec = decoder(shared_pos=True)
    ids, states = sample_ids(), sample_states()
    enc_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    with torch.no_grad():
        out = dec(ids, None, states, None)
        masked = dec(ids, sample_mask(), states, enc_mask)
        alone = dec(ids)
    assert tuple(out.shape) == (2, 12, DIM)
    assert out.dtype == torch.float32
    assert close(out[0, [0, 5, 11], :4], [[1.13224, -0.83908, -0.74926, 0.63268],
                                          [-1.00429, 1.27841, 0.86011, -0.46968],
                                          [0.9662, -0.92867, -0.57194, 0.74046]])
    assert close(masked[1, [0, 7, 11], :4], [[-0.67801, 1.19763, 0.47491, -0.73414],
                                             [-0.63195, -1.06755, 0.65421, 1.346],
                                             [-0.39763, 1.25691, 0.30978, -0.8508]])
    assert close(alone[0, [0, 11], :4], [[1.01037, -0.9062, -0.68748, 0.70182],
                                         [0.87648, -0.97278, -0.5192, 0.78141]])
    assert out.abs().mean().item() == pytest.approx(0.79401, abs=2e-4)
    assert masked.abs().mean().item() == pytest.approx(0.78862, abs=2e-4)
    assert alone.abs().mean().item() == pytest.approx(0.79559, abs=2e-4)


def test_decoder_forward_values_per_block_positions():
    dec = decoder(shared_pos=False)
    ids, states = sample_ids(), sample_states()
    enc_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    with torch.no_grad():
        out = dec(ids, None, states, None)
        masked = dec(ids, sample_mask(), states, enc_mask)
        alone = dec(ids)
    assert close(out[0, [0, 5, 11], :4], [[1.13224, -0.83908, -0.74926, 0.63268],
                                          [-1.0578, 1.25263, 0.87893, -0.44033],
                                          [0.97126, -0.91565, -0.60883, 0.7376]])
    assert close(masked[1, [0, 7, 11], :4], [[-0.67801, 1.19763, 0.47491, -0.73414],
                                             [-0.63694, -1.1072, 0.63588, 1.33193],
                                             [-0.39076, 1.25417, 0.30077, -0.85282]])
    assert close(alone[0, [0, 11], :4], [[1.02694, -0.89374, -0.68926, 0.69597],
                                         [0.86861, -0.96214, -0.5406, 0.78855]])
    assert out.abs().mean().item() == pytest.approx(0.79337, abs=2e-4)
    assert masked.abs().mean().item() == pytest.approx(0.7867, abs=2e-4)
    assert alone.abs().mean().item() == pytest.approx(0.79743, abs=2e-4)


def test_decoder_is_causal_by_default_and_with_a_two_dimensional_mask():
    dec = decoder()
    ids, states = sample_ids(), sample_states()
    changed = ids.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % VOCAB
    ones = torch.ones(2, 12, dtype=torch.long)
    with torch.no_grad():
        a, b = dec(ids, None, states), dec(changed, None, states)
        a2, b2 = dec(ids, ones, states), dec(changed, ones, states)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6, rtol=0)
    assert (a[:, 6:] - b[:, 6:]).abs().max().item() > 1e-3
    assert torch.allclose(a2, a, atol=1e-6, rtol=0)
    assert torch.allclose(b2, b, atol=1e-6, rtol=0)


def test_decoder_three_dimensional_mask_is_used_as_given():
    dec = decoder()
    ids, states = sample_ids(), sample_states()
    changed = ids.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % VOCAB
    full = torch.ones(2, 12, 12)
    with torch.no_grad():
        a, b = dec(ids, full, states), dec(changed, full, states)
        causal = dec(ids, torch.tril(full), states)
        default = dec(ids, None, states)
    # a full three-dimensional mask is not made causal: later ids reach earlier positions
    assert (a[:, :6] - b[:, :6]).abs().max().item() > 1e-3
    assert torch.allclose(causal, default, atol=1e-6, rtol=0)


def test_decoder_encoder_mask_hides_encoder_states():
    dec = decoder()
    ids, states = sample_ids(), sample_states()
    enc_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    other = states.clone()
    other[1, 3:] = other[1, 3:] + 2.0
    with torch.no_grad():
        a, b = dec(ids, None, states, enc_mask), dec(ids, None, other, enc_mask)
        free_a, free_b = dec(ids, None, states), dec(ids, None, other)
    assert torch.allclose(a, b, atol=1e-6, rtol=0)
    assert (free_a[1] - free_b[1]).abs().max().item() > 1e-3
    assert torch.allclose(free_a[0], free_b[0], atol=1e-6, rtol=0)


# ------------------------------------------------------------------ model

@pytest.mark.parametrize("shared_pos, total", [(True, 2456), (False, 2472)])
def test_model_state_dict_and_parameter_count(shared_pos, total):
    model = T5Model(VOCAB, DIM, DIM_ATTN, DIM_FFN, HEADS, 2, 1, BUCKETS, shared_pos=shared_pos)
    state = model.state_dict()
    expected = ["token_embedding.weight", "head.weight"]
    expected += encoder_keys(2, shared_pos, "encoder.") + decoder_keys(1, shared_pos, "decoder.")
    assert sorted(state) == sorted(expected)
    assert tuple(state["head.weight"].shape) == (VOCAB, DIM)
    # one token embedding serves the model, its encoder and its decoder
    assert torch.equal(state["encoder.token_embedding.weight"], state["token_embedding.weight"])
    assert torch.equal(state["decoder.token_embedding.weight"], state["token_embedding.weight"])
    assert sum(p.numel() for p in model.parameters()) == total


@pytest.mark.parametrize("shared_pos, rows0, rows1, mean", [
    (True, [[-0.55267, -0.9898, 0.09826, 1.03492], [-0.99798, -0.42491, 0.80291, 0.79352]],
     [[-0.73409, -0.67727, 0.42316, 0.87154], [0.83103, 1.07887, -0.33573, -1.233]], 0.71765),
    (False, [[-0.54645, -0.98726, 0.0932, 1.03004], [-0.99753, -0.42816, 0.80096, 0.79588]],
     [[-0.71144, -0.67677, 0.40074, 0.86075], [0.85154, 1.10335, -0.345, -1.26174]], 0.71626),
])
def test_model_forward_values(shared_pos, rows0, rows1, mean):
    model = fill(T5Model(VOCAB, DIM, DIM_ATTN, DIM_FFN, HEADS, 2, 1, BUCKETS, shared_pos=shared_pos))
    dec_ids = (torch.arange(8).reshape(2, 4) * 5 + 1) % VOCAB
    dec_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    with torch.no_grad():
        out = model(sample_ids(), sample_mask(), dec_ids, dec_mask)
    assert tuple(out.shape) == (2, 4, VOCAB)
    assert out.dtype == torch.float32
    assert close(out[0, [0, 3], :4], rows0)
    assert close(out[1, [0, 3], :4], rows1)
    assert out.abs().mean().item() == pytest.approx(mean, abs=2e-4)


def test_model_logits_are_causal_and_ignore_masked_encoder_ids():
    model = fill(T5Model(VOCAB, DIM, DIM_ATTN, DIM_FFN, HEADS, 1, 1, BUCKETS))
    enc_ids, enc_mask = sample_ids(), sample_mask()
    dec_ids = (torch.arange(8).reshape(2, 4) * 5 + 1) % VOCAB
    dec_mask = torch.ones(2, 4, dtype=torch.long)
    later = dec_ids.clone()
    later[:, 2:] = (later[:, 2:] + 3) % VOCAB
    padded = enc_ids.clone()
    padded[1, 8:] = (padded[1, 8:] + 1) % VOCAB
    visible = enc_ids.clone()
    visible[1, :8] = (visible[1, :8] + 1) % VOCAB
    with torch.no_grad():
        base = model(enc_ids, enc_mask, dec_ids, dec_mask)
        out_later = model(enc_ids, enc_mask, later, dec_mask)
        out_padded = model(padded, enc_mask, dec_ids, dec_mask)
        out_visible = model(visible, enc_mask, dec_ids, dec_mask)
    assert torch.allclose(base[:, :2], out_later[:, :2], atol=1e-6, rtol=0)
    assert (base[:, 2:] - out_later[:, 2:]).abs().max().item() > 1e-3
    assert torch.allclose(base, out_padded, atol=1e-6, rtol=0)
    assert (base[1] - out_visible[1]).abs().max().item() > 1e-3
    assert torch.allclose(base[0], out_visible[0], atol=1e-6, rtol=0)
