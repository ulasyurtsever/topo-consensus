import math

import pytest
import torch

from topo_consensus import diffusion as dfn
from topo_consensus.model import UNet, parameter_count


class ConstantModel(torch.nn.Module):
    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, image, y, t):
        return torch.full_like(y, self.logit)


def test_cosine_schedule():
    abar = dfn.cosine_alpha_bar(1000)
    assert abar.shape == (1001,) and float(abar[0]) == 1.0
    assert bool((abar[1:] < abar[:-1]).all()) and 0 < float(abar[-1]) < 1e-3


def test_timestep_sequence():
    ts = dfn.timestep_sequence(50)
    assert len(ts) == 50 and ts[0] == 1000 and ts[-1] == 1
    with pytest.raises(ValueError):
        dfn.timestep_sequence(2000, 1000)


def test_forward_noise_moments():
    abar = dfn.cosine_alpha_bar()
    y = dfn.add_noise(torch.ones(4000, 1, 4, 4), torch.full((4000,), 500), abar)
    a = float(abar[500])
    assert abs(float(y.mean()) - math.sqrt(a)) < 0.02
    assert abs(float(y.std()) - math.sqrt(1 - a)) < 0.02


def test_last_step_returns_the_clean_prediction():
    y, p = dfn.reverse_step(ConstantModel(2.0), torch.zeros(3, 3, 8, 8), torch.randn(3, 1, 8, 8), 1, 0,
                            dfn.cosine_alpha_bar(), None, amp=False)
    assert torch.allclose(p, torch.full_like(p, 1 / (1 + math.exp(-2.0))))
    assert torch.allclose(y, 2 * p - 1)


class NoiseDependentModel(torch.nn.Module):
    def forward(self, image, y, t):
        return 3.0 * y


def test_sampling_is_reproducible():
    abar = dfn.cosine_alpha_bar()
    image = torch.zeros(3, 16, 24)

    def run(seed):
        return dfn.sample(NoiseDependentModel(), image, 4, 20, abar, torch.Generator().manual_seed(seed), amp=False)

    p1, p2, p3 = run(5), run(5), run(6)
    assert p1.shape == (4, 16, 24) and torch.equal(p1, p2)
    assert not torch.equal(p1, p3)


def test_sampler_recovers_a_known_mask():
    mask = (torch.rand(1, 1, 16, 16) > 0.5).float()

    class Oracle(torch.nn.Module):
        def forward(self, image, y, t):
            return (mask * 2 - 1).expand_as(y) * 50.0

    p = dfn.sample(Oracle(), torch.zeros(3, 16, 16), 3, 50, dfn.cosine_alpha_bar(), torch.Generator().manual_seed(0),
                   amp=False)
    assert torch.equal((p >= 0.5).float(), mask[0].expand(3, -1, -1))


def test_training_loss_is_differentiable():
    model = UNet(8)
    image = torch.randn(2, 3, 32, 32)
    mask = (torch.rand(2, 1, 32, 32) > 0.8).float()
    loss = dfn.training_loss(model, image, mask, dfn.cosine_alpha_bar())
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None for p in model.parameters())


def test_model_shape_and_size():
    model = UNet(32)
    out = model(torch.randn(2, 3, 64, 40), torch.randn(2, 1, 64, 40), torch.rand(2))
    assert out.shape == (2, 1, 64, 40)
    assert model.deterministic(torch.randn(1, 3, 32, 32)).shape == (1, 1, 32, 32)
    assert parameter_count(model) == 3_504_929
