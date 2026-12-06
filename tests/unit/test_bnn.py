"""Unit tests for ml.models.bnn (F5-M2, D5-1 y D5-10).

Cubren la capa bayesiana con reparametrizacion local (media y varianza de la
preactivacion, KL cerrado frente a torch.distributions), la red heteroscedastica
(formas, suelo de sigma, validacion), el banco fijo de ruido (la predictiva de un
instante no depende del lote en el que va) y el ELBO.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import Normal, kl_divergence
from torch.nn import functional as fn

from ml.models.bnn import (
    N_CONTEXT,
    BayesianMLP,
    BayesLinear,
    check_bank,
    elbo_terms,
    gaussian_nll,
    make_noise_bank,
    softplus_inverse,
)


def _net(**overrides: object) -> BayesianMLP:
    kwargs: dict[str, object] = {
        "n_sensors": 5,
        "n_context": 2,
        "hidden": 8,
        "n_hidden": 2,
        "prior_sigma": 1.0,
        "posterior_rho_init": -3.0,
        "sigma_floor": 1.0e-3,
    }
    kwargs.update(overrides)
    model = BayesianMLP(**kwargs)  # type: ignore[arg-type]
    model.reset_parameters(torch.Generator().manual_seed(0))
    return model


def _layer(seed: int = 0) -> BayesLinear:
    layer = BayesLinear(3, 4, prior_sigma=0.5, rho_init=-2.0)
    layer.reset_parameters(torch.Generator().manual_seed(seed), -2.0)
    with torch.no_grad():
        layer.weight_rho.add_(torch.linspace(-1.0, 1.0, 12).reshape(4, 3))
        layer.bias_rho.add_(torch.linspace(-0.5, 0.5, 4))
    return layer


class TestSoftplusInverse:
    """rho from a target sigma."""

    @pytest.mark.parametrize("value", [1.0e-4, 0.0067, 1.0, 30.0])
    def test_round_trip(self, value: float) -> None:
        """softplus(softplus_inverse(v)) = v."""
        rho = torch.tensor(softplus_inverse(value), dtype=torch.float64)
        assert float(fn.softplus(rho)) == pytest.approx(value, rel=1e-9)

    def test_rejects_non_positive(self) -> None:
        """sigma must be > 0."""
        with pytest.raises(ValueError, match="> 0"):
            softplus_inverse(0.0)


class TestBayesLinear:
    """Local reparametrisation and closed-form KL."""

    def test_zero_noise_is_the_mean_layer(self) -> None:
        """eps = 0 gives x W_mu^T + b_mu."""
        layer = _layer()
        x = torch.randn(6, 3, generator=torch.Generator().manual_seed(1))
        out = layer(x, torch.zeros(4))
        expected = x @ layer.weight_mu.T + layer.bias_mu
        torch.testing.assert_close(out, expected)

    def test_unit_noise_adds_the_preactivation_std(self) -> None:
        """eps = 1 adds sqrt(x^2 s_W^2 + s_b^2) per output."""
        layer = _layer()
        x = torch.randn(6, 3, generator=torch.Generator().manual_seed(2))
        s_w = fn.softplus(layer.weight_rho)
        s_b = fn.softplus(layer.bias_rho)
        std = torch.sqrt((x * x) @ (s_w * s_w).T + s_b * s_b)
        torch.testing.assert_close(layer(x, torch.ones(4)) - layer(x, torch.zeros(4)), std)

    def test_matches_weight_sampling_in_distribution(self) -> None:
        """Mean and variance of the output equal those of sampling the weights."""
        layer = _layer()
        x = torch.tensor([[0.5, -1.0, 2.0]])
        g = torch.Generator().manual_seed(3)
        n = 200_000
        local = layer(x.expand(n, 3), torch.randn(n, 4, generator=g))
        s_w = fn.softplus(layer.weight_rho).detach()
        s_b = fn.softplus(layer.bias_rho).detach()
        weights = layer.weight_mu.detach() + s_w * torch.randn(n, 4, 3, generator=g)
        biases = layer.bias_mu.detach() + s_b * torch.randn(n, 4, generator=g)
        sampled = torch.einsum("nij,j->ni", weights, x[0]) + biases
        torch.testing.assert_close(local.mean(0), sampled.mean(0), atol=0.02, rtol=0.0)
        torch.testing.assert_close(local.var(0), sampled.var(0), atol=0.0, rtol=0.03)

    def test_kl_matches_torch_distributions(self) -> None:
        """Sum of KL(N(mu, s^2) || N(0, p^2)) over weights and biases."""
        layer = _layer()
        prior = Normal(torch.tensor(0.0), torch.tensor(0.5))
        expected = sum(
            kl_divergence(Normal(mu, fn.softplus(rho)), prior).sum()
            for mu, rho in (
                (layer.weight_mu, layer.weight_rho),
                (layer.bias_mu, layer.bias_rho),
            )
        )
        torch.testing.assert_close(layer.kl(), expected)

    def test_kl_is_zero_at_the_prior(self) -> None:
        """Posterior equal to the prior has KL 0."""
        layer = BayesLinear(2, 2, prior_sigma=0.3, rho_init=softplus_inverse(0.3))
        assert float(layer.kl().detach()) == pytest.approx(0.0, abs=1e-5)

    def test_reset_is_reproducible_and_like_linear(self) -> None:
        """Same Generator, same means (the nn.Linear draws); rho constant."""
        a, b = _layer(5), _layer(5)
        torch.testing.assert_close(a.weight_mu, b.weight_mu)
        assert not torch.equal(a.weight_mu, _layer(6).weight_mu)
        linear = torch.nn.Linear(3, 4)
        g = torch.Generator().manual_seed(9)
        torch.nn.init.kaiming_uniform_(linear.weight, a=math.sqrt(5), generator=g)
        c = BayesLinear(3, 4, 1.0, -4.0)
        c.reset_parameters(torch.Generator().manual_seed(9), -4.0)
        torch.testing.assert_close(c.weight_mu, linear.weight)
        assert torch.all(c.weight_rho == -4.0) and torch.all(c.bias_rho == -4.0)

    @pytest.mark.parametrize(("n_in", "n_out", "prior"), [(0, 2, 1.0), (2, 0, 1.0), (2, 2, 0.0)])
    def test_rejects_bad_arguments(self, n_in: int, n_out: int, prior: float) -> None:
        """Sizes >= 1 and prior_sigma > 0."""
        with pytest.raises(ValueError, match="BayesLinear"):
            BayesLinear(n_in, n_out, prior, -5.0)


class TestBayesianMLP:
    """Network shapes, sigma floor and validation."""

    def test_shapes_and_floor(self) -> None:
        """(mu, sigma) per sensor; sigma never below the floor."""
        model = _net(sigma_floor=0.25)
        x = torch.randn(7, 7, generator=torch.Generator().manual_seed(0))
        mu, sigma = model(x, model.sample_noise((7,), torch.Generator().manual_seed(1)))
        assert mu.shape == sigma.shape == (7, 5)
        assert torch.all(sigma >= 0.25)

    def test_kwargs_round_trip_and_widths(self) -> None:
        """model_kwargs rebuilds the same network; one noise width per layer."""
        model = _net()
        assert model.model_kwargs()["sigma_floor"] == 1.0e-3
        clone = BayesianMLP(**model.model_kwargs())
        clone.load_state_dict(model.state_dict())
        assert model.noise_widths == (8, 8, 10)
        assert model.n_inputs == 7
        assert BayesianMLP(n_sensors=3).n_context == N_CONTEXT

    def test_kl_is_the_sum_of_the_layers(self) -> None:
        """Network KL = sum of layer KLs, and it gets a gradient on rho."""
        model = _net()
        layers = [m for m in model.modules() if isinstance(m, BayesLinear)]
        torch.testing.assert_close(model.kl(), sum(layer.kl() for layer in layers))
        model.kl().backward()
        assert layers[0].weight_rho.grad is not None

    def test_noise_changes_the_sample(self) -> None:
        """Different noise, different mu; the same noise, the same mu."""
        model = _net()
        x = torch.randn(3, 7, generator=torch.Generator().manual_seed(4))
        n1 = model.sample_noise((3,), torch.Generator().manual_seed(1))
        n2 = model.sample_noise((3,), torch.Generator().manual_seed(2))
        assert not torch.equal(model(x, n1)[0], model(x, n2)[0])
        torch.testing.assert_close(model(x, n1)[0], model(x, n1)[0])

    def test_validation(self) -> None:
        """Bad sizes, floor, rho, input width and noise length raise."""
        with pytest.raises(ValueError, match=">= 1"):
            BayesianMLP(n_sensors=0)
        with pytest.raises(ValueError, match="n_context"):
            BayesianMLP(n_sensors=2, n_context=-1)
        with pytest.raises(ValueError, match="sigma_floor"):
            BayesianMLP(n_sensors=2, sigma_floor=0.0)
        with pytest.raises(ValueError, match="posterior_rho_init"):
            BayesianMLP(n_sensors=2, posterior_rho_init=math.inf)
        model = _net()
        noise = model.sample_noise((1,), torch.Generator().manual_seed(0))
        with pytest.raises(ValueError, match="expects"):
            model(torch.zeros(1, 6), noise)
        with pytest.raises(ValueError, match="noise tensors"):
            model(torch.zeros(1, 7), noise[:2])


class TestNoiseBank:
    """Fixed Monte Carlo bank (D5-10)."""

    def test_bank_shapes_and_reproducibility(self) -> None:
        """One (K, width) tensor per layer, the same for the same seed."""
        model = _net()
        bank = make_noise_bank(model, 32, torch.Generator().manual_seed(7))
        assert [tuple(b.shape) for b in bank] == [(32, 8), (32, 8), (32, 10)]
        again = make_noise_bank(model, 32, torch.Generator().manual_seed(7))
        assert all(torch.equal(a, b) for a, b in zip(bank, again, strict=True))
        assert check_bank(model, bank) == 32

    def test_instant_alone_equals_instant_in_batch(self) -> None:
        """The predictive of an instant does not depend on its batch."""
        model = _net()
        bank = make_noise_bank(model, 16, torch.Generator().manual_seed(7))
        x = torch.randn(20, 7, generator=torch.Generator().manual_seed(8))
        batch = model.predictive(x, bank)
        for i in (0, 7, 19):
            alone = model.predictive(x[i : i + 1], bank)
            torch.testing.assert_close(alone.mean[0], batch.mean[i])
            torch.testing.assert_close(alone.std[0], batch.std[i])

    def test_predictive_moments(self) -> None:
        """mean and var of the K-component mixture, split into aleatoric and epistemic."""
        model = _net()
        bank = make_noise_bank(model, 8, torch.Generator().manual_seed(1))
        x = torch.randn(4, 7, generator=torch.Generator().manual_seed(2))
        mu_k, sigma_k = model.sample_outputs(x, bank)
        assert mu_k.shape == (8, 4, 5)
        # La pasada k del lote es la red con el ruido k de cada capa.
        for k in (0, 5):
            one, _ = model(x, [eps[k] for eps in bank])
            torch.testing.assert_close(mu_k[k], one)
        pred = model.predictive(x, bank)
        torch.testing.assert_close(pred.mean, mu_k.mean(0))
        var = (sigma_k**2).mean(0) + mu_k.var(0, unbiased=False)
        torch.testing.assert_close(pred.std, var.sqrt())
        torch.testing.assert_close(pred.std**2, pred.aleatoric_std**2 + pred.epistemic_std**2)

    def test_single_sample_has_no_epistemic_part(self) -> None:
        """K = 1: the spread of the means is zero."""
        model = _net()
        bank = make_noise_bank(model, 1, torch.Generator().manual_seed(1))
        pred = model.predictive(torch.zeros(2, 7), bank)
        assert torch.all(pred.epistemic_std == 0.0)

    def test_bad_banks(self) -> None:
        """K >= 1, one tensor per layer, matching widths and a single K."""
        model = _net()
        with pytest.raises(ValueError, match="samples"):
            make_noise_bank(model, 0, torch.Generator())
        bank = make_noise_bank(model, 4, torch.Generator().manual_seed(0))
        with pytest.raises(ValueError, match="layers"):
            check_bank(model, bank[:2])
        with pytest.raises(ValueError, match="one K"):
            check_bank(model, (bank[0], bank[1][:3], bank[2]))
        with pytest.raises(ValueError, match="one K"):
            check_bank(model, (bank[0], bank[1], torch.zeros(4, 9)))
        with pytest.raises(ValueError, match="one K"):
            check_bank(model, (torch.zeros(8), bank[1], bank[2]))
        with pytest.raises(ValueError, match="expects"):
            model.sample_outputs(torch.zeros(7), bank)


class TestElbo:
    """Gaussian NLL and negative ELBO per pair."""

    def test_nll_matches_normal_log_prob(self) -> None:
        """gaussian_nll = -Normal(mu, sigma).log_prob(y)."""
        g = torch.Generator().manual_seed(0)
        y, mu = torch.randn(10, generator=g), torch.randn(10, generator=g)
        sigma = torch.rand(10, generator=g) + 0.1
        torch.testing.assert_close(gaussian_nll(y, mu, sigma), -Normal(mu, sigma).log_prob(y))

    def test_terms(self) -> None:
        """NLL summed over sensors and averaged over rows; KL split over N_train."""
        y = torch.zeros(4, 3)
        mu = torch.ones(2, 4, 3)
        sigma = torch.ones(2, 4, 3)
        terms = elbo_terms(mu, sigma, y, torch.tensor(50.0), n_train=100, kl_scale=0.5)
        per_cell = 0.5 * math.log(2.0 * math.pi) + 0.5
        assert float(terms.nll) == pytest.approx(3 * per_cell)
        assert float(terms.loss) == pytest.approx(3 * per_cell + 0.25)
        assert float(terms.kl) == 50.0

    @pytest.mark.parametrize(("n_train", "scale"), [(0, 1.0), (10, -0.1)])
    def test_rejects_bad_scales(self, n_train: int, scale: float) -> None:
        """n_train >= 1 and kl_scale >= 0."""
        with pytest.raises(ValueError, match="elbo_terms"):
            elbo_terms(
                torch.zeros(1, 1),
                torch.ones(1, 1),
                torch.zeros(1, 1),
                torch.zeros(()),
                n_train,
                scale,
            )

    def test_training_steps_lower_the_loss(self) -> None:
        """A few Adam steps on a fixed batch lower the negative ELBO."""
        model = _net()
        g = torch.Generator().manual_seed(3)
        x = torch.randn(64, 7, generator=g)
        y = 0.5 * x[:, :5] + 0.1 * torch.randn(64, 5, generator=g)
        bank = make_noise_bank(model, 8, torch.Generator().manual_seed(4))

        def loss() -> float:
            mu, sigma = model.sample_outputs(x, bank)
            return float(elbo_terms(mu, sigma, y, model.kl(), 64, 1.0).loss.detach())

        before = loss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        noise_g = torch.Generator().manual_seed(5)
        for _ in range(60):
            mu, sigma = model(x, model.sample_noise((64,), noise_g))
            terms = elbo_terms(mu, sigma, y, model.kl(), 64, 1.0)
            optimizer.zero_grad()
            terms.loss.backward()
            optimizer.step()
        assert loss() < before
