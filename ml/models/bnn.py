"""BNN de la Fase 5: Bayes by Backprop de campo medio con salida heteroscedastica (D5-1).

Red aparte de la PINN con la misma entrada (27 sensores medidos en t + 4 de contexto
D4-2, en z-score) y, por sensor, una gaussiana del valor medido en t+1:
media `mu` y desviacion `sigma` (incertidumbre aleatoria). La incertidumbre
epistemica sale de la posterior de los pesos.

Capa bayesiana (`BayesLinear`): cada peso y cada sesgo tiene una posterior
N(mu, s^2) con s = softplus(rho) y un prior N(0, prior_sigma^2). La pasada usa el
truco de reparametrizacion local (Kingma 2015): en lugar de muestrear los pesos se
muestrea la preactivacion, que es gaussiana con

    media    = x W_mu^T + b_mu
    varianza = x^2 (s_W^2)^T + s_b^2

y se le suma `sqrt(varianza) * eps`, con `eps` ~ N(0, 1) de forma (..., out).

Red (`BayesianMLP`):

    BayesLinear(n_sensors + n_context, hidden) -> Tanh
    [-> BayesLinear(hidden, hidden) -> Tanh] x (n_hidden - 1)
    -> BayesLinear(hidden, 2 n_sensors) -> (mu, sigma_floor + softplus(.))

Tanh como la PINN (TDD 5.2, decision del usuario en F5-M2).

ELBO por par (lo que se minimiza es su opuesto):

    loss = NLL + kl_scale * KL / N_train

con NLL la suma sobre sensores de la log-verosimilitud gaussiana negativa (media
sobre los pares del lote) y `kl_scale` = `kl_weight` por la rampa del calentamiento.

Banco de ruido fijo (D5-10): para predecir se usan K vectores `eps` por capa,
sembrados una vez y guardados en el checkpoint, los mismos para todos los
instantes. La predictiva es asi una funcion determinista de la entrada: un instante
solo y el mismo instante dentro de un lote usan el mismo ruido. Las K pasadas de un
instante van en un solo lote (K, n_inputs). La predictiva es la mezcla de las K
gaussianas, resumida por sus dos primeros momentos:

    mu    = media_k mu_k
    var   = media_k sigma_k^2 (aleatoria) + media_k (mu_k - mu)^2 (epistemica)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as fn

N_CONTEXT = 4
"""Entradas de contexto de operacion (D4-2), como la PINN."""

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def softplus_inverse(value: float) -> float:
    """Return rho such that softplus(rho) = value (value > 0)."""
    if not value > 0.0:
        raise ValueError(f"softplus_inverse: value must be > 0, got {value}.")
    return value + math.log(-math.expm1(-value))


class BayesLinear(nn.Module):
    """Capa lineal bayesiana de campo medio con reparametrizacion local.

    Args:
        in_features: Entradas.
        out_features: Salidas.
        prior_sigma: Desviacion del prior N(0, prior_sigma^2) de cada peso y sesgo.
        rho_init: Valor inicial de rho (sigma de la posterior = softplus(rho)).

    Raises:
        ValueError: If a size is < 1 or prior_sigma is not > 0.
    """

    def __init__(
        self, in_features: int, out_features: int, prior_sigma: float, rho_init: float
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(
                f"BayesLinear: sizes must be >= 1, got {in_features} x {out_features}."
            )
        if not prior_sigma > 0.0:
            raise ValueError(f"BayesLinear: prior_sigma must be > 0, got {prior_sigma}.")
        self.in_features = in_features
        self.out_features = out_features
        self.prior_sigma = prior_sigma
        self.weight_mu = nn.Parameter(torch.zeros(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), rho_init))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_rho = nn.Parameter(torch.full((out_features,), rho_init))

    def reset_parameters(self, generator: torch.Generator, rho_init: float) -> None:
        """Initialise the means as nn.Linear does (from a Generator) and rho to a constant.

        Args:
            generator: Generator sembrado.
            rho_init: Valor de rho de pesos y sesgos.
        """
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5), generator=generator)
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias_mu, -bound, bound, generator=generator)
            self.weight_rho.fill_(rho_init)
            self.bias_rho.fill_(rho_init)

    def forward(self, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Return one sample of the pre-activation by local reparametrisation.

        Args:
            x: Tensor (..., in_features).
            eps: Ruido N(0, 1) que se difunde con (..., out_features).

        Returns:
            Tensor with the broadcast shape of (..., out_features) and eps.
        """
        weight_var = fn.softplus(self.weight_rho) ** 2
        bias_var = fn.softplus(self.bias_rho) ** 2
        mean = fn.linear(x, self.weight_mu, self.bias_mu)
        var = fn.linear(x * x, weight_var, bias_var)
        return mean + torch.sqrt(var) * eps

    def kl(self) -> torch.Tensor:
        """Return KL(q || prior) summed over weights and biases (closed form)."""
        total = torch.zeros(())
        for mu, rho in ((self.weight_mu, self.weight_rho), (self.bias_mu, self.bias_rho)):
            sigma = fn.softplus(rho)
            ratio = (sigma * sigma + mu * mu) / (2.0 * self.prior_sigma**2)
            total = total + torch.sum(math.log(self.prior_sigma) - torch.log(sigma) + ratio - 0.5)
        return total


@dataclass(frozen=True)
class Predictive:
    """Resumen gaussiano de la predictiva de K muestras, por instante y sensor.

    Attributes:
        mean: Tensor (n, n_sensors): media de la mezcla.
        std: Tensor (n, n_sensors): desviacion total de la mezcla.
        aleatoric_std: Tensor (n, n_sensors): raiz de media_k sigma_k^2.
        epistemic_std: Tensor (n, n_sensors): raiz de media_k (mu_k - mean)^2.
    """

    mean: torch.Tensor
    std: torch.Tensor
    aleatoric_std: torch.Tensor
    epistemic_std: torch.Tensor


def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Return the elementwise negative log-likelihood of y under N(mu, sigma^2)."""
    z = (y - mu) / sigma
    return _HALF_LOG_2PI + torch.log(sigma) + 0.5 * z * z


class BayesianMLP(nn.Module):
    """Red bayesiana heteroscedastica del paso siguiente.

    Args:
        n_sensors: Sensores de entrada y de salida.
        n_context: Entradas de contexto tras los sensores.
        hidden: Anchura de las capas ocultas.
        n_hidden: Capas ocultas (cada una seguida de Tanh).
        prior_sigma: Desviacion del prior de cada peso.
        posterior_rho_init: rho inicial de la posterior.
        sigma_floor: Suelo de la sigma aleatoria de la salida (z-score).

    Raises:
        ValueError: If a size is < 1 (n_context < 0) or prior_sigma, sigma_floor
            are not > 0 or posterior_rho_init is not finite.
    """

    def __init__(
        self,
        n_sensors: int,
        n_context: int = N_CONTEXT,
        hidden: int = 128,
        n_hidden: int = 2,
        prior_sigma: float = 1.0,
        posterior_rho_init: float = -5.0,
        sigma_floor: float = 1.0e-3,
    ) -> None:
        super().__init__()
        if n_sensors < 1 or hidden < 1 or n_hidden < 1:
            raise ValueError(
                f"BayesianMLP: n_sensors, hidden and n_hidden must be >= 1, got "
                f"{n_sensors}, {hidden}, {n_hidden}."
            )
        if n_context < 0:
            raise ValueError(f"BayesianMLP: n_context must be >= 0, got {n_context}.")
        if not sigma_floor > 0.0:
            raise ValueError(f"BayesianMLP: sigma_floor must be > 0, got {sigma_floor}.")
        if not math.isfinite(posterior_rho_init):
            raise ValueError(
                f"BayesianMLP: posterior_rho_init must be finite, got {posterior_rho_init}."
            )
        self.n_sensors = n_sensors
        self.n_context = n_context
        self.hidden = hidden
        self.n_hidden = n_hidden
        self.prior_sigma = prior_sigma
        self.posterior_rho_init = posterior_rho_init
        self.sigma_floor = sigma_floor
        widths = [n_sensors + n_context] + [hidden] * n_hidden + [2 * n_sensors]
        self.layers = nn.ModuleList(
            BayesLinear(a, b, prior_sigma, posterior_rho_init)
            for a, b in zip(widths[:-1], widths[1:], strict=True)
        )

    @property
    def n_inputs(self) -> int:
        """Return the input width (n_sensors + n_context)."""
        return self.n_sensors + self.n_context

    @property
    def noise_widths(self) -> tuple[int, ...]:
        """Return the width of the noise vector of each layer."""
        return tuple(layer.out_features for layer in self._bayes_layers())

    def _bayes_layers(self) -> list[BayesLinear]:
        """Return the layers with their concrete type."""
        return [layer for layer in self.layers if isinstance(layer, BayesLinear)]

    def model_kwargs(self) -> dict[str, Any]:
        """Return the constructor arguments as primitives (for the checkpoint)."""
        return {
            "n_sensors": self.n_sensors,
            "n_context": self.n_context,
            "hidden": self.hidden,
            "n_hidden": self.n_hidden,
            "prior_sigma": self.prior_sigma,
            "posterior_rho_init": self.posterior_rho_init,
            "sigma_floor": self.sigma_floor,
        }

    def reset_parameters(self, generator: torch.Generator) -> None:
        """Initialise every layer from a Generator (means as nn.Linear, rho constant)."""
        for layer in self._bayes_layers():
            layer.reset_parameters(generator, self.posterior_rho_init)

    def sample_noise(
        self, shape: Sequence[int], generator: torch.Generator
    ) -> tuple[torch.Tensor, ...]:
        """Draw one N(0, 1) noise tensor per layer, of shape (*shape, layer width).

        Args:
            shape: Prefijo de la forma (por ejemplo (batch,) o (K,)).
            generator: Generator sembrado.

        Returns:
            One tensor per layer.
        """
        return tuple(
            torch.randn((*shape, width), generator=generator) for width in self.noise_widths
        )

    def kl(self) -> torch.Tensor:
        """Return KL(q || prior) of the whole network."""
        total = torch.zeros(())
        for layer in self._bayes_layers():
            total = total + layer.kl()
        return total

    def forward(
        self, x: torch.Tensor, noise: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one sample of (mu, sigma) per row, with the given noise.

        Args:
            x: Tensor (..., n_inputs) en z-score.
            noise: Un tensor por capa que se difunde con (..., ancho de la capa).

        Returns:
            (mu, sigma), each of shape (..., n_sensors) after broadcasting.

        Raises:
            ValueError: If x does not end in n_inputs or noise has the wrong length.
        """
        if x.ndim < 1 or x.shape[-1] != self.n_inputs:
            raise ValueError(f"BayesianMLP expects (..., {self.n_inputs}), got {tuple(x.shape)}.")
        layers = self._bayes_layers()
        if len(noise) != len(layers):
            raise ValueError(
                f"BayesianMLP: expected {len(layers)} noise tensors, got {len(noise)}."
            )
        h = x
        for i, (layer, eps) in enumerate(zip(layers, noise, strict=True)):
            h = layer(h, eps)
            if i < len(layers) - 1:
                h = torch.tanh(h)
        mu, raw = h[..., : self.n_sensors], h[..., self.n_sensors :]
        return mu, self.sigma_floor + fn.softplus(raw)

    def sample_outputs(
        self, x: torch.Tensor, bank: Sequence[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mu_k, sigma_k) of the K passes of a fixed noise bank (D5-10).

        Args:
            x: Tensor (n, n_inputs).
            bank: Un tensor (K, ancho) por capa (`make_noise_bank`).

        Returns:
            (mu, sigma), each of shape (K, n, n_sensors).

        Raises:
            ValueError: If x is not 2-D or the bank is malformed.
        """
        if x.ndim != 2:
            raise ValueError(f"sample_outputs expects (n, {self.n_inputs}), got {tuple(x.shape)}.")
        check_bank(self, bank)
        noise = [eps.unsqueeze(1) for eps in bank]
        mu, sigma = self(x.unsqueeze(0), noise)
        return mu, sigma

    def predictive(self, x: torch.Tensor, bank: Sequence[torch.Tensor]) -> Predictive:
        """Return the moment summary of the K-sample predictive (D5-10).

        Args:
            x: Tensor (n, n_inputs) en z-score.
            bank: Banco fijo de ruido.

        Returns:
            The Predictive, in z-score units.
        """
        mu_k, sigma_k = self.sample_outputs(x, bank)
        mean = mu_k.mean(dim=0)
        aleatoric_var = (sigma_k * sigma_k).mean(dim=0)
        epistemic_var = ((mu_k - mean) ** 2).mean(dim=0)
        return Predictive(
            mean=mean,
            std=torch.sqrt(aleatoric_var + epistemic_var),
            aleatoric_std=torch.sqrt(aleatoric_var),
            epistemic_std=torch.sqrt(epistemic_var),
        )


def make_noise_bank(
    model: BayesianMLP, samples: int, generator: torch.Generator
) -> tuple[torch.Tensor, ...]:
    """Draw the fixed Monte Carlo noise bank: one (K, width) tensor per layer (D5-10).

    Args:
        model: Red (fija los anchos).
        samples: K (>= 1).
        generator: Generator sembrado.

    Returns:
        One float32 tensor per layer.

    Raises:
        ValueError: If samples < 1.
    """
    if samples < 1:
        raise ValueError(f"make_noise_bank: samples must be >= 1, got {samples}.")
    return model.sample_noise((samples,), generator)


def check_bank(model: BayesianMLP, bank: Sequence[torch.Tensor]) -> int:
    """Return K of a noise bank, raising ValueError if it does not fit the model."""
    widths = model.noise_widths
    if len(bank) != len(widths):
        raise ValueError(f"noise bank: expected {len(widths)} layers, got {len(bank)}.")
    samples = int(bank[0].shape[0]) if bank[0].ndim == 2 else -1
    for eps, width in zip(bank, widths, strict=True):
        if eps.ndim != 2 or tuple(eps.shape) != (samples, width):
            raise ValueError(
                f"noise bank: expected tensors (K, {widths}) with one K, got "
                f"{[tuple(e.shape) for e in bank]}."
            )
    return samples


@dataclass(frozen=True)
class ElboTerms:
    """Terminos del ELBO de un lote (con gradiente).

    Attributes:
        nll: Media sobre filas (y muestras) de la NLL sumada sobre sensores.
        kl: KL(q || prior) de toda la red (sin dividir).
        loss: nll + kl_scale * kl / n_train.
    """

    nll: torch.Tensor
    kl: torch.Tensor
    loss: torch.Tensor


def elbo_terms(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    target: torch.Tensor,
    kl: torch.Tensor,
    n_train: int,
    kl_scale: float,
) -> ElboTerms:
    """Return the negative ELBO per pair of a batch of samples.

    Args:
        mu: Tensor (..., n, n_sensors) de medias muestreadas.
        sigma: Tensor de la misma forma con las sigmas.
        target: Tensor (n, n_sensors) del valor medido en t+1 (z-score).
        kl: KL de la red (`BayesianMLP.kl`).
        n_train: Pares de train (el KL se reparte entre ellos).
        kl_scale: Peso del KL (kl_weight por la rampa).

    Returns:
        The ElboTerms.

    Raises:
        ValueError: If n_train < 1 or kl_scale < 0.
    """
    if n_train < 1:
        raise ValueError(f"elbo_terms: n_train must be >= 1, got {n_train}.")
    if kl_scale < 0.0:
        raise ValueError(f"elbo_terms: kl_scale must be >= 0, got {kl_scale}.")
    nll = gaussian_nll(target, mu, sigma).sum(dim=-1).mean()
    return ElboTerms(nll=nll, kl=kl, loss=nll + kl_scale * kl / n_train)
