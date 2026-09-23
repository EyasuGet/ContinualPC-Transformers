"""ViT MLP expansion node (first half of the encoder MLP).

Implements the MLP half of Vision Transformer Equation 3

    z_ℓ = z'_ℓ + MLP(LN(z'_ℓ))
                 └── this node: MLP's LN + first dense + GELU

This is the first half of the two-node MLP decomposition used by FabricPC:
LayerNorm over the residual stream, a linear projection from ``embed_dim``
to ``ff_dim``, GELU, then an optional inverted-dropout mask. The second
dense and residual add live in a separate MLP2 node.

Dropout is never sampled here. An inverted-dropout mask may be supplied
through the ``dropout_mask`` slot so the same mask is held for a whole PC
inference solve.
"""

from typing import Dict
import jax
import jax.numpy as jnp

from fabricpc.nodes.base import NodeBase, SlotSpec
from fabricpc.core.types import NodeParams
from fabricpc.core.initializers import (
    initialize,
    NormalInitializer,
    KaimingInitializer,
)
from fabricpc.core.activations import GeluActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.utils.helpers import layernorm


def _apply_dropout_mask(
    x: jnp.ndarray,
    inputs: Dict[str, jnp.ndarray],
    slot_suffix: str = ":dropout_mask",
) -> jnp.ndarray:
    """Apply an externally clamped inverted-dropout mask if present.

    Dropout masks are represented as source nodes so the same mask is held
    fixed throughout a PC inference solve. Training helpers clamp Bernoulli /
    keep_prob masks, while evaluation/generation clamps ones.
    """
    mask_key = next((k for k in inputs if k.endswith(slot_suffix)), None)
    if mask_key is None:
        return x
    return x * inputs[mask_key]


def _validate_ln_eps(name: str, value: float) -> float:
    """LayerNorm epsilon must be a positive float.

    Defaults to ``1e-6`` on this node to match Flax ``nn.LayerNorm`` / ViT.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0.0:
        raise ValueError(f"{name} must be a positive float, got {value!r}")
    return float(value)


class VitMlp1Node(NodeBase):
    """Pre-LN GELU expansion: ``GELU(LN(z) W_ff1 + b_ff1)``.

    Input shape excluding batch: ``(L, embed_dim)``.
    Output shape excluding batch: ``(L, ff_dim)``.
    """

    DEFAULT_ENERGY = GaussianEnergy
    DEFAULT_ACTIVATION = GeluActivation

    def __init__(
        self,
        shape,
        name,
        embed_dim,
        ff_dim,
        activation=None,
        dropout_rate=0.0,
        ln_eps=1e-6,
        weight_init=None,
        latent_init=None,
        energy=None,
        **kwargs,
    ):
        super().__init__(
            shape=shape,
            name=name,
            embed_dim=embed_dim,
            ff_dim=ff_dim,
            activation=activation or GeluActivation(),
            dropout_rate=dropout_rate,
            ln_eps=_validate_ln_eps("ln_eps", ln_eps),
            weight_init=weight_init or KaimingInitializer(),
            latent_init=latent_init or NormalInitializer(),
            energy=energy or GaussianEnergy(),
            **kwargs,
        )

    @staticmethod
    def get_slots():
        # Post-GELU dropout lives here (ViT Appendix B.1 drops after every
        # dense layer; justification §18). The mask is an auxiliary clamped
        # source, width ff_dim, so it stays fixed for a whole PC solve.
        return {
            "in": SlotSpec("in", False),
            "dropout_mask": SlotSpec("dropout_mask", False, is_variance_scalable=False),
        }

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config):
        embed_dim, ff_dim = config["embed_dim"], config["ff_dim"]
        keys = jax.random.split(key, 2)

        weights = {
            "ln_gamma": jnp.ones((embed_dim,)),
            "W_ff1": initialize(keys[0], (embed_dim, ff_dim), weight_init),
        }
        biases = {"ln_beta": jnp.zeros((embed_dim,)), "b_ff1": jnp.zeros((ff_dim,))}
        return NodeParams(weights, biases)

    @staticmethod
    def forward(params, inputs, state, node_info):
        x = inputs[next(k for k in inputs if k.endswith(":in"))]
        cfg = node_info.node_config
        x_norm = layernorm(
            x,
            params.weights["ln_gamma"],
            params.biases["ln_beta"],
            eps=cfg.get("ln_eps", 1e-6),
        )
        h = jnp.dot(x_norm, params.weights["W_ff1"]) + params.biases["b_ff1"]

        act_obj = node_info.activation
        # Dropout goes after GELU, not before: ViT drops the activated unit.
        z_mu = _apply_dropout_mask(type(act_obj).forward(h, act_obj.config), inputs)

        error = state.z_latent - z_mu
        state = state._replace(pre_activation=h, z_mu=z_mu, error=error)
        state = node_info.node_class.energy_functional(state, node_info)
        return jnp.sum(state.energy), state
