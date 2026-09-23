"""ViT MLP projection-and-residual node (second half of the encoder MLP).
    z_ℓ = z'_ℓ + MLP(LN(z'_ℓ))

This is the second half of the two-node MLP decomposition used by FabricPC:
a linear projection from ``ff_dim`` back to ``embed_dim``, optional inverted
dropout, then the residual add. LayerNorm and the GELU expansion live in
``VitMlp1Node``.

Dropout is never sampled here. An inverted-dropout mask may be supplied
through the ``dropout_mask`` slot so the same mask is held for a whole PC
inference solve.
"""

from typing import Dict
import jax.numpy as jnp

from fabricpc.nodes.base import NodeBase, SlotSpec
from fabricpc.core.types import NodeParams
from fabricpc.core.initializers import (
    initialize,
    NormalInitializer,
    XavierInitializer,
)
from fabricpc.core.activations import IdentityActivation
from fabricpc.core.energy import GaussianEnergy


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


class VitMlp2Node(NodeBase):
    """MLP projection + residual: ``z_ℓ = z'_ℓ + dropout(h W_ff2 + b_ff2)``.

    Input ``in`` shape excluding batch: ``(L, ff_dim)``.
    Input ``residual`` / output shape excluding batch: ``(L, embed_dim)``.
    """

    DEFAULT_ENERGY = GaussianEnergy
    DEFAULT_ACTIVATION = IdentityActivation

    def __init__(
        self,
        shape,
        name,
        embed_dim,
        ff_dim,
        dropout_rate=0.0,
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
            dropout_rate=dropout_rate,
            weight_init=weight_init or XavierInitializer(),
            latent_init=latent_init or NormalInitializer(),
            energy=energy or GaussianEnergy(),
            **kwargs,
        )

    @staticmethod
    def get_slots():
        return {
            "in": SlotSpec("in", False),
            "residual": SlotSpec(
                "residual", False, is_variance_scalable=False, is_skip_connection=True
            ),
            "dropout_mask": SlotSpec("dropout_mask", False, is_variance_scalable=False),
        }

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config):
        embed_dim, ff_dim = config["embed_dim"], config["ff_dim"]
        weights = {"W_ff2": initialize(key, (ff_dim, embed_dim), weight_init)}
        return NodeParams(weights, {"b_ff2": jnp.zeros((embed_dim,))})

    @staticmethod
    def forward(params, inputs, state, node_info):
        mlp1_in = next(val for key, val in inputs.items() if key.endswith(":in"))
        res_in = next(val for key, val in inputs.items() if key.endswith(":residual"))

        mlp2 = jnp.dot(mlp1_in, params.weights["W_ff2"]) + params.biases["b_ff2"]
        mlp2 = _apply_dropout_mask(mlp2, inputs)
        z_mu = res_in + mlp2

        error = state.z_latent - z_mu
        state = state._replace(z_mu=z_mu, error=error)
        state = node_info.node_class.energy_functional(state, node_info)
        return jnp.sum(state.energy), state
