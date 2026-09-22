"""ViT multi-head self-attention residual node.

This is a ViT-specific bidirectional attention node: every token attends to
every other token, with no causal mask and no rotary position embeddings.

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
    XavierInitializer,
)
from fabricpc.core.activations import IdentityActivation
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


class VitMhaNode(NodeBase):
    """Bidirectional Pre-LN multi-head attention with residual.

    Hardcoded bidirectional (no causal mask) and no RoPE.
    Input / output shape excluding batch: ``(L, D)``.
    """

    DEFAULT_ENERGY = GaussianEnergy
    DEFAULT_ACTIVATION = IdentityActivation

    def __init__(
        self,
        shape,
        name,
        embed_dim,
        num_heads,
        ln_eps=1e-6,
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
            num_heads=num_heads,
            dropout_rate=dropout_rate,
            ln_eps=_validate_ln_eps("ln_eps", ln_eps),
            weight_init=weight_init or XavierInitializer(),
            latent_init=latent_init or NormalInitializer(),
            energy=energy or GaussianEnergy(),
            **kwargs,
        )

    @staticmethod
    def get_slots():
        return {
            "in": SlotSpec("in", False),
            "skip": SlotSpec(
                "skip", False, is_variance_scalable=False, is_skip_connection=True
            ),
            "dropout_mask": SlotSpec("dropout_mask", False, is_variance_scalable=False),
        }

    @staticmethod
    def initialize_params(key, node_shape, input_shapes, weight_init, config):
        dim = config["embed_dim"]
        keys = jax.random.split(key, 6)

        def init_w(k, s):
            return initialize(k, s, weight_init)

        weights = {
            "ln_gamma": jnp.ones((dim,)),
            "W_q": init_w(keys[0], (dim, dim)),
            "W_k": init_w(keys[1], (dim, dim)),
            "W_v": init_w(keys[2], (dim, dim)),
            "W_o": init_w(keys[3], (dim, dim)),
        }
        biases = {
            "ln_beta": jnp.zeros((dim,)),
            "b_q": jnp.zeros((dim,)),
            "b_k": jnp.zeros((dim,)),
            "b_v": jnp.zeros((dim,)),
            "b_o": jnp.zeros((dim,)),
        }
        return NodeParams(weights, biases)

    @staticmethod
    def forward(params, inputs, state, node_info):
        x = inputs[next(k for k in inputs if k.endswith(":in"))]
        skip_key = next((k for k in inputs if k.endswith(":skip")), None)
        skip = inputs[skip_key] if skip_key else x

        cfg = node_info.node_config
        B, L, D = x.shape
        num_heads = cfg["num_heads"]
        head_dim = D // num_heads

        x_norm = layernorm(
            x,
            params.weights["ln_gamma"],
            params.biases["ln_beta"],
            eps=cfg.get("ln_eps", 1e-6),
        )

        def proj(h, w_name, b_name):
            return jnp.dot(h, params.weights[w_name]) + params.biases[b_name]

        Q = proj(x_norm, "W_q", "b_q").reshape(B, L, num_heads, head_dim)
        K = proj(x_norm, "W_k", "b_k").reshape(B, L, num_heads, head_dim)
        V = proj(x_norm, "W_v", "b_v").reshape(B, L, num_heads, head_dim)

        Q, K, V = (
            Q.transpose(0, 2, 1, 3),
            K.transpose(0, 2, 1, 3),
            V.transpose(0, 2, 1, 3),
        )
        scores = jnp.matmul(Q, K.swapaxes(-1, -2)) / jnp.sqrt(head_dim)

        attn = jax.nn.softmax(scores, axis=-1)
        mha = jnp.matmul(attn, V).transpose(0, 2, 1, 3).reshape(B, L, D)
        mha = proj(mha, "W_o", "b_o")
        mha = _apply_dropout_mask(mha, inputs)

        z_mu = skip + mha
        error = state.z_latent - z_mu

        state = state._replace(z_mu=z_mu, error=error)
        state = node_info.node_class.energy_functional(state, node_info)
        return jnp.sum(state.energy), state
