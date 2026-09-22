"""Unit tests for VitMhaNode.

Equivalence: ``VitMhaNode(ln_eps=1e-5)`` is bit-identical to
``MhaResidualNode(is_causal=False, use_rope=False)``, whose LayerNorm uses
the helper default ``eps=1e-5`` (``transformer_v2`` has no ``ln_eps``).
A second check runs ``VitMhaNode`` at the ViT default ``ln_eps=1e-6``.
"""

import inspect
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp

from fabricpc.core.activations import IdentityActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import NormalInitializer, XavierInitializer
from fabricpc.core.types import NodeInfo, NodeState
from fabricpc.nodes.transformer_v2 import MhaResidualNode
from fabricpc.nodes.vit_mha import VitMhaNode, _apply_dropout_mask
import fabricpc.nodes.vit_mha as vit_mha_mod

B, L, D = 2, 65, 64
NUM_HEADS = 4
PERTURB_POS = 30
LN_EPS = 1e-6

def _make_state(key, batch_size=B, node_shape=(L, D)):
    z_latent = jax.random.normal(key, (batch_size, *node_shape))
    zeros = jnp.zeros_like(z_latent)
    return NodeState(
        z_latent=z_latent,
        z_mu=zeros,
        error=zeros,
        energy=jnp.zeros(batch_size),
        pre_activation=zeros,
        latent_grad=zeros,
    )


def _make_node_info(node_cls, config, node_shape=(L, D), in_edges=None):
    if in_edges is None:
        in_edges = ("src->mha:in", "src->mha:skip")
    return NodeInfo(
        name="mha",
        shape=node_shape,
        node_type=node_cls.__name__,
        node_class=node_cls,
        node_config=config,
        activation=IdentityActivation(),
        energy=GaussianEnergy(),
        latent_init=NormalInitializer(),
        weight_init=XavierInitializer(),
        slots={},
        in_degree=len(in_edges),
        out_degree=0,
        in_edges=in_edges,
        out_edges=(),
    )


def _vit_config():
    return {
        "embed_dim": D,
        "num_heads": NUM_HEADS,
        "ln_eps": LN_EPS,
        "dropout_rate": 0.0,
    }


def _mha_config():
    cfg = _vit_config()
    cfg.update({"is_causal": False, "use_rope": False})
    return cfg


def _init_params(key, dim=D):
    return VitMhaNode.initialize_params(
        key=key,
        node_shape=(L, dim),
        input_shapes={"src->mha:in": (L, dim), "src->mha:skip": (L, dim)},
        weight_init=XavierInitializer(),
        config={"embed_dim": dim, "num_heads": NUM_HEADS, "ln_eps": LN_EPS},
    )


def _forward(node_cls, params, inputs, state, config=None, node_shape=(L, D)):
    if config is None:
        config = _vit_config() if node_cls is VitMhaNode else _mha_config()
    in_edges = tuple(inputs.keys())
    node_info = _make_node_info(
        node_cls, config, node_shape=node_shape, in_edges=in_edges
    )
    return node_cls.forward(params, inputs, state, node_info)


class TestEquivalenceWithMhaResidualNode:
    def test_matches_mha_residual_at_lm_eps(self):
        """Exact match when VitMhaNode uses the LM helper eps (1e-5)."""
        vit_node = VitMhaNode(
            shape=(L, D), name="vit_mha", embed_dim=D, num_heads=NUM_HEADS, ln_eps=1e-5
        )
        mha_node = MhaResidualNode(
            shape=(L, D),
            name="mha",
            embed_dim=D,
            num_heads=NUM_HEADS,
            is_causal=False,
            use_rope=False,
        )
        assert vit_node._extra_config["ln_eps"] == 1e-5
        assert "ln_eps" not in mha_node._extra_config

        key = jax.random.PRNGKey(0)
        k_p, k_x, k_z = jax.random.split(key, 3)

        params_vit = _init_params(k_p)
        params_mha = MhaResidualNode.initialize_params(
            key=k_p,
            node_shape=(L, D),
            input_shapes={"src->mha:in": (L, D), "src->mha:skip": (L, D)},
            weight_init=XavierInitializer(),
            config={"embed_dim": D, "num_heads": NUM_HEADS},
        )
        for name in params_vit.weights:
            assert jnp.allclose(
                params_vit.weights[name], params_mha.weights[name], atol=0
            )
        for name in params_vit.biases:
            assert jnp.allclose(
                params_vit.biases[name], params_mha.biases[name], atol=0
            )

        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mha:in": x, "src->mha:skip": x}

        _, state_vit = _forward(
            VitMhaNode,
            params_vit,
            inputs,
            state,
            config={**_vit_config(), "ln_eps": 1e-5},
        )
        _, state_mha = _forward(MhaResidualNode, params_mha, inputs, state)

        assert jnp.allclose(state_vit.z_mu, state_mha.z_mu, atol=1e-7)
        assert jnp.allclose(state_vit.energy, state_mha.energy, atol=1e-7)
        assert jnp.allclose(state_vit.error, state_mha.error, atol=1e-7)

    def test_vit_default_eps_runs_and_differs_from_lm_eps(self):
        """ln_eps=1e-6 is the ViT/Flax default and is not a no-op vs 1e-5."""
        key = jax.random.PRNGKey(1)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(k_p)
        # Near-zero per-token variance makes the eps term dominate LN.
        x = jnp.ones((B, L, D)) * 1e-8
        x = x.at[:, 0, 0].add(1e-8)
        state = _make_state(k_z)
        inputs = {"src->mha:in": x, "src->mha:skip": x}

        _, state_vit = _forward(VitMhaNode, params, inputs, state)
        _, state_lm_eps = _forward(
            VitMhaNode,
            params,
            inputs,
            state,
            config={**_vit_config(), "ln_eps": 1e-5},
        )
        _, state_mha = _forward(MhaResidualNode, params, inputs, state)

        assert state_vit.z_mu.shape == (B, L, D)
        assert jnp.all(jnp.isfinite(state_vit.z_mu))
        assert jnp.all(jnp.isfinite(state_vit.energy))
        assert not jnp.allclose(state_vit.z_mu, state_lm_eps.z_mu, atol=1e-8)
        assert jnp.allclose(state_lm_eps.z_mu, state_mha.z_mu, atol=1e-7)


class TestShape:
    def test_output_shape_matches_input(self):
        key = jax.random.PRNGKey(1)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mha:in": x, "src->mha:skip": x}

        _, new_state = _forward(VitMhaNode, params, inputs, state)

        assert new_state.z_mu.shape == x.shape == (B, L, D)
        assert new_state.error.shape == (B, L, D)
        assert new_state.energy.shape == (B,)


class TestBidirectional:
    def test_perturbing_token_30_changes_all_outputs(self):
        key = jax.random.PRNGKey(2)
        k_p, k_x, k_z, k_d = jax.random.split(key, 4)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        # Constant offsets are LayerNorm-invariant; a random delta changes Q/K/V.
        delta = jax.random.normal(k_d, (D,))
        x_pert = x.at[:, PERTURB_POS, :].add(delta)
        state = _make_state(k_z)

        _, out = _forward(
            VitMhaNode, params, {"src->mha:in": x, "src->mha:skip": x}, state
        )
        _, out_pert = _forward(
            VitMhaNode,
            params,
            {"src->mha:in": x_pert, "src->mha:skip": x_pert},
            state,
        )

        per_token = jnp.max(jnp.abs(out.z_mu - out_pert.z_mu), axis=-1)
        assert per_token.shape == (B, L)
        assert bool(jnp.all(per_token > 1e-5)), (
            "Bidirectional attention failed: some tokens ignored the "
            f"perturbation at position {PERTURB_POS}. deltas={per_token}"
        )


class TestSlots:
    def test_get_slots_names_and_flags(self):
        slots = VitMhaNode.get_slots()
        assert set(slots) == {"in", "skip", "dropout_mask"}
        assert slots["in"].is_multi_input is False
        assert slots["in"].is_variance_scalable is True
        assert slots["skip"].is_skip_connection is True
        assert slots["skip"].is_variance_scalable is False
        assert slots["dropout_mask"].is_variance_scalable is False


class TestParamCount:
    def test_weight_and_bias_keys_and_shapes(self):
        params = _init_params(jax.random.PRNGKey(3))
        assert set(params.weights) == {"ln_gamma", "W_q", "W_k", "W_v", "W_o"}
        assert set(params.biases) == {"ln_beta", "b_q", "b_k", "b_v", "b_o"}
        assert len(params.weights) == 5
        assert len(params.biases) == 5
        assert params.weights["ln_gamma"].shape == (D,)
        assert params.biases["ln_beta"].shape == (D,)
        for name in ("W_q", "W_k", "W_v", "W_o"):
            assert params.weights[name].shape == (D, D)
        for name in ("b_q", "b_k", "b_v", "b_o"):
            assert params.biases[name].shape == (D,)


class TestDropoutMask:
    def test_apply_dropout_mask_helper(self):
        x = jnp.arange(24.0).reshape(2, 3, 4)
        unchanged = _apply_dropout_mask(x, {"src->mha:in": x, "src->mha:skip": x})
        assert jnp.allclose(unchanged, x, atol=0)

        mask = jnp.array(
            [
                [[1.0, 0.0, 2.0, 0.5], [0.0, 1.0, 1.0, 0.0], [2.0, 2.0, 0.0, 1.0]],
                [[0.5, 0.5, 0.5, 0.5], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]],
            ]
        )
        applied = _apply_dropout_mask(
            x, {"src->mha:in": x, "src->mha:dropout_mask": mask}
        )
        assert jnp.allclose(applied, x * mask, atol=0)

    def test_forward_applies_dropout_mask(self):
        key = jax.random.PRNGKey(4)
        k_p, k_x, k_z, k_m = jax.random.split(key, 4)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        keep = 0.5
        mask = jax.random.bernoulli(k_m, keep, (B, L, D)).astype(x.dtype) / keep

        _, without = _forward(
            VitMhaNode, params, {"src->mha:in": x, "src->mha:skip": x}, state
        )
        _, with_mask = _forward(
            VitMhaNode,
            params,
            {
                "src->mha:in": x,
                "src->mha:skip": x,
                "src->mha:dropout_mask": mask,
            },
            state,
        )
        # Residual is skip + dropout(mha), so the dropped branch must differ.
        assert not jnp.allclose(without.z_mu, with_mask.z_mu)
        expected = x + (without.z_mu - x) * mask
        assert jnp.allclose(with_mask.z_mu, expected, atol=1e-5)

class TestStandaloneConstraints:
    def test_ln_eps_defaults_to_vit_flax_value(self):
        sig = inspect.signature(VitMhaNode.__init__)
        assert sig.parameters["ln_eps"].default == 1e-6
        node = VitMhaNode(shape=(L, D), name="mha", embed_dim=D, num_heads=NUM_HEADS)
        assert node._extra_config["ln_eps"] == 1e-6
        assert "is_causal" not in sig.parameters
        assert "use_rope" not in sig.parameters
        assert "rope_theta" not in sig.parameters
        assert "is_causal" not in node._extra_config
        assert "use_rope" not in node._extra_config

    def test_no_positional_encoding_dependency(self):
        src = inspect.getsource(vit_mha_mod)
        assert "fabricpc.core.positional" not in src
        assert "precompute_freqs_cis" not in src
        assert "apply_rotary_emb" not in src

    def test_defaults(self):
        assert VitMhaNode.DEFAULT_ENERGY is GaussianEnergy
        assert VitMhaNode.DEFAULT_ACTIVATION is IdentityActivation
