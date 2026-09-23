"""Unit tests for VitMlp2Node (MLP second half).

The residual slot carries ``z'_ℓ`` (MHA output)"""

import inspect
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp

from fabricpc.core.activations import IdentityActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import NormalInitializer, XavierInitializer
from fabricpc.core.types import NodeInfo, NodeParams, NodeState
from fabricpc.nodes.transformer_v2 import Mlp2ResidualNode
from fabricpc.nodes.vit_mlp2 import VitMlp2Node, _apply_dropout_mask
import fabricpc.nodes.vit_mlp2 as vit_mlp2_mod

B, L, D, FF = 2, 65, 64, 128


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


def _config():
    return {"embed_dim": D, "ff_dim": FF, "dropout_rate": 0.0}


def _make_node_info(node_cls, in_edges=None):
    if in_edges is None:
        in_edges = ("mlp1->mlp2:in", "mha->mlp2:residual")
    return NodeInfo(
        name="mlp2",
        shape=(L, D),
        node_type=node_cls.__name__,
        node_class=node_cls,
        node_config=_config(),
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


def _init_params(key):
    return VitMlp2Node.initialize_params(
        key=key,
        node_shape=(L, D),
        input_shapes={
            "mlp1->mlp2:in": (L, FF),
            "mha->mlp2:residual": (L, D),
        },
        weight_init=XavierInitializer(),
        config=_config(),
    )


def _inputs(mlp1, residual):
    return {"mlp1->mlp2:in": mlp1, "mha->mlp2:residual": residual}


def _forward(node_cls, params, inputs, state):
    node_info = _make_node_info(node_cls, in_edges=tuple(inputs.keys()))
    return node_cls.forward(params, inputs, state, node_info)


class TestEquivalenceWithMlp2ResidualNode:
    def test_forward_outputs_are_bit_identical(self):
        vit_node = VitMlp2Node(shape=(L, D), name="vit_mlp2", embed_dim=D, ff_dim=FF)
        ref_node = Mlp2ResidualNode(shape=(L, D), name="mlp2", embed_dim=D, ff_dim=FF)
        assert "ln_eps" not in vit_node._extra_config
        assert "ln_eps" not in ref_node._extra_config
        assert set(VitMlp2Node.get_slots()) == set(Mlp2ResidualNode.get_slots())

        key = jax.random.PRNGKey(0)
        k_p, k_in, k_res, k_z = jax.random.split(key, 4)

        params_vit = _init_params(k_p)
        params_ref = Mlp2ResidualNode.initialize_params(
            key=k_p,
            node_shape=(L, D),
            input_shapes={
                "mlp1->mlp2:in": (L, FF),
                "mha->mlp2:residual": (L, D),
            },
            weight_init=XavierInitializer(),
            config=_config(),
        )
        assert jnp.allclose(
            params_vit.weights["W_ff2"], params_ref.weights["W_ff2"], atol=0
        )
        assert jnp.allclose(
            params_vit.biases["b_ff2"], params_ref.biases["b_ff2"], atol=0
        )

        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)
        inputs = _inputs(mlp1, residual)

        _, state_vit = _forward(VitMlp2Node, params_vit, inputs, state)
        _, state_ref = _forward(Mlp2ResidualNode, params_ref, inputs, state)

        assert jnp.allclose(state_vit.z_mu, state_ref.z_mu, atol=0)
        assert jnp.allclose(state_vit.energy, state_ref.energy, atol=0)
        assert jnp.allclose(state_vit.error, state_ref.error, atol=0)


class TestShape:
    def test_output_shape_matches_residual(self):
        key = jax.random.PRNGKey(1)
        k_p, k_in, k_res, k_z = jax.random.split(key, 4)
        params = _init_params(k_p)
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)

        _, new_state = _forward(VitMlp2Node, params, _inputs(mlp1, residual), state)

        assert mlp1.shape == (B, L, FF)
        assert residual.shape == (B, L, D)
        assert new_state.z_mu.shape == (B, L, D)
        assert new_state.error.shape == (B, L, D)
        assert new_state.energy.shape == (B,)


class TestResidual:
    def test_zero_projection_passes_residual_through(self):
        key = jax.random.PRNGKey(2)
        k_in, k_res, k_z = jax.random.split(key, 3)
        params = NodeParams(
            weights={"W_ff2": jnp.zeros((FF, D))},
            biases={"b_ff2": jnp.zeros((D,))},
        )
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)

        _, new_state = _forward(VitMlp2Node, params, _inputs(mlp1, residual), state)

        assert jnp.allclose(new_state.z_mu, residual, atol=0)


class TestDropoutMask:
    def test_zero_mask_equals_residual_only(self):
        key = jax.random.PRNGKey(4)
        k_p, k_in, k_res, k_z = jax.random.split(key, 4)
        params = _init_params(k_p)
        mlp1 = jax.random.normal(k_in, (B, L, FF))
        residual = jax.random.normal(k_res, (B, L, D))
        state = _make_state(k_z)
        mask = jnp.zeros((B, L, D))

        inputs = _inputs(mlp1, residual)
        inputs["src->mlp2:dropout_mask"] = mask
        _, new_state = _forward(VitMlp2Node, params, inputs, state)

        assert jnp.allclose(new_state.z_mu, residual, atol=0)


class TestSlots:
    def test_get_slots(self):
        slots = VitMlp2Node.get_slots()
        assert set(slots) == {"in", "residual", "dropout_mask"}
        assert slots["in"].is_multi_input is False
        assert slots["residual"].is_skip_connection is True
        assert slots["residual"].is_variance_scalable is False
        assert slots["dropout_mask"].is_variance_scalable is False


class TestParams:
    def test_weight_and_bias_shapes(self):
        params = _init_params(jax.random.PRNGKey(3))
        assert set(params.weights) == {"W_ff2"}
        assert set(params.biases) == {"b_ff2"}
        assert params.weights["W_ff2"].shape == (FF, D)
        assert params.biases["b_ff2"].shape == (D,)


class TestConstruction:
    def test_defaults_and_no_ln_eps(self):
        sig = inspect.signature(VitMlp2Node.__init__)
        assert "ln_eps" not in sig.parameters
        node = VitMlp2Node(shape=(L, D), name="mlp2", embed_dim=D, ff_dim=FF)
        assert "ln_eps" not in node._extra_config
        assert isinstance(node._weight_init, XavierInitializer)
        assert VitMlp2Node.DEFAULT_ENERGY is GaussianEnergy
        assert VitMlp2Node.DEFAULT_ACTIVATION is IdentityActivation

    def test_no_transformer_v2_import_and_local_helper(self):
        src = inspect.getsource(vit_mlp2_mod)
        assert "fabricpc.nodes.transformer_v2" not in src
        assert "def _apply_dropout_mask" in src
        x = jnp.arange(6.0).reshape(1, 2, 3)
        assert jnp.allclose(_apply_dropout_mask(x, {"a:in": x}), x, atol=0)
