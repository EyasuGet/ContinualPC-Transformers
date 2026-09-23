"""Unit tests for VitMlp1Node (MLP first half).

Mathematical equivalence: ``VitMlp1Node(ln_eps=1e-5)`` matches reverted
``LnMlp1Node`` on ``z_mu`` / energy / error (LM has no ``ln_eps``, no
``dropout_mask``, and does not record ``pre_activation``).

Behavioral equivalence: ``VitMlp1Node`` at the ViT default
``ln_eps=1e-6`` matches the manual formula
``dropout(GELU(LN(x, eps=1e-6) W_ff1 + b_ff1))``.
"""

import inspect
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp

from fabricpc.core.activations import GeluActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import KaimingInitializer, NormalInitializer
from fabricpc.core.types import NodeInfo, NodeState
from fabricpc.nodes.transformer_v2 import LnMlp1Node
from fabricpc.nodes.vit_mlp1 import VitMlp1Node, _apply_dropout_mask
import fabricpc.nodes.vit_mlp1 as vit_mlp1_mod
from fabricpc.utils.helpers import layernorm

B, L, D, FF = 2, 65, 64, 128
LN_EPS = 1e-6


def _make_state(key, batch_size=B, node_shape=(L, FF)):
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
    return {
        "embed_dim": D,
        "ff_dim": FF,
        "ln_eps": LN_EPS,
        "dropout_rate": 0.0,
    }


def _make_node_info(node_cls, config=None, activation=None, in_edges=None):
    if config is None:
        config = _config()
    if in_edges is None:
        in_edges = ("src->mlp1:in",)
    return NodeInfo(
        name="mlp1",
        shape=(L, FF),
        node_type=node_cls.__name__,
        node_class=node_cls,
        node_config=config,
        activation=activation or GeluActivation(),
        energy=GaussianEnergy(),
        latent_init=NormalInitializer(),
        weight_init=KaimingInitializer(),
        slots={},
        in_degree=len(in_edges),
        out_degree=0,
        in_edges=in_edges,
        out_edges=(),
    )


def _init_params(key):
    return VitMlp1Node.initialize_params(
        key=key,
        node_shape=(L, FF),
        input_shapes={"src->mlp1:in": (L, D)},
        weight_init=KaimingInitializer(),
        config=_config(),
    )


def _forward(node_cls, params, inputs, state, activation=None, config=None):
    node_info = _make_node_info(
        node_cls,
        config=config,
        in_edges=tuple(inputs.keys()),
        activation=activation,
    )
    return node_cls.forward(params, inputs, state, node_info)


def _manual_mlp1(x, params, eps, mask=None):
    """Pre-revert ViT MLP1: LN → dense → GELU → optional inverted dropout."""
    x_norm = layernorm(
        x,
        params.weights["ln_gamma"],
        params.biases["ln_beta"],
        eps=eps,
    )
    h = jnp.dot(x_norm, params.weights["W_ff1"]) + params.biases["b_ff1"]
    activated = jax.nn.gelu(h)
    z_mu = activated if mask is None else activated * mask
    return h, z_mu


class TestEquivalenceWithLnMlp1Node:
    def test_z_mu_energy_and_error_match_at_lm_eps(self):
        """No-dropout match vs reverted LnMlp1Node (hardcoded helper eps=1e-5)."""
        vit_node = VitMlp1Node(
            shape=(L, FF), name="vit_mlp1", embed_dim=D, ff_dim=FF, ln_eps=1e-5
        )
        ln_node = LnMlp1Node(shape=(L, FF), name="mlp1", embed_dim=D, ff_dim=FF)
        assert vit_node._extra_config["ln_eps"] == 1e-5
        assert "ln_eps" not in ln_node._extra_config
        assert "dropout_mask" not in LnMlp1Node.get_slots()

        key = jax.random.PRNGKey(0)
        k_p, k_x, k_z = jax.random.split(key, 3)

        params_vit = _init_params(k_p)
        params_ln = LnMlp1Node.initialize_params(
            key=k_p,
            node_shape=(L, FF),
            input_shapes={"src->mlp1:in": (L, D)},
            weight_init=KaimingInitializer(),
            config={"embed_dim": D, "ff_dim": FF},
        )
        for name in params_vit.weights:
            assert jnp.allclose(
                params_vit.weights[name], params_ln.weights[name], atol=0
            )
        for name in params_vit.biases:
            assert jnp.allclose(params_vit.biases[name], params_ln.biases[name], atol=0)

        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        inputs = {"src->mlp1:in": x}
        lm_eps_cfg = {**_config(), "ln_eps": 1e-5}

        _, state_vit = _forward(
            VitMlp1Node, params_vit, inputs, state, config=lm_eps_cfg
        )
        _, state_ln = _forward(LnMlp1Node, params_ln, inputs, state)

        assert jnp.allclose(state_vit.z_mu, state_ln.z_mu, atol=0)
        assert jnp.allclose(state_vit.energy, state_ln.energy, atol=0)
        assert jnp.allclose(state_vit.error, state_ln.error, atol=0)
        # Reverted LnMlp1Node does not write pre_activation; VitMlp1Node does.
        assert jnp.allclose(state_ln.pre_activation, state.pre_activation, atol=0)
        assert not jnp.allclose(state_vit.pre_activation, state_ln.pre_activation)


class TestManualVitFormula:
    def test_matches_ln_dense_gelu_dropout_at_vit_eps(self):
        """Reconstruct the old ln_eps/dropout LnMlp1Node at Flax eps=1e-6."""
        key = jax.random.PRNGKey(5)
        k_p, k_x, k_z, k_m = jax.random.split(key, 4)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        keep = 0.5
        mask = jax.random.bernoulli(k_m, keep, (B, L, FF)).astype(x.dtype) / keep

        h, expected_plain = _manual_mlp1(x, params, eps=LN_EPS)
        _, expected_drop = _manual_mlp1(x, params, eps=LN_EPS, mask=mask)

        _, state_plain = _forward(VitMlp1Node, params, {"src->mlp1:in": x}, state)
        _, state_drop = _forward(
            VitMlp1Node,
            params,
            {"src->mlp1:in": x, "src->mlp1:dropout_mask": mask},
            state,
        )

        assert jnp.allclose(state_plain.z_mu, expected_plain, atol=0)
        assert jnp.allclose(state_plain.pre_activation, h, atol=0)
        assert jnp.allclose(state_drop.z_mu, expected_drop, atol=0)
        assert jnp.allclose(state_drop.pre_activation, h, atol=0)


class TestShape:
    def test_output_shape_is_ff_dim(self):
        key = jax.random.PRNGKey(1)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)

        _, new_state = _forward(VitMlp1Node, params, {"src->mlp1:in": x}, state)

        assert x.shape == (B, L, D)
        assert new_state.z_mu.shape == (B, L, FF)
        assert new_state.pre_activation.shape == (B, L, FF)
        assert new_state.error.shape == (B, L, FF)
        assert new_state.energy.shape == (B,)


class TestActivation:
    def test_gelu_is_applied(self):
        key = jax.random.PRNGKey(2)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)

        _, new_state = _forward(VitMlp1Node, params, {"src->mlp1:in": x}, state)

        assert not jnp.allclose(new_state.z_mu, new_state.pre_activation)
        expected = jax.nn.gelu(new_state.pre_activation)
        assert jnp.allclose(new_state.z_mu, expected, atol=0)

    def test_pre_activation_equals_pre_gelu_h(self):
        key = jax.random.PRNGKey(6)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)

        h, _ = _manual_mlp1(x, params, eps=LN_EPS)
        _, new_state = _forward(VitMlp1Node, params, {"src->mlp1:in": x}, state)

        assert jnp.allclose(new_state.pre_activation, h, atol=0)
        assert new_state.pre_activation.shape == (B, L, FF)


class TestSlots:
    def test_get_slots(self):
        slots = VitMlp1Node.get_slots()
        assert set(slots) == {"in", "dropout_mask"}
        assert slots["in"].is_multi_input is False
        assert slots["dropout_mask"].is_variance_scalable is False


class TestParams:
    def test_weight_and_bias_shapes(self):
        params = _init_params(jax.random.PRNGKey(3))
        assert set(params.weights) == {"ln_gamma", "W_ff1"}
        assert set(params.biases) == {"ln_beta", "b_ff1"}
        assert params.weights["ln_gamma"].shape == (D,)
        assert params.weights["W_ff1"].shape == (D, FF)
        assert params.biases["ln_beta"].shape == (D,)
        assert params.biases["b_ff1"].shape == (FF,)


class TestDropoutMask:
    def test_apply_dropout_mask_helper(self):
        x = jnp.arange(24.0).reshape(2, 3, 4)
        unchanged = _apply_dropout_mask(x, {"src->mlp1:in": x})
        assert jnp.allclose(unchanged, x, atol=0)
        mask = jnp.zeros_like(x)
        applied = _apply_dropout_mask(
            x, {"src->mlp1:in": x, "src->mlp1:dropout_mask": mask}
        )
        assert jnp.allclose(applied, jnp.zeros_like(x), atol=0)

    def test_zero_mask_zeros_output(self):
        key = jax.random.PRNGKey(4)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        mask = jnp.zeros((B, L, FF))

        _, new_state = _forward(
            VitMlp1Node,
            params,
            {"src->mlp1:in": x, "src->mlp1:dropout_mask": mask},
            state,
        )
        assert jnp.allclose(new_state.z_mu, jnp.zeros_like(new_state.z_mu), atol=0)

    def test_ones_mask_matches_no_dropout(self):
        key = jax.random.PRNGKey(7)
        k_p, k_x, k_z = jax.random.split(key, 3)
        params = _init_params(k_p)
        x = jax.random.normal(k_x, (B, L, D))
        state = _make_state(k_z)
        mask = jnp.ones((B, L, FF))

        _, without = _forward(VitMlp1Node, params, {"src->mlp1:in": x}, state)
        _, with_ones = _forward(
            VitMlp1Node,
            params,
            {"src->mlp1:in": x, "src->mlp1:dropout_mask": mask},
            state,
        )
        assert jnp.allclose(with_ones.z_mu, without.z_mu, atol=0)


class TestConstruction:
    def test_ln_eps_and_gelu_defaults(self):
        sig = inspect.signature(VitMlp1Node.__init__)
        assert sig.parameters["ln_eps"].default == 1e-6
        assert sig.parameters["activation"].default is None
        node = VitMlp1Node(shape=(L, FF), name="mlp1", embed_dim=D, ff_dim=FF)
        assert node._extra_config["ln_eps"] == 1e-6
        assert isinstance(node._activation, GeluActivation)
        assert isinstance(node._weight_init, KaimingInitializer)
        assert VitMlp1Node.DEFAULT_ENERGY is GaussianEnergy
        assert VitMlp1Node.DEFAULT_ACTIVATION is GeluActivation

    def test_no_transformer_v2_import_and_local_helpers(self):
        src = inspect.getsource(vit_mlp1_mod)
        assert "fabricpc.nodes.transformer_v2" not in src
        assert "def _apply_dropout_mask" in src
        assert "def _validate_ln_eps" in src
