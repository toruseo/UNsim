"""
Tests for gradient checkpointing (checkpoint_every option) in unsim_diff.

Verifies that simulate / simulate_duo with checkpoint_every produce the same states and gradients as the default (non-checkpointed) path, including segment lengths that do not divide tsize evenly.

Requires JAX to be installed.
Skipped if JAX is unavailable.
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import jax
    import jax.numpy as jnp
except (ImportError, RuntimeError):
    pytest.skip("JAX not available on this platform", allow_module_level=True)

from unsim import World
from unsim.unsim_diff import (
    world_to_jax, simulate, simulate_duo, total_travel_time,
)


def make_ltm_world():
    """2-link bottleneck network for plain LTM simulation."""
    W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
    W.addNode("orig", 0, 0)
    W.addNode("mid", 0.5, 0)
    W.addNode("dest", 1, 1)
    W.addLink("l1", "orig", "mid", length=1000, free_flow_speed=20, jam_density=0.2)
    W.addLink("l2", "mid", "dest", length=1000, free_flow_speed=10, jam_density=0.2)
    W.adddemand("orig", "dest", 0, 500, 0.4)
    return W


def make_duo_world():
    """2-route network with congestion for DUO route choice."""
    W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="duo", duo_travel_time="instant")
    W.addNode("orig", 0, 0)
    W.addNode("mid1", 0.5, 0)
    W.addNode("mid2", 0.5, 1)
    W.addNode("dest", 1, 1)
    W.addLink("l1", "orig", "mid1", length=1000, free_flow_speed=20, jam_density=0.2)
    W.addLink("l2", "orig", "mid2", length=1500, free_flow_speed=20, jam_density=0.2)
    W.addLink("l3", "mid1", "dest", length=1000, free_flow_speed=10, jam_density=0.2)
    W.addLink("l4", "mid2", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
    W.adddemand("orig", "dest", 0, 500, 0.6)
    return W


# checkpoint_every values: divisor of tsize=400, non-divisor (remainder), 1 (per-step), equal to tsize, and larger than tsize (clamped)
CE_VALUES = [1, 7, 100, 400, 1000]
# simulate_duo (route update interval = 60 steps, 6 full intervals): segments inside an interval (7), one interval per segment (100) and all intervals in one segment (400).
# 1000 is clamped to the case of 400, and 1 takes the branch of 7.
CE_VALUES_DUO = [7, 100, 400]


class TestSimulateCheckpoint:
    """simulate() with checkpoint_every matches the default path."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request):
        """Build the scenario and the reference state once for the class."""
        cls = request.cls
        cls.params, cls.config = world_to_jax(make_ltm_world())
        cls.state_ref = simulate(cls.params, cls.config)

    @pytest.fixture(scope="class")
    def grad_ref(self, request):
        """Gradient of TTT on the default (non-checkpointed) path."""
        cls = request.cls
        return jax.grad(lambda p: total_travel_time(simulate(p, cls.config), cls.config))(cls.params)

    @pytest.mark.parametrize("ce", CE_VALUES)
    def test_state_matches(self, ce):
        state = simulate(self.params, self.config, checkpoint_every=ce)
        assert np.allclose(np.array(self.state_ref.cum_arrival),
                           np.array(state.cum_arrival), atol=1e-5)
        assert np.allclose(np.array(self.state_ref.cum_departure),
                           np.array(state.cum_departure), atol=1e-5)

    @pytest.mark.parametrize("ce", CE_VALUES)
    def test_grad_matches(self, ce, grad_ref):
        grad = jax.grad(
            lambda p: total_travel_time(
                simulate(p, self.config, checkpoint_every=ce), self.config)
        )(self.params)
        assert np.allclose(np.array(grad_ref.q_star),
                           np.array(grad.q_star), atol=1e-4)
        assert np.allclose(np.array(grad_ref.u),
                           np.array(grad.u), atol=1e-4)
        assert np.allclose(np.array(grad_ref.demand_rate),
                           np.array(grad.demand_rate), atol=1e-4)

    def test_invalid_checkpoint_every(self):
        with pytest.raises(ValueError):
            simulate(self.params, self.config, checkpoint_every=0)
        with pytest.raises(ValueError):
            simulate(self.params, self.config, checkpoint_every=-5)


class TestSimulateDuoCheckpoint:
    """simulate_duo() with checkpoint_every matches the default path."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request):
        """Build the scenario once for the class."""
        cls = request.cls
        cls.params, cls.config = world_to_jax(make_duo_world())

    def grad_and_state(self, ce):
        """Gradient of TTT and the cumulative counts of the same run, so that one compilation gives both."""
        def loss(p):
            state = simulate_duo(p, self.config, checkpoint_every=ce)
            return total_travel_time(state, self.config), (state.cum_arrival, state.cum_departure_d)
        return jax.jit(jax.grad(loss, has_aux=True))(self.params)

    @pytest.fixture(scope="class")
    def ref(self):
        """Gradient and state on the default (non-checkpointed) path."""
        return self.grad_and_state(None)

    @pytest.mark.parametrize("ce", CE_VALUES_DUO)
    def test_state_and_grad_match(self, ce, ref):
        grad_ref, (cum_arrival_ref, cum_departure_d_ref) = ref
        grad, (cum_arrival, cum_departure_d) = self.grad_and_state(ce)
        assert np.allclose(np.array(cum_arrival_ref),
                           np.array(cum_arrival), atol=1e-5)
        assert np.allclose(np.array(cum_departure_d_ref),
                           np.array(cum_departure_d), atol=1e-5)
        assert np.allclose(np.array(grad_ref.q_star),
                           np.array(grad.q_star), atol=1e-4)
        assert np.allclose(np.array(grad_ref.od_demand_rate),
                           np.array(grad.od_demand_rate), atol=1e-4)


def make_logit_world():
    """2-route network with a bottleneck and a second destination at an intermediate node, for duo_logit with strict FIFO and average travel times.

    125 timesteps: 12 route update intervals of 10 steps and 5 remaining steps.
    """
    W = World(name="", deltat=30, tmax=3750, print_mode=0, route_choice="duo_logit", logit_scale=1/60)
    W.addNode("orig", 0, 0)
    W.addNode("mid1", 0.5, 0)
    W.addNode("mid2", 0.5, 1)
    W.addNode("dest", 1, 1)
    W.addLink("l1", "orig", "mid1", length=1000, free_flow_speed=20, jam_density=0.2)
    W.addLink("l2", "orig", "mid2", length=1500, free_flow_speed=20, jam_density=0.2)
    W.addLink("l3", "mid1", "dest", length=1000, free_flow_speed=10, jam_density=0.2)
    W.addLink("l4", "mid2", "dest", length=1000, free_flow_speed=20, jam_density=0.2, capacity=0.25)
    W.adddemand("orig", "dest", 0, 1500, 0.6)
    W.adddemand("orig", "mid1", 300, 1200, 0.1)
    return W


def rel_diff(a, b):
    """L2 norm of a - b relative to that of b."""
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


class TestSimulateDuoLogitCheckpoint:
    """simulate_duo() with duo_logit and strict FIFO gives the same results with and without checkpoint_every."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request):
        """Build the scenario and the weights of the loss."""
        cls = request.cls
        cls.params, cls.config = world_to_jax(make_logit_world())
        rng = np.random.default_rng(0)
        cls.weights = jnp.asarray(rng.uniform(size=(cls.config.n_links, cls.config.n_dests, 1)), dtype=jnp.float32)
        cls.direction = jnp.asarray(rng.normal(size=cls.params.toll.shape), dtype=jnp.float32)

    def loss(self, params, ce):
        """TTT plus terms on every other output: per-destination cumulative counts and the final queues and absorbed counts."""
        state = simulate_duo(params, self.config, checkpoint_every=ce)
        return (total_travel_time(state, self.config) + jnp.sum(self.weights * (state.cum_arrival_d + 2 * state.cum_departure_d))
                + 10 * jnp.sum(state.demand_queue) + 10 * jnp.sum(state.absorbed_count))

    @pytest.fixture(scope="class")
    def ref(self):
        """Value and gradient of the loss on the default (non-checkpointed) path."""
        return jax.jit(jax.value_and_grad(self.loss), static_argnums=1)(self.params, None)

    # Segments inside a route update interval (3), one interval per segment (10), two intervals per segment and remaining intervals (25, rounded down to 20).
    @pytest.mark.parametrize("ce", [3, 10, 25])
    def test_value_and_grad_match(self, ce, ref):
        ref, g_ref = ref
        value, g = jax.jit(jax.value_and_grad(self.loss), static_argnums=1)(self.params, ce)
        np.testing.assert_allclose(value, ref, rtol=1e-6)
        for name in ("u", "kappa", "q_star", "toll", "od_demand_rate"):
            assert np.linalg.norm(getattr(g_ref, name)) > 0
            assert rel_diff(getattr(g, name), getattr(g_ref, name)) < 1e-4, name

    def test_second_order_matches(self):
        """The Hessian-vector product with respect to the tolls is the same."""
        hvp = jax.jit(lambda toll, ce: jax.jvp(
            lambda x: jax.grad(lambda t: self.loss(self.params._replace(toll=t), ce))(x), (toll,), (self.direction,))[1], static_argnums=1)
        ref = hvp(self.params.toll, None)
        assert np.linalg.norm(ref) > 0
        assert rel_diff(hvp(self.params.toll, 10), ref) < 1e-3


class TestCheckpointUnderJit:
    """checkpoint_every works under jax.jit with static argument."""

    def test_jit_value_and_grad(self):
        W = make_ltm_world()
        params, config = world_to_jax(W)

        def loss(p, ce):
            return total_travel_time(
                simulate(p, config, checkpoint_every=ce), config)

        loss_ref = float(total_travel_time(simulate(params, config), config))
        jitted = jax.jit(jax.value_and_grad(loss), static_argnums=(1,))
        val, grad = jitted(params, 50)
        assert np.isclose(float(val), loss_ref, rtol=1e-5)
        grad_ref = jax.grad(
            lambda p: total_travel_time(simulate(p, config), config))(params)
        assert np.allclose(np.array(grad_ref.q_star),
                           np.array(grad.q_star), atol=1e-4)
