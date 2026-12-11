"""
Tests for the JAX differentiable LTM simulator (unsim_diff.py).
Verifies numerical agreement with unsim.py, gradient computation,
and AD vs finite-difference regression.

Requires JAX to be installed. Skipped if JAX is unavailable.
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

from unsim import World, equal_tolerance
from unsim.unsim_diff import (
    world_to_jax, simulate, simulate_duo, total_travel_time, trip_completed,
    average_travel_time, compute_N, invert_interp_1d, link_exit_time,
    travel_time, travel_time_auto, NetworkConfig, Params, SimState,
)


# ================================================================
# Helper
# ================================================================

def run_both(world_factory):
    """Run simulation with both unsim.py and unsim_diff.py, return results."""
    # Original
    W = world_factory()
    W.exec_simulation()
    W.analyzer.basic_analysis()

    # JAX
    W2 = world_factory()
    params, config = world_to_jax(W2)
    state = simulate(params, config)

    return W, params, config, state


def _factory_minimal_merge(n_in=2):
    """Factory for minimal n-to-1 merge world."""
    def factory():
        W = World(name="", deltat=1, tmax=3, print_mode=0, route_choice="fix", duo_travel_time="instant")
        for i in range(n_in):
            W.addNode(f"orig{i}", 0, i)
        W.addNode("merge", 1, 1)
        W.addNode("dest", 2, 1)
        for i in range(n_in):
            W.addLink(f"in{i}", f"orig{i}", "merge", length=1, free_flow_speed=1,
                      jam_density=10.0, capacity=10.0)
        W.addLink("out", "merge", "dest", length=1, free_flow_speed=1,
                  jam_density=10.0, capacity=1.0)
        for i in range(n_in):
            W.adddemand(f"orig{i}", "dest", 0, 3, 1.0)
        return W
    return factory


def _factory_merge3(priorities=(1, 2, 1), demands=(0.4, 0.4, 0.4)):
    """Factory for 3-to-1 merge world (link1-3 -> link4).

    Parameters
    ----------
    priorities : tuple of float, optional
        Merge priorities of link1, link2, link3.
    demands : tuple of float, optional
        Demand rates (veh/s) from orig1, orig2, orig3 to dest during 0-1000 s.
    """
    def factory():
        W = World(name="", deltat=5, tmax=1200, print_mode=0, route_choice="fix", duo_travel_time="instant")
        for i in range(3):
            W.addNode(f"orig{i+1}", 0, 2 * i)
        W.addNode("merge", 1, 2)
        W.addNode("dest", 2, 2)
        for i in range(3):
            W.addLink(f"link{i+1}", f"orig{i+1}", "merge", length=1000, free_flow_speed=20,
                      jam_density=0.2, merge_priority=priorities[i])
        W.addLink("link4", "merge", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
        for i in range(3):
            W.adddemand(f"orig{i+1}", "dest", 0, 1000, demands[i])
        return W
    return factory


def _simulate_minimal_merge(factory, D, p, S, return_linkwise=False):
    """Run minimal merge World through simulate and return merge node flow(s)."""
    W = factory()
    params, config = world_to_jax(W)
    n_in = len(D)
    outlink_id = n_in
    params = params._replace(
        demand_rate=params.demand_rate.at[:n_in, :].set(D[:, None]),
        merge_priority=params.merge_priority.at[:n_in].set(p),
        q_star=params.q_star.at[outlink_id].set(S),
    )
    state = simulate(params, config)
    if return_linkwise:
        return jnp.array(
            [state.cum_departure[i][2] - state.cum_departure[i][1] for i in range(n_in)]
        )
    else:
        return state.cum_arrival[outlink_id][2] - state.cum_arrival[outlink_id][1]


# ================================================================
# Numerical agreement tests
# ================================================================

class TestNumericalAgreement:
    """Verify JAX simulation matches original unsim.py results."""

    def test_1link_freeflow(self):
        """Single link, free flow."""
        def factory():
            W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig", 0, 0)
            W.addNode("dest", 1, 1)
            W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig", "dest", 0, 500, 0.5)
            return W

        W, params, config, state = run_both(factory)

        # Cumulative counts match
        orig_ca = np.array(W.LINKS[0].cum_arrival)
        jax_ca = np.array(state.cum_arrival[0])
        assert np.allclose(orig_ca, jax_ca, atol=0.1), \
            f"cum_arrival mismatch: max diff={np.max(np.abs(orig_ca - jax_ca))}"

        orig_cd = np.array(W.LINKS[0].cum_departure)
        jax_cd = np.array(state.cum_departure[0])
        assert np.allclose(orig_cd, jax_cd, atol=0.1), \
            f"cum_departure mismatch: max diff={np.max(np.abs(orig_cd - jax_cd))}"

        # Total travel time
        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig), \
            f"TTT mismatch: orig={ttt_orig}, jax={ttt_jax}"

    def test_1link_maxflow(self):
        """Single link, overcapacity demand."""
        def factory():
            W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig", 0, 0)
            W.addNode("dest", 1, 1)
            W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig", "dest", 0, 2000, 2)
            return W

        W, params, config, state = run_both(factory)
        orig_cd = np.array(W.LINKS[0].cum_departure)
        jax_cd = np.array(state.cum_departure[0])
        assert np.allclose(orig_cd, jax_cd, atol=0.5)

    def test_2link_bottleneck(self):
        """2-link bottleneck due to speed difference."""
        def factory():
            W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig", 0, 0)
            W.addNode("mid", 1, 1)
            W.addNode("dest", 2, 2)
            W.addLink("link1", "orig", "mid", length=1000, free_flow_speed=20, jam_density=0.2)
            W.addLink("link2", "mid", "dest", length=1000, free_flow_speed=10, jam_density=0.2)
            W.adddemand("orig", "dest", 0, 500, 0.8)
            W.adddemand("orig", "dest", 500, 1500, 0.4)
            return W

        W, params, config, state = run_both(factory)
        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig)

    def test_merge_fair(self):
        """2-to-1 merge, equal priority, congestion."""
        def factory():
            W = World(name="", deltat=5, tmax=1200, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig1", 0, 0)
            W.addNode("orig2", 0, 2)
            W.addNode("merge", 1, 1)
            W.addNode("dest", 2, 1)
            W.addLink("link1", "orig1", "merge", length=1000, free_flow_speed=20,
                       jam_density=0.2, merge_priority=1)
            W.addLink("link2", "orig2", "merge", length=1000, free_flow_speed=20,
                       jam_density=0.2, merge_priority=1)
            W.addLink("link3", "merge", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig1", "dest", 0, 1000, 0.5)
            W.adddemand("orig2", "dest", 0, 1000, 0.5)
            return W

        W, params, config, state = run_both(factory)
        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig)

    def test_merge_unfair(self):
        """2-to-1 merge, priority 1:2."""
        def factory():
            W = World(name="", deltat=5, tmax=1200, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig1", 0, 0)
            W.addNode("orig2", 0, 2)
            W.addNode("merge", 1, 1)
            W.addNode("dest", 2, 1)
            W.addLink("link1", "orig1", "merge", length=1000, free_flow_speed=20,
                       jam_density=0.2, merge_priority=1)
            W.addLink("link2", "orig2", "merge", length=1000, free_flow_speed=20,
                       jam_density=0.2, merge_priority=2)
            W.addLink("link3", "merge", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig1", "dest", 0, 1000, 0.8)
            W.adddemand("orig2", "dest", 0, 1000, 0.8)
            return W

        W, params, config, state = run_both(factory)
        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig)

    def test_merge_3inlinks(self):
        """3-to-1 merge, multiple priorities and congestion (Issue #18)."""
        W, params, config, state = run_both(_factory_merge3())
        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig)

    def test_diverge(self):
        """1-to-2 diverge."""
        def factory():
            W = World(name="", deltat=5, tmax=1200, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig", 0, 0)
            W.addNode("mid", 1, 1)
            W.addNode("dest1", 2, 0)
            W.addNode("dest2", 2, 2)
            W.addLink("link1", "orig", "mid", length=1000, free_flow_speed=20, jam_density=0.2)
            W.addLink("link2", "mid", "dest1", length=1000, free_flow_speed=20, jam_density=0.2)
            W.addLink("link3", "mid", "dest2", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig", "dest1", 0, 1000, 0.3)
            W.adddemand("orig", "dest2", 0, 1000, 0.3)
            return W

        W, params, config, state = run_both(factory)
        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig)


    @staticmethod
    def _assert_all_equal_tolerance(val_arr, check_arr, rel_tol=0.1, abs_tol=0.1, err_msg=""):
        """Check that all elements in val_arr match check_arr with the same criterion as equal_tolerance."""
        val_flat = np.ravel(np.asarray(val_arr, dtype=np.float64))
        check_flat = np.ravel(np.asarray(check_arr, dtype=np.float64))
        assert len(val_flat) == len(check_flat), f"Length mismatch: {len(val_flat)} vs {len(check_flat)}"
        atol = np.where((check_flat == 0) & (abs_tol == 0), 0.1, abs_tol)
        bad = np.where(np.abs(val_flat - check_flat) > np.abs(check_flat * rel_tol) + atol)[0]
        if len(bad) > 0:
            details = ", ".join([f"idx {i}: val={val_flat[i]:.4f} vs check={check_flat[i]:.4f}" for i in bad])
            raise AssertionError(f"{err_msg} {len(bad)} mismatches: {details}")

    def _check_linkwise(self, W, state, config, rel_tol=0.1, abs_tol=0.5):
        for link_id, link in enumerate(W.LINKS):
            orig_ca = jnp.array(link.cum_arrival)
            jax_ca = jnp.array(state.cum_arrival[link_id])
            self._assert_all_equal_tolerance(
                jax_ca, orig_ca, rel_tol=rel_tol, abs_tol=abs_tol,
                err_msg=f"Link {link.name} (id={link_id}) cum_arrival mismatch:"
            )

            orig_cd = jnp.array(link.cum_departure)
            jax_cd = jnp.array(state.cum_departure[link_id])
            self._assert_all_equal_tolerance(
                jax_cd, orig_cd, rel_tol=rel_tol, abs_tol=abs_tol,
                err_msg=f"Link {link.name} (id={link_id}) cum_departure mismatch:"
            )

    @pytest.mark.parametrize("p1,p2,dem", [(1, 1, 0.5), (1, 2, 0.8)])
    def test_merge_2inlinks_linkwise(self, p1, p2, dem):
        """2-to-1 merge (fair/unfair): check every link's cumulative arrival and departure."""
        def factory():
            W = World(name="", deltat=5, tmax=1200, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig1", 0, 0)
            W.addNode("orig2", 0, 2)
            W.addNode("merge", 1, 1)
            W.addNode("dest", 2, 1)
            W.addLink("link1", "orig1", "merge", length=1000, free_flow_speed=20,
                       jam_density=0.2, merge_priority=p1)
            W.addLink("link2", "orig2", "merge", length=1000, free_flow_speed=20,
                       jam_density=0.2, merge_priority=p2)
            W.addLink("link3", "merge", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig1", "dest", 0, 1000, dem)
            W.adddemand("orig2", "dest", 0, 1000, dem)
            return W

        W, params, config, state = run_both(factory)
        self._check_linkwise(W, state, config)

    def test_merge_3inlinks_linkwise(self):
        """3-to-1 merge (Issue #18): check every link's cumulative arrival and departure."""
        W, params, config, state = run_both(_factory_merge3())
        self._check_linkwise(W, state, config)

    def test_merge_surplus_reallocation_linkwise(self):
        """3-to-1 merge with surplus supply reallocation: link1 demand < alpha1 * S."""
        factory = _factory_merge3(priorities=(1, 1, 1), demands=(0.1, 0.5, 0.5))
        W, params, config, state = run_both(factory)
        self._check_linkwise(W, state, config)

    def test_merge_4inlinks_linkwise(self):
        """4-to-1 merge: check link-wise cumulative counts for 4 inlinks."""
        def factory():
            W = World(name="", deltat=5, tmax=1200, print_mode=0, route_choice="fix", duo_travel_time="instant")
            for i in range(1, 5):
                W.addNode(f"orig{i}", 0, i * 2)
            W.addNode("merge", 1, 4)
            W.addNode("dest", 2, 4)
            priorities = [1, 2, 1, 3]
            for i in range(1, 5):
                W.addLink(f"link{i}", f"orig{i}", "merge", length=1000, free_flow_speed=20,
                           jam_density=0.2, merge_priority=priorities[i-1])
            W.addLink("link_out", "merge", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            for i in range(1, 5):
                W.adddemand(f"orig{i}", "dest", 0, 1000, 0.3)
            return W

        W, params, config, state = run_both(factory)
        self._check_linkwise(W, state, config)

    @pytest.mark.parametrize("scale", [1e-12, 1e-6, 1e-3, 0.1, 0.5, 2.0, 10.0, 1e3, 1e6])
    def test_priority_scale_invariance_formula(self, scale):
        """Minimal merge simulation check: flows must be invariant when scaling p by any positive factor."""
        D = jnp.array([0.6, 0.8, 0.7])
        p_base = jnp.array([1.0, 2.0, 3.0])
        S = jnp.float32(1.0)
        p_scaled = p_base * scale

        flow_base = _simulate_minimal_merge(_factory_minimal_merge(3), D, p_base, S, return_linkwise=True)
        flow_scaled = _simulate_minimal_merge(_factory_minimal_merge(3), D, p_scaled, S, return_linkwise=True)

        self._assert_all_equal_tolerance(flow_scaled, flow_base, rel_tol=1e-4, abs_tol=1e-5)

    def test_tiny_priority_allocation(self):
        """Merge allocation is invariant to priority scale: congested priorities 1e-12:2e-12:1e-12 must give the 1:2:1 split [0.25, 0.5, 0.25] (no epsilon floor on the priority sum)."""
        D = jnp.array([1.0, 1.0, 1.0])
        p_tiny = jnp.array([1e-12, 2e-12, 1e-12])
        S = jnp.float32(1.0)

        flows = _simulate_minimal_merge(_factory_minimal_merge(3), D, p_tiny, S, return_linkwise=True)
        expected = jnp.array([0.25, 0.50, 0.25])
        assert jnp.allclose(flows, expected, atol=1e-4), f"Expected {expected}, got {flows}"

    @pytest.mark.parametrize("scale", [1e-12, 1e-3, 0.1, 2.0, 10.0, 1e3])
    def test_simulation_scale_invariance(self, scale):
        """Simulation check: scaling merge priority by constant k should not change simulation results."""
        W_base = _factory_merge3()()
        params_base, config_base = world_to_jax(W_base)
        state_base = simulate(params_base, config_base)

        W_scaled = _factory_merge3(priorities=(1.0 * scale, 2.0 * scale, 1.0 * scale))()
        params_scaled, config_scaled = world_to_jax(W_scaled)
        state_scaled = simulate(params_scaled, config_scaled)

        ttt_base = float(total_travel_time(state_base, config_base))
        ttt_scaled = float(total_travel_time(state_scaled, config_scaled))
        assert equal_tolerance(ttt_scaled, ttt_base, rel_tol=1e-4, abs_tol=1e-3)

        for link_id in range(config_base.n_links):
            self._assert_all_equal_tolerance(
                jnp.array(state_scaled.cum_arrival[link_id]),
                jnp.array(state_base.cum_arrival[link_id]),
                rel_tol=1e-4, abs_tol=1e-3,
                err_msg=f"scale {scale} cum_arrival link {link_id} mismatch:"
            )
            self._assert_all_equal_tolerance(
                jnp.array(state_scaled.cum_departure[link_id]),
                jnp.array(state_base.cum_departure[link_id]),
                rel_tol=1e-4, abs_tol=1e-3,
                err_msg=f"scale {scale} cum_departure link {link_id} mismatch:"
            )


# ================================================================
# Gradient tests
# ================================================================

class TestGradient:
    """Verify jax.grad works and produces finite gradients."""

    def test_grad_demand(self):
        """Gradient of TTT w.r.t. demand rate."""
        W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("orig", 0, 0)
        W.addNode("dest", 1, 1)
        W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
        W.adddemand("orig", "dest", 0, 500, 0.5)

        params, config = world_to_jax(W)

        def loss(p):
            s = simulate(p, config)
            return total_travel_time(s, config)

        grad_fn = jax.grad(loss)
        grads = grad_fn(params)

        # demand_rate gradients should be finite
        assert jnp.all(jnp.isfinite(grads.demand_rate))
        # Positive demand should increase TTT
        assert jnp.sum(grads.demand_rate) > 0

    def test_grad_freeflow_speed(self):
        """Gradient of TTT w.r.t. free flow speed."""
        W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("orig", 0, 0)
        W.addNode("dest", 1, 1)
        W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
        W.adddemand("orig", "dest", 0, 500, 0.5)

        params, config = world_to_jax(W)

        def loss(p):
            s = simulate(p, config)
            return total_travel_time(s, config)

        grad_fn = jax.grad(loss)
        grads = grad_fn(params)

        # Speed gradient should be finite
        assert jnp.all(jnp.isfinite(grads.u))
        # Increasing speed should decrease TTT (negative gradient)
        assert grads.u[0] < 0

    def test_grad_merge_priority(self):
        """Gradient of TTT w.r.t. merge priority."""
        W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("orig1", 0, 0)
        W.addNode("orig2", 0, 2)
        W.addNode("merge", 1, 1)
        W.addNode("dest", 2, 1)
        W.addLink("link1", "orig1", "merge", length=1000, free_flow_speed=20,
                   jam_density=0.2, merge_priority=1)
        W.addLink("link2", "orig2", "merge", length=1000, free_flow_speed=20,
                   jam_density=0.2, merge_priority=2)
        W.addLink("link3", "merge", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
        W.adddemand("orig1", "dest", 0, 800, 0.5)
        W.adddemand("orig2", "dest", 0, 800, 0.5)

        params, config = world_to_jax(W)

        def loss(p):
            s = simulate(p, config)
            return total_travel_time(s, config)

        grad_fn = jax.grad(loss)
        grads = grad_fn(params)

        assert jnp.all(jnp.isfinite(grads.merge_priority))

    def test_jit_consistency(self):
        """jax.jit produces same results as non-jit."""
        W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("orig", 0, 0)
        W.addNode("dest", 1, 1)
        W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
        W.adddemand("orig", "dest", 0, 500, 0.5)

        params, config = world_to_jax(W)

        state_nojit = simulate(params, config)

        @jax.jit
        def simulate_jit(p):
            return simulate(p, config)

        state_jit = simulate_jit(params)

        assert jnp.allclose(state_nojit.cum_arrival, state_jit.cum_arrival, atol=1e-5)
        assert jnp.allclose(state_nojit.cum_departure, state_jit.cum_departure, atol=1e-5)


    @staticmethod
    def _prior_merge_2inlinks(D, p, S):
        """Prior implementation from e66a512~1 using differentiable_mid."""
        D1, D2 = D[0], D[1]
        p1, p2 = p[0], p[1]
        a1 = p1 / jnp.sum(p)
        a2 = p2 / jnp.sum(p)
        total_D = D1 + D2
        def mid(a, b, c):
            return a + b + c - jnp.minimum(a, jnp.minimum(b, c)) - jnp.maximum(a, jnp.maximum(b, c))
        q1_cong = jnp.maximum(mid(D1, S - D2, a1 * S), 0.0)
        q2_cong = jnp.maximum(mid(D2, S - D1, a2 * S), 0.0)
        q1 = jnp.where(total_D <= S, D1, q1_cong)
        q2 = jnp.where(total_D <= S, D2, q2_cong)
        return jnp.array([q1, q2])

    @pytest.mark.parametrize("D,p,S,exp_dD,exp_dp,exp_dS", [
        (jnp.array([0.8, 0.8]), jnp.array([1.0, 2.0]), jnp.float32(1.0), jnp.array([0.0, 0.0]), jnp.array([0.0, 0.0]), 1.0),
        (jnp.array([0.3, 0.4]), jnp.array([1.0, 1.0]), jnp.float32(1.0), jnp.array([1.0, 1.0]), jnp.array([0.0, 0.0]), 0.0),
        (jnp.array([0.2, 0.9]), jnp.array([1.0, 1.0]), jnp.float32(1.0), jnp.array([0.0, 0.0]), jnp.array([0.0, 0.0]), 1.0),
    ], ids=["smooth_congested", "uncongested", "one_under_capacity"])
    def test_grad_merge_2inlinks_vs_prior(self, D, p, S, exp_dD, exp_dp, exp_dS):
        """Compare gradients with prior 2-inlink implementation across key regimes."""
        prior_dQ_dD = jax.grad(lambda d: jnp.sum(self._prior_merge_2inlinks(d, p, S)))(D)
        prior_dQ_dp = jax.grad(lambda pr: jnp.sum(self._prior_merge_2inlinks(D, pr, S)))(p)
        prior_dQ_dS = jax.grad(lambda s: jnp.sum(self._prior_merge_2inlinks(D, p, s)))(S)

        curr_dQ_dD = jax.grad(lambda d: _simulate_minimal_merge(_factory_minimal_merge(2), d, p, S))(D)
        curr_dQ_dp = jax.grad(lambda pr: _simulate_minimal_merge(_factory_minimal_merge(2), D, pr, S))(p)
        curr_dQ_dS = jax.grad(lambda s: _simulate_minimal_merge(_factory_minimal_merge(2), D, p, s))(S)

        assert jnp.allclose(prior_dQ_dD, exp_dD, atol=1e-5)
        assert jnp.allclose(prior_dQ_dp, exp_dp, atol=1e-5)
        assert jnp.allclose(prior_dQ_dS, exp_dS, atol=1e-5)

        assert jnp.allclose(curr_dQ_dD, prior_dQ_dD, atol=1e-5)
        assert jnp.allclose(curr_dQ_dp, prior_dQ_dp, atol=1e-5)
        assert jnp.allclose(curr_dQ_dS, prior_dQ_dS, atol=1e-5)

    def test_grad_merge_2inlinks_boundary(self):
        """Under supply constraint at boundary D[0] == alpha[0]*S, true sensitivities must be:
        dQ/dD = [0, 0], dQ/dp = [0, 0], dQ/dS = 1.0.
        """
        D = jnp.array([0.5, 1.0])
        p = jnp.array([1.0, 1.0])
        S = jnp.float32(1.0)

        curr_dQ_dD = jax.grad(lambda d: _simulate_minimal_merge(_factory_minimal_merge(2), d, p, S))(D)
        curr_dQ_dp = jax.grad(lambda pr: _simulate_minimal_merge(_factory_minimal_merge(2), D, pr, S))(p)
        curr_dQ_dS = jax.grad(lambda s: _simulate_minimal_merge(_factory_minimal_merge(2), D, p, s))(S)

        assert jnp.allclose(curr_dQ_dD, jnp.array([0.0, 0.0]), atol=1e-4), f"Expected dQ/dD=[0, 0], got {curr_dQ_dD}"
        assert jnp.allclose(curr_dQ_dp, jnp.array([0.0, 0.0]), atol=1e-4), f"Expected dQ/dp=[0, 0], got {curr_dQ_dp}"
        assert jnp.isclose(float(curr_dQ_dS), 1.0, atol=1e-4), f"Expected dQ/dS=1.0, got {curr_dQ_dS}"

    @staticmethod
    def _eval_merge_grads(D, p, S):
        """Compute sensitivities of total flow Q and upstream sum Qin w.r.t D, S, p."""
        factory_3in = _factory_minimal_merge(3)
        dQ_dD = jax.grad(lambda d: _simulate_minimal_merge(factory_3in, d, p, S, return_linkwise=False))(D)
        dQ_dS = jax.grad(lambda s: _simulate_minimal_merge(factory_3in, D, p, s, return_linkwise=False))(S)
        dQ_dp = jax.grad(lambda pr: _simulate_minimal_merge(factory_3in, D, pr, S, return_linkwise=False))(p)
        dQin_dD = jax.grad(lambda d: jnp.sum(_simulate_minimal_merge(factory_3in, d, p, S, return_linkwise=True)))(D)
        dQin_dS = jax.grad(lambda s: jnp.sum(_simulate_minimal_merge(factory_3in, D, p, s, return_linkwise=True)))(S)
        return dQ_dD, dQ_dS, dQ_dp, dQin_dD, dQin_dS

    def test_grad_merge_3inlinks_freeflow_uncongested(self):
        """Free-flow regime (total_D < S_merge): demand fully discharges freely.

        Setting: D = [0.2, 0.3, 0.4] (sum=0.9), S = 1.2, p = [1, 1, 1].
        Sensitivities: dQ/dD = [1, 1, 1], dQ/dS = 0, dQ/dp = [0, 0, 0].
        Adjoint consistency between upstream outflow and downstream inflow must hold.
        """
        D = jnp.array([0.2, 0.3, 0.4])
        p = jnp.array([1.0, 1.0, 1.0])
        S = jnp.float32(1.2)

        q_in = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=True)
        Q = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=False)
        assert jnp.allclose(q_in, D, atol=1e-5)
        assert jnp.isclose(Q, 0.9, atol=1e-5)

        dQ_dD, dQ_dS, dQ_dp, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.allclose(dQ_dD, jnp.array([1.0, 1.0, 1.0]), atol=1e-4)
        assert jnp.isclose(float(dQ_dS), 0.0, atol=1e-4)
        assert jnp.allclose(dQ_dp, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.allclose(dQ_dD, dQin_dD, atol=1e-4)
        assert jnp.isclose(float(dQ_dS), float(dQin_dS), atol=1e-4)

    def test_grad_merge_3inlinks_congested_all_oversaturated(self):
        """Congested regime where all inlinks exceed priority capacity (forall i, D_i > alpha_i * S).

        Setting: D = [0.6, 0.6, 0.6], S = 1.0, p = [1, 2, 1] (alpha = [0.25, 0.50, 0.25]).
        No surplus supply exists. Each link discharges exactly alpha_i * S.
        Sensitivities: dQ/dD = [0, 0, 0], dQ/dS = 1.0, dQ/dp = [0, 0, 0].
        Individual link sensitivity: dq_in_i / dS = alpha_i.
        """
        D = jnp.array([0.6, 0.6, 0.6])
        p = jnp.array([1.0, 2.0, 1.0])
        S = jnp.float32(1.0)
        expected_alpha = jnp.array([0.25, 0.50, 0.25])

        q_in = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=True)
        Q = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=False)
        assert jnp.allclose(q_in, expected_alpha * S, atol=1e-5)
        assert jnp.isclose(Q, 1.0, atol=1e-5)

        dQ_dD, dQ_dS, dQ_dp, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.allclose(dQ_dD, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.isclose(float(dQ_dS), 1.0, atol=1e-4)
        assert jnp.allclose(dQ_dp, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.allclose(dQ_dD, dQin_dD, atol=1e-4)
        assert jnp.isclose(float(dQ_dS), float(dQin_dS), atol=1e-4)

        dqi_dS = jax.jacobian(lambda s: _simulate_minimal_merge(_factory_minimal_merge(3), D, p, s, return_linkwise=True))(S)
        assert jnp.allclose(dqi_dS, expected_alpha, atol=1e-4)

    def test_grad_merge_3inlinks_congested_partial_surplus_reallocated(self):
        """Congested regime with partial surplus reallocation (exists i, D_i < alpha_i * S).

        Setting: D = [0.1, 0.8, 0.8], S = 1.0, p = [1, 1, 1] (alpha = [1/3, 1/3, 1/3]).
        Link 0 has D_0 = 0.1 < alpha_0 * S = 1/3; surplus 7/30 is reallocated to link 1.
        Flows: [0.1, 17/30, 10/30], Q = 1.0.
        Sensitivities: dQ/dD = [0, 0, 0], dQ/dS = 1.0, dQ/dp = [0, 0, 0].
        """
        D = jnp.array([0.1, 0.8, 0.8])
        p = jnp.array([1.0, 1.0, 1.0])
        S = jnp.float32(1.0)

        q_in = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=True)
        Q = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=False)
        expected_q = jnp.array([0.1, 17.0 / 30.0, 10.0 / 30.0])
        assert jnp.allclose(q_in, expected_q, atol=1e-5)
        assert jnp.isclose(Q, 1.0, atol=1e-5)

        dQ_dD, dQ_dS, dQ_dp, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.allclose(dQ_dD, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.isclose(float(dQ_dS), 1.0, atol=1e-4)
        assert jnp.allclose(dQ_dp, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.allclose(dQ_dD, dQin_dD, atol=1e-4)
        assert jnp.isclose(float(dQ_dS), float(dQin_dS), atol=1e-4)

    def test_grad_merge_3inlinks_boundary_demand_equals_supply(self):
        """Critical boundary condition where total demand equals downstream supply (total_D == S_merge).

        Setting: D = [0.3, 0.3, 0.4] (sum=1.0), S = 1.0, p = [1, 1, 1].
        Tests upstream vs downstream adjoint consistency at the phase-transition boundary.
        """
        D = jnp.array([0.3, 0.3, 0.4])
        p = jnp.array([1.0, 1.0, 1.0])
        S = jnp.float32(1.0)

        dQ_dD, dQ_dS, _, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.allclose(dQ_dD, dQin_dD, atol=1e-4), \
            f"Boundary mismatch dQ/dD: down={dQ_dD}, up_sum={dQin_dD}"
        assert jnp.isclose(float(dQ_dS), float(dQin_dS), atol=1e-4), \
            f"Boundary mismatch dQ/dS: down={dQ_dS}, up_sum={dQin_dS}"

    def test_grad_merge_3inlinks_zero_supply_complete_blockage(self):
        """Complete blockage with zero supply (S_merge == 0, total_D > 0).

        Setting: D = [0.5, 0.5, 0.5], S = 0.0, p = [1, 2, 1] (alpha = [0.25, 0.50, 0.25]).
        Flow is 0, but sensitivities w.r.t. supply S must NOT vanish:
        dq_in_i / dS = alpha_i > 0, dQin/dS = 1.0, dQ/dS = 1.0.
        """
        D = jnp.array([0.5, 0.5, 0.5])
        p = jnp.array([1.0, 2.0, 1.0])
        S = jnp.float32(0.0)
        expected_alpha = jnp.array([0.25, 0.50, 0.25])

        q_in = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=True)
        Q = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=False)
        assert jnp.allclose(q_in, 0.0, atol=1e-5)
        assert jnp.isclose(Q, 0.0, atol=1e-5)

        dqi_dS = jax.jacobian(lambda s: _simulate_minimal_merge(_factory_minimal_merge(3), D, p, s, return_linkwise=True))(S)
        assert jnp.allclose(dqi_dS, expected_alpha, atol=1e-4), \
            f"Zero supply vanished/NaN upstream gradient! Expected {expected_alpha}, got {dqi_dS}"

        _, dQ_dS, _, _, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.isclose(float(dQin_dS), 1.0, atol=1e-4), \
            f"Zero supply upstream total dQin/dS vanished: got {dQin_dS}"
        assert jnp.isclose(float(dQ_dS), 1.0, atol=1e-4)
        assert jnp.isclose(float(dQ_dS), float(dQin_dS), atol=1e-4)

    def test_grad_merge_3inlinks_zero_demand_and_zero_supply(self):
        """Zero traffic state (total_D == 0, S == 0).

        Setting: D = [0, 0, 0], S = 0, p = [1, 1, 1].
        Must evaluate cleanly to 0 without NaNs or Infs, with all gradients finite.
        """
        D = jnp.array([0.0, 0.0, 0.0])
        p = jnp.array([1.0, 1.0, 1.0])
        S = jnp.float32(0.0)

        q_in = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=True)
        Q = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=False)
        assert jnp.allclose(q_in, 0.0, atol=1e-5)
        assert jnp.isclose(Q, 0.0, atol=1e-5)

        dQ_dD, dQ_dS, _, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.all(jnp.isfinite(dQ_dD))
        assert jnp.isfinite(dQ_dS)
        assert jnp.all(jnp.isfinite(dQin_dD))
        assert jnp.isfinite(dQin_dS)

    def test_grad_merge_3inlinks_base_allocation_tie_point(self):
        """Base allocation tie-point under congestion (D_0 == alpha_0 * S).

        Setting: D = [0.25, 0.75, 0.75], S = 1.0, p = [1, 1, 2] (alpha = [0.25, 0.25, 0.50]).
        Link 0 demand reaches its share exactly (D_0 == 0.25 == alpha_0 * S).
        The one-sided derivatives dq_in_0 / dD_0 are 0 (D_0 increased) and 1 (D_0 decreased).
        At the tie the derivative follows the inlink's own demand (tie convention of unsim_diff), so it is 1.0.
        """
        D = jnp.array([0.25, 0.75, 0.75])
        p = jnp.array([1.0, 1.0, 2.0])
        S = jnp.float32(1.0)

        dQ_dD, dQ_dS, _, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.allclose(dQ_dD, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.isclose(float(dQ_dS), 1.0, atol=1e-4)
        assert jnp.allclose(dQin_dD, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.isclose(float(dQin_dS), 1.0, atol=1e-4)
        assert jnp.allclose(dQ_dD, dQin_dD, atol=1e-4)

        dqi_dD = jax.jacobian(lambda d: _simulate_minimal_merge(_factory_minimal_merge(3), d, p, S, return_linkwise=True))(D)
        assert jnp.isclose(float(dqi_dD[0, 0]), 1.0, atol=1e-4), \
            f"Base allocation tie-point link 0 sensitivity distorted! Expected 1.0, got {dqi_dD[0, 0]}"

    def test_grad_merge_3inlinks_surplus_exhaustion_boundary(self):
        """Surplus exhaustion boundary where residual supply exactly depletes at a link.

        Setting: D = [0.1, 0.7, 0.8], S = 1.2, p = [1, 1, 1] (alpha_i * S = 0.4).
        Link 0 surplus = 0.3. Link 1 capacity cap_1 = 0.7 - 0.4 = 0.3 == rem_S.
        Link 1 consumes all remaining surplus; any further increase in D_1 cannot increase flow, while a decrease of D_1 decreases it.
        The one-sided derivatives dq_in_1 / dD_1 are 0 (D_1 increased) and 1 (D_1 decreased).
        At the tie the derivative follows the inlink's own surplus (tie convention of unsim_diff), so it is 1.0.
        """
        D = jnp.array([0.1, 0.7, 0.8])
        p = jnp.array([1.0, 1.0, 1.0])
        S = jnp.float32(1.2)

        q_in = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=True)
        Q = _simulate_minimal_merge(_factory_minimal_merge(3), D, p, S, return_linkwise=False)
        assert jnp.allclose(q_in, jnp.array([0.1, 0.7, 0.4]), atol=1e-5)
        assert jnp.isclose(Q, 1.2, atol=1e-5)

        dQ_dD, dQ_dS, _, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.allclose(dQ_dD, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.isclose(float(dQ_dS), 1.0, atol=1e-4)
        assert jnp.allclose(dQin_dD, jnp.array([0.0, 0.0, 0.0]), atol=1e-4)
        assert jnp.isclose(float(dQin_dS), 1.0, atol=1e-4)
        assert jnp.allclose(dQ_dD, dQin_dD, atol=1e-4)

        dqi_dD = jax.jacobian(lambda d: _simulate_minimal_merge(_factory_minimal_merge(3), d, p, S, return_linkwise=True))(D)
        assert jnp.isclose(float(dqi_dD[1, 1]), 1.0, atol=1e-4), \
            f"Surplus exhaustion link 1 sensitivity distorted! Expected 1.0, got {dqi_dD[1, 1]}"

    def test_grad_merge_3inlinks_priority_zero_degeneracy(self):
        """Priority degeneracy (alpha_0 == 0 and sum(p) == 0).

        Setting: Case A: p = [0, 1, 1]; Case B: p = [0, 0, 0].
        Verifies safe evaluation without zero division or NaN gradients.
        """
        D = jnp.array([0.5, 0.5, 0.5])
        S = jnp.float32(1.0)

        # Case A: One link has priority 0
        p_zero1 = jnp.array([0.0, 1.0, 1.0])
        q_in = _simulate_minimal_merge(_factory_minimal_merge(3), D, p_zero1, S, return_linkwise=True)
        assert jnp.isclose(float(q_in[0]), 0.0, atol=1e-5)
        assert jnp.all(jnp.isfinite(q_in))

        dQ_dD = jax.grad(lambda d: _simulate_minimal_merge(_factory_minimal_merge(3), d, p_zero1, S, return_linkwise=False))(D)
        assert jnp.all(jnp.isfinite(dQ_dD))

        # Case B: All links have priority 0
        p_allzero = jnp.array([0.0, 0.0, 0.0])
        q_in_allzero = _simulate_minimal_merge(_factory_minimal_merge(3), D, p_allzero, S, return_linkwise=True)
        assert jnp.all(jnp.isfinite(q_in_allzero))

    def test_grad_merge_3inlinks_freeflow_hidden_congested_branch(self):
        """Hidden congested branch evaluation under free flow (total_D < S_merge).

        JAX jnp.where evaluates both branches eagerly. Under free-flow (D = [0.2, 0.2, 0.2], S = 1.0),
        q_cong is evaluated behind the scenes. Ensure no NaN or gradient leaks occur.
        """
        D = jnp.array([0.2, 0.2, 0.2])
        p = jnp.array([1.0, 1.0, 1.0])
        S = jnp.float32(1.0)

        dQ_dD, dQ_dS, _, dQin_dD, dQin_dS = self._eval_merge_grads(D, p, S)
        assert jnp.all(jnp.isfinite(dQ_dD))
        assert jnp.isfinite(dQ_dS)
        assert jnp.all(jnp.isfinite(dQin_dD))
        assert jnp.isfinite(dQin_dS)

        assert jnp.allclose(dQ_dD, jnp.array([1.0, 1.0, 1.0]), atol=1e-4)
        assert jnp.isclose(float(dQ_dS), 0.0, atol=1e-4)


# ================================================================
# INM (general node) tests
# ================================================================

class TestINM:
    """Verify JAX INM matches Python INM and supports gradients."""

    def _build_flotterod(self, sw_capacity=1400/3600):
        """Build the Floetteroed & Rohde (2011) Section 2.4 test network.

        Downstream supplies R_N = R_S = 1400 veh/h, R_W = ``sw_capacity``
        (1400 veh/h in Table 1, 400 veh/h in Table 2).
        """
        W = World(name="", deltat=5, tmax=3000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("O_S", 0, 0)
        W.addNode("O_E", 2, 0)
        W.addNode("O_N", 1, 2)
        W.addNode("intersection", 1, 1,
                  turning_fractions={
                      "P_S": {"S_N": 0.5, "S_W": 0.5},
                      "P_E": {"S_W": 1.0},
                      "P_N": {"S_W": 0.5, "S_S": 0.5},
                  })
        W.addNode("D_N", 1, 3)
        W.addNode("D_W", -1, 1)
        W.addNode("D_S", 1, -1)
        W.addLink("P_S", "O_S", "intersection", length=1000,
                  free_flow_speed=20, backward_wave_speed=5, jam_density=0.2, merge_priority=1.0)
        W.addLink("P_E", "O_E", "intersection", length=1000,
                  free_flow_speed=20, backward_wave_speed=5, jam_density=0.2, merge_priority=0.1)
        W.addLink("P_N", "O_N", "intersection", length=1000,
                  free_flow_speed=20, backward_wave_speed=5, jam_density=0.2, merge_priority=10.0)
        W.addLink("S_N", "intersection", "D_N", length=1000,
                  free_flow_speed=20, backward_wave_speed=5, capacity=1400/3600)
        W.addLink("S_W", "intersection", "D_W", length=1000,
                  free_flow_speed=20, backward_wave_speed=5, capacity=sw_capacity)
        W.addLink("S_S", "intersection", "D_S", length=1000,
                  free_flow_speed=20, backward_wave_speed=5, capacity=1400/3600)
        W.adddemand("O_S", "D_N", 0, 2000, 600/3600)
        W.adddemand("O_E", "D_W", 0, 2000, 100/3600)
        W.adddemand("O_N", "D_S", 0, 2000, 600/3600)
        return W

    @staticmethod
    def _jax_avg_rate(state, W, name, t1, t2):
        """Average flow rate (veh/s) of link ``name`` over [t1, t2] s from the JAX state.

        Outflow (cum_departure) for the upstream links P_*, inflow (cum_arrival) for the downstream links S_*.
        """
        i = [l.name for l in W.LINKS].index(name)
        cum = state.cum_departure[i] if name.startswith("P") else state.cum_arrival[i]
        i1, i2 = int(t1 / W.DELTAT), int(t2 / W.DELTAT)
        return float(cum[i2] - cum[i1]) / ((i2 - i1) * W.DELTAT)

    def test_inm_uncongested(self):
        """JAX INM reproduces Floetteroed Table 1 (uncongested) and matches Python."""
        W = self._build_flotterod()
        W.exec_simulation()
        W.analyzer.basic_analysis()

        params, config = world_to_jax(W)
        state = simulate(params, config)

        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig)
        # Paper Table 1: q_S = 600, q_E = 100, q_N = 600, q_N^out = 300, q_W^out = 700, q_S^out = 300 veh/h
        expected = {"P_S": 600, "P_E": 100, "P_N": 600, "S_N": 300, "S_W": 700, "S_S": 300}
        for name, veh_per_h in expected.items():
            assert equal_tolerance(self._jax_avg_rate(state, W, name, 200, 1500), veh_per_h/3600)

    def test_inm_congested(self):
        """JAX INM reproduces Floetteroed Table 2 (congested, R_W = 400 veh/h) and matches Python."""
        W = self._build_flotterod(sw_capacity=400/3600)
        W.exec_simulation()
        W.analyzer.basic_analysis()

        params, config = world_to_jax(W)
        state = simulate(params, config)

        ttt_orig = W.analyzer.total_travel_time
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_orig)
        # Paper Table 2: q_S = 166.67, q_E = 16.67, q_N = 600, q_N^out = 83.34, q_W^out = 400, q_S^out = 300 veh/h
        assert equal_tolerance(self._jax_avg_rate(state, W, "P_S", 500, 2000), 166.67/3600, rel_tol=0.15)
        expected = {"P_E": 16.67, "P_N": 600, "S_N": 83.34, "S_W": 400, "S_S": 300}
        for name, veh_per_h in expected.items():
            assert equal_tolerance(self._jax_avg_rate(state, W, name, 500, 2000), veh_per_h/3600)

    def test_inm_grad_turning_fractions(self):
        """Gradient of TTT w.r.t. turning fractions is finite."""
        W = self._build_flotterod()
        params, config = world_to_jax(W)

        def loss(p):
            s = simulate(p, config)
            return total_travel_time(s, config)

        grads = jax.grad(loss)(params)
        assert jnp.all(jnp.isfinite(grads.turning_fractions))


# ================================================================
# DUO tests
# ================================================================

class TestDUO:
    """Verify JAX DUO matches Python DUO and supports gradients."""

    def _build_kuwahara(self):
        """Build Kuwahara & Akamatsu (2001) Fig.5 scenario."""
        W = World(tmax=5*3600, print_mode=0, route_choice="duo", duo_travel_time="instant")
        W.addNode("1", -2, 0); W.addNode("2", 0, -1); W.addNode("3", 2, -1)
        W.addNode("4", -1, 1); W.addNode("5", 0.5, 1); W.addNode("6", 1.5, 1)
        link_data = [
            ("1","4",2,0.05,0.1,450,6000), ("4","5",16,0.2,0.8,375,6000),
            ("5","6",8,0.1,0.4,250,4000), ("6","3",2,0.05,0.1,225,3000),
            ("1","2",16,0.4,0.8,450,6000), ("2","3",12,0.3,0.6,450,6000),
            ("5","2",2,0.05,0.1,450,6000)]
        for s, e, L, lw, lwp, km, fm in link_data:
            W.addLink(f"{s}_{e}", s, e, length=L*1000,
                      free_flow_speed=(L/lw)*1000/3600, backward_wave_speed=(L/lwp)*1000/3600,
                      capacity=fm/3600)
        W.adddemand("1", "2", 0, 3600, 1000/3600)
        W.adddemand("1", "2", 3600, 10800, 2000/3600)
        W.adddemand("1", "3", 0, 3600, 2000/3600)
        W.adddemand("1", "3", 3600, 10800, 4000/3600)
        return W

    def test_duo_jax_runs(self):
        """JAX DUO simulation runs without error."""
        from unsim.unsim_diff import world_to_jax, simulate_duo, total_travel_time
        W = self._build_kuwahara()
        W.exec_simulation()  # Python DUO
        params, config = world_to_jax(W)
        state = simulate_duo(params, config)
        ttt = total_travel_time(state, config)
        assert jnp.isfinite(ttt)
        assert float(ttt) > 0

    def test_duo_jax_matches_python(self):
        """JAX DUO TTT matches Python DUO TTT."""
        from unsim.unsim_diff import world_to_jax, simulate_duo, total_travel_time
        W = self._build_kuwahara()
        W.exec_simulation()
        W.analyzer.basic_analysis()
        ttt_py = W.analyzer.total_travel_time

        params, config = world_to_jax(W)
        state = simulate_duo(params, config)
        ttt_jax = float(total_travel_time(state, config))
        assert equal_tolerance(ttt_jax, ttt_py, rel_tol=0.3), \
            f"JAX TTT={ttt_jax:.0f} vs Python TTT={ttt_py:.0f}"

    def test_duo_grad_od_demand(self):
        """Gradient of TTT w.r.t. OD demand is finite."""
        from unsim.unsim_diff import world_to_jax, simulate_duo, total_travel_time
        W = self._build_kuwahara()
        params, config = world_to_jax(W)

        def loss(p):
            s = simulate_duo(p, config)
            return total_travel_time(s, config)

        grads = jax.grad(loss)(params)
        assert jnp.all(jnp.isfinite(grads.od_demand_rate))


# ================================================================
# Virtual vehicle travel time tests
# ================================================================

class TestTravelTime:
    """Verify differentiable travel_time matches Analyzer.travel_time."""

    def test_1link_freeflow(self):
        """Single link, free flow: travel time = d/u."""
        def factory():
            W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig", 0, 0)
            W.addNode("dest", 1, 1)
            W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig", "dest", 0, 500, 0.5)
            return W

        W, params, config, state = run_both(factory)
        link_id = 0
        t_dep = 100.0

        tt_jax = float(travel_time([link_id], t_dep, state, params, config))
        tt_py = W.analyzer.travel_time("orig", "dest", t_dep, path=["link"])

        assert abs(tt_jax - 1000/20) < 1.0, f"Free flow: expected 50, got {tt_jax}"
        assert abs(tt_jax - tt_py) < 1.0, f"Mismatch: jax={tt_jax}, py={tt_py}"

    def test_2link_freeflow(self):
        """Two links, free flow: travel time = d1/u1 + d2/u2."""
        def factory():
            W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig", 0, 0)
            W.addNode("mid", 1, 1)
            W.addNode("dest", 2, 2)
            W.addLink("link1", "orig", "mid", length=1000, free_flow_speed=20, jam_density=0.2)
            W.addLink("link2", "mid", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
            W.adddemand("orig", "dest", 0, 500, 0.3)
            return W

        W, params, config, state = run_both(factory)
        tt_jax = float(travel_time([0, 1], 100.0, state, params, config))
        tt_py = W.analyzer.travel_time("orig", "dest", 100.0, path=["link1", "link2"])

        expected = 1000/20 + 1000/20  # 100s
        assert abs(tt_jax - expected) < 2.0, f"Free flow 2-link: expected {expected}, got {tt_jax}"
        assert abs(tt_jax - tt_py) < 2.0, f"Mismatch: jax={tt_jax}, py={tt_py}"

    def test_bottleneck_congestion(self):
        """Bottleneck causes travel time > free flow."""
        def factory():
            W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig", 0, 0)
            W.addNode("mid", 1, 1)
            W.addNode("dest", 2, 2)
            W.addLink("link1", "orig", "mid", length=1000, free_flow_speed=20, jam_density=0.2)
            W.addLink("link2", "mid", "dest", length=1000, free_flow_speed=10, jam_density=0.2)
            W.adddemand("orig", "dest", 0, 1000, 0.8)
            return W

        W, params, config, state = run_both(factory)

        # Late departure should experience congestion
        tt_jax = float(travel_time([0, 1], 500.0, state, params, config))
        tt_py = W.analyzer.travel_time("orig", "dest", 500.0, path=["link1", "link2"])

        free_flow_tt = 1000/20 + 1000/10  # 150s
        assert tt_jax > free_flow_tt, f"Should exceed free flow: {tt_jax} <= {free_flow_tt}"
        assert abs(tt_jax - tt_py) / max(tt_py, 1.0) < 0.05, \
            f"Mismatch: jax={tt_jax:.1f}, py={tt_py:.1f}"

    def test_grad_travel_time_demand(self):
        """AD gradient of travel_time w.r.t. demand matches Newell theory.

        Scenario: 2-link bottleneck, demand = q1* = 0.8 veh/s.
          q1* = u1*w1*kappa/(u1+w1) = 20*5*0.2/25 = 0.8
          q2* = u2*w2*kappa/(u2+w2) = 10*5*0.2/15 = 2/3

        Theory: demand = q1* places the origin node exactly at the
        min(demand, supply) boundary. The supply branch is selected,
        so d(origin_flow)/d(demand_rate) = 0. Consequently the entire
        gradient d(travel_time)/d(demand_rate) = 0.
        """
        W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("orig", 0, 0)
        W.addNode("mid", 1, 1)
        W.addNode("dest", 2, 2)
        W.addLink("link1", "orig", "mid", length=1000, free_flow_speed=20, jam_density=0.2)
        W.addLink("link2", "mid", "dest", length=1000, free_flow_speed=10, jam_density=0.2)
        W.adddemand("orig", "dest", 0, 1000, 0.8)

        params, config = world_to_jax(W)
        path = [0, 1]

        def loss(p):
            s = simulate(p, config)
            return travel_time(path, 500.0, s, p, config)

        grads = jax.grad(loss)(params)

        assert jnp.all(jnp.isfinite(grads.demand_rate))
        # Theory: gradient = 0 (demand = q1*, supply branch selected at origin)
        assert jnp.allclose(grads.demand_rate, 0.0, atol=1e-6), \
            f"Expected 0, got sum={float(jnp.sum(grads.demand_rate))}"

    def test_grad_invert_interp_1d(self):
        """Unit test: invert_interp_1d gradient matches theory.

        array = [0, 2.5, 5, 7.5, 10], value = 3.75
        result = 1.5 (between indices 1 and 2)
        slope = 2.5
        Theory: d(result)/d(value) = 1/slope = 0.4
                d(result)/d(array[1]) = -(1-0.5)/2.5 = -0.2
                d(result)/d(array[2]) = -0.5/2.5 = -0.2
        """
        arr = jnp.array([0.0, 2.5, 5.0, 7.5, 10.0])
        val = jnp.float32(3.75)

        # Forward check
        result = float(invert_interp_1d(arr, val))
        assert abs(result - 1.5) < 1e-10, f"Forward: {result} != 1.5"

        # Gradient w.r.t. value
        grad_val = float(jax.grad(lambda v: invert_interp_1d(arr, v))(val))
        assert abs(grad_val - 0.4) < 0.01, \
            f"d/d(value): AD={grad_val:.4f}, theory=0.4"

        # Gradient w.r.t. array
        grad_arr = jax.grad(lambda a: invert_interp_1d(a, val))(arr)
        assert abs(float(grad_arr[1]) - (-0.2)) < 0.01, \
            f"d/d(arr[1]): AD={float(grad_arr[1]):.4f}, theory=-0.2"
        assert abs(float(grad_arr[2]) - (-0.2)) < 0.01, \
            f"d/d(arr[2]): AD={float(grad_arr[2]):.4f}, theory=-0.2"

    def test_grad_link_exit_time_direct(self):
        """link_exit_time gradient with frozen state (no simulate gradient).

        1 link free flow, t_enter=10. t_freeflow = t_queue = 60 (tie).
        At the tie the derivative follows the free-flow branch (tie convention of unsim_diff, see "Derivatives at ties").
        With frozen state: d(t_queue)/d(u) = 0 (stop_gradient), so the one-sided derivatives are -d/u^2 (u decreased) and 0 (u increased).

        Theory: d(t_freeflow)/d(u) = -d/u^2 = -2.5
        """
        W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("orig", 0, 0)
        W.addNode("dest", 1, 1)
        W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
        W.adddemand("orig", "dest", 0, 500, 0.5)

        params, config = world_to_jax(W)

        state = simulate(params, config)
        frozen_ca = jax.lax.stop_gradient(state.cum_arrival)
        frozen_cd = jax.lax.stop_gradient(state.cum_departure)
        frozen_state = state._replace(cum_arrival=frozen_ca, cum_departure=frozen_cd)

        def loss_direct(p):
            return link_exit_time(0, 10.0, frozen_state, p, config) - 10.0

        grads = jax.grad(loss_direct)(params)
        ad_grad = float(grads.u[0])
        expected = -1000.0 / 20.0 ** 2  # -2.5
        assert abs(ad_grad - expected) < 0.1, \
            f"AD={ad_grad:.4f}, theory={expected:.4f}"

    def test_grad_travel_time_speed(self):
        """Full pipeline: simulate + travel_time, gradient w.r.t. speed.

        1 link free flow, t_enter=10. t_freeflow = t_queue = 60 (tie).
        jnp.maximum at tie gives 50/50 gradient split.
        In simulate, jnp.maximum(D, 0) at D=0 (step k=9) also gives
        50/50, halving d(cum_departure)/d(u).  But the straight-through
        clip in invert_interp_1d prevents further halving of d(t_queue).

        AD gradient verified against central finite differences.
        """
        W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
        W.addNode("orig", 0, 0)
        W.addNode("dest", 1, 1)
        W.addLink("link", "orig", "dest", length=1000, free_flow_speed=20, jam_density=0.2)
        W.adddemand("orig", "dest", 0, 500, 0.5)

        params, config = world_to_jax(W)

        def loss_full(p):
            s = simulate(p, config)
            return travel_time([0], 10.0, s, p, config)

        grads = jax.grad(loss_full)(params)
        ad_grad = float(grads.u[0])

        # Finite-difference reference
        eps = 1e-4
        u0 = float(params.u[0])
        pp = params._replace(u=params.u.at[0].set(u0 + eps))
        pm = params._replace(u=params.u.at[0].set(u0 - eps))
        fd_grad = (float(loss_full(pp)) - float(loss_full(pm))) / (2 * eps)

        assert abs(ad_grad - fd_grad) / max(abs(fd_grad), 1.0) < 0.15, \
            f"AD={ad_grad:.4f}, FD={fd_grad:.4f}"


# ================================================================
# AD vs Finite-Difference regression tests
# ================================================================

_REG_REL_TOL = 0.20
_REG_ABS_TOL = 0.1
_FD_DELTA = 1e-3


def _check_reg(actual, expected, label=""):
    """Assert actual matches expected within rel_tol=20% or abs_tol=0.1."""
    diff = abs(actual - expected)
    if abs(expected) > _REG_ABS_TOL:
        ok = diff / abs(expected) < _REG_REL_TOL or diff < _REG_ABS_TOL
    else:
        ok = diff < _REG_ABS_TOL
    assert ok, (
        f"{label}: actual={actual:.6f}, expected={expected:.6f}, "
        f"diff={diff:.6f}")


def _build_merge_regression():
    W = World(name="", deltat=5, tmax=2000, print_mode=0, route_choice="fix", duo_travel_time="instant")
    W.addNode("orig1", 0, 0); W.addNode("orig2", 0, 2)
    W.addNode("merge", 1, 1); W.addNode("dest", 2, 1)
    W.addLink("link1", "orig1", "merge", length=1000,
              free_flow_speed=20, jam_density=0.2, merge_priority=1)
    W.addLink("link2", "orig2", "merge", length=1000,
              free_flow_speed=20, jam_density=0.2, merge_priority=1)
    W.addLink("link3", "merge", "dest", length=1000,
              free_flow_speed=20, jam_density=0.2)
    W.adddemand("orig1", "dest", 0, 1000, 0.45)
    W.adddemand("orig2", "dest", 400, 1000, 0.6)
    return W


def _build_merge_np(u=(20.0, 20.0, 20.0), mp1=1.0, extra=(0.0, 0.0), q=(0.45, 0.6), **world_kw):
    """Python World of the merge regression scenario with perturbable parameters.

    q* = 0.8 and kappa = 0.2 are fixed when u changes (w derived), as in the JAX parameterization.

    Parameters
    ----------
    u : tuple of float
        Free-flow speeds of link1, link2, link3.
    mp1 : float
        Merge priority of link1.
    extra : tuple of float
        Additional demand rate of orig1 and orig2 over the whole horizon (the all-timestep direction).
    q : tuple of float
        Demand rates of orig1 (t in [0, 1000)) and orig2 (t in [400, 1000)).
    **world_kw
        Further World arguments (e.g. route_choice, node_fifo).

    Returns
    -------
    World
    """
    q_star, kappa = 0.8, 0.2
    world_kw = {"route_choice": "fix", "duo_travel_time": "instant", **world_kw}
    W = World(name="", deltat=5, tmax=2000, print_mode=0, **world_kw)
    W.addNode("orig1", 0, 0); W.addNode("orig2", 0, 2)
    W.addNode("merge", 1, 1); W.addNode("dest", 2, 1)
    for (name, a, b, mp), ui in zip((("link1", "orig1", "merge", mp1), ("link2", "orig2", "merge", 1.0),
                                     ("link3", "merge", "dest", 1.0)), u):
        W.addLink(name, a, b, length=1000, free_flow_speed=ui, backward_wave_speed=q_star / (kappa - q_star / ui),
                  capacity=q_star, merge_priority=mp)
    W.adddemand("orig1", "dest", 0, 1000, q[0])
    W.adddemand("orig2", "dest", 400, 1000, q[1])
    for i, e in enumerate(extra):
        if e != 0.0:
            W.adddemand(f"orig{i + 1}", "dest", 0, 2000, e)
    return W


def _merge_np_objectives(W):
    """[TTT, TTT of link1..3, TT(orig1 -> dest, t=100), TT(orig2 -> dest, t=500)] of the float64 Python model.

    Travel times use the conventions of link_exit_time (linear interpolation, searchsorted side='right').
    """
    W.exec_simulation()
    dt, tsize = W.DELTAT, W.TSIZE
    ca = [np.asarray(l.cum_arrival, dtype=np.float64) for l in W.LINKS]
    cd = [np.asarray(l.cum_departure, dtype=np.float64) for l in W.LINKS]
    link_ttt = [float(np.sum(ca[i][:tsize] - cd[i][:tsize])) * dt for i in range(3)]
    ttt = sum(link_ttt) + sum(float(np.sum(np.asarray(n.demand_queue_history[:tsize], dtype=np.float64)))
                              for n in W.NODES) * dt

    def interp(a, fi):
        fi = min(max(fi, 0.0), len(a) - 1.0)
        i = min(int(np.floor(fi)), len(a) - 2)
        return a[i] * (1.0 - (fi - i)) + a[i + 1] * (fi - i)

    def invert(a, v):
        idx = min(max(int(np.searchsorted(a, v, side="right")), 1), len(a) - 1)
        frac = min(max((v - a[idx - 1]) / max(a[idx] - a[idx - 1], 1e-10), 0.0), 1.0)
        return min(max(idx - 1 + frac, 0.0), len(a) - 1.0)

    def path_tt(path, t0):
        t = t0
        for i in path:
            t = max(t + W.LINKS[i].length / W.LINKS[i].u, invert(cd[i], interp(ca[i], t / dt)) * dt)
        return t - t0

    return np.array([ttt] + link_ttt + [path_tt((0, 2), 100.0), path_tt((1, 2), 500.0)])


_ONE_SIDED_EPS = 1e-6
_ONE_SIDED_CACHE = {}


def _merge_one_sided(name):
    """Forward and backward float64 differences of _merge_np_objectives for one parameter direction."""
    if name not in _ONE_SIDED_CACHE:
        e = _ONE_SIDED_EPS
        if name.startswith("demand"):
            k = int(name[-1]) - 1
            kw = lambda s: dict(extra=tuple(s * e if i == k else 0.0 for i in range(2)))
        elif name.startswith("q"):
            k = int(name[-1]) - 1
            kw = lambda s: dict(q=tuple(q0 + (s * e if i == k else 0.0) for i, q0 in enumerate((0.45, 0.6))))
        elif name.startswith("u"):
            k = int(name[-1]) - 1
            kw = lambda s: dict(u=tuple(20.0 + (s * e if i == k else 0.0) for i in range(3)))
        else:
            kw = lambda s: dict(mp1=1.0 + s * e)
        f0 = _merge_np_objectives(_build_merge_np())
        fp = _merge_np_objectives(_build_merge_np(**kw(1.0)))
        fm = _merge_np_objectives(_build_merge_np(**kw(-1.0)))
        _ONE_SIDED_CACHE[name] = ((fp - f0) / e, (f0 - fm) / e)
    return _ONE_SIDED_CACHE[name]


def _check_one_sided(actual, d_plus, d_minus, label=""):
    """Assert that actual lies between the one-sided derivatives (tolerance 1e-4 relative + 1e-2)."""
    lo, hi = min(d_plus, d_minus), max(d_plus, d_minus)
    tol = 1e-4 * max(abs(d_plus), abs(d_minus)) + 1e-2
    assert lo - tol <= actual <= hi + tol, (
        f"{label}: AD={actual:.6f} outside [{lo:.6f}, {hi:.6f}] (D+={d_plus:.6f}, D-={d_minus:.6f})")


class TestMergeAD:
    """AD of the merge scenario lies between the one-sided derivatives of the float64 Python model.

    The scenario has exact ties (integer free-flow steps, equal merge priorities, queues that clear at step boundaries), where several quantities are not differentiable.
    The reference is the interval between the forward and backward differences (eps = 1e-6) of the float64 Python simulator.
    """

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request):
        W = _build_merge_regression()
        params, config = world_to_jax(W)
        request.cls.params = params
        request.cls.config = config
        request.cls.mp1_base = params.merge_priority[0]

    def test_ad_demand_orig1(self):
        p, c = self.params, self.config
        grad = jax.grad(lambda dr: total_travel_time(
            simulate(p._replace(demand_rate=dr), c), c))(p.demand_rate)
        dp, dm = _merge_one_sided("demand1")
        _check_one_sided(float(jnp.sum(grad[0])), dp[0], dm[0], "demand_orig1")

    def test_ad_demand_orig2(self):
        p, c = self.params, self.config
        grad = jax.grad(lambda dr: total_travel_time(
            simulate(p._replace(demand_rate=dr), c), c))(p.demand_rate)
        dp, dm = _merge_one_sided("demand2")
        _check_one_sided(float(jnp.sum(grad[1])), dp[0], dm[0], "demand_orig2")

    @pytest.mark.parametrize("k", [0, 1, 2])
    def test_ad_speed(self, k):
        p, c = self.params, self.config
        grad = jax.grad(lambda u: total_travel_time(
            simulate(p._replace(u=u), c), c))(p.u)
        dp, dm = _merge_one_sided(f"u{k + 1}")
        _check_one_sided(float(grad[k]), dp[0], dm[0], f"speed_link{k + 1}")

    @pytest.mark.parametrize("k", [0, 1, 2])
    def test_ad_linkTTT(self, k):
        p, c, mp1 = self.params, self.config, self.mp1_base
        def fn(m):
            s = simulate(p._replace(
                merge_priority=p.merge_priority.at[0].set(m)), c)
            n = s.cum_arrival[:, :c.tsize] - s.cum_departure[:, :c.tsize]
            return jnp.sum(n, axis=1) * c.deltat
        dp, dm = _merge_one_sided("mp1")
        _check_one_sided(float(jax.jacfwd(fn)(mp1)[k]), dp[1 + k], dm[1 + k], f"linkTTT_link{k + 1}")

    def test_ad_ttt_merge_priority_invariant(self):
        """TTT does not depend on the merge priority here (the merge discharges at capacity either way)."""
        p, c, mp1 = self.params, self.config, self.mp1_base
        def fn(m):
            return total_travel_time(simulate(p._replace(merge_priority=p.merge_priority.at[0].set(m)), c), c)
        dp, dm = _merge_one_sided("mp1")
        assert abs(dp[0]) < 1e-2 and abs(dm[0]) < 1e-2
        _check_one_sided(float(jax.grad(fn)(mp1)), dp[0], dm[0], "ttt_mp1")

    def test_ad_odTT_orig1_t100(self):
        p, c, mp1 = self.params, self.config, self.mp1_base
        def fn(m):
            pp = p._replace(merge_priority=p.merge_priority.at[0].set(m))
            return travel_time_auto(0, 3, 100.0, simulate(pp, c), pp, c)
        dp, dm = _merge_one_sided("mp1")
        _check_one_sided(float(jax.grad(fn)(mp1)), dp[4], dm[4], "odTT_orig1_t100")

    def test_ad_odTT_orig2_t500(self):
        p, c, mp1 = self.params, self.config, self.mp1_base
        def fn(m):
            pp = p._replace(merge_priority=p.merge_priority.at[0].set(m))
            return travel_time_auto(1, 3, 500.0, simulate(pp, c), pp, c)
        dp, dm = _merge_one_sided("mp1")
        _check_one_sided(float(jax.grad(fn)(mp1)), dp[5], dm[5], "odTT_orig2_t500")


class TestMergeFD:
    """Finite-difference gradient regression for merge scenario."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request):
        W = _build_merge_regression()
        params, config = world_to_jax(W)
        request.cls.params = params
        request.cls.config = config
        request.cls.mp1_base = float(params.merge_priority[0])

    def _fd(self, fn):
        return (fn(_FD_DELTA) - fn(-_FD_DELTA)) / (2 * _FD_DELTA)

    def test_fd_demand_orig1(self):
        p, c = self.params, self.config
        def fn(d):
            return float(total_travel_time(
                simulate(p._replace(demand_rate=p.demand_rate.at[0,:].add(d)), c), c))
        _check_reg(self._fd(fn), 448125.00, "fd_demand_orig1")

    def test_fd_speed_link1(self):
        p, c = self.params, self.config
        def fn(d):
            return float(total_travel_time(
                simulate(p._replace(u=p.u.at[0].add(d)), c), c))
        _check_reg(self._fd(fn), -1351.56, "fd_speed_link1")

    def test_fd_odTT_orig2_t500(self):
        p, c, mp1 = self.params, self.config, self.mp1_base
        def fn(d):
            pp = p._replace(merge_priority=p.merge_priority.at[0].set(mp1+d))
            return float(travel_time_auto(1, 3, 500.0, simulate(pp, c), pp, c))
        _check_reg(self._fd(fn), 75.04, "fd_odTT_orig2_t500")


class TestTieConvention:
    """Derivatives at ties follow one convention (see "Derivatives at ties" in unsim_diff)."""

    def test_tie_helpers(self):
        """Values equal min/max exactly; at a tie (also within the relative tolerance) the derivative is that of the first operand."""
        from unsim.unsim_diff import _tie_min, _tie_max, _nonneg
        cases = [(0.3, 0.5), (0.5, 0.3), (0.4, 0.4), (0.4, float(np.float32(0.4) * np.float32(1 - 1e-6)))]
        for x, y in cases:
            x32, y32 = jnp.float32(x), jnp.float32(y)
            assert float(_tie_min(x32, y32)) == float(jnp.minimum(x32, y32))
            assert float(_tie_max(x32, y32)) == float(jnp.maximum(x32, y32))
        g_min = lambda x, y: jax.grad(lambda a, b: _tie_min(a, b), argnums=(0, 1))(jnp.float32(x), jnp.float32(y))
        g_max = lambda x, y: jax.grad(lambda a, b: _tie_max(a, b), argnums=(0, 1))(jnp.float32(x), jnp.float32(y))
        assert [float(v) for v in g_min(0.3, 0.5)] == [1.0, 0.0]
        assert [float(v) for v in g_min(0.5, 0.3)] == [0.0, 1.0]
        assert [float(v) for v in g_min(0.4, 0.4)] == [1.0, 0.0]
        assert [float(v) for v in g_min(0.4, cases[3][1])] == [1.0, 0.0]
        assert [float(v) for v in g_max(0.4, 0.4)] == [1.0, 0.0]
        assert [float(v) for v in g_max(0.3, 0.5)] == [0.0, 1.0]
        for x in (0.0, -1e-9, 2.0):
            assert float(_nonneg(jnp.float32(x))) == max(float(np.float32(x)), 0.0)
            assert float(jax.grad(_nonneg)(jnp.float32(x))) == 1.0

    @pytest.mark.parametrize("node_fifo", ["strict", "coarse"])
    @pytest.mark.parametrize("param", ["q2", "mp1"])
    def test_duo_merge_one_sided(self, node_fifo, param):
        """DUO AD of TTT and link TTT lies between the one-sided derivatives of the float64 model.

        The ties of this scenario include the end of orig2's vertical queue and FIFO lookups at grid values.
        """
        params, config = world_to_jax(_build_merge_np(route_choice="duo", node_fifo=node_fifo))

        def f(x):
            if param == "q2":  # orig2 -> dest, t in [400, 1000)
                p = params._replace(od_demand_rate=params.od_demand_rate.at[1, 0, 80:200].add(x),
                                    demand_rate=params.demand_rate.at[1, 80:200].add(x))
            else:
                p = params._replace(merge_priority=params.merge_priority.at[0].add(x))
            s = simulate_duo(p, config)
            n = s.cum_arrival[:, :config.tsize] - s.cum_departure[:, :config.tsize]
            return jnp.concatenate([total_travel_time(s, config)[None], jnp.sum(n, axis=1) * config.deltat])

        ad = np.asarray(jax.jacrev(f)(jnp.float32(0.0)))
        dp, dm = _merge_one_sided(param)
        for i, name in enumerate(["TTT", "TTT_link1", "TTT_link2", "TTT_link3"]):
            _check_one_sided(float(ad[i]), dp[i], dm[i], f"{node_fifo} {param} {name}")

    def test_cfl_limit_speed_gradient(self):
        """At the CFL limit d = u * dt only the left derivative in u exists (a larger u violates the CFL condition); AD returns it."""
        def build(u2):
            q_star, kappa = 0.8, 0.2
            W = World(name="", deltat=5, tmax=1500, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("o", 0, 0); W.addNode("m", 1, 0); W.addNode("d", 2, 0)
            for name, a, b, length, u in (("l1", "o", "m", 1000, 20.0), ("l2", "m", "d", 100, u2)):
                W.addLink(name, a, b, length=length, free_flow_speed=u, backward_wave_speed=q_star / (kappa - q_star / u),
                          capacity=q_star)
            W.adddemand("o", "d", 0, 600, 0.5)
            return W

        def ttt_np(W):
            W.exec_simulation()
            v = sum(float(np.sum(np.asarray(l.cum_arrival[:W.TSIZE]) - np.asarray(l.cum_departure[:W.TSIZE]))) for l in W.LINKS)
            v += sum(float(np.sum(np.asarray(n.demand_queue_history[:W.TSIZE]))) for n in W.NODES)
            return v * W.DELTAT

        eps = 1e-6
        d_minus = (ttt_np(build(20.0)) - ttt_np(build(20.0 - eps))) / eps
        params, config = world_to_jax(build(20.0))
        g = jax.grad(lambda u: total_travel_time(simulate(params._replace(u=u), config), config))(params.u)
        assert abs(float(g[1]) - d_minus) <= 1e-3 * abs(d_minus) + 1e-2, f"AD={float(g[1])}, left derivative={d_minus}"

    @pytest.mark.parametrize("param", ["q1", "q2", "alpha1"])
    def test_inm_simultaneous_saturation_one_sided(self, param):
        """INM general node: inlinks that reach their demand in the same iteration keep their own derivatives.

        Both inlinks of the 2x2 general node carry 0.4 veh/s with priorities 1 and 1 and reach their demand in the same INM iteration.
        Sharing the averaged step derivative gave d TTT / d q2 = 1525375 and d TTT / d alpha1 = 49600, outside the one-sided derivatives ([776437, 782312] and 0).
        At t = 995, 1095 and 1295 s an inlink demand and an outlink supply also bind in the same iteration; d TTT / d q1 was 1556875, outside [930937, 1158562].
        """
        def build(dq1=0.0, dq2=0.0, dmp1=0.0):
            q_star, kappa = 0.8, 0.2
            W = World(name="", deltat=5, tmax=3000, print_mode=0, route_choice="fix", duo_travel_time="instant")
            W.addNode("orig1", 0, 0); W.addNode("orig2", 0, 2)
            W.addNode("gen", 1, 1, turning_fractions={"l1": {"l3": 0.5, "l4": 0.5}, "l2": {"l3": 0.5, "l4": 0.5}})
            W.addNode("dest1", 2, 2); W.addNode("m4", 2, 0); W.addNode("dest2", 3, 0)
            for name, a, b, qs, mp in (("l1", "orig1", "gen", q_star, 1.0 + dmp1), ("l2", "orig2", "gen", q_star, 1.0),
                                       ("l3", "gen", "dest1", q_star, None), ("l4", "gen", "m4", q_star, None),
                                       ("l5", "m4", "dest2", 0.2, None)):
                kw = {} if mp is None else dict(merge_priority=mp)
                W.addLink(name, a, b, length=1000, free_flow_speed=20, backward_wave_speed=qs / (kappa - qs / 20),
                          capacity=qs, **kw)
            W.adddemand("orig1", "dest1", 0, 1200, 0.4 + dq1)
            W.adddemand("orig2", "dest1", 200, 1000, 0.4 + dq2)
            return W

        def objectives_np(W):
            W.exec_simulation()
            ts = W.TSIZE
            link = [float(np.sum(np.asarray(l.cum_arrival[:ts], np.float64) - np.asarray(l.cum_departure[:ts], np.float64))) * W.DELTAT
                    for l in W.LINKS]
            queue = sum(float(np.sum(np.asarray(n.demand_queue_history[:ts], np.float64))) for n in W.NODES) * W.DELTAT
            return np.array([sum(link) + queue] + link)

        params, config = world_to_jax(build())

        def f(x):
            if param == "q1":  # orig1, t in [0, 1200)
                p = params._replace(demand_rate=params.demand_rate.at[0, 0:240].add(x),
                                    od_demand_rate=params.od_demand_rate.at[0, 0, 0:240].add(x))
            elif param == "q2":  # orig2, t in [200, 1000)
                p = params._replace(demand_rate=params.demand_rate.at[1, 40:200].add(x),
                                    od_demand_rate=params.od_demand_rate.at[1, 0, 40:200].add(x))
            else:
                p = params._replace(merge_priority=params.merge_priority.at[0].add(x))
            s = simulate(p, config)
            n = s.cum_arrival[:, :config.tsize] - s.cum_departure[:, :config.tsize]
            return jnp.concatenate([total_travel_time(s, config)[None], jnp.sum(n, axis=1) * config.deltat])

        ad = np.asarray(jax.jacrev(f)(jnp.float32(0.0)))
        eps = 1e-6
        kw = lambda s: {{"q1": "dq1", "q2": "dq2", "alpha1": "dmp1"}[param]: s * eps}
        f0 = objectives_np(build())
        d_plus = (objectives_np(build(**kw(1.0))) - f0) / eps
        d_minus = (f0 - objectives_np(build(**kw(-1.0)))) / eps
        for i, name in enumerate(["TTT"] + [f"TTT_l{k}" for k in range(1, 6)]):
            _check_one_sided(float(ad[i]), d_plus[i], d_minus[i], f"{param} {name}")


def _build_duo_regression():
    W = World(name="", deltat=5, tmax=4000, print_mode=0,
              route_choice="duo_logit", duo_travel_time="instant")
    W.LOGIT_TEMPERATURE = 60.0
    W.addNode("orig", 0, 0); W.addNode("mid1", 1, 1)
    W.addNode("mid2", 1, -1); W.addNode("dest", 2, 0)
    W.addLink("fast1", "orig", "mid1", length=1000, free_flow_speed=20, capacity=0.8)
    W.addLink("fast2", "mid1", "dest", length=500, free_flow_speed=20, capacity=0.6)
    W.addLink("slow1", "orig", "mid2", length=1000, free_flow_speed=10, capacity=0.8)
    W.addLink("slow2", "mid2", "dest", length=500, free_flow_speed=10, capacity=0.8)
    W.adddemand("orig", "dest", 0, 3000, 0.6)
    W.adddemand("orig", "dest", 500, 2000, 0.2)
    return W


class TestDuoAD:
    """AD gradient regression for DUO logit scenario."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request):
        W = _build_duo_regression()
        params, config = world_to_jax(W)
        li = {l.name: i for i, l in enumerate(W.LINKS)}
        ni = {n.name: i for i, n in enumerate(W.NODES)}
        request.cls.params = params
        request.cls.config = config
        request.cls.fast2_id = li["fast2"]
        request.cls.orig_id = ni["orig"]
        request.cls.dest_id = ni["dest"]
        request.cls.fast_path = (li["fast1"], li["fast2"])
        request.cls.cap0 = float(params.q_star[li["fast2"]])

    def _replace_cap(self, cap):
        return self.params._replace(
            q_star=self.params.q_star.at[self.fast2_id].set(cap))

    def test_ad_ttt_all(self):
        g = float(jax.grad(lambda c: total_travel_time(
            simulate_duo(self._replace_cap(c), self.config),
            self.config))(self.cap0))
        _check_reg(g, -642039.00, "ttt_all")

    def test_ad_odTT_t1500(self):
        def fn(c):
            p = self._replace_cap(c)
            return travel_time_auto(self.orig_id, self.dest_id,
                                    1500.0, simulate_duo(p, self.config), p, self.config)
        _check_reg(float(jax.grad(fn)(self.cap0)), -358.59, "odTT_t1500")

    def test_ad_pathTT_fast_t1500(self):
        def fn(c):
            p = self._replace_cap(c)
            return travel_time(self.fast_path, 1500.0,
                               simulate_duo(p, self.config), p, self.config)
        _check_reg(float(jax.grad(fn)(self.cap0)), -358.59, "pathTT_fast_t1500")


class TestDuoFD:
    """Finite-difference gradient regression for DUO logit scenario."""

    @pytest.fixture(autouse=True, scope="class")
    def setup(self, request):
        W = _build_duo_regression()
        params, config = world_to_jax(W)
        li = {l.name: i for i, l in enumerate(W.LINKS)}
        ni = {n.name: i for i, n in enumerate(W.NODES)}
        request.cls.params = params
        request.cls.config = config
        request.cls.fast2_id = li["fast2"]
        request.cls.orig_id = ni["orig"]
        request.cls.dest_id = ni["dest"]
        request.cls.fast_path = (li["fast1"], li["fast2"])
        request.cls.cap0 = float(params.q_star[li["fast2"]])

    def _replace_cap(self, cap):
        return self.params._replace(
            q_star=self.params.q_star.at[self.fast2_id].set(cap))

    def _fd(self, fn):
        return (fn(self.cap0+_FD_DELTA) - fn(self.cap0-_FD_DELTA)) / (2*_FD_DELTA)

    def test_fd_ttt_all(self):
        def fn(c):
            return float(total_travel_time(
                simulate_duo(self._replace_cap(c), self.config), self.config))
        _check_reg(self._fd(fn), -638328.12, "fd_ttt_all")

    def test_fd_odTT_t1500(self):
        def fn(c):
            p = self._replace_cap(c)
            return float(travel_time_auto(
                self.orig_id, self.dest_id, 1500.0,
                simulate_duo(p, self.config), p, self.config))
        _check_reg(self._fd(fn), -356.38, "fd_odTT_t1500")


_FLOAT64_SCRIPT = r"""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import jax
import jax.numpy as jnp
import test_diff as td
from unsim.unsim_diff import world_to_jax, simulate, simulate_duo, total_travel_time

def counts(W):
    T = W.TSIZE
    return (np.array([l.cum_arrival[:T + 1] for l in W.LINKS]), np.array([l.cum_departure[:T + 1] for l in W.LINKS]))

# Merge: forward agrees with the float64 Python model, AD lies between its one-sided derivatives
p, c = world_to_jax(td._build_merge_np(), dtype="float64")
s = simulate(p, c)
assert p.u.dtype == jnp.float64 and s.cum_arrival.dtype == jnp.float64
W = td._build_merge_np()
W.exec_simulation()
U, D = counts(W)
err = max(np.max(np.abs(np.asarray(s.cum_arrival) - U)), np.max(np.abs(np.asarray(s.cum_departure) - D)))
assert err < 1e-9, err
g = jax.grad(lambda u: total_travel_time(simulate(p._replace(u=u), c), c))(p.u)
for k in range(3):
    dp, dm = td._merge_one_sided(f"u{k + 1}")
    td._check_one_sided(float(g[k]), dp[0], dm[0], f"speed_link{k + 1}")

# Logit DUO: forward agrees with the float64 Python model
p, c = world_to_jax(td._build_duo_regression(), dtype="float64")
s = simulate_duo(p, c)
assert s.cum_arrival.dtype == jnp.float64
W = td._build_duo_regression()
W.exec_simulation()
U, D = counts(W)
err = max(np.max(np.abs(np.asarray(s.cum_arrival) - U)), np.max(np.abs(np.asarray(s.cum_departure) - D)))
assert err < 1e-8, err

# With x64 on, the default stays float32
p, c = world_to_jax(td._build_merge_np())
assert p.u.dtype == jnp.float32 and simulate(p, c).cum_arrival.dtype == jnp.float32
print("OK")
"""


class TestFloat64:
    """world_to_jax(dtype="float64") runs the simulation in float64.

    float64 turns on jax_enable_x64 for the whole process, so the checks run in a subprocess.
    """

    def test_float64_subprocess(self):
        import subprocess
        tests_dir = os.path.dirname(os.path.abspath(__file__))
        env = dict(os.environ, PYTHONPATH=os.path.join(tests_dir, ".."))
        r = subprocess.run([sys.executable, "-c", _FLOAT64_SCRIPT, tests_dir], capture_output=True, text=True, env=env)
        assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stdout + r.stderr

    def test_invalid_dtype(self):
        with pytest.raises(ValueError):
            world_to_jax(_build_merge_regression(), dtype="float16")
