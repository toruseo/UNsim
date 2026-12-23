"""
Tests for explicit path-specified traffic assignment (route_choice="path").

Verifies validation, path deduplication, analytical bottleneck solution, exact AoN equivalence, non-Markovian crossover path preservation across intermediate merges, intermediate-node absorption, NumPy vs JAX parity (strict and coarse FIFO), reverse/forward-mode automatic differentiation against finite differences, gradient checkpointing, batch experienced path travel times, and the high-level DifferentiableWorld facade.
"""

import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from unsim import World
from unsim.unsim_diff import (
    world_to_jax,
    simulate_aon,
    simulate_path,
    path_travel_times,
    travel_time,
    total_travel_time,
    trip_completed,
)
from unsim.api import PathFlowVariable, SimResult, VariableSet


# ================================================================
# Scenario builders
# ================================================================

def build_crossover_world(fifo="strict", fifo_segments=4):
    """Non-Markovian crossover network where two paths to the same destination merge and split.

    O1 -> M -> A -> D and O2 -> M -> B -> D share intermediate node M and destination D,
    so destination-based Markovian routing cannot separate them downstream of M.
    """
    W = World(
        name="",
        deltat=5,
        tmax=1400,
        print_mode=0,
        route_choice="path",
        node_fifo=fifo,
        fifo_segments=fifo_segments,
    )
    W.addNode("O1", 0, 1)
    W.addNode("O2", 0, -1)
    W.addNode("M", 1, 0)
    W.addNode("A", 2, 1)
    W.addNode("B", 2, -1)
    W.addNode("D", 3, 0)

    W.addLink("l_o1m", "O1", "M", length=500, free_flow_speed=20, capacity=0.8, merge_priority=1.0)
    W.addLink("l_o2m", "O2", "M", length=500, free_flow_speed=20, capacity=0.8, merge_priority=2.0)
    W.addLink("l_ma", "M", "A", length=600, free_flow_speed=20, capacity=0.35)
    W.addLink("l_mb", "M", "B", length=800, free_flow_speed=20, capacity=0.45)
    W.addLink("l_ad", "A", "D", length=500, free_flow_speed=20, capacity=0.8)
    W.addLink("l_bd", "B", "D", length=500, free_flow_speed=20, capacity=0.8)

    W.adddemand_path(["l_o1m", "l_ma", "l_ad"], 0, 400, flow=0.40)
    W.adddemand("O1", "D", 400, 600, flow=0.20, path=["l_o1m", "l_ma", "l_ad"])
    W.adddemand_path(["l_o2m", "l_mb", "l_bd"], 50, 550, flow=0.30)
    return W


def build_two_route_world(flow_fast=0.55, flow_slow=0.05):
    """Parallel two-route network from a single multi-exit origin to destination."""
    W = World(name="", deltat=5, tmax=1500, print_mode=0, route_choice="path", node_fifo="strict")
    W.addNode("O", 0, 0)
    W.addNode("A", 1, 1)
    W.addNode("B", 1, -1)
    W.addNode("D", 2, 0)
    l_oa = W.addLink("l_oa", "O", "A", length=600, free_flow_speed=20, capacity=0.80)
    l_ad = W.addLink("l_ad", "A", "D", length=600, free_flow_speed=20, capacity=0.30)
    l_ob = W.addLink("l_ob", "O", "B", length=900, free_flow_speed=20, capacity=0.70)
    l_bd = W.addLink("l_bd", "B", "D", length=900, free_flow_speed=20, capacity=0.70)
    W.adddemand_path([l_oa, l_ad], 0, 500, flow=flow_fast)
    W.adddemand_path([l_ob, l_bd], 0, 500, flow=flow_slow)
    return W


# ================================================================
# Validation and deduplication
# ================================================================

class TestPathValidation:
    def test_missing_path_in_path_mode_raises(self):
        W = World(name="", deltat=5, tmax=200, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("D", 1, 0)
        W.addLink("l1", "O", "D", length=200, free_flow_speed=20)
        W.adddemand("O", "D", 0, 100, flow=0.2)
        with pytest.raises(ValueError, match="non-empty path"):
            W.finalize_scenario()

    def test_explicit_path_in_non_path_mode_raises(self):
        W = World(name="", deltat=5, tmax=200, print_mode=0, route_choice="duo_logit")
        W.addNode("O", 0, 0)
        W.addNode("D", 1, 0)
        W.addLink("l1", "O", "D", length=200, free_flow_speed=20)
        W.adddemand("O", "D", 0, 100, flow=0.2, path=["l1"])
        with pytest.raises(ValueError, match="route_choice='path'"):
            W.finalize_scenario()

    def test_disconnected_or_mismatched_endpoints_raise(self):
        W = World(name="", deltat=5, tmax=200, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("M1", 1, 0)
        W.addNode("M2", 1, 1)
        W.addNode("D", 2, 0)
        W.addLink("l1", "O", "M1", length=200, free_flow_speed=20)
        W.addLink("l2", "M2", "D", length=200, free_flow_speed=20)
        W.adddemand("O", "D", 0, 100, flow=0.2, path=["l1", "l2"])
        with pytest.raises(ValueError, match="Disconnected"):
            W.finalize_scenario()

        W2 = World(name="", deltat=5, tmax=200, print_mode=0, route_choice="path")
        W2.addNode("O", 0, 0)
        W2.addNode("M", 1, 0)
        W2.addNode("D", 2, 0)
        W2.addLink("l1", "O", "M", length=200, free_flow_speed=20)
        W2.addLink("l2", "M", "D", length=200, free_flow_speed=20)
        W2.adddemand("O", "D", 0, 100, flow=0.2, path=["l1"])
        with pytest.raises(ValueError, match="end node"):
            W2.finalize_scenario()

    def test_deduplication_and_volume_support(self):
        W = World(name="", deltat=5, tmax=300, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("M", 1, 0)
        W.addNode("D", 2, 0)
        W.addLink("l1", "O", "M", length=200, free_flow_speed=20)
        W.addLink("l2", "M", "D", length=200, free_flow_speed=20)
        d0 = W.adddemand_path(["l1", "l2"], 0, 100, volume=20.0)
        d1 = W.adddemand("O", "D", 100, 200, flow=0.5, path=["l1", "l2"])
        params, config = world_to_jax(W)
        assert d0.flow == pytest.approx(0.2)
        assert d0.path_id == 0 and d1.path_id == 0
        assert config.path_config.n_paths == 1
        assert config.path_config.n_slots == 2
        np.testing.assert_allclose(np.asarray(params.path_demand_rate[0, :20]), 0.2, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(params.path_demand_rate[0, 20:40]), 0.5, rtol=1e-6)

    def test_zero_demands_runs_cleanly(self):
        W = World(name="", deltat=5, tmax=100, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("D", 1, 0)
        W.addLink("l1", "O", "D", length=200, free_flow_speed=20)
        W.exec_simulation()
        W.analyzer.basic_analysis()
        assert W.analyzer.total_travel_time == 0.0
        assert W.analyzer.trip_completed == 0.0

        W2 = World(name="", deltat=5, tmax=100, print_mode=0, route_choice="path")
        W2.addNode("O", 0, 0)
        W2.addNode("D", 1, 0)
        W2.addLink("l1", "O", "D", length=200, free_flow_speed=20)
        p, c = world_to_jax(W2)
        st = simulate_path(p, c, differentiable=True)
        assert float(total_travel_time(st, c)) == 0.0
        assert float(trip_completed(st, c)) == 0.0


# ================================================================
# Theoretical bottleneck, AoN equivalence, crossover, parity
# ================================================================

class TestPhysicsAndParity:
    def test_analytical_bottleneck_queue(self):
        # Straight 2-link path: link1 (L=500, u=25 -> ff=20s, cap=1.0), link2 (L=500, u=25 -> ff=20s, cap_out=0.25).
        # Demand q=0.5 veh/s over [0, 200s) -> total N=100 veh.
        # Free-flow time = 40s. Bottleneck discharges 100 veh at 0.25 veh/s over 400s -> queuing delay integral = 0.5 * 100 * (400 - 200) = 10000 veh-s.
        # Analytical TTT = 100 * 40 + 10000 = 14000 veh-s.
        def build():
            W = World(name="", deltat=5, tmax=800, print_mode=0, route_choice="path")
            W.addNode("O", 0, 0)
            W.addNode("M", 1, 0)
            W.addNode("D", 2, 0)
            W.addLink("l1", "O", "M", length=500, free_flow_speed=25, capacity=1.0, backward_wave_speed=25)
            W.addLink("l2", "M", "D", length=500, free_flow_speed=25, capacity=1.0, backward_wave_speed=25, capacity_out=0.25)
            W.adddemand_path(["l1", "l2"], 0, 200, flow=0.5)
            return W

        Wn = build()
        Wn.exec_simulation()
        Wn.analyzer.basic_analysis()
        assert Wn.analyzer.trip_completed == pytest.approx(100.0, abs=1e-4)
        assert Wn.analyzer.total_travel_time == pytest.approx(14000.0, rel=1e-2)

        Wj = build()
        p, c = world_to_jax(Wj)
        st = simulate_path(p, c, differentiable=True)
        assert float(trip_completed(st, c)) == pytest.approx(100.0, abs=1e-3)
        assert float(total_travel_time(st, c)) == pytest.approx(Wn.analyzer.total_travel_time, rel=1e-5)

    @pytest.mark.parametrize("fifo", ["strict", "coarse"])
    def test_matches_aon_on_shortest_path_trees(self, fifo):
        def build(rc):
            W = World(name="", deltat=5, tmax=1400, print_mode=0, route_choice=rc, node_fifo=fifo)
            W.addNode("O1", 0, 1)
            W.addNode("O2", 0, -1)
            W.addNode("M", 1, 0)
            W.addNode("A", 2, 1)
            W.addNode("B", 2, -1)
            W.addNode("D1", 3, 1)
            W.addNode("D2", 3, -1)
            W.addLink("l_o1m", "O1", "M", length=500, free_flow_speed=20, capacity=0.6)
            W.addLink("l_o2m", "O2", "M", length=500, free_flow_speed=20, capacity=0.6)
            W.addLink("l_ma", "M", "A", length=500, free_flow_speed=20, capacity=0.45)
            W.addLink("l_mb", "M", "B", length=600, free_flow_speed=20, capacity=0.45)
            W.addLink("l_ad1", "A", "D1", length=500, free_flow_speed=20, capacity=0.6)
            W.addLink("l_bd2", "B", "D2", length=500, free_flow_speed=20, capacity=0.6)
            if rc == "aon":
                W.adddemand("O1", "D1", 0, 500, flow=0.35)
                W.adddemand("O2", "D2", 100, 600, flow=0.40)
            else:
                W.adddemand_path(["l_o1m", "l_ma", "l_ad1"], 0, 500, flow=0.35)
                W.adddemand_path(["l_o2m", "l_mb", "l_bd2"], 100, 600, flow=0.40)
            return W

        Wa = build("aon")
        Wp = build("path")
        Wa.exec_simulation()
        Wp.exec_simulation()
        for la, lp in zip(Wa.LINKS, Wp.LINKS):
            np.testing.assert_allclose(la.cum_arrival, lp.cum_arrival, atol=1e-6)
            np.testing.assert_allclose(la.cum_departure, lp.cum_departure, atol=1e-6)

        pa, ca = world_to_jax(build("aon"))
        pp, cp = world_to_jax(build("path"))
        sta = simulate_aon(pa, ca, differentiable=False)
        stp = simulate_path(pp, cp, differentiable=False)
        np.testing.assert_allclose(np.asarray(sta.cum_arrival), np.asarray(stp.cum_arrival), atol=5e-4)
        np.testing.assert_allclose(np.asarray(sta.cum_departure), np.asarray(stp.cum_departure), atol=5e-4)

    @pytest.mark.parametrize("fifo", ["strict", "coarse"])
    def test_non_markovian_crossover_and_numpy_jax_parity(self, fifo):
        Wn = build_crossover_world(fifo=fifo)
        Wn.exec_simulation()
        Wn.analyzer.basic_analysis()

        # Path 0 (O1->M->A->D): 0.40*400 + 0.20*200 = 200 veh must ALL traverse l_ad
        # Path 1 (O2->M->B->D): 0.30*500 = 150 veh must ALL traverse l_bd
        assert Wn.get_link("l_ad").cum_departure[-1] == pytest.approx(200.0, abs=1e-3)
        assert Wn.get_link("l_bd").cum_departure[-1] == pytest.approx(150.0, abs=1e-3)
        assert Wn.analyzer.trip_completed == pytest.approx(350.0, abs=1e-3)

        Wj = build_crossover_world(fifo=fifo)
        p, c = world_to_jax(Wj)
        st_diff = simulate_path(p, c, differentiable=True)
        st_fwd = simulate_path(p, c, differentiable=False)

        ca_np = np.array([l.cum_arrival for l in Wn.LINKS])
        cd_np = np.array([l.cum_departure for l in Wn.LINKS])
        np.testing.assert_allclose(np.asarray(st_diff.cum_arrival), ca_np, atol=1e-3)
        np.testing.assert_allclose(np.asarray(st_diff.cum_departure), cd_np, atol=1e-3)
        np.testing.assert_allclose(np.asarray(st_fwd.cum_departure), np.asarray(st_diff.cum_departure), atol=1e-3)
        assert float(trip_completed(st_diff, c)) == pytest.approx(350.0, abs=1e-2)

    @pytest.mark.parametrize("fifo", ["strict", "coarse"])
    def test_intermediate_node_absorption_and_stepped_execution(self, fifo):
        def build():
            W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="path", node_fifo=fifo)
            W.addNode("O", 0, 0)
            W.addNode("A", 1, 0)
            W.addNode("D", 2, 0)
            W.addLink("l_oa", "O", "A", length=400, free_flow_speed=20, capacity=0.8)
            W.addLink("l_ad", "A", "D", length=400, free_flow_speed=20, capacity=0.35)
            # Path 0 terminates at intermediate node A; Path 1 continues through A to D
            W.adddemand_path(["l_oa"], 0, 300, flow=0.25)
            W.adddemand_path(["l_oa", "l_ad"], 0, 300, flow=0.30)
            return W

        W_full = build()
        W_full.exec_simulation()
        W_step = build()
        while W_step.check_simulation_ongoing():
            W_step.exec_simulation(duration_t=200)

        W_full.analyzer.basic_analysis()
        W_step.analyzer.basic_analysis()
        assert W_full.analyzer.trip_completed == pytest.approx(165.0, abs=1e-3)
        assert W_step.analyzer.trip_completed == pytest.approx(165.0, abs=1e-3)
        assert W_full.get_node("A").absorbed_count == pytest.approx(75.0, abs=1e-3)
        assert W_full.get_node("D").absorbed_count == pytest.approx(90.0, abs=1e-3)
        for l1, l2 in zip(W_full.LINKS, W_step.LINKS):
            np.testing.assert_allclose(l1.cum_departure, l2.cum_departure, atol=1e-9)

        p, c = world_to_jax(build())
        st = simulate_path(p, c, differentiable=True)
        np.testing.assert_allclose(
            np.asarray(st.absorbed_count),
            np.array([n.absorbed_count for n in W_full.NODES]),
            atol=1e-2,
        )


# ================================================================
# Gradients and Checkpointing
# ================================================================

class TestGradientsAndCheckpointing:
    def test_gradients_match_finite_differences(self):
        W = build_crossover_world(fifo="strict")
        params, config = world_to_jax(W)

        # 1. Bottleneck capacity q_star on l_ma (index 2)
        def loss_q(q_ma):
            p2 = params._replace(q_star=params.q_star.at[2].set(q_ma))
            return total_travel_time(simulate_path(p2, config), config)

        q0 = float(params.q_star[2])
        eps = 1e-3
        fd_q = (float(loss_q(q0 + eps)) - float(loss_q(q0 - eps))) / (2.0 * eps)
        ad_q = float(jax.grad(loss_q)(jnp.float32(q0)))
        _, jvp_q = jax.jvp(loss_q, (jnp.float32(q0),), (jnp.float32(1.0),))
        assert ad_q < 0.0
        assert ad_q == pytest.approx(fd_q, rel=2e-2)
        assert float(jvp_q) == pytest.approx(ad_q, rel=1e-4)

        # 2. Free-flow speed u on l_ad (index 4)
        def loss_u(u_ad):
            p2 = params._replace(u=params.u.at[4].set(u_ad))
            return total_travel_time(simulate_path(p2, config), config)

        u0 = float(params.u[4])
        eps_u = 2e-2
        fd_u = (float(loss_u(u0 + eps_u)) - float(loss_u(u0 - eps_u))) / (2.0 * eps_u)
        ad_u = float(jax.grad(loss_u)(jnp.float32(u0)))
        assert ad_u < 0.0
        assert ad_u == pytest.approx(fd_u, rel=2e-2)

        # 3. Path departure flow scale on path 0
        def loss_h(scale):
            h2 = params.path_demand_rate.at[0].set(params.path_demand_rate[0] * scale)
            return total_travel_time(simulate_path(params._replace(path_demand_rate=h2), config), config)

        eps_h = 2e-3
        fd_h = (float(loss_h(1.0 + eps_h)) - float(loss_h(1.0 - eps_h))) / (2.0 * eps_h)
        ad_h = float(jax.grad(loss_h)(jnp.float32(1.0)))
        assert ad_h > 0.0
        assert ad_h == pytest.approx(fd_h, rel=2e-2)

    @pytest.mark.parametrize("ce", [1, 11, 70, 280, 500])
    def test_checkpoint_every_matches_default(self, ce):
        W = build_crossover_world(fifo="strict")
        params, config = world_to_jax(W)
        st_ref = simulate_path(params, config)
        g_ref = jax.grad(lambda p: total_travel_time(simulate_path(p, config), config))(params)

        st_ce = simulate_path(params, config, checkpoint_every=ce)
        g_ce = jax.grad(lambda p: total_travel_time(simulate_path(p, config, checkpoint_every=ce), config))(params)

        np.testing.assert_allclose(np.asarray(st_ce.cum_arrival), np.asarray(st_ref.cum_arrival), atol=1e-5)
        np.testing.assert_allclose(np.asarray(st_ce.cum_departure), np.asarray(st_ref.cum_departure), atol=1e-5)
        np.testing.assert_allclose(np.asarray(g_ce.q_star), np.asarray(g_ref.q_star), atol=1e-4)
        np.testing.assert_allclose(np.asarray(g_ce.u), np.asarray(g_ref.u), atol=1e-4)
        np.testing.assert_allclose(np.asarray(g_ce.path_demand_rate), np.asarray(g_ref.path_demand_rate), atol=1e-4)


# ================================================================
# Experienced Path Travel Times & High-Level API
# ================================================================

class TestPathTravelTimesAndFacade:
    def test_path_travel_times_unused_and_congested(self):
        # Path 0 congested, Path 1 zero flow (completely unused!)
        W = build_two_route_world(flow_fast=0.55, flow_slow=0.0)
        W.exec_simulation()
        params, config = world_to_jax(build_two_route_world(flow_fast=0.55, flow_slow=0.0))
        st = simulate_path(params, config)
        ptt = path_travel_times(st, params, config)
        assert ptt.shape == (2, config.tsize)

        # Unused path 1 must equal exact free-flow travel time (900/20 + 900/20 = 90s) everywhere
        np.testing.assert_allclose(np.asarray(ptt[1]), 90.0, atol=1e-4)

        # Congested path 0 starts at free-flow (60s) at t=0 and exceeds 90s during peak congestion
        assert float(ptt[0, 0]) == pytest.approx(60.0, abs=1e-3)
        assert float(ptt[0, 40]) > 95.0
        # Compare against Analyzer.travel_time and scalar unsim_diff.travel_time at t=200s (step 40)
        tt_an = W.analyzer.travel_time("O", "D", 200.0, path=["l_oa", "l_ad"])
        tt_sc = float(travel_time([0, 1], 200.0, st, params, config))
        assert float(ptt[0, 40]) == pytest.approx(tt_an, rel=3e-2)
        assert float(ptt[0, 40]) == pytest.approx(tt_sc, rel=3e-2)

        # Gradient of path_travel_times wrt u on unused link l_ob (index 2) equals -L/u^2 = -900/400 = -2.25
        g_unused = jax.grad(lambda u_val: path_travel_times(st, params._replace(u=params.u.at[2].set(u_val)), config)[1, 10])(
            jnp.float32(20.0)
        )
        assert float(g_unused) == pytest.approx(-2.25, rel=1e-4)

    def test_high_level_facade_demand_and_path_flow_optimization(self):
        W = build_two_route_world(flow_fast=0.55, flow_slow=0.05)
        M = W.compile(backend="jax")
        R1 = M.run(differentiable=True)
        R2 = M.run(differentiable=False)
        assert float(R1.metrics.total_travel_time()) == pytest.approx(
            float(R2.metrics.total_travel_time()), rel=1e-4
        )

        # Analyzer write-back parity
        an = R1.analyzer
        an.basic_analysis()
        assert an.total_travel_time == pytest.approx(float(R1.metrics.total_travel_time()), rel=1e-3)
        assert an.trip_completed == pytest.approx(float(R1.metrics.completed_trips()), rel=1e-3)

        # Result batch path_travel_times query
        ptt = R1.path_travel_times()
        assert ptt.shape == (2, M.raw.config.tsize)
        ptt_sub = R1.path_travel_times(paths=[["l_ob", "l_bd"]])
        np.testing.assert_allclose(np.asarray(ptt_sub[0]), np.asarray(ptt[1]), atol=1e-5)

        # Built-in Demand.flow gradient matches raw JAX
        d0_ref = M.parameter(W.DEMANDS[0], "flow")
        obj = M.objective(lambda R: R.metrics.total_travel_time())
        _, g_fac = obj.value_and_gradient(wrt=[d0_ref])

        params, config = M.raw.params, M.raw.config
        dt = config.deltat
        i1 = int(round(500.0 / dt))
        g_raw = float(
            jax.grad(
                lambda fl: total_travel_time(
                    simulate_path(
                        params._replace(path_demand_rate=params.path_demand_rate.at[0, :i1].set(fl)),
                        config,
                    ),
                    config,
                )
            )(jnp.float32(0.55))
        )
        assert float(g_fac[d0_ref]) == pytest.approx(g_raw, rel=1e-5)

        # PathFlowVariable optimization: shifting departure rate reduces TTT
        pf = M.path_flow_variable(interval=250.0, lower=0.0, upper=0.8)
        assert isinstance(pf, PathFlowVariable)
        assert pf.shape == (2, int(np.ceil(config.tsize / 50)))
        text = obj.explain(wrt=[pf])
        assert "path flow on 2 paths" in text
        assert "explicit path assignment" in text
        assert "logit_scale:" not in text
        assert "route update" not in text
        assert np.isfinite(float(R1.od("O", "D").travel_time(100.0, method="soft", logit_scale=0.05)))

        # Optimize with soft OD rate conservation penalty so shifting excess flow lowers TTT
        target_od_rate = jnp.sum(M.raw.params.path_demand_rate, axis=0)
        prob = M.minimize(
            variables=[pf],
            objective=lambda R, x: R.metrics.total_travel_time()
            + 2000.0 * jnp.sum((jnp.sum(R.params.path_demand_rate, axis=0) - target_od_rate) ** 2) * dt,
        )
        sol = prob.solve(steps=25, learning_rate=0.01)
        assert sol.loss_history[-1] < sol.loss_history[0]
        # Peak block flow on over-congested path 0 decreases while under-used path 1 increases
        assert float(sol.value[pf][0, 0]) < 0.55
        assert float(sol.value[pf][1, 0]) > 0.05


# ================================================================
# Adversarial Review Regressions
# ================================================================

class TestAdversarialRegressions:
    @pytest.mark.parametrize(
        "flow,cap_out",
        [(0.3, 1e10), (0.7, 1e10), (0.37, 1e10), (0.61, 0.33)],
    )
    def test_post_emptying_free_flow_minimal_repro(self, flow, cap_out):
        W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("M", 1, 0)
        W.addNode("D", 2, 0)
        W.addLink("l1", "O", "M", length=500, free_flow_speed=25, capacity=1.0)
        W.addLink("l2", "M", "D", length=500, free_flow_speed=25, capacity=1.0, capacity_out=cap_out)
        W.adddemand_path(["l1", "l2"], 0, 200, flow=flow)

        params, config = world_to_jax(W)
        st_diff = simulate_path(params, config, differentiable=True)
        st_fwd = simulate_path(params, config, differentiable=False)

        ptt_diff = np.asarray(path_travel_times(st_diff, params, config))
        ptt_fwd = np.asarray(path_travel_times(st_fwd, params, config))
        np.testing.assert_allclose(ptt_diff[0, 150:195], 40.0, atol=1e-4)
        np.testing.assert_allclose(ptt_diff, ptt_fwd, atol=1e-4)

        # Also verify resilience when cum_arrival exceeds cum_departure by float32 ULPs on plateaus
        eps = jnp.finfo(jnp.float32).eps
        st_ulp = st_diff._replace(
            cum_arrival=st_diff.cum_arrival + 8.0 * eps * jnp.abs(st_diff.cum_arrival)
        )
        ptt_ulp = np.asarray(path_travel_times(st_ulp, params, config))
        np.testing.assert_allclose(ptt_ulp[0, 150:195], 40.0, atol=1e-4)

    def test_intermediate_plateau_does_not_contaminate_trailing_vehicles(self):
        def make_world():
            W = World(name="", deltat=5, tmax=1500, print_mode=0, route_choice="path")
            W.addNode("O", 0, 0)
            W.addNode("A", 1, 0)
            W.addNode("B", 2, 0)
            W.addNode("D", 3, 0)
            W.addLink("l1", "O", "A", length=500, free_flow_speed=25, capacity=1.0)
            W.addLink("l2", "A", "B", length=530, free_flow_speed=23, capacity=0.33)
            W.addLink("l3", "B", "D", length=470, free_flow_speed=21, capacity=0.29)
            W.adddemand_path(["l1", "l2", "l3"], 0, 185, flow=0.61)
            W.adddemand_path(["l1", "l2", "l3"], 1000, 1120, flow=0.37)
            return W

        W_np = make_world()
        W_np.exec_simulation()
        params, config = world_to_jax(make_world())
        st = simulate_path(params, config, differentiable=True)
        eps = jnp.finfo(jnp.float32).eps
        st_ulp = st._replace(cum_arrival=st.cum_arrival + 8.0 * eps * jnp.abs(st.cum_arrival))

        ptt = np.asarray(path_travel_times(st_ulp, params, config))[0]
        ref = np.array([W_np.analyzer.travel_time("O", "D", k * 5.0, path=["l1", "l2", "l3"]) for k in range(45)])
        np.testing.assert_allclose(ptt[:45], ref, atol=1.5)

        ff_tot = 500.0 / 25.0 + 530.0 / 23.0 + 470.0 / 21.0
        np.testing.assert_allclose(ptt[140:190], ff_tot, atol=1e-4)

    def test_sioux_falls_post_emptying_matches_free_flow(self):
        sf_dir = os.path.join(os.path.dirname(__file__), "..", "dat", "sioux_falls")
        with open(os.path.join(sf_dir, "siouxfalls_nodes.csv")) as f:
            nodes = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
        with open(os.path.join(sf_dir, "siouxfalls_links.csv")) as f:
            links = [
                (
                    r["name"],
                    r["start"],
                    r["end"],
                    float(r["length"]),
                    float(r["u"]),
                    float(r["kappa"]),
                    float(r["merge_priority"]),
                )
                for r in csv.DictReader(f)
            ]
        agg = defaultdict(float)
        with open(os.path.join(sf_dir, "siouxfalls_demand.csv")) as f:
            for r in csv.DictReader(f):
                agg[(r["orig"], r["dest"], float(r["start_t"]), float(r["end_t"]))] += float(r["q"])

        min_ff = min(l / u for _, _, _, l, u, _, _ in links)
        conn_len = 15.0 * min_ff
        origins = sorted({o for (o, _, _, _) in agg}, key=int)

        def populate_topology(W):
            for name, x, y in nodes:
                W.addNode(name, x, y)
            for o in origins:
                W.addNode(f"orig_{o}", 0, 0)
                W.addLink(f"conn_{o}", f"orig_{o}", o, length=conn_len, free_flow_speed=15.0, capacity=5.0)
            for name, s, e, length, u, kappa, mp in links:
                W.addLink(name, s, e, length=length, free_flow_speed=u, jam_density=kappa, merge_priority=mp)

        W_sp = World(name="", tmax=8000, print_mode=0, route_choice="aon")
        populate_topology(W_sp)
        selected_ods = sorted(agg.items())[:60]
        for (o, d, _, _), q in selected_ods:
            W_sp.adddemand(f"orig_{o}", d, 0.0, 600.0, flow=q * 0.37)
        W_sp.finalize_scenario()

        W = World(name="", tmax=8000, print_mode=0, route_choice="path")
        populate_topology(W)
        for (o, d, _, _), q in selected_ods:
            W.adddemand(f"orig_{o}", d, 0.0, 600.0, flow=q * 0.37, path=W_sp._shortest_paths[(f"orig_{o}", d)])

        params, config = world_to_jax(W)
        st = simulate_path(params, config, differentiable=True)
        total_dem = float(jnp.sum(params.path_demand_rate) * config.deltat)
        assert float(trip_completed(st, config)) == pytest.approx(total_dem, rel=1e-4)

        ptt = np.asarray(path_travel_times(st, params, config))
        ff_paths = np.array(
            [sum(W.LINKS_NAME_DICT[ln].length / W.LINKS_NAME_DICT[ln].u for ln in pnames) for pnames in W._path_names]
        )
        # All vehicles have cleared well before the final quarter of the 8000s horizon
        np.testing.assert_allclose(ptt[:, -15:-4], np.broadcast_to(ff_paths[:, None], ptt[:, -15:-4].shape), atol=1e-3)

    def test_congested_bottleneck_analytical_value_and_jacobian(self):
        W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("A", 1, 0)
        W.addNode("D", 2, 0)
        W.addLink("l1", "O", "A", length=500, free_flow_speed=25, capacity=1.0)
        W.addLink("l2", "A", "D", length=500, free_flow_speed=25, capacity=1.0, capacity_out=0.33)
        W.adddemand_path(["l1", "l2"], 0, 300, flow=0.61)

        params, config = world_to_jax(W)

        def eval_ptt(h):
            p2 = params._replace(path_demand_rate=h)
            st = simulate_path(p2, config, differentiable=True)
            return path_travel_times(st, p2, config)[0]

        ptt = np.asarray(eval_ptt(params.path_demand_rate))
        ks = np.arange(1, 40)
        expected = 40.0 + (0.61 / 0.33 - 1.0) * (ks * 5.0)
        np.testing.assert_allclose(ptt[ks], expected, atol=1e-3)

        J = np.asarray(jax.jacrev(eval_ptt)(params.path_demand_rate))[:, 0, :]
        np.testing.assert_allclose(J[20, :15], 5.0 / 0.33, rtol=1e-4)
        np.testing.assert_allclose(J[170, :], 0.0, atol=1e-6)

    def test_free_flow_gradient_on_unused_and_emptied_links(self):
        W = build_two_route_world(flow_fast=0.37, flow_slow=0.0)
        params, config = world_to_jax(W)

        def tt_at(u_vec):
            p2 = params._replace(u=u_vec)
            st = simulate_path(p2, config, differentiable=True)
            return path_travel_times(st, p2, config)

        # Unused link l_ob (index 2, L=900, u=20) -> -900 / 20^2 = -2.25
        g_unused = np.asarray(jax.grad(lambda u_vec: tt_at(u_vec)[1, 20])(params.u))
        assert float(g_unused[2]) == pytest.approx(-2.25, rel=1e-4)

        # Emptied link l_oa (index 0, L=600, u=20) at t=1200s (k=240, well after queue clears) -> -600 / 20^2 = -1.50
        g_emptied = np.asarray(jax.grad(lambda u_vec: tt_at(u_vec)[0, 240])(params.u))
        assert float(g_emptied[0]) == pytest.approx(-1.50, rel=1e-4)
        assert float(g_emptied[1]) == pytest.approx(-1.50, rel=1e-4)

    def test_origin_vertical_queue_matches_travel_time_and_documented(self):
        def make_world():
            W = World(name="", deltat=5, tmax=1000, print_mode=0, route_choice="path")
            W.addNode("O", 0, 0)
            W.addNode("M", 1, 0)
            W.addNode("D", 2, 0)
            W.addLink("l1", "O", "M", length=500, free_flow_speed=25, capacity=0.25)
            W.addLink("l2", "M", "D", length=500, free_flow_speed=25, capacity=1.0)
            W.adddemand_path(["l1", "l2"], 0, 200, flow=0.5)
            return W

        W_np = make_world()
        W_np.exec_simulation()
        params, config = world_to_jax(make_world())
        for diff in (True, False):
            st = simulate_path(params, config, differentiable=diff)
            assert float(jnp.max(st.demand_queue_history[0])) == pytest.approx(50.0, abs=1.5)
            ptt = np.asarray(path_travel_times(st, params, config))[0]
            ref_jax = np.asarray(
                jax.vmap(lambda t: travel_time([0, 1], t, st, params, config))(
                    jnp.arange(config.tsize, dtype=config.dtype) * config.deltat
                )
            )
            np.testing.assert_allclose(ptt, 40.0, atol=1e-4)
            # Active first-link entry window [0, 400) (steps 0..79): 100 veh discharge at 0.25 veh/s
            np.testing.assert_allclose(ref_jax[:80], 40.0, atol=1e-4)
            np.testing.assert_allclose(ptt[:80], ref_jax[:80], atol=1e-4)

        ref_an = np.array([W_np.analyzer.travel_time("O", "D", 5.0 * k, path=["l1", "l2"]) for k in range(80)])
        np.testing.assert_allclose(ref_an, 40.0, atol=1e-4)

        g_h = np.asarray(
            jax.grad(
                lambda h: path_travel_times(
                    simulate_path(params._replace(path_demand_rate=h), config, differentiable=True),
                    params._replace(path_demand_rate=h),
                    config,
                )[0, 20]
            )(params.path_demand_rate)
        )
        np.testing.assert_allclose(g_h, 0.0, atol=1e-6)

        for doc in (path_travel_times.__doc__, SimResult.path_travel_times.__doc__):
            norm = " ".join(doc.split())
            assert "travel_time" in norm
            assert "vertical" in norm
            assert "not included" in norm

    def test_horizon_truncation_matches_travel_time_and_documented(self):
        W = World(name="", deltat=5, tmax=300, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("M", 1, 0)
        W.addNode("D", 2, 0)
        W.addLink("l1", "O", "M", length=500, free_flow_speed=25, capacity=1.0)
        W.addLink("l2", "M", "D", length=500, free_flow_speed=25, capacity=1.0, capacity_out=0.25)
        W.adddemand_path(["l1", "l2"], 0, 200, flow=0.5)

        params, config = world_to_jax(W)
        ks = np.array([20, 23, 26, 29, 32, 35, 38])
        expected = np.array([140.0, 155.0, 170.0, 155.0, 140.0, 125.0, 110.0])

        for diff in (True, False):
            st = simulate_path(params, config, differentiable=diff)
            ptt = np.asarray(path_travel_times(st, params, config))[0]
            assert np.all(np.isfinite(ptt))
            ref_jax = np.array([float(travel_time([0, 1], 5.0 * int(k), st, params, config)) for k in ks])
            np.testing.assert_allclose(ptt[ks], expected, atol=1e-3)
            np.testing.assert_allclose(ref_jax, expected, atol=1e-3)
            np.testing.assert_allclose(ptt[ks], ref_jax, atol=1e-3)

        for doc in (path_travel_times.__doc__, SimResult.path_travel_times.__doc__):
            norm = " ".join(doc.split())
            assert "travel_time" in norm
            assert "horizon" in norm
            assert "truncated" in norm

    def test_demand_flow_and_path_flow_variable_conflict_raises(self):
        W = build_two_route_world(flow_fast=0.37, flow_slow=0.13)
        M = W.compile(backend="jax")
        d0_ref = M.parameter(W.DEMANDS[0], "flow")
        d1_ref = M.parameter(W.DEMANDS[1], "flow")
        pf_all = M.path_flow_variable(interval=250.0)
        pf_0 = M.path_flow_variable(paths=[0], interval=250.0)
        obj = M.objective(lambda R: R.metrics.total_travel_time())

        with pytest.raises(ValueError, match="Cannot combine Demand flow"):
            obj.value_and_gradient(wrt=[d0_ref, pf_all])
        with pytest.raises(ValueError, match="Cannot combine Demand flow"):
            obj.value_and_gradient(wrt=[pf_all, d0_ref])
        with pytest.raises(ValueError, match="Cannot combine Demand flow"):
            M.minimize(variables=[pf_0, d0_ref], objective=lambda R, x: R.metrics.total_travel_time())
        with pytest.raises(ValueError, match="Duplicate PathFlowVariable"):
            VariableSet(M, [pf_0, pf_all])

        # Disjoint path_ids (pf_0 on path 0, d1_ref on path 1) are order-independent and valid
        _, g_a = obj.value_and_gradient(wrt=[d1_ref, pf_0])
        _, g_b = obj.value_and_gradient(wrt=[pf_0, d1_ref])
        assert float(g_a[d1_ref]) == pytest.approx(float(g_b[d1_ref]), rel=1e-5)
        np.testing.assert_allclose(np.asarray(g_a[pf_0]), np.asarray(g_b[pf_0]), rtol=1e-5, atol=1e-5)

    def test_path_flow_variable_duplicate_paths_raises(self):
        W = build_two_route_world(flow_fast=0.37, flow_slow=0.13)
        M = W.compile(backend="jax")
        with pytest.raises(ValueError, match="Duplicate path"):
            M.path_flow_variable(paths=[0, 0])
        with pytest.raises(ValueError, match="Duplicate path"):
            M.path_flow_variable(paths=[0, W.DEMANDS[0]])
        with pytest.raises(ValueError, match="Duplicate path"):
            M.path_flow_variable(paths=[0, ["l_oa", "l_ad"]])

    def test_path_flow_variable_non_multiple_interval_raises(self):
        W = build_two_route_world(flow_fast=0.37, flow_slow=0.13)
        M = W.compile(backend="jax")
        for bad_interval in [12, 2, 7.5, 0, -5]:
            with pytest.raises(ValueError):
                M.path_flow_variable(interval=bad_interval)
        pf_ok = M.path_flow_variable(interval=25.0)
        assert pf_ok.step_size == 5

    def test_unknown_link_and_string_path_raise_value_error(self):
        W = World(name="", deltat=5, tmax=500, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("D", 1, 0)
        W.addLink("l_od", "O", "D", length=500, free_flow_speed=20, capacity=0.8)

        with pytest.raises(ValueError, match="missing_link_xyz"):
            W.adddemand_path(["missing_link_xyz"], 0, 100, flow=0.2)
        with pytest.raises(ValueError, match="not a string"):
            W.adddemand_path("l_od", 0, 100, flow=0.2)
        with pytest.raises(ValueError, match="not a string"):
            W.adddemand("O", "D", 0, 100, flow=0.2, path="l_od")

        W.adddemand_path(["l_od"], 0, 100, flow=0.2)
        M = W.compile(backend="jax")
        R = M.run()
        with pytest.raises(ValueError, match="not a string"):
            M.path_flow_variable(paths="l_od")
        with pytest.raises(ValueError, match="not a string"):
            R.path_travel_times(paths="l_od")
        with pytest.raises(ValueError, match="not a string"):
            R.path_travel_times(paths=["l_od"])

    def test_analyzer_average_delay_uses_specified_path_free_flow(self):
        # Uncongested detour path only (free-flow 90s vs shortest path 60s) -> average_delay must be 0s
        W = build_two_route_world(flow_fast=0.0, flow_slow=0.10)
        W.exec_simulation()
        W.analyzer.basic_analysis()
        assert W.analyzer.average_travel_time == pytest.approx(90.0, abs=1e-2)
        assert W.analyzer.average_delay == pytest.approx(0.0, abs=1e-2)

        # Uncongested mixed paths (equal flow on 60s and 90s paths -> avg_ff = 75s, average_delay = 0s)
        W2 = build_two_route_world(flow_fast=0.10, flow_slow=0.10)
        W2.exec_simulation()
        W2.analyzer.basic_analysis()
        assert W2.analyzer.average_travel_time == pytest.approx(75.0, abs=1e-2)
        assert W2.analyzer.average_delay == pytest.approx(0.0, abs=1e-2)

    def test_path_flow_variable_unaligned_block_conserves_volume_and_documented(self):
        W = World(name="", deltat=5, tmax=500, print_mode=0, route_choice="path")
        W.addNode("O", 0, 0)
        W.addNode("D", 1, 0)
        W.addLink("l_od", "O", "D", length=500, free_flow_speed=25, capacity=1.0)
        W.adddemand_path(["l_od"], 0, 185, flow=0.61)

        M = W.compile(backend="jax")
        pf = M.path_flow_variable(interval=100.0)
        vs = VariableSet(M, [pf])
        init_blocks = np.asarray(vs.unflatten(vs.initial_theta())[pf])
        assert init_blocks[0, 0] == pytest.approx(0.61, rel=1e-6)
        assert init_blocks[0, 1] == pytest.approx(0.61 * 85.0 / 100.0, rel=1e-6)
        p_inj = vs.inject(vs.initial_theta(), M.raw.params)
        assert float(jnp.sum(p_inj.path_demand_rate) * 5.0) == pytest.approx(0.61 * 185.0, rel=1e-6)

        assert "conserves total demand volume" in " ".join(M.path_flow_variable.__doc__.split())
        assert "conserves total volume" in " ".join(PathFlowVariable.__doc__.split())
