"""
Tests for DUO route choice models (duo, duo_logit, JAX duo_logit) and dynamic congestion pricing (toll).
Based on Kuwahara & Akamatsu (2001) Fig. 5 scenario.

Network: Freeway + Arterial with off-ramp
  1(Work) -> 4 -> 5 -> 6 -> 3(Residential)   [Freeway]
  1(Work) -> 2 -> 3(Residential)             [Arterial]
  5 -> 2                                     [Off-ramp]

OD: 1->2, 1->3 (time-varying)
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unsim import *


# ================================================================
# Scenario builders
# ================================================================

def _build_kuwahara(route_choice="duo", logit_scale=1/60, node_fifo="strict", duo_travel_time="instant"):
    """Build the Kuwahara & Akamatsu (2001) Fig. 5 network.

    Parameters
    ----------
    route_choice : str
        "duo", "duo_logit" or "duo_rl".
    logit_scale : float
        Scale parameter (1/s) for duo_logit and duo_rl (ignored for duo).
    node_fifo : str
        "strict" or "coarse".
    duo_travel_time : str
        "instant" or "average".
    """
    kwargs = {"tmax": 5*3600, "print_mode": 0, "route_choice": route_choice, "node_fifo": node_fifo,
              "duo_travel_time": duo_travel_time}
    if route_choice in ("duo_logit", "duo_rl"):
        kwargs["logit_scale"] = logit_scale
    W = World(**kwargs)

    W.addNode("1", -2, 0)
    W.addNode("2", 0, -1)
    W.addNode("3", 2, -1)
    W.addNode("4", -1, 1)
    W.addNode("5", 0.5, 1)
    W.addNode("6", 1.5, 1)

    link_data = [
        ("1", "4", 2,  0.05, 0.1, 450, 6000),
        ("4", "5", 16, 0.2,  0.8, 375, 6000),
        ("5", "6", 8,  0.1,  0.4, 250, 4000),
        ("6", "3", 2,  0.05, 0.1, 225, 3000),
        ("1", "2", 16, 0.4,  0.8, 450, 6000),
        ("2", "3", 12, 0.3,  0.6, 450, 6000),
        ("5", "2", 2,  0.05, 0.1, 450, 6000),
    ]
    for s, e, L, lw, lwp, km, fm in link_data:
        W.addLink(f"{s}_{e}", s, e, length=L*1000,
                  free_flow_speed=(L/lw)*1000/3600,
                  backward_wave_speed=(L/lwp)*1000/3600,
                  capacity=fm/3600)

    # Paper Fig. 5: q12 = 1000 (0 < t <= 1 h, 3 h < t), 2000 (1 < t <= 3 h);
    #               q13 = 2000 (0 < t <= 1 h, 3 h < t), 4000 (1 < t <= 3 h) veh/h
    W.adddemand("1", "2", 0, 3600, 1000/3600)
    W.adddemand("1", "2", 3600, 10800, 2000/3600)
    W.adddemand("1", "2", 10800, 5*3600, 1000/3600)
    W.adddemand("1", "3", 0, 3600, 2000/3600)
    W.adddemand("1", "3", 3600, 10800, 4000/3600)
    W.adddemand("1", "3", 10800, 5*3600, 2000/3600)
    return W


# ================================================================
# Python DUO tests
# ================================================================

class TestDUO:
    """Python DUO (hard route choice) tests."""

    def test_initial_freeflow_route(self):
        """Initially, all dest-3 traffic uses freeway (faster in free flow)."""
        W = _build_kuwahara("duo")
        W.exec_simulation()
        dt = W.DELTAT
        t_idx = int(1000 / dt)
        assert W.get_link("1_4").cum_arrival[min(t_idx, W.TSIZE)] > \
               W.get_link("1_2").cum_arrival[min(t_idx, W.TSIZE)]

    def test_route_switching(self):
        """After congestion, some traffic switches to arterial."""
        W = _build_kuwahara("duo")
        W.exec_simulation()
        assert W.get_link("1_2").cum_arrival[-1] > 100

    def test_flow_conservation(self):
        W = _build_kuwahara("duo")
        W.exec_simulation()
        W.analyzer.basic_analysis()
        total_demand = W.analyzer.trip_all
        total_absorbed = sum(n.absorbed_count for n in W.NODES)
        remaining = W.get_node("1").demand_queue + \
                    sum(l.cum_arrival[-1] - l.cum_departure[-1] for l in W.LINKS)
        assert equal_tolerance(total_absorbed + remaining, total_demand, rel_tol=0.1)


# ================================================================
# Python DUO logit tests
# ================================================================

class TestDUOLogit:
    """Python DUO logit (soft route choice) tests."""

    def test_initial_freeflow_route(self):
        """Most dest-3 traffic uses freeway initially (with logit leakage)."""
        W = _build_kuwahara("duo_logit")
        W.exec_simulation()
        dt = W.DELTAT
        t_idx = int(1000 / dt)
        assert W.get_link("1_4").cum_arrival[min(t_idx, W.TSIZE)] > \
               W.get_link("1_2").cum_arrival[min(t_idx, W.TSIZE)]

    def test_route_switching(self):
        W = _build_kuwahara("duo_logit")
        W.exec_simulation()
        assert W.get_link("1_2").cum_arrival[-1] > 100

    def test_flow_conservation(self):
        W = _build_kuwahara("duo_logit")
        W.exec_simulation()
        W.analyzer.basic_analysis()
        total_demand = W.analyzer.trip_all
        total_absorbed = sum(n.absorbed_count for n in W.NODES)
        remaining = W.get_node("1").demand_queue + \
                    sum(l.cum_arrival[-1] - l.cum_departure[-1] for l in W.LINKS)
        assert equal_tolerance(total_absorbed + remaining, total_demand, rel_tol=0.1)

    def test_high_scale_approaches_duo(self):
        """High logit_scale should approximate hard DUO."""
        W_duo = _build_kuwahara("duo")
        W_duo.exec_simulation()
        W_duo.analyzer.basic_analysis()

        W_logit = _build_kuwahara("duo_logit", logit_scale=1.0)
        W_logit.exec_simulation()
        W_logit.analyzer.basic_analysis()

        assert equal_tolerance(W_logit.analyzer.total_travel_time,
                               W_duo.analyzer.total_travel_time, rel_tol=0.3)

    def test_link_avg_density_travel_time_matches_world(self):
        """Link.instantaneous_travel_time(method="avg_density") equals the vectorized travel times of the route choice."""
        W = _build_kuwahara("duo_logit")
        W.exec_simulation()
        t = 2 * 3600
        tt_link = [link.instantaneous_travel_time(t, method="avg_density") for link in W.LINKS]
        tt_world = W._duo_link_tt(t)
        assert any(tt > 1.01 * link.length / link.u for tt, link in zip(tt_world, W.LINKS))
        np.testing.assert_allclose(tt_link, tt_world, rtol=1e-12)


# ================================================================
# Multi-commodity FIFO tests (Python)
# ================================================================

def _build_time_separated(node_fifo="strict"):
    """One link fed by two destinations in disjoint time windows, with a bottleneck on the first destination's outlink.

    O -> M (in), M -> D1 (o1, capacity 0.1), M -> D2 (o2).
    D1 vehicles enter during [0, 600), D2 vehicles during [600, 1200).
    Under FIFO no D2 vehicle can leave link "in" before all 180 D1 vehicles have left.
    """
    W = World(tmax=4000, deltat=10, print_mode=0, route_choice="duo", node_fifo=node_fifo, duo_travel_time="instant")
    for n in ["O", "M", "D1", "D2"]:
        W.addNode(n, 0, 0)
    W.addLink("in", "O", "M", length=3000, free_flow_speed=10, backward_wave_speed=5, capacity=0.5)
    W.addLink("o1", "M", "D1", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.1)
    W.addLink("o2", "M", "D2", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.5)
    W.adddemand("O", "D1", 0, 600, 0.3)
    W.adddemand("O", "D2", 600, 1200, 0.3)
    return W


def _build_general_node():
    """2-in 2-out node where each inlink carries a single destination.

    O1 -> X (in1), O2 -> X (in2), X -> D1 (o1), X -> D2 (o2, capacity 0.05).
    in1 carries only D1 vehicles, so the bottleneck on o2 must not block in1.
    """
    W = World(tmax=3000, deltat=10, print_mode=0, route_choice="duo", duo_travel_time="instant")
    for n in ["O1", "O2", "X", "D1", "D2"]:
        W.addNode(n, 0, 0)
    W.addLink("in1", "O1", "X", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.5)
    W.addLink("in2", "O2", "X", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.5)
    W.addLink("o1", "X", "D1", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.5)
    W.addLink("o2", "X", "D2", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.05)
    W.adddemand("O1", "D1", 0, 1000, 0.3)
    W.adddemand("O2", "D2", 0, 1000, 0.3)
    return W


def _build_origin_bottleneck():
    """Origin whose outlink capacity (0.5) is below the demand rate (1.0)."""
    W = World(tmax=2000, deltat=10, print_mode=0, route_choice="duo", duo_travel_time="instant")
    for n in ["O", "M", "D"]:
        W.addNode(n, 0, 0)
    W.addLink("a", "O", "M", length=1000, free_flow_speed=20, backward_wave_speed=5, capacity=0.5)
    W.addLink("b", "M", "D", length=1000, free_flow_speed=20, backward_wave_speed=5, capacity=0.2)
    W.adddemand("O", "D", 0, 1000, 1.0)
    return W


def _run_recording_supplies(W):
    """Run W and return the supply of every link at every timestep, shape (n_links, TSIZE)."""
    from unsim.unsim import Link
    rec = {}
    orig = Link.compute_supply

    def recording(link, t_index):
        S = orig(link, t_index)
        rec[(link.id, t_index)] = S
        return S

    Link.compute_supply = recording
    try:
        W.exec_simulation()
    finally:
        Link.compute_supply = orig
    return np.array([[rec[(l.id, t)] for t in range(W.TSIZE)] for l in W.LINKS])


def _inverse_cumulative(cum_agg, value):
    """Fractional timestep tau with cum_agg(tau) = value (piecewise linear inverse)."""
    cum_agg = np.asarray(cum_agg)
    j = int(np.searchsorted(cum_agg, value, side="right")) - 1
    j = min(max(j, 0), len(cum_agg) - 2)
    lo, hi = cum_agg[j], cum_agg[j + 1]
    frac = (value - lo) / (hi - lo) if hi > lo else 0.0
    return j + min(max(frac, 0.0), 1.0)


class TestFIFO:
    """Per-destination departures follow N_D^s(t) = N_U^s(tau(t)) with N_U(tau(t)) = N_D(t)."""

    def test_time_separated_destinations_depart_in_order(self):
        W = _build_time_separated()
        W.exec_simulation()
        link = W.get_link("in")
        cd1 = np.asarray(link.cum_departure_d["D1"])
        cd2 = np.asarray(link.cum_departure_d["D2"])
        # Every D2 departure happens after all 180 D1 vehicles have departed
        assert np.all(cd1[cd2 > 1e-6] > 180 - 1e-6)
        assert cd2[-1] > 100
        assert abs(W.get_node("D1").absorbed_count - 180) < 1e-6
        assert abs(W.get_node("D2").absorbed_count - 180) < 1e-6

    @pytest.mark.parametrize("route_choice", ["duo", "duo_logit"])
    def test_species_conservation(self, route_choice):
        """N_D^s <= N_U^s for every destination, and per-destination curves sum to the aggregate."""
        W = _build_kuwahara(route_choice)
        W.exec_simulation()
        for link in W.LINKS:
            ca = np.array([link.cum_arrival_d[d] for d in W._destinations])
            cd = np.array([link.cum_departure_d[d] for d in W._destinations])
            assert np.all(cd <= ca + 1e-6)
            np.testing.assert_allclose(ca.sum(axis=0), link.cum_arrival, atol=1e-6)
            np.testing.assert_allclose(cd.sum(axis=0), link.cum_departure, atol=1e-6)

    @pytest.mark.parametrize("route_choice", ["duo", "duo_logit"])
    def test_fifo_invariant(self, route_choice):
        """Departure composition equals the arrival composition at the matching cumulative rank."""
        W = _build_kuwahara(route_choice)
        W.exec_simulation()
        for link in W.LINKS:
            ca = np.array([link.cum_arrival_d[d] for d in W._destinations])
            for t in range(0, W.TSIZE + 1, max(1, W.TSIZE // 50)):
                tau = _inverse_cumulative(link.cum_arrival, link.cum_departure[t])
                j = int(tau)
                frac = tau - j
                expected = ca[:, j] * (1 - frac) + ca[:, min(j + 1, W.TSIZE)] * frac
                actual = np.array([link.cum_departure_d[d][t] for d in W._destinations])
                np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_general_node_per_inlink_turning_fractions(self):
        W = _build_general_node()
        W.exec_simulation()
        assert abs(W.get_node("D1").absorbed_count - 300) < 1e-6
        assert W.get_node("D2").absorbed_count < 200

    def test_origin_supply_respected(self):
        W = _build_origin_bottleneck()
        W.exec_simulation()
        a = W.get_link("a")
        inflow = np.diff(np.asarray(a.cum_arrival)) / W.DELTAT
        assert inflow.max() <= 0.5 + 1e-9
        on_links = sum(l.cum_arrival[-1] - l.cum_departure[-1] for l in W.LINKS)
        total = W.get_node("O").demand_queue + on_links + W.get_node("D").absorbed_count
        assert abs(total - 1000) < 1e-6

    def test_inm_fifo_front_of_cohort_sets_the_flow(self):
        """The node model follows the composition of the vehicles that leave, not of the whole cohort.

        Cohort of 10 vehicles in two segments of 5; outlink a has supply 2, outlink b is free.
        Front segment to a: 2 vehicles leave, all into a.
        Front segment to b: the 5 vehicles to b and 2 of the vehicles to a leave.
        """
        from unsim.unsim import _inm_fifo
        ends = np.array([[5.0, 10.0]])
        to_a, to_b = [1.0, 0.0], [0.0, 1.0]
        q_in, q_out = _inm_fifo(ends, np.array([[to_a, to_b]]), [1.0], [2.0, 100.0], 1e10)
        np.testing.assert_allclose(q_in, [2.0])
        np.testing.assert_allclose(q_out, [2.0, 0.0])
        q_in, q_out = _inm_fifo(ends, np.array([[to_b, to_a]]), [1.0], [2.0, 100.0], 1e10)
        np.testing.assert_allclose(q_in, [7.0])
        np.testing.assert_allclose(q_out, [2.0, 5.0])

    def test_cohort_segments_split_and_single(self):
        """A cohort of 5 vehicles to outlink a followed by 5 to outlink b, with supply 2 on a.

        Two segments: the node model sees the front segment and 2 vehicles leave.
        One segment (fifo_segments=1): the node model sees the mean composition (1/2, 1/2) and 4 vehicles leave.
        """
        from unsim.unsim import _cohort_segments, _inm_fifo
        cum_d = np.array([[0.0, 5.0, 5.0], [0.0, 0.0, 5.0]])  # (n_dests, T+1)
        cum_agg = cum_d.sum(axis=0)
        P = np.eye(2)
        for n_seg, tf_expected, q_expected in ((2, [[1.0, 0.0], [0.0, 1.0]], 2.0), (1, [[0.5, 0.5]], 4.0)):
            ends, tf = _cohort_segments(cum_agg, cum_d, 0.0, np.zeros(2), 10.0, 1.0, 2, P, n_seg)
            np.testing.assert_allclose(ends, [5.0, 10.0][2 - n_seg:])
            np.testing.assert_allclose(tf, tf_expected)
            q_in, _ = _inm_fifo(ends[None], tf[None], [1.0], [2.0, 100.0], 1e10)
            np.testing.assert_allclose(q_in, [q_expected])

    def test_invalid_fifo_segments(self):
        with pytest.raises(ValueError):
            World(tmax=100, print_mode=0, route_choice="duo", fifo_segments=0, duo_travel_time="instant")

    def test_invalid_route_choice(self):
        with pytest.raises(ValueError, match="route_choice"):
            World(tmax=100, print_mode=0, route_choice="duo_typo")
        assert World(tmax=100, print_mode=0, route_choice=None).ROUTE_CHOICE == "duo_logit"

    @pytest.mark.parametrize("scenario", ["time_separated", "general_node", "kuwahara_duo", "kuwahara_logit", "grid_logit"])
    def test_inflow_within_supply(self, scenario):
        """No link receives more than its supply, also in the steps in which the destination composition of a cohort changes."""
        W = _EQUIV_SCENARIOS[scenario]()
        supplies = _run_recording_supplies(W)
        inflow = np.diff(np.array([l.cum_arrival for l in W.LINKS]), axis=1) / W.DELTAT
        assert np.all(inflow <= supplies + 1e-9)

    def test_intermediate_destination_does_not_consume_outlink_supply(self):
        """Absorbed vehicles at an intermediate destination do not consume outlink supply or trigger equal-split blocking."""
        from unsim.unsim import _cohort_segments, _inm_fifo

        # Unit check: dest 0 is absorbed at this node (P[0, :] = 0), dest 1 goes to outlink 0 (P[1, 0] = 1).
        P = np.array([[0.0, 0.0], [1.0, 0.0]])
        cum_agg = np.array([0.0, 10.0])
        # 50% absorbed, 50% to outlink 0 -> tf = [0.5, 0.0]
        cum_d_mix = np.array([[0.0, 5.0], [0.0, 5.0]])
        ends, tf = _cohort_segments(cum_agg, cum_d_mix, 0.0, np.zeros(2), 1.0, 1.0, 1, P, 4)
        np.testing.assert_allclose(tf[0], [0.5, 0.0])
        # Supply = 0.5 equals through-demand (0.5): all 1.0 veh/s exits freely
        q_in, q_out = _inm_fifo(ends[None], tf[None], [1.0], [0.5, 1.0], 1e10)
        np.testing.assert_allclose(q_in, [1.0])
        np.testing.assert_allclose(q_out, [0.5, 0.0])
        # Supply = 0.3 < 0.5: FIFO caps outflow at 0.3 / 0.5 = 0.6 veh/s so outlink 0 uses 100% of supply 0.3
        q_in, q_out = _inm_fifo(ends[None], tf[None], [1.0], [0.3, 1.0], 1e10)
        np.testing.assert_allclose(q_in, [0.6])
        np.testing.assert_allclose(q_out, [0.3, 0.0])

        # 100% absorbed inlink 0 alongside congested through-inlink 1 (dest 1 -> outlink 0, supply 0.3):
        # inlink 0 must have tf = [0, 0], exit at full demand 0.4, and not steal supply from inlink 1.
        cum_d_abs = np.array([[0.0, 10.0], [0.0, 0.0]])
        cum_d_thr = np.array([[0.0, 0.0], [0.0, 10.0]])
        ends0, tf0 = _cohort_segments(cum_agg, cum_d_abs, 0.0, np.zeros(2), 0.4, 1.0, 1, P, 4)
        ends1, tf1 = _cohort_segments(cum_agg, cum_d_thr, 0.0, np.zeros(2), 0.8, 1.0, 1, P, 4)
        np.testing.assert_allclose(tf0[0], [0.0, 0.0])
        np.testing.assert_allclose(tf1[0], [1.0, 0.0])
        q_in, q_out = _inm_fifo(
            np.stack([ends0, ends1]), np.stack([tf0, tf1]), [1.0, 1.0], [0.3, 0.0], 1e10
        )
        np.testing.assert_allclose(q_in, [0.4, 0.3])
        np.testing.assert_allclose(q_out, [0.3, 0.0])

        # End-to-end simulation check: 50% A->B (absorbed) + 50% A->C (through) with cap(BC)=0.5 builds no queue on AB
        for rc in ("duo", "duo_logit", "duo_rl"):
            W = World(tmax=600, deltat=20, print_mode=0, route_choice=rc,
                      logit_scale=1/60, node_fifo="strict", duo_travel_time="instant")
            W.addNode("A", 0, 0)
            W.addNode("B", 1, 0)
            W.addNode("C", 2, 0)
            W.addLink("AB", "A", "B", length=400, free_flow_speed=20, capacity=1.5)
            W.addLink("BC", "B", "C", length=400, free_flow_speed=20, capacity=0.5)
            W.adddemand("A", "B", 0, 300, 0.5)
            W.adddemand("A", "C", 0, 300, 0.5)
            W.exec_simulation()
            ab = W.get_link("AB")
            bc = W.get_link("BC")
            out_ab = np.diff(ab.cum_departure) / W.DELTAT
            in_bc = np.diff(bc.cum_arrival) / W.DELTAT
            np.testing.assert_allclose(out_ab[5:15], 1.0, atol=1e-6)
            np.testing.assert_allclose(in_bc[5:15], 0.5, atol=1e-6)


# ================================================================
# JAX DUO logit tests
# ================================================================

try:
    import jax
    import jax.numpy as jnp
    from unsim.unsim_diff import world_to_jax, simulate_duo, total_travel_time, rl_route_prob
    HAS_JAX = True
except (ImportError, RuntimeError):
    HAS_JAX = False


class TestCoarse:
    """node_fifo="coarse": lightweight proportional allocation (no FIFO guarantee)."""

    def test_invalid_option(self):
        with pytest.raises(ValueError):
            World(tmax=100, print_mode=0, route_choice="duo", node_fifo="loose", duo_travel_time="instant")

    @pytest.mark.parametrize("route_choice", ["aon", "duo", "duo_multipoint", "duo_logit"])
    def test_runs_and_conserves(self, route_choice):
        W = _build_kuwahara(route_choice, node_fifo="coarse")
        W.exec_simulation()
        W.analyzer.basic_analysis()
        for link in W.LINKS:
            ca = np.array([link.cum_arrival_d[d] for d in W._destinations])
            cd = np.array([link.cum_departure_d[d] for d in W._destinations])
            np.testing.assert_allclose(ca.sum(axis=0), link.cum_arrival, atol=1e-6)
            np.testing.assert_allclose(cd.sum(axis=0), link.cum_departure, atol=1e-6)
        remaining = sum(n.demand_queue for n in W.NODES) + \
            sum(l.cum_arrival[-1] - l.cum_departure[-1] for l in W.LINKS)
        assert abs(W.analyzer.trip_completed + remaining - W.analyzer.trip_all) < 1e-3

    def test_coarse_departs_out_of_order(self):
        """In the time-separated scenario, coarse lets D2 vehicles leave before all D1 vehicles."""
        W = _build_time_separated(node_fifo="coarse")
        W.exec_simulation()
        link = W.get_link("in")
        cd1 = np.asarray(link.cum_departure_d["D1"])
        cd2 = np.asarray(link.cum_departure_d["D2"])
        assert np.any((cd2 > 1e-6) & (cd1 < 180 - 1.0))

    def test_strict_is_default(self):
        W = World(tmax=100, print_mode=0, route_choice="duo", duo_travel_time="instant")
        assert W.NODE_FIFO == "strict"


def _build_two_degree_groups():
    """Feed a six-way merge from both single-exit and split origins."""
    W = World(tmax=1200, deltat=10, print_mode=0, route_choice="duo_logit", duo_travel_time="instant")
    W.addNode("M", 1, 0)
    W.addNode("D", 2, 0)
    for i in range(6):
        W.addNode(str(i), 0, i)
        W.addLink(str(i), str(i), "M", length=1000, free_flow_speed=20, capacity=0.6)
        W.adddemand(str(i), "D", 0, 500, 0.2)
    W.addLink("exit", "M", "D", length=1000, free_flow_speed=20, capacity=0.7)
    W.addLink("bypass", "0", "D", length=2500, free_flow_speed=20, capacity=0.6)
    return W


def _build_grid_logit():
    W = _build_grid()
    W.ROUTE_CHOICE = "duo_logit"
    W.set_logit_scale(1/60)
    return W


def _single_segment(build):
    """Scenario builder with fifo_segments = 1 (each sending cohort is one segment)."""
    def build_single():
        W = build()
        W.FIFO_SEGMENTS = 1
        return W
    return build_single


_EQUIV_SCENARIOS = {
    "kuwahara_duo": lambda: _build_kuwahara("duo"),
    "kuwahara_logit": lambda: _build_kuwahara("duo_logit"),
    "time_separated": _build_time_separated,
    "general_node": _build_general_node,
    "origin_bottleneck": _build_origin_bottleneck,
    "two_degree_groups": _build_two_degree_groups,
    "grid_duo": lambda: _build_grid(),  # defined below
    "grid_logit": _build_grid_logit,
    "time_separated_1seg": _single_segment(_build_time_separated),
    "kuwahara_logit_1seg": _single_segment(lambda: _build_kuwahara("duo_logit")),
    "grid_logit_1seg": _single_segment(_build_grid_logit),
    "kuwahara_rl": lambda: _build_kuwahara("duo_rl"),
    "grid_rl": lambda: _build_grid_rl(),  # defined below
}


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
class TestFIFOJAX:
    """JAX DUO reproduces the Python reference implementation (same algorithm, float32)."""

    @pytest.mark.parametrize("scenario", list(_EQUIV_SCENARIOS))
    def test_matches_python(self, scenario):
        """Differentiable and forward-only JAX runs against one Python run of the scenario."""
        build = _EQUIV_SCENARIOS[scenario]
        W = build()
        W.exec_simulation()
        W.analyzer.basic_analysis()
        ca_py = np.array([l.cum_arrival for l in W.LINKS])
        cd_py = np.array([l.cum_departure for l in W.LINKS])
        cad_py = np.array([[l.cum_arrival_d[d] for d in W._destinations] for l in W.LINKS])
        cdd_py = np.array([[l.cum_departure_d[d] for d in W._destinations] for l in W.LINKS])
        absorbed_py = np.array([n.absorbed_count for n in W.NODES])

        params, config = world_to_jax(build())
        tol = 1e-5 * ca_py.max()
        for differentiable in (True, False):
            msg = f"differentiable={differentiable}"
            state = simulate_duo(params, config, differentiable=differentiable)
            np.testing.assert_allclose(np.asarray(state.cum_arrival), ca_py, atol=tol, err_msg=msg)
            np.testing.assert_allclose(np.asarray(state.cum_departure), cd_py, atol=tol, err_msg=msg)
            np.testing.assert_allclose(np.asarray(state.cum_arrival_d), cad_py, atol=tol, err_msg=msg)
            np.testing.assert_allclose(np.asarray(state.cum_departure_d), cdd_py, atol=tol, err_msg=msg)
            np.testing.assert_allclose(np.asarray(state.absorbed_count), absorbed_py, atol=tol, err_msg=msg)
            assert equal_tolerance(float(total_travel_time(state, config)), W.analyzer.total_travel_time, rel_tol=0.3), msg

    def test_lookup_derivative_follows_rank(self):
        """The derivatives of the FIFO lookup sum over destinations to the derivative of the rank.

        The rank is on a grid point, at the end of the written range and on a plateau, where the clip, the endpoint branch and the flat-segment branch of the value would give other derivatives.
        On the plateau the derivative follows the composition of the last arrivals.
        """
        from unsim.unsim import _fifo_lookup
        from unsim.unsim_diff import _fifo_lookup_batch
        # increments (step, row, destination); rows 0 and 1 share a curve, row 2 is flat from step 3 on
        inc = np.zeros((7, 3, 2), dtype=np.float32)
        inc[:, 0] = inc[:, 1] = [[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [0, 2], [1, 0]]
        inc[:3, 2] = [[1, 0], [0, 1], [0, 2]]
        cum_d = np.concatenate([np.zeros((1, 3, 2), np.float32), np.cumsum(inc, axis=0)])  # (T+1, n, k)
        cum_agg = cum_d.sum(axis=2).T
        t_max = 6
        values = cum_agg[[0, 1, 2], [3, t_max, t_max]]
        rng = np.random.default_rng(0)
        t_d = rng.normal(size=cum_d.shape).astype(np.float32)
        t_d[0] = 0.0
        t_v = rng.normal(size=3).astype(np.float32)
        y, ty = jax.jvp(lambda a, d, v: _fifo_lookup_batch(a, d, v, t_max),
                        (jnp.asarray(cum_agg), jnp.asarray(cum_d), jnp.asarray(values)),
                        (jnp.asarray(t_d.sum(axis=2).T), jnp.asarray(t_d), jnp.asarray(t_v)))
        for i in range(3):
            ref = _fifo_lookup(cum_agg[i].astype(np.float64), cum_d[:, i, :].T.astype(np.float64), float(values[i]), t_max)
            np.testing.assert_allclose(np.asarray(y[i]), ref, atol=1e-6)
        np.testing.assert_allclose(np.asarray(ty.sum(axis=1)), t_v, atol=1e-5)
        # plateau row: lo is at step t_max - 1, and the last arrivals (step 2 to 3) are all of destination 2
        t_lo = t_d[t_max - 1, 2]
        np.testing.assert_allclose(np.asarray(ty[2]), t_lo + np.array([0.0, 1.0]) * (t_v[2] - t_lo.sum()), atol=1e-5)

    def test_inm_fifo_matches_python(self):
        """The JAX node model on FIFO segments reproduces ``unsim._inm_fifo`` on random nodes (3 inlinks, 3 outlinks, 4 segments)."""
        from unsim.unsim import _inm_fifo
        from unsim.unsim_diff import _inm_fifo_batch
        rng = np.random.default_rng(0)
        solve = jax.jit(_inm_fifo_batch)
        for _ in range(50):
            ends = np.cumsum(rng.uniform(0.0, 0.3, size=(3, 4)) * (rng.uniform(size=(3, 4)) < 0.8), axis=1)
            tf = rng.dirichlet(np.ones(4), size=(3, 4))[:, :, :3] * (rng.uniform(size=(3, 4, 3)) < 0.7)
            alpha = rng.uniform(0.5, 2.0, size=3)
            sup = rng.uniform(0.0, 0.6, size=3)
            q_py, _ = _inm_fifo(ends, tf, alpha, sup, 1e10)
            q_jax = solve(jnp.asarray(ends, jnp.float32)[None], jnp.asarray(tf, jnp.float32)[None], jnp.asarray(alpha, jnp.float32)[None],
                          jnp.asarray(sup, jnp.float32)[None], jnp.full(1, 1e10, jnp.float32), jnp.ones((1, 3), bool), jnp.ones((1, 3), bool))[0]
            np.testing.assert_allclose(np.asarray(q_jax), q_py, atol=1e-5)

    def test_fifo_search_rounded_plateau(self):
        """Count every qualifying sample despite a one-ulp drop on a plateau."""
        from unsim.unsim_diff import _fifo_search
        curves = np.full((1, 361), 20000, dtype=np.float32)
        curves[0, 0] = 0
        curves[0, 150] = np.nextafter(curves[0, 150], np.float32(0))
        np.testing.assert_array_equal(_fifo_search(curves, curves[:, 150], 200), [2])
        np.testing.assert_array_equal(_fifo_search(curves, curves[:, 1], 200, right=False), [2])

    @pytest.mark.parametrize("width", [8, 128, 129, 256, 361])
    def test_fifo_search_prefix(self, width):
        """Compare both insertion rules on plateaus and at the ends of partially written curves."""
        from unsim.unsim_diff import _fifo_search
        rng = np.random.default_rng(21)
        curves = rng.integers(0, 3, (32, width)).cumsum(axis=1).astype(np.float32)
        search = jax.jit(_fifo_search, static_argnames=("right",))
        for t in (0, 1, width // 2, width - 1):
            values = curves[np.arange(len(curves)), rng.integers(t + 1, size=len(curves))]
            values[:2] = [-1, curves.max() + 1]
            prefix = curves.copy()
            prefix[:, t + 1:] = 0
            for right in (True, False):
                expected = [np.searchsorted(row[:t + 1], v, side="right" if right else "left") for row, v in zip(prefix, values)]
                np.testing.assert_array_equal(search(prefix, values, t, right=right), expected)

    def test_single_exit_origin_flow(self):
        """Match the segmented INM and its derivatives at empty, blocked and tied queues."""
        from unsim.unsim_diff import _inm_fifo_batch, _single_exit_origin_flow
        inputs = jnp.array([[0., 2., 3.], [1e-11, 2., 3.], [2., 0., 3.], [2., 3., 0.],
                            [2., 2., 3.], [2., 3., 2.], [3., 2., 2.], [3., 1., 2.],
                            [3., 2., 1.], [1., 2., 3.], [3., 1.5, 2.]], dtype=jnp.float32)

        def reference(x):
            """Solve one virtual inlink with four equal segments."""
            d, s, cap = x.T
            ends = d[:, None, None] * jnp.arange(1, 5) / 4
            active = jnp.ones((len(x), 1), dtype=bool)
            return _inm_fifo_batch(ends, jnp.ones_like(ends[..., None]), jnp.ones_like(d[:, None]),
                                   s[:, None], cap, active, active)[:, 0]

        def direct(x):
            """Solve each queue directly."""
            return _single_exit_origin_flow(*x.T)

        np.testing.assert_allclose(direct(inputs), reference(inputs))
        np.testing.assert_allclose(jax.grad(lambda x: direct(x).sum())(inputs),
                                   jax.grad(lambda x: reference(x).sum())(inputs), atol=1e-6)

    def test_inm_fifo_zero_demand_derivative(self):
        """An inlink without demand sends nothing, and its outflow has the derivative of its demand unless an outlink has no supply."""
        from unsim.unsim_diff import _inm_fifo_batch
        tf = jnp.ones((1, 1, 4, 1), jnp.float32)

        def outflow(demand, supply):
            return _inm_fifo_batch(jnp.full((1, 1, 4), demand), tf, jnp.ones((1, 1), jnp.float32), supply[None, None], jnp.full(1, 1e10, jnp.float32),
                                   jnp.ones((1, 1), bool), jnp.ones((1, 1), bool))[0, 0]

        for supply, expected in ((0.5, 1.0), (0.0, 0.0)):
            q, g = jax.value_and_grad(outflow)(jnp.float32(0.0), jnp.float32(supply))
            assert float(q) == 0.0
            assert float(g) == expected

    def test_inm_fifo_coinciding_segment_ends(self):
        """Segment ends of two inlinks that coincide before an outlink fills do not affect the derivatives.

        Both inlinks send a first segment to outlink a and then a second segment to outlink b, with equal priorities.
        Outlink b fills at the step theta with (theta - e0) + (theta - e1) = supply of b, where e0 and e1 are the ends of the first segments.
        Both outflows equal theta, so that their derivatives with respect to e0 and to the supply are 1/2, also where e0 = e1.
        """
        from unsim.unsim_diff import _inm_fifo_batch
        tf = jnp.asarray(np.array([[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]], np.float32))[None]

        def outflows(first_end, supply_b):
            ends = jnp.stack([jnp.stack([first_end, jnp.float32(0.5)]), jnp.array([0.125, 0.5], jnp.float32)])[None]
            return _inm_fifo_batch(ends, tf, jnp.ones((1, 2), jnp.float32), jnp.stack([jnp.float32(10.0), supply_b])[None],
                                   jnp.full(1, 1e10, jnp.float32), jnp.ones((1, 2), bool), jnp.ones((1, 2), bool))[0]

        q = outflows(jnp.float32(0.125), jnp.float32(0.25))
        np.testing.assert_allclose(np.asarray(q), [0.25, 0.25], atol=1e-6)
        for jac in (jax.jacfwd, jax.jacrev):
            d_end, d_sup = jac(outflows, argnums=(0, 1))(jnp.float32(0.125), jnp.float32(0.25))
            np.testing.assert_allclose(np.asarray(d_end), [0.5, 0.5], atol=1e-6)
            np.testing.assert_allclose(np.asarray(d_sup), [0.5, 0.5], atol=1e-6)

    def test_cohort_segments_end_on_grid_value(self):
        """A sending cohort that ends on a grid value of the arrival curve ends in the arrival segment before it.

        The segment that ends there takes the derivative of the demand, and the per-destination counts at the end of the cohort take the derivative of the composition before the grid value.
        """
        from unsim.unsim_diff import _cohort_segments_batch
        inc = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)  # two steps of destination 1, then two of destination 2
        cum_d = np.concatenate([np.zeros((1, 2), np.float32), np.cumsum(inc, axis=0)])[:, None, :]  # (T+1, n, k)
        cum_agg = cum_d.sum(axis=2).T
        (ends, counts), (t_ends, t_counts) = jax.jvp(
            lambda d: _cohort_segments_batch(jnp.asarray(cum_agg), jnp.asarray(cum_d), jnp.array([0.0]), jnp.zeros((1, 2)),
                                             d, 1.0, 4, 4),
            (jnp.array([2.0]),), (jnp.array([1.0]),))
        np.testing.assert_allclose(np.asarray(ends[0, :2]), [1.0, 2.0])
        np.testing.assert_allclose(np.asarray(t_ends[0, :2]), [0.0, 1.0])
        np.testing.assert_allclose(np.asarray(ends[0, -1]), 2.0)
        np.testing.assert_allclose(np.asarray(counts[0, :2]), [[1.0, 0.0], [1.0, 0.0]])
        np.testing.assert_allclose(np.asarray(counts[0, -1]), [0.0, 0.0])
        np.testing.assert_allclose(np.asarray(t_counts[0, -1]), [1.0, 0.0])

    def test_cohort_boundary_derivative_within_one_sided(self):
        """d TTT / d q* of link "in" (time-separated scenario) lies between the float64 one-sided differences.

        At t = 2050 s the sending cohort of "in" ends exactly at the last D1 vehicle (rank 180, a grid value of the arrival curve).
        Taking the composition after it (D2 vehicles) gave -63179, outside [D-, D+] = [-62895.5, 81.3].
        """
        def ttt_np(dq):
            W = World(tmax=4000, deltat=10, print_mode=0, route_choice="duo", node_fifo="strict", duo_travel_time="instant")
            for n in ["O", "M", "D1", "D2"]:
                W.addNode(n, 0, 0)
            q = 0.5 + dq  # kappa = 0.15 fixed, w derived as in Params
            W.addLink("in", "O", "M", length=3000, free_flow_speed=10, backward_wave_speed=10 * q / (1.5 - q), capacity=q)
            W.addLink("o1", "M", "D1", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.1)
            W.addLink("o2", "M", "D2", length=1000, free_flow_speed=10, backward_wave_speed=5, capacity=0.5)
            W.adddemand("O", "D1", 0, 600, 0.3)
            W.adddemand("O", "D2", 600, 1200, 0.3)
            W.exec_simulation()
            ts = W.TSIZE
            v = sum(np.sum(np.asarray(l.cum_arrival, np.float64)[:ts] - np.asarray(l.cum_departure, np.float64)[:ts]) for l in W.LINKS)
            v += sum(np.sum(np.asarray(n.demand_queue_history, np.float64)[:ts]) for n in W.NODES)
            return v * W.DELTAT

        eps = 1e-6
        f0 = ttt_np(0.0)
        d_plus, d_minus = (ttt_np(eps) - f0) / eps, (f0 - ttt_np(-eps)) / eps
        params, config = world_to_jax(_build_time_separated())
        grads = jax.grad(lambda p: total_travel_time(simulate_duo(p, config), config))(params)
        assert jnp.all(jnp.isfinite(grads.od_demand_rate))
        assert jnp.all(jnp.isfinite(grads.q_star))
        assert float(jnp.abs(grads.q_star).max()) > 0.0
        g = float(grads.q_star[0])
        tol = 1e-4 * max(abs(d_plus), abs(d_minus)) + 0.5
        assert min(d_plus, d_minus) - tol <= g <= max(d_plus, d_minus) + tol, (g, d_plus, d_minus)


def _build_general_node_coarse():
    W = _build_general_node()
    W.NODE_FIFO = "coarse"
    return W


def _build_origin_bottleneck_coarse():
    W = _build_origin_bottleneck()
    W.NODE_FIFO = "coarse"
    return W


def _build_merge(node_fifo):
    """Y-shaped merge whose congestion spills back into the vertical queue of orig2, which empties after its demand ends.

    orig1 -> merge (link1), orig2 -> merge (link2), merge -> dest (link3).

    Parameters
    ----------
    node_fifo : str
        "strict" or "coarse".

    Returns
    -------
    World
    """
    W = World(tmax=2000, deltat=5, print_mode=0, route_choice="duo", node_fifo=node_fifo, duo_travel_time="instant")
    for n, x, y in (("orig1", 0, 0), ("orig2", 0, 2), ("merge", 1, 1), ("dest", 2, 1)):
        W.addNode(n, x, y)
    for name, a, b in (("link1", "orig1", "merge"), ("link2", "orig2", "merge"), ("link3", "merge", "dest")):
        W.addLink(name, a, b, length=1000, free_flow_speed=20, backward_wave_speed=5, capacity=0.8)
    W.adddemand("orig1", "dest", 0, 1000, 0.45)
    W.adddemand("orig2", "dest", 400, 1000, 0.6)
    return W


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
class TestCoarseJAX:
    """JAX node_fifo="coarse" reproduces the Python coarse model."""

    # The time-separated scenario is excluded: the coarse model overshoots the downstream supply there and float32/float64 differences grow exponentially.
    @pytest.mark.parametrize("build", [
        lambda: _build_kuwahara("duo", node_fifo="coarse"),
        lambda: _build_kuwahara("duo_multipoint", node_fifo="coarse"),
        lambda: _build_kuwahara("duo_logit", node_fifo="coarse"),
        _build_general_node_coarse,
        _build_origin_bottleneck_coarse,
    ], ids=["kuwahara_duo", "kuwahara_multipoint", "kuwahara_logit", "general_node", "origin_bottleneck"])
    def test_matches_python(self, build):
        """Differentiable and forward-only JAX runs against one Python run of the scenario."""
        W = build()
        W.exec_simulation()
        ca_py = np.array([l.cum_arrival for l in W.LINKS])
        cd_py = np.array([l.cum_departure for l in W.LINKS])
        cdd_py = np.array([[l.cum_departure_d[d] for d in W._destinations] for l in W.LINKS])
        params, config = world_to_jax(build())
        assert config.node_fifo == "coarse"
        tol = 1e-5 * ca_py.max()
        for differentiable in (True, False):
            msg = f"differentiable={differentiable}"
            state = simulate_duo(params, config, differentiable=differentiable)
            np.testing.assert_allclose(np.asarray(state.cum_arrival), ca_py, atol=tol, err_msg=msg)
            np.testing.assert_allclose(np.asarray(state.cum_departure), cd_py, atol=tol, err_msg=msg)
            np.testing.assert_allclose(np.asarray(state.cum_departure_d), cdd_py, atol=tol, err_msg=msg)

    def test_grad_finite(self):
        params, config = world_to_jax(_build_kuwahara("duo_logit", node_fifo="coarse"))
        g = jax.grad(lambda p: total_travel_time(simulate_duo(p, config), config))(params)
        assert jnp.all(jnp.isfinite(g.od_demand_rate))
        assert float(jnp.abs(g.q_star).max()) > 0.0

    @pytest.mark.parametrize("node_fifo", ["strict", "coarse"])
    def test_origin_queue_end_conserves_tangent(self, node_fifo):
        """Vehicles added to orig2's demand all enter link2 in the linearization (forward and reverse mode).

        The vertical queue of orig2 empties in a step without demand.
        There the coarse composition share is 0 (0/0), which used to keep the derivative of the queued vehicles in the queue (derivative 0, not 600).
        """
        params, config = world_to_jax(_build_merge(node_fifo))

        def entered(x):
            od = params.od_demand_rate.at[1, 0, 80:200].add(x)  # orig2 -> dest, t in [400, 1000)
            return simulate_duo(params._replace(od_demand_rate=od), config).cum_arrival[1, -1]

        added = config.deltat * 120
        _, dn = jax.jvp(entered, (0.0,), (1.0,))
        assert abs(float(dn) - added) < 1e-3 * added
        assert abs(float(jax.grad(entered)(0.0)) - added) < 1e-3 * added

    @pytest.mark.parametrize("node_fifo", ["strict", "coarse"])
    @pytest.mark.parametrize("differentiable", [True, False])
    def test_aon_matches_python(self, node_fifo, differentiable):
        """Python "aon" (routes frozen at free flow) reproduces simulate_aon."""
        from unsim.unsim_diff import simulate_aon
        W = _build_kuwahara("aon", node_fifo=node_fifo)
        W.exec_simulation()
        ca_py = np.array([l.cum_arrival for l in W.LINKS])
        cd_py = np.array([l.cum_departure for l in W.LINKS])
        params, config = world_to_jax(_build_kuwahara("aon", node_fifo=node_fifo))
        state = simulate_aon(params, config, differentiable=differentiable)
        tol = 1e-5 * ca_py.max()
        np.testing.assert_allclose(np.asarray(state.cum_arrival), ca_py, atol=tol)
        np.testing.assert_allclose(np.asarray(state.cum_departure), cd_py, atol=tol)

    @pytest.mark.parametrize("node_fifo", ["strict", "coarse"])
    @pytest.mark.parametrize("route_choice", ["duo_logit", "duo_rl"])
    def test_intermediate_destination_total_count_tf_and_grad(self, node_fifo, route_choice):
        """JAX matches Python with total-count tf normalization at intermediate destinations, and AD matches FD."""
        W = World(tmax=900, deltat=30, print_mode=0, route_choice=route_choice,
                  logit_scale=1/60, node_fifo=node_fifo, duo_travel_time="average",
                  rl_gamma_adj=1.0, rl_n_iter=100)
        W.addNode("A", 0, 0)
        W.addNode("E", 0, 1)
        W.addNode("B", 1, 0)
        W.addNode("C", 2, 0)
        W.addNode("D", 2, 1)
        W.addLink("AB", "A", "B", length=600, free_flow_speed=20, capacity=1.5)
        W.addLink("EB", "E", "B", length=600, free_flow_speed=20, capacity=1.5)
        W.addLink("BC", "B", "C", length=600, free_flow_speed=20, capacity=0.4)
        W.addLink("BD", "B", "D", length=600, free_flow_speed=20, capacity=1.0)
        W.addLink("DC", "D", "C", length=600, free_flow_speed=20, capacity=1.0)
        W.adddemand("A", "B", 0, 450, 0.4)
        W.adddemand("E", "B", 0, 450, 0.3)
        W.adddemand("E", "C", 0, 450, 0.6)
        W.adddemand("E", "D", 0, 450, 0.2)

        params, config = world_to_jax(W)
        state_jax = simulate_duo(params, config, differentiable=False)
        W.exec_simulation()
        ca_py = np.stack([l.cum_arrival for l in W.LINKS])
        cd_py = np.stack([l.cum_departure for l in W.LINKS])
        np.testing.assert_allclose(np.asarray(state_jax.cum_arrival), ca_py, atol=1e-2)
        np.testing.assert_allclose(np.asarray(state_jax.cum_departure), cd_py, atol=1e-2)

        if node_fifo == "strict":
            out_ab = np.diff(W.get_link("AB").cum_departure) / W.DELTAT
            np.testing.assert_allclose(out_ab[3:15], 0.4, atol=1e-6)

        toll0 = jnp.zeros((config.n_dests, config.n_links, config.n_toll_steps), dtype=jnp.float32)
        p_dest = params._replace(toll=toll0)
        z = jnp.array(np.random.default_rng(11).normal(size=toll0.shape), dtype=jnp.float32)
        f = jax.jit(lambda s: total_travel_time(
            simulate_duo(p_dest._replace(toll=toll0 + s * z), config, differentiable=True), config))
        g_ad = float(jax.grad(f)(0.0))
        _, g_jvp = jax.jvp(f, (0.0,), (1.0,))
        np.testing.assert_allclose(g_jvp, g_ad, rtol=1e-4)
        h = 0.5
        g_fd = (float(f(h)) - float(f(-h))) / (2 * h)
        assert abs(g_fd) > 1.0
        assert abs(g_ad - g_fd) < 0.02 * abs(g_fd)


def _build_kuwahara_dt30(route_choice, duo_travel_time="average"):
    """Kuwahara network with deltat = 30 s, so that one route update interval (300 s) holds 10 steps."""
    W = _build_kuwahara(route_choice, duo_travel_time=duo_travel_time)
    W.DELTAT = 30
    return W


class TestAverageTravelTime:
    """duo_travel_time="average": route choice on link travel times averaged since the previous route update."""

    def test_invalid_option(self):
        with pytest.raises(ValueError):
            World(tmax=100, print_mode=0, route_choice="duo", duo_travel_time="mean")

    def test_defaults(self):
        W = World(tmax=100, print_mode=0)
        assert W.ROUTE_CHOICE == "duo_logit"
        assert W.DUO_TRAVEL_TIME == "average"
        _, config = world_to_jax(_build_kuwahara_dt30(None, duo_travel_time="average"))
        assert config.use_logit and config.tt_average

    @pytest.mark.parametrize("route_choice", ["duo", "duo_multipoint"])
    def test_route_choice_uses_interval_mean(self, route_choice):
        """The travel times passed to the shortest path search equal the mean of the instantaneous travel times over the steps since the previous route update."""
        W = _build_kuwahara_dt30(route_choice)
        W.finalize_scenario()
        calls = []
        orig = W._duo_shortest_trees

        def recording(t_seconds, link_tt_arr=None):
            calls.append((W.T, link_tt_arr.copy()))
            return orig(t_seconds, link_tt_arr)

        W._duo_shortest_trees = recording
        W.exec_simulation()
        R = max(1, int(300 / W.DELTAT))
        assert [T for T, _ in calls] == list(range(0, W.TSIZE, R))
        differs_from_instant = False
        for T, used in calls:
            steps = range(max(T - R + 1, 0), T + 1)
            samples = np.array([W._duo_link_tt(t * W.DELTAT) for t in steps])
            np.testing.assert_allclose(used, samples.mean(axis=0), rtol=1e-10)
            differs_from_instant |= not np.allclose(used, samples[-1], rtol=1e-6)
        assert differs_from_instant

    @pytest.mark.parametrize("route_choice", ["duo", "duo_multipoint", "duo_logit"])
    def test_runs_and_conserves(self, route_choice):
        W = _build_kuwahara_dt30(route_choice)
        W.exec_simulation()
        W.analyzer.basic_analysis()
        remaining = sum(n.demand_queue for n in W.NODES) + \
            sum(l.cum_arrival[-1] - l.cum_departure[-1] for l in W.LINKS)
        assert abs(W.analyzer.trip_completed + remaining - W.analyzer.trip_all) < 1e-3

    def test_aon_unaffected(self):
        results = []
        for mode in ["instant", "average"]:
            W = _build_kuwahara("aon", duo_travel_time=mode)
            W.exec_simulation()
            results.append(np.array([l.cum_arrival for l in W.LINKS]))
        np.testing.assert_array_equal(results[0], results[1])

    @pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
    @pytest.mark.parametrize("route_choice", ["duo", "duo_multipoint", "duo_logit"])
    def test_jax_matches_python(self, route_choice):
        """Differentiable and forward-only JAX runs against one Python run of the scenario."""
        W = _build_kuwahara_dt30(route_choice)
        W.exec_simulation()
        ca_py = np.array([l.cum_arrival for l in W.LINKS])
        cd_py = np.array([l.cum_departure for l in W.LINKS])

        params, config = world_to_jax(_build_kuwahara_dt30(route_choice))
        assert config.tt_average
        tol = 1e-5 * ca_py.max()
        for differentiable in (True, False):
            msg = f"differentiable={differentiable}"
            state = simulate_duo(params, config, differentiable=differentiable)
            np.testing.assert_allclose(np.asarray(state.cum_arrival), ca_py, atol=tol, err_msg=msg)
            np.testing.assert_allclose(np.asarray(state.cum_departure), cd_py, atol=tol, err_msg=msg)

    @pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
    def test_jax_interval_one_equals_instant(self):
        """With a route update at every step the interval holds one sample, so both options coincide."""
        states = []
        for mode in ["instant", "average"]:
            params, config = world_to_jax(_build_kuwahara_dt30("duo", duo_travel_time=mode))
            config = config._replace(route_update_interval=1)
            states.append(simulate_duo(params, config, differentiable=False))
        np.testing.assert_array_equal(np.asarray(states[0].cum_arrival), np.asarray(states[1].cum_arrival))

    @pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
    def test_jax_grad_finite(self):
        params, config = world_to_jax(_build_kuwahara_dt30("duo_logit"))
        g = jax.grad(lambda p: total_travel_time(simulate_duo(p, config), config))(params)
        assert jnp.all(jnp.isfinite(g.od_demand_rate))
        assert jnp.all(jnp.isfinite(g.q_star))
        assert float(jnp.abs(g.q_star).max()) > 0.0


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
class TestDUOLogitJAX:
    """JAX duo_logit: numerical agreement and gradient support."""

    def test_route_softmax_jvp(self):
        """Check tied logits, padding and a common shift against the analytic derivative."""
        from unsim.unsim_diff import _route_softmax
        logits = np.array([[-13.986654, -8.460191, -4.2093005, -1e15], [1., 1., 0., -1e15], [0., 0., 0., 0.]], dtype=np.float32)
        direction = np.array([[1., 2., -1., 0.], [-2., 3., 1., 0.], [1., 1., 1., 1.]], dtype=np.float32)
        weights = np.exp(logits.astype(float) - logits.max(axis=-1, keepdims=True))
        ref = weights / weights.sum(axis=-1, keepdims=True)
        tangent = ref * (direction - (ref * direction).sum(axis=-1, keepdims=True))
        p, dp = jax.jvp(_route_softmax, (jnp.asarray(logits),), (jnp.asarray(direction),))
        np.testing.assert_allclose(p, ref, rtol=1e-6)
        np.testing.assert_allclose(dp, tangent, atol=2e-7)

    def test_toll_gradient_checkpoint(self):
        """Compare the same strict FIFO toll gradient with and without rematerialization."""
        params, config = world_to_jax(_build_kuwahara_dt30("duo_logit"))

        def loss(toll, interval):
            """Include travel time feedback between route updates."""
            state = simulate_duo(params._replace(toll=toll), config, checkpoint_every=interval)
            return total_travel_time(state, config)

        evaluate = jax.jit(jax.value_and_grad(loss), static_argnums=1)
        ref, g = evaluate(params.toll, None)
        value, gc = evaluate(params.toll, 5 * config.route_update_interval)
        np.testing.assert_allclose(value, ref, rtol=1e-6)
        assert np.linalg.norm(g) > 0
        assert np.linalg.norm(gc - g) < 1e-4 * np.linalg.norm(g)

    @pytest.mark.parametrize("fifo", ["strict", "coarse"])
    def test_link_probabilities_match_slot_routing(self, fifo, monkeypatch):
        """Compare the link and slot layouts for destination-specific tolls and their gradients."""
        import unsim.unsim_diff as ud
        params, config = world_to_jax(_build_kuwahara("duo_logit", node_fifo=fifo))
        toll = jnp.arange(config.n_dests * params.toll.size, dtype=params.toll.dtype).reshape((config.n_dests,) + params.toll.shape) % 13

        def loss(t):
            """Return travel time for the given tolls."""
            return total_travel_time(simulate_duo(params._replace(toll=t), config), config)

        update = ud._duo_route_update

        def slots_only(*args):
            """Use the original downstream scatter and padded turning fractions."""
            tree, match, _, tt_sum = update(*args)
            return tree, match, None, tt_sum

        value, grad = jax.value_and_grad(loss)(toll)
        monkeypatch.setattr(ud, "_duo_route_update", slots_only)
        ref, ref_grad = jax.value_and_grad(loss)(toll)
        np.testing.assert_allclose(value, ref, rtol=1e-5)
        # The two layouts accumulate the float32 adjoints in different orders.
        scale = float(jnp.max(jnp.abs(ref_grad)))
        assert scale > 0
        assert float(jnp.max(jnp.abs(grad - ref_grad))) < 1e-5 * scale

    def test_grad_toll_nonzero(self):
        """Toll gradient is non-zero for duo_logit, and the OD demand gradient is finite."""
        W = World(tmax=3600, print_mode=0, route_choice="duo_logit",
                  logit_scale=1/60, duo_travel_time="instant")
        W.addNode("O", 0, 0)
        W.addNode("D", 1, 0)
        W.addLink("a", "O", "D", length=1000, free_flow_speed=25,
                  congestion_pricing=lambda t: 50)
        W.addLink("b", "O", "D", length=1000, free_flow_speed=20)
        W.adddemand("O", "D", 0, 3600, 0.2)
        params, config = world_to_jax(W)
        grads = jax.grad(lambda p: total_travel_time(
            simulate_duo(p, config), config))(params)
        assert jnp.all(jnp.isfinite(grads.toll))
        assert float(jnp.linalg.norm(grads.toll)) > 1e-6
        assert jnp.all(jnp.isfinite(grads.od_demand_rate))

    def test_bellman_ford_ties(self):
        """A tie keeps an earlier path or chooses the lowest link ID within a round."""
        from unsim.unsim_diff import bellman_ford_reverse
        W = World(tmax=100, route_choice="duo_logit", duo_travel_time="instant", print_mode=0)
        for i in range(4):
            W.addNode(str(i), i, 0)
        for k, (i, j) in enumerate([(0, 1), (1, 2), (1, 2), (0, 2), (0, 3)]):
            W.addLink(str(k), str(i), str(j), length=1000)
        W.adddemand("0", "2", 0, 100, 0.1)
        _, config = world_to_jax(W)
        costs = jnp.array([1., 1., 1., 2., 1.], dtype=jnp.float32)
        dist, pred = bellman_ford_reverse(costs, 2, config)
        np.testing.assert_array_equal(pred, [3, 1, -1, -1])
        np.testing.assert_array_equal(dist[:3], [2., 1., 0.])
        assert dist[3] > 1e14
        # Reverse the padded slots so the first minimizing slot has the larger ID.
        swapped = config._replace(node_outlinks=config.node_outlinks[:, ::-1])
        dist2, pred2 = bellman_ford_reverse(costs, 2, swapped)
        np.testing.assert_array_equal(dist2, dist)
        np.testing.assert_array_equal(pred2, pred)
        jac = jax.jacrev(lambda c: bellman_ford_reverse(c, 2, config)[0])(costs)
        np.testing.assert_array_equal(jac[:2], np.eye(5)[[3, 1]])

    @pytest.mark.parametrize("shared", [True, False])
    def test_bellman_ford_all_dests(self, shared):
        """Compare batched shortest paths and their derivatives with independent trees."""
        from unsim.unsim_diff import bellman_ford_all_dests, bellman_ford_reverse
        _, config = world_to_jax(_build_grid())
        shape = (config.n_links,) if shared else (config.n_dests, config.n_links)
        rng = np.random.default_rng(42)
        costs = jnp.asarray(rng.uniform(50, 150, shape), dtype=config.dtype)
        direction = jnp.asarray(rng.normal(size=shape), dtype=config.dtype)

        def separate(x):
            """Solve one scalar destination at a time."""
            rows = [bellman_ford_reverse(x if shared else x[i], dest, config) for i, dest in enumerate(config.dest_node_ids)]
            return tuple(jnp.stack(field) for field in zip(*rows))

        batch = jax.jit(lambda x: bellman_ford_all_dests(x, config))
        (dist, pred), (dd, _) = jax.jvp(batch, (costs,), (direction,))
        (ref, tree), (dr, _) = jax.jvp(separate, (costs,), (direction,))
        np.testing.assert_array_equal(dist, ref)
        np.testing.assert_array_equal(pred, tree)
        np.testing.assert_allclose(dd, dr, atol=1e-6)
        weights = jnp.arange(dist.size, dtype=costs.dtype).reshape(dist.shape)
        grad = jax.grad(lambda x: jnp.sum(weights * batch(x)[0]))(costs)
        expected = jax.grad(lambda x: jnp.sum(weights * separate(x)[0]))(costs)
        np.testing.assert_array_equal(grad, expected)

    def test_bellman_ford_derivative_matches_unrolled(self):
        """Tree-based derivative of bellman_ford_reverse equals AD through the relaxation iterations.

        6x6 grid with random link costs (no equal-cost paths, iterations converged).
        The values are identical, and the Jacobian of the distances in reverse and forward mode equals the reverse-mode Jacobian of the unrolled iterations, whose entries are 0 or 1.
        """
        from unsim.unsim_diff import bellman_ford_reverse, _bellman_ford_relax
        _, config = world_to_jax(_build_grid())
        link_tt = jnp.asarray(np.random.default_rng(0).uniform(50.0, 150.0, config.n_links), dtype=config.dtype)
        dest_id = int(config.dest_node_ids[0])
        dist, pred = bellman_ford_reverse(link_tt, dest_id, config)
        dist_ref, pred_ref = _bellman_ford_relax(link_tt, dest_id, config)
        np.testing.assert_array_equal(np.asarray(dist), np.asarray(dist_ref))
        np.testing.assert_array_equal(np.asarray(pred), np.asarray(pred_ref))
        jac_ref = np.asarray(jax.jacrev(lambda c: _bellman_ford_relax(c, dest_id, config)[0])(link_tt))
        jac_rev = np.asarray(jax.jacrev(lambda c: bellman_ford_reverse(c, dest_id, config)[0])(link_tt))
        jac_fwd = np.asarray(jax.jacfwd(lambda c: bellman_ford_reverse(c, dest_id, config)[0])(link_tt))
        assert jac_ref.sum() > config.n_nodes
        np.testing.assert_array_equal(jac_rev, jac_ref)
        np.testing.assert_array_equal(jac_fwd, jac_ref)

    @pytest.mark.parametrize("node_fifo", ["strict", "coarse"])
    def test_destination_outlinks_zero_prob_and_grad(self, node_fifo):
        """Outlinks leaving a destination node receive zero probability in duo_logit (Python and JAX) and AD matches FD."""
        from unsim.unsim_diff import bellman_ford_all_dests, _duo_route_match

        W = World(tmax=1200, deltat=30, print_mode=0, route_choice="duo_logit",
                  logit_scale=1/60, node_fifo=node_fifo, duo_travel_time="average")
        W.addNode("A", 0, 0)
        W.addNode("B", 1, 0)
        W.addNode("C", 2, 0)
        W.addNode("D", 2, 1)
        W.addLink("AB", "A", "B", length=600, free_flow_speed=20, capacity=1.5)
        W.addLink("BC", "B", "C", length=600, free_flow_speed=20, capacity=0.5)
        W.addLink("BD", "B", "D", length=600, free_flow_speed=20, capacity=1.0)
        W.addLink("CB", "C", "B", length=600, free_flow_speed=20, capacity=1.0)
        W.addLink("DC", "D", "C", length=600, free_flow_speed=20, capacity=1.0)
        W.adddemand("A", "B", 0, 600, 0.5)
        W.adddemand("A", "C", 0, 600, 0.6)
        W.adddemand("A", "D", 0, 600, 0.3)

        params, config = world_to_jax(W)
        ff = config.link_lengths / params.u
        dists, nxt = bellman_ford_all_dests(ff, config)
        rm = np.asarray(_duo_route_match(nxt, dists, ff, config))
        dest_ids = np.asarray(config.dest_node_ids)
        # Destination nodes B and C have outlinks, yet their own-destination probabilities must be zero
        assert (np.asarray(config.node_n_outlinks)[dest_ids] > 0).any()
        np.testing.assert_array_equal(rm[np.arange(config.n_dests), dest_ids, :], 0.0)

        # Python routing matrices also zero out own-destination rows and match JAX simulation
        W.finalize_scenario()
        tree_arr, dist_arr, lc_arr = W._duo_shortest_trees(0.0)
        route_P = W._duo_route_matrices(tree_arr, dist_arr, lc_arr)
        for di, ni in enumerate(W._duo_dest_node_idxs):
            if route_P[ni] is not None:
                np.testing.assert_array_equal(route_P[ni][di, :], 0.0)

        state_jax = simulate_duo(params, config, differentiable=False)
        W.exec_simulation()
        ca_py = np.stack([l.cum_arrival for l in W.LINKS])
        np.testing.assert_allclose(np.asarray(state_jax.cum_arrival), ca_py, atol=1e-2)

        # Destination-specific toll AD (VJP and JVP) vs central finite differences
        toll0 = jnp.zeros((config.n_dests, config.n_links, config.n_toll_steps), dtype=jnp.float32)
        p_dest = params._replace(toll=toll0)
        z = jnp.array(np.random.default_rng(7).normal(size=toll0.shape), dtype=jnp.float32)
        f = jax.jit(lambda s: total_travel_time(
            simulate_duo(p_dest._replace(toll=toll0 + s * z), config, differentiable=True), config))
        g_ad = float(jax.grad(f)(0.0))
        _, g_jvp = jax.jvp(f, (0.0,), (1.0,))
        np.testing.assert_allclose(g_jvp, g_ad, rtol=1e-4)
        h = 0.5
        g_fd = (float(f(h)) - float(f(-h))) / (2 * h)
        assert abs(g_fd) > 1.0
        assert abs(g_ad - g_fd) < 0.02 * abs(g_fd)


# ================================================================
# Dynamic congestion pricing (toll) tests
# ================================================================

def _build_two_route(toll_a=None, toll_b=None,
                     u_a=20, u_b=20, tmax=3600, demand_flow=0.2):
    """Build 2-route parallel network with optional toll."""
    W = World(tmax=tmax, print_mode=0, route_choice="duo", duo_travel_time="instant")
    W.addNode("O", 0, 0)
    W.addNode("D", 1, 0)
    W.addLink("link_a", "O", "D", length=1000, free_flow_speed=u_a,
              congestion_pricing=toll_a)
    W.addLink("link_b", "O", "D", length=1000, free_flow_speed=u_b,
              congestion_pricing=toll_b)
    W.adddemand("O", "D", 0, tmax, demand_flow)
    return W


class TestTollPython:
    """Congestion pricing controls DUO route choice (Python)."""

    def test_toll_shifts_traffic(self):
        W = _build_two_route(toll_a=lambda t: 100, u_a=25, u_b=20)
        W.exec_simulation()
        arr_a = W.LINKS_NAME_DICT["link_a"].cum_arrival[W.TSIZE]
        arr_b = W.LINKS_NAME_DICT["link_b"].cum_arrival[W.TSIZE]
        assert arr_b > 0
        assert arr_a < arr_b * 0.05

    def test_no_toll_faster_preferred(self):
        W = _build_two_route(u_a=25, u_b=20)
        W.exec_simulation()
        arr_a = W.LINKS_NAME_DICT["link_a"].cum_arrival[W.TSIZE]
        arr_b = W.LINKS_NAME_DICT["link_b"].cum_arrival[W.TSIZE]
        assert arr_a > arr_b

    def test_time_varying_toll(self):
        mid = 1800
        W = World(tmax=3600, print_mode=0, route_choice="duo", duo_travel_time="instant")
        W.addNode("O", 0, 0); W.addNode("D", 1, 0)
        W.addLink("link_a", "O", "D", length=1000, free_flow_speed=20,
                  congestion_pricing=lambda t: 200 if t < mid else 0)
        W.addLink("link_b", "O", "D", length=1000, free_flow_speed=20,
                  congestion_pricing=lambda t: 0 if t < mid else 200)
        W.adddemand("O", "D", 0, 3600, 0.2)
        W.exec_simulation()
        t_mid = int(mid / W.DELTAT)
        la = W.LINKS_NAME_DICT["link_a"]
        lb = W.LINKS_NAME_DICT["link_b"]
        assert lb.cum_arrival[t_mid] > la.cum_arrival[t_mid]
        assert (la.cum_arrival[W.TSIZE] - la.cum_arrival[t_mid]) > \
               (lb.cum_arrival[W.TSIZE] - lb.cum_arrival[t_mid])

    def test_zero_toll_no_effect(self):
        W_none = _build_two_route(u_a=25, u_b=20)
        W_none.exec_simulation()
        W_zero = _build_two_route(toll_a=lambda t: 0, toll_b=lambda t: 0,
                                  u_a=25, u_b=20)
        W_zero.exec_simulation()
        for ln in ["link_a", "link_b"]:
            a1 = W_none.LINKS_NAME_DICT[ln].cum_arrival[W_none.TSIZE]
            a2 = W_zero.LINKS_NAME_DICT[ln].cum_arrival[W_zero.TSIZE]
            assert abs(a1 - a2) < 0.1


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
class TestTollJAX:
    """Congestion pricing in JAX DUO."""

    def test_jax_shifts_traffic_and_matches_python(self):
        W_py = _build_two_route(toll_a=lambda t: 100, u_a=25, u_b=20)
        W_py.exec_simulation(); W_py.analyzer.basic_analysis()
        W_jax = _build_two_route(toll_a=lambda t: 100, u_a=25, u_b=20)
        params, config = world_to_jax(W_jax)
        state = simulate_duo(params, config)
        assert float(state.cum_arrival[0, -1]) < float(state.cum_arrival[1, -1]) * 0.05
        assert equal_tolerance(float(total_travel_time(state, config)),
                               W_py.analyzer.total_travel_time, rel_tol=0.3)

    def test_grad_finite(self):
        W = _build_two_route(toll_a=lambda t: 50, u_a=25, u_b=20)
        params, config = world_to_jax(W)
        grads = jax.grad(lambda p: total_travel_time(
            simulate_duo(p, config), config))(params)
        assert jnp.all(jnp.isfinite(grads.toll))

    def test_toll_array_populated(self):
        W = _build_two_route(toll_a=lambda t: 42, toll_b=lambda t: 0)
        params, config = world_to_jax(W)
        assert jnp.all(params.toll[0] == 42.0)
        assert jnp.all(params.toll[1] == 0.0)


def _build_two_dest(route_choice):
    """Two parallel links O -> M (a faster than b), then one link to each of two destinations."""
    W = World(tmax=3600, print_mode=0, route_choice=route_choice,
              logit_scale=1/60, duo_travel_time="instant")
    W.addNode("O", 0, 0)
    W.addNode("M", 1, 0)
    W.addNode("D1", 2, 1)
    W.addNode("D2", 2, -1)
    W.addLink("a", "O", "M", length=1000, free_flow_speed=25)
    W.addLink("b", "O", "M", length=1000, free_flow_speed=20)
    W.addLink("m1", "M", "D1", length=500, free_flow_speed=20)
    W.addLink("m2", "M", "D2", length=500, free_flow_speed=20)
    W.adddemand("O", "D1", 0, 3600, 0.1)
    W.adddemand("O", "D2", 0, 3600, 0.1)
    return W


def _dest_toll_on_a(W, params, config, value):
    """Destination-specific toll: ``value`` on link a for destination D1 only.

    Returns
    -------
    (jnp.ndarray, int, int)
        Toll (n_dests, n_links, n_toll_steps) and the destination indices of D1 and D2.
    """
    dest_ids = np.asarray(config.dest_node_ids)
    d1 = int(np.argmax(dest_ids == W.NODES_NAME_DICT["D1"].id))
    d2 = int(np.argmax(dest_ids == W.NODES_NAME_DICT["D2"].id))
    toll = jnp.zeros((config.n_dests,) + params.toll.shape,
                     dtype=params.toll.dtype).at[d1, 0, :].set(value)
    return toll, d1, d2


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
class TestDestTollJAX:
    """Destination-specific toll (n_dests, n_links, n_toll_steps) in JAX DUO."""

    @pytest.mark.parametrize("route_choice", ["duo", "duo_logit"])
    @pytest.mark.parametrize("differentiable", [True, False])
    def test_same_toll_for_all_dests_matches_link_toll(self, route_choice, differentiable):
        """A toll repeated over the destination axis gives the state of the link toll."""
        W = _build_two_dest(route_choice)
        params, config = world_to_jax(W)
        toll2 = params.toll.at[0, :].set(30.0)
        toll3 = jnp.broadcast_to(toll2, (config.n_dests,) + toll2.shape)
        s2 = simulate_duo(params._replace(toll=toll2), config, differentiable=differentiable)
        s3 = simulate_duo(params._replace(toll=toll3), config, differentiable=differentiable)
        np.testing.assert_allclose(np.asarray(s3.cum_arrival), np.asarray(s2.cum_arrival), atol=1e-4)

    def test_hard_duo_reroutes_only_tolled_destination(self):
        """Hard DUO: D1 traffic leaves the tolled link a, D2 traffic stays on it."""
        W = _build_two_dest("duo")
        params, config = world_to_jax(W)
        toll, d1, d2 = _dest_toll_on_a(W, params, config, 100.0)
        state = simulate_duo(params._replace(toll=toll), config)
        arr = np.asarray(state.cum_arrival_d[:, :, -1])  # (n_links, n_dests)
        assert arr[0, d1] < 1e-3 and equal_tolerance(arr[1, d1], 360.0, rel_tol=0.01)
        assert arr[1, d2] < 1e-3 and equal_tolerance(arr[0, d2], 360.0, rel_tol=0.01)

    def test_logit_shifts_only_tolled_destination(self):
        """Logit DUO: the split of D1 moves to link b, the split of D2 is unchanged."""
        W = _build_two_dest("duo_logit")
        params, config = world_to_jax(W)
        toll, d1, d2 = _dest_toll_on_a(W, params, config, 100.0)
        s0 = simulate_duo(params, config)
        s1 = simulate_duo(params._replace(toll=toll), config)
        arr0 = np.asarray(s0.cum_arrival_d[:, :, -1])
        arr1 = np.asarray(s1.cum_arrival_d[:, :, -1])
        assert arr1[0, d1] < 0.5 * arr0[0, d1]
        np.testing.assert_allclose(arr1[:2, d2], arr0[:2, d2], rtol=1e-4)

    def test_grad_finite_nonzero(self):
        W = _build_two_dest("duo_logit")
        params, config = world_to_jax(W)
        toll, _, _ = _dest_toll_on_a(W, params, config, 100.0)
        g = jax.grad(lambda t: total_travel_time(
            simulate_duo(params._replace(toll=t), config), config))(toll)
        assert g.shape == toll.shape
        assert jnp.all(jnp.isfinite(g))
        assert float(jnp.linalg.norm(g)) > 1e-6

    def test_link_cost_from_state_uses_destination_toll(self):
        from unsim.unsim_diff import compute_link_cost_from_state
        W = _build_two_dest("duo_logit")
        params, config = world_to_jax(W)
        toll, _, _ = _dest_toll_on_a(W, params, config, 100.0)
        p = params._replace(toll=toll)
        state = simulate_duo(p, config)
        c1, tt = compute_link_cost_from_state(600.0, state, p, config, W.NODES_NAME_DICT["D1"].id)
        c2, _ = compute_link_cost_from_state(600.0, state, p, config, W.NODES_NAME_DICT["D2"].id)
        assert equal_tolerance(float(c1[0] - tt[0]), 100.0, rel_tol=1e-5)
        assert abs(float(c2[0] - tt[0])) < 1e-5


# ================================================================
# Grid network
# ================================================================

def _build_grid():
    """Build 6x6 grid network with 6 OD pairs."""
    GRID = 6
    W = World(tmax=21600, print_mode=0, route_choice="duo", duo_travel_time="instant")
    for i in range(GRID):
        for j in range(GRID):
            W.addNode(f"n{i}{j}", j*2, -i*2)
    for i in range(GRID):
        for j in range(GRID-1):
            u_r = 18 + 0.5*j + 0.3*i
            u_l = 17 + 0.4*(GRID-j) + 0.2*i
            W.addLink(f"h{i}{j}r", f"n{i}{j}", f"n{i}{j+1}",
                      length=2000, free_flow_speed=u_r, backward_wave_speed=5, capacity=0.6)
            W.addLink(f"h{i}{j}l", f"n{i}{j+1}", f"n{i}{j}",
                      length=2000, free_flow_speed=u_l, backward_wave_speed=5, capacity=0.6)
    for i in range(GRID-1):
        for j in range(GRID):
            u_d = 19 + 0.3*i + 0.4*j
            u_u = 18 + 0.2*(GRID-i) + 0.5*j
            W.addLink(f"v{i}{j}d", f"n{i}{j}", f"n{i+1}{j}",
                      length=2000, free_flow_speed=u_d, backward_wave_speed=5, capacity=0.6)
            W.addLink(f"v{i}{j}u", f"n{i+1}{j}", f"n{i}{j}",
                      length=2000, free_flow_speed=u_u, backward_wave_speed=5, capacity=0.6)
    od_data = [
        ("o1","n00","d1","n55",0,5400,0.55), ("o2","n05","d2","n50",0,5400,0.55),
        ("o3","n02","d3","n52",600,5400,0.45), ("o4","n20","d4","n25",600,5400,0.45),
        ("o5","n50","d5","n05",0,5400,0.45), ("o6","n55","d6","n00",0,5400,0.45),
    ]
    for on, og, dn, dg, ts, te, fl in od_data:
        oi, oj = int(og[1]), int(og[2])
        di, dj = int(dg[1]), int(dg[2])
        if on not in [n.name for n in W.NODES]:
            W.addNode(on, oj*2-1, -oi*2+1)
            W.addLink(f"l_{on}", on, og, length=2000, free_flow_speed=20,
                      backward_wave_speed=5, capacity=1.0)
        if dn not in [n.name for n in W.NODES]:
            W.addNode(dn, dj*2+1, -di*2-1)
            W.addLink(f"l_{dg}_{dn}", dg, dn, length=2000, free_flow_speed=20,
                      backward_wave_speed=5, capacity=1.0)
        W.adddemand(on, dn, ts, te, fl)
    return W


def _build_grid_rl():
    W = _build_grid()
    W.ROUTE_CHOICE = "duo_rl"
    return W


# ================================================================
# Recursive logit ("duo_rl") tests
# ================================================================

class TestRecursiveLogit:
    """Node-based recursive logit route choice (NumPy reference functions and Python simulation)."""

    def test_two_path_network_equals_path_logit(self):
        """Without cycles the branching probabilities multiply to the path logit of the effective costs.

        O -> A -> D and O -> B -> D: p(O->A) = exp(-c_upper/tau) / (exp(-c_upper/tau) + exp(-c_lower/tau)) with c_path = sum of link costs + 2 * delta (no backtrack penalty on links toward D).
        """
        tau, delta = 60.0, 0.05
        link_from = np.array([0, 1, 0, 2])
        link_to = np.array([1, 3, 2, 3])
        cost = np.array([100.0, 150.0, 120.0, 100.0])
        dest = np.array([3])
        pi = rl_backtrack_penalty(cost, link_from, link_to, dest, 4, 1.5)
        np.testing.assert_array_equal(pi, 0.0)
        p = rl_route_prob_np(cost[:, None] + pi + delta, link_from, link_to, dest, 4, tau, 50)
        c_up, c_lo = 250.0 + 2 * delta, 220.0 + 2 * delta
        expected = np.exp(-c_up / tau) / (np.exp(-c_up / tau) + np.exp(-c_lo / tau))
        np.testing.assert_allclose(p[0, 0], expected, rtol=1e-10)
        np.testing.assert_allclose(p[[1, 3], 0], 1.0)

    def test_backtrack_penalty_and_fixed_point(self):
        """Two-way road O <-> A -> D: the backward link carries the penalty and the iteration reaches the soft Bellman fixed point."""
        tau = 60.0
        link_from = np.array([0, 1, 1])
        link_to = np.array([1, 0, 2])
        cost = np.array([100.0, 100.0, 50.0])
        dest = np.array([2])
        pi = rl_backtrack_penalty(cost, link_from, link_to, dest, 3, 1.5)
        # phi(O) = 150, phi(A) = 50: only A -> O goes away from D
        np.testing.assert_allclose(pi[:, 0], [0.0, 1.5 * 100.0, 0.0])
        cost_eff = cost[:, None] + pi + 0.05
        p = rl_route_prob_np(cost_eff, link_from, link_to, dest, 3, tau, 50)
        # Fixed point: V_A = -tau log(exp(-(c_AO + V_O)/tau) + exp(-c_AD/tau)), V_O = c_OA + V_A
        V_O = 0.0
        for _ in range(200):
            V_A = -tau * np.log(np.exp(-(cost_eff[1, 0] + V_O) / tau) + np.exp(-cost_eff[2, 0] / tau))
            V_O = cost_eff[0, 0] + V_A
        p_AO = np.exp(-(cost_eff[1, 0] + V_O) / tau) / (np.exp(-(cost_eff[1, 0] + V_O) / tau) + np.exp(-cost_eff[2, 0] / tau))
        np.testing.assert_allclose(p[1, 0], p_AO, rtol=1e-8)
        np.testing.assert_allclose(p[0, 0], 1.0)

    def test_backtrack_penalty_matches_bellman_ford(self):
        """The Dijkstra potentials of the penalty equal a plain Bellman-Ford: on the grid with random costs, and on a small network with parallel links (the cheaper one counts) and a node without links (unreachable)."""
        def penalty_bellman_ford(cost, link_from, link_to, dest_ids, n_nodes, alpha):
            ar = np.arange(len(dest_ids))
            phi = np.full((n_nodes, len(dest_ids)), RL_INF)
            phi[dest_ids, ar] = 0.0
            for _ in range(n_nodes):
                for o in range(len(cost)):
                    phi[link_from[o]] = np.minimum(phi[link_from[o]], phi[link_to[o]] + cost[o])
                phi[dest_ids, ar] = 0.0
            pi = alpha * np.maximum(0.0, phi[link_to] - phi[link_from])
            pi[phi[link_to] >= RL_INF] = RL_INF
            return pi

        W = _build_grid_rl()
        W.finalize_scenario()
        cost = np.random.default_rng(0).uniform(10.0, 200.0, len(W.LINKS))
        args = (cost, W._duo_link_from_idx, W._duo_link_to_idx, W._rl_dest_ids, len(W.NODES), 1.5)
        np.testing.assert_allclose(rl_backtrack_penalty(*args), penalty_bellman_ford(*args), rtol=1e-12)
        args = (np.array([5.0, 3.0, 2.0, 1.0, 4.0]), np.array([0, 0, 1, 2, 3]), np.array([1, 1, 2, 0, 0]), np.array([2, 0]), 5, 1.0)
        np.testing.assert_allclose(rl_backtrack_penalty(*args), penalty_bellman_ford(*args), rtol=1e-12)

    def test_existence_check_rejects_small_scale(self):
        """On the two-way grid a very small logit_scale gives the cycles a weight above 1; the acyclic Kuwahara network passes at any scale (nilpotent weight matrix)."""
        W = _build_grid_rl()
        W.set_logit_scale(1e-6)
        with pytest.raises(ValueError, match="Raise logit_scale"):
            W.finalize_scenario()
        W = _build_grid_rl()
        W.finalize_scenario()
        assert W._rl_pi.shape == (len(W.LINKS), len(W._destinations))
        W = _build_kuwahara("duo_rl", logit_scale=1e-6)
        W.finalize_scenario()

    def test_existence_check_matches_spectral_radius(self):
        """The check raises iff the largest spectral radius exceeds rl_rho_max, through each of its paths on the grid: row sums below the margin, the sparse M-matrix solve, and rejection (the spectral radius crosses 0.9 near tau = 120 s)."""
        W = _build_grid_rl()
        W.finalize_scenario()
        link_from, link_to, dest_ids, n_nodes = W._duo_link_from_idx, W._duo_link_to_idx, W._rl_dest_ids, len(W.NODES)
        cost_eff = np.array([l.length / l.u for l in W.LINKS])[:, None] + W._rl_pi
        rho_max = 0.9
        paths = set()
        for tau in np.linspace(60.0, 160.0, 21):
            w = np.exp(-cost_eff / tau)
            rho, row_sum = 0.0, 0.0
            for di, dest in enumerate(dest_ids):
                wd = w[:, di] * (link_from != dest)
                M = np.zeros((n_nodes, n_nodes))
                np.add.at(M, (link_from, link_to), wd)
                rho = max(rho, np.abs(np.linalg.eigvals(M)).max())
                row_sum = max(row_sum, np.bincount(link_from, weights=wd, minlength=n_nodes).max())
            if rho > rho_max:
                paths.add("reject")
                with pytest.raises(ValueError, match="spectral radius"):
                    rl_check_existence(cost_eff, link_from, link_to, dest_ids, n_nodes, tau, rho_max)
            else:
                paths.add("row_sum" if row_sum <= rho_max else "solve")
                rl_check_existence(cost_eff, link_from, link_to, dest_ids, n_nodes, tau, rho_max)
        assert paths == {"row_sum", "solve", "reject"}

    def test_runs_and_conserves(self):
        W = _build_kuwahara("duo_rl")
        W.exec_simulation()
        W.analyzer.basic_analysis()
        total_absorbed = sum(n.absorbed_count for n in W.NODES)
        remaining = W.get_node("1").demand_queue + sum(l.cum_arrival[-1] - l.cum_departure[-1] for l in W.LINKS)
        assert equal_tolerance(total_absorbed + remaining, W.analyzer.trip_all, rel_tol=0.01)
        for link in W.LINKS:
            sum_arr = sum(link.cum_arrival_d[d][-1] for d in W._destinations)
            assert abs(link.cum_arrival[-1] - sum_arr) < 1

    def test_freeway_preferred_then_switching(self):
        W = _build_kuwahara("duo_rl")
        W.exec_simulation()
        t_idx = min(int(1000 / W.DELTAT), W.TSIZE)
        assert W.get_link("1_4").cum_arrival[t_idx] > W.get_link("1_2").cum_arrival[t_idx]
        assert W.get_link("1_2").cum_arrival[-1] > 100

    def test_destination_outlinks_zero_prob(self):
        """Outlinks leaving a destination node receive zero branching probability for that destination."""
        # A -> B, B -> C, B -> D, C -> B (B is a destination with outlinks)
        link_from = np.array([0, 1, 1, 2])
        link_to = np.array([1, 2, 3, 1])
        cost = np.array([100.0, 100.0, 120.0, 100.0])
        dest = np.array([1, 2, 3])
        pi = rl_backtrack_penalty(cost, link_from, link_to, dest, 4, 1.5)
        p = rl_route_prob_np(cost[:, None] + pi, link_from, link_to, dest, 4, 60.0, 50)
        # Links leaving destination B (indices 1, 2) must have zero probability for dest B (col 0)
        np.testing.assert_array_equal(p[[1, 2], 0], 0.0)
        # Link leaving destination C (index 3) must have zero probability for dest C (col 1)
        np.testing.assert_array_equal(p[3, 1], 0.0)
        # Non-destination nodes with outlinks still sum to 1
        np.testing.assert_allclose(p[[1, 2], 1].sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(p[[1, 2], 2].sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(p[0, :], 1.0, atol=1e-12)


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
class TestRecursiveLogitJAX:
    """JAX recursive logit: forward equals the NumPy reference, implicit gradient equals finite differences."""

    def _grid_costs(self):
        params, config = world_to_jax(_build_grid_rl())
        rng = np.random.default_rng(0)
        ff = np.asarray(config.link_lengths) / np.asarray(params.u)
        c = (ff * rng.uniform(1.0, 3.0, config.n_links)).astype(np.float64)
        return config, c

    def _prob_np(self, config, c, n_iter):
        cost_eff = c[:, None] + np.asarray(config.rl_pi, dtype=np.float64)
        return rl_route_prob_np(cost_eff, np.asarray(config.link_start_node), np.asarray(config.link_end_node),
                                np.asarray(config.dest_node_ids), config.n_nodes, config.logit_temperature, n_iter)

    def test_forward_matches_numpy(self):
        config, c = self._grid_costs()
        p_jax = np.asarray(rl_route_prob(jnp.array(c, dtype=jnp.float32), config))
        np.testing.assert_allclose(p_jax, self._prob_np(config, c, config.rl_n_iter), atol=1e-5)
        # Branching probabilities of each node with outlinks sum to one for every destination
        sums = np.zeros((config.n_nodes, config.n_dests))
        np.add.at(sums, np.asarray(config.link_start_node), p_jax)
        has_out = np.asarray(config.node_n_outlinks) > 0
        np.testing.assert_allclose(sums[has_out], 1.0, atol=1e-5)

    def test_implicit_gradient_matches_finite_differences(self):
        """Undamped adjoint (gamma = 1) at a converged fixed point reproduces central finite differences of the NumPy forward."""
        config, c = self._grid_costs()
        cfg = config._replace(rl_gamma_adj=1.0, rl_n_iter=200)
        rng = np.random.default_rng(1)
        wts = rng.normal(size=(config.n_links, config.n_dests))
        loss = lambda cc: jnp.sum(jnp.array(wts, dtype=jnp.float32) * rl_route_prob(cc, cfg))
        g_ad = np.asarray(jax.grad(loss)(jnp.array(c, dtype=jnp.float32)))
        loss_np = lambda cc: np.sum(wts * self._prob_np(config, cc, 200))
        h = 1e-4
        g_fd = np.zeros_like(c)
        for i in range(len(c)):
            cp, cm = c.copy(), c.copy()
            cp[i] += h
            cm[i] -= h
            g_fd[i] = (loss_np(cp) - loss_np(cm)) / (2 * h)
        assert np.abs(g_ad - g_fd).max() < 1e-4 * np.abs(g_fd).max()

    def test_jvp_matches_finite_differences(self):
        """Compare undamped probability tangents with the NumPy central difference."""
        config, c = self._grid_costs()
        cfg = config._replace(rl_gamma_adj=1.0, rl_n_iter=200)
        d = np.random.default_rng(2).normal(size=c.shape)
        f = lambda x: rl_route_prob(x, cfg)
        _, dp = jax.jvp(f, (jnp.asarray(c, jnp.float32),), (jnp.asarray(d, jnp.float32),))
        h = 1e-3
        fd = (self._prob_np(cfg, c + h * d, 200) - self._prob_np(cfg, c - h * d, 200)) / (2 * h)
        assert np.max(np.abs(np.asarray(dp) - fd)) < 1e-4 * np.max(np.abs(fd))

    @pytest.mark.parametrize("per_dest", [False, True])
    def test_jacfwd_matches_adjoint(self, per_dest):
        """Check both cost layouts against the damped adjoint, including short iterations."""
        from unsim.unsim_diff import _rl_backward

        config, c = self._grid_costs()
        cfg = config._replace(rl_n_iter=7, rl_gamma_adj=0.85)
        rng = np.random.default_rng(3)
        x = jnp.asarray(c, jnp.float32)
        if per_dest:
            x = x[None, :] + jnp.asarray(rng.uniform(size=(cfg.n_dests, cfg.n_links)), jnp.float32)
        p = rl_route_prob(x, cfg)
        w = jnp.asarray(rng.normal(size=p.shape), jnp.float32)
        expected = _rl_backward(p, w, cfg)
        expected = expected.T if per_dest else expected.sum(axis=1)
        loss = lambda costs: jnp.vdot(w, rl_route_prob(costs, cfg))
        np.testing.assert_allclose(jax.jit(jax.jacfwd(loss))(x), expected, atol=1e-7, rtol=1e-4)
        np.testing.assert_allclose(jax.grad(loss)(x), expected, atol=1e-7, rtol=1e-4)

    def test_damped_gradient_is_close(self):
        """The default damping (gamma = 0.99, 50 iterations) stays within a few percent of the exact gradient."""
        config, c = self._grid_costs()
        cfg = config._replace(rl_gamma_adj=1.0, rl_n_iter=200)
        rng = np.random.default_rng(1)
        wts = jnp.array(rng.normal(size=(config.n_links, config.n_dests)), dtype=jnp.float32)
        c32 = jnp.array(c, dtype=jnp.float32)
        g_exact = np.asarray(jax.grad(lambda cc: jnp.sum(wts * rl_route_prob(cc, cfg)))(c32))
        g_damped = np.asarray(jax.grad(lambda cc: jnp.sum(wts * rl_route_prob(cc, config)))(c32))
        assert np.abs(g_damped - g_exact).max() < 0.05 * np.abs(g_exact).max()

    def test_simulation_grad_finite_nonzero(self):
        params, config = world_to_jax(_build_grid_rl())
        g = jax.grad(lambda p: total_travel_time(simulate_duo(p, config), config))(params)
        assert bool(jnp.all(jnp.isfinite(g.q_star)))
        assert bool(jnp.all(jnp.isfinite(g.toll)))
        assert float(jnp.abs(g.toll).max()) > 0.0

    @pytest.mark.parametrize("node_fifo", ["strict", "coarse"])
    @pytest.mark.parametrize("checkpoint_every", [None, 5])
    def test_simulation_grad_matches_finite_differences(self, node_fifo, checkpoint_every):
        """Directional derivative of TTT along a random toll direction equals central finite differences (Kuwahara, undamped adjoint).

        Covers both AD modes through routing by link, recomputed turning fractions and the implicit derivative.
        """
        W = _build_kuwahara("duo_rl")
        W.NODE_FIFO = node_fifo
        params, config = world_to_jax(W)
        config = config._replace(rl_gamma_adj=1.0, rl_n_iter=200)
        z = jnp.array(np.random.default_rng(0).normal(size=params.toll.shape), dtype=jnp.float32)
        f = jax.jit(lambda s: total_travel_time(
            simulate_duo(params._replace(toll=params.toll + s * z), config, checkpoint_every=checkpoint_every), config))
        g_ad = float(jax.grad(f)(0.0))
        _, g_jvp = jax.jvp(f, (0.0,), (1.0,))
        np.testing.assert_allclose(g_jvp, g_ad, rtol=1e-4)
        h = 1.0
        g_fd = (float(f(h)) - float(f(-h))) / (2 * h)
        assert abs(g_ad - g_fd) < 0.02 * abs(g_fd)

    def test_destination_toll_shape(self):
        """A destination-specific toll (n_dests, n_links) is accepted by the recursive logit."""
        params, config = world_to_jax(_build_kuwahara("duo_rl"))
        toll_d = jnp.broadcast_to(params.toll[None], (config.n_dests,) + params.toll.shape)
        state_link = simulate_duo(params, config, differentiable=False)
        state_dest = simulate_duo(params._replace(toll=toll_d), config, differentiable=False)
        np.testing.assert_allclose(np.asarray(state_dest.cum_arrival), np.asarray(state_link.cum_arrival), atol=1e-3)

    def test_destination_outlinks_zero_prob_and_grad(self):
        """When destination nodes have outlinks, forward probabilities are zero on those outlinks and AD matches FD."""
        # Congested destination node B with two outlinks (B -> C bottleneck, B -> D) and bidirectional B <-> C
        W = World(tmax=1200, deltat=30, print_mode=0, route_choice="duo_rl",
                  logit_scale=1/60, node_fifo="strict", duo_travel_time="average",
                  rl_gamma_adj=1.0, rl_n_iter=100)
        W.addNode("A", 0, 0)
        W.addNode("B", 1, 0)
        W.addNode("C", 2, 0)
        W.addNode("D", 2, 1)
        W.addLink("AB", "A", "B", length=600, free_flow_speed=20, capacity=1.5)
        W.addLink("BC", "B", "C", length=600, free_flow_speed=20, capacity=0.5)
        W.addLink("BD", "B", "D", length=600, free_flow_speed=20, capacity=1.0)
        W.addLink("CB", "C", "B", length=600, free_flow_speed=20, capacity=1.0)
        W.addLink("DC", "D", "C", length=600, free_flow_speed=20, capacity=1.0)
        W.adddemand("A", "B", 0, 600, 0.5)
        W.adddemand("A", "C", 0, 600, 0.6)
        W.adddemand("A", "D", 0, 600, 0.3)

        params, config = world_to_jax(W)
        ff = np.asarray(config.link_lengths / params.u, dtype=np.float32)
        p_jax = np.asarray(rl_route_prob(jnp.asarray(ff), config))
        is_dest = np.arange(config.n_nodes)[:, None] == np.asarray(config.dest_node_ids)[None, :]
        dest_out_mask = is_dest[np.asarray(config.link_start_node)]
        assert dest_out_mask.any()
        np.testing.assert_array_equal(p_jax[dest_out_mask], 0.0)

        # Python vs JAX forward equivalence on network with destination outlinks
        state_jax = simulate_duo(params, config, differentiable=False)
        W.exec_simulation()
        ca_py = np.stack([l.cum_arrival for l in W.LINKS])
        np.testing.assert_allclose(np.asarray(state_jax.cum_arrival), ca_py, atol=1e-2)

        # Destination-specific toll AD (VJP and JVP) vs central finite differences
        toll0 = jnp.zeros((config.n_dests, config.n_links, config.n_toll_steps), dtype=jnp.float32)
        p_dest = params._replace(toll=toll0)
        z = jnp.array(np.random.default_rng(7).normal(size=toll0.shape), dtype=jnp.float32)
        f = jax.jit(lambda s: total_travel_time(
            simulate_duo(p_dest._replace(toll=toll0 + s * z), config, differentiable=True), config))
        g_ad = float(jax.grad(f)(0.0))
        _, g_jvp = jax.jvp(f, (0.0,), (1.0,))
        np.testing.assert_allclose(g_jvp, g_ad, rtol=1e-4)
        h = 0.5
        g_fd = (float(f(h)) - float(f(-h))) / (2 * h)
        assert abs(g_fd) > 1.0
        assert abs(g_ad - g_fd) < 0.02 * abs(g_fd)


class TestLogitScaleSpecification:
    """Verify logit_scale API, set_logit_scale, and logit_temperature backward compatibility."""

    @staticmethod
    def _build_two_path(route_choice="duo_logit", **world_kwargs):
        W = World(tmax=1200, deltat=20, print_mode=0, route_choice=route_choice, **world_kwargs)
        W.addNode("O", 0, 0)
        W.addNode("D", 1, 0)
        W.addLink("fast", "O", "D", length=1000, free_flow_speed=20)
        W.addLink("slow", "O", "D", length=1400, free_flow_speed=20)
        W.adddemand("O", "D", 0, 800, 0.25)
        return W

    def test_default_and_scale_conversion(self):
        import copy
        import warnings
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            W_def = World(print_mode=0)
            W_flt = World(print_mode=0, logit_scale=0.01)
            W_int = World(print_mode=0, logit_scale=1)
            W_np = World(print_mode=0, logit_scale=np.float64(0.05))
        assert len(rec) == 0
        assert W_def.LOGIT_TEMPERATURE == 60.0
        assert W_def.LOGIT_SCALE == pytest.approx(1.0 / 60.0)
        assert W_flt.LOGIT_TEMPERATURE == pytest.approx(100.0)
        assert W_flt.LOGIT_SCALE == pytest.approx(0.01)
        assert W_int.LOGIT_TEMPERATURE == 1.0
        assert W_int.LOGIT_SCALE == 1.0
        assert W_np.LOGIT_TEMPERATURE == pytest.approx(20.0)
        assert W_np.LOGIT_SCALE == pytest.approx(0.05)

        W_copy = copy.deepcopy(W_flt)
        assert W_copy.LOGIT_SCALE == pytest.approx(0.01)
        assert W_copy.LOGIT_TEMPERATURE == pytest.approx(100.0)

    @pytest.mark.parametrize("rc", ["duo_logit", "duo_rl"])
    def test_set_logit_scale_and_direct_attribute_behavior(self, rc):
        # Reference with logit_scale=1/120 in constructor
        W_ref = self._build_two_path(rc, logit_scale=1/120)
        W_ref.exec_simulation()
        arr_ref = np.asarray(W_ref.get_link("fast").cum_arrival)

        # Reference with default scale=1/60
        W_def = self._build_two_path(rc)
        W_def.exec_simulation()
        arr_def = np.asarray(W_def.get_link("fast").cum_arrival)
        assert not np.allclose(arr_ref, arr_def)

        # Public setter updates the behavior identically
        W_set = self._build_two_path(rc)
        W_set.set_logit_scale(1/120)
        assert W_set.LOGIT_SCALE == pytest.approx(1/120)
        W_set.exec_simulation()
        np.testing.assert_array_equal(W_set.get_link("fast").cum_arrival, arr_ref)

        # Direct assignment to W.LOGIT_SCALE delegates to set_logit_scale
        W_direct_scale = self._build_two_path(rc)
        W_direct_scale.LOGIT_SCALE = 1/120
        assert W_direct_scale.LOGIT_TEMPERATURE == pytest.approx(120.0)
        assert W_direct_scale.LOGIT_SCALE == pytest.approx(1/120)
        W_direct_scale.exec_simulation()
        np.testing.assert_array_equal(W_direct_scale.get_link("fast").cum_arrival, arr_ref)

        # Backward-compatible direct assignment to W.LOGIT_TEMPERATURE still works and updates LOGIT_SCALE view
        W_direct_temp = self._build_two_path(rc)
        W_direct_temp.LOGIT_TEMPERATURE = 120.0
        assert W_direct_temp.LOGIT_SCALE == pytest.approx(1/120)
        W_direct_temp.exec_simulation()
        np.testing.assert_array_equal(W_direct_temp.get_link("fast").cum_arrival, arr_ref)

        if HAS_JAX:
            p_set, c_set = world_to_jax(self._build_two_path(rc, logit_scale=1/120))
            W_s2 = self._build_two_path(rc)
            W_s2.set_logit_scale(1/120)
            _, c_s2 = world_to_jax(W_s2)
            assert c_set.logit_temperature == pytest.approx(120.0)
            assert c_s2.logit_temperature == pytest.approx(120.0)

            W_prop = self._build_two_path(rc)
            W_prop.LOGIT_SCALE = 1/120
            _, c_prop = world_to_jax(W_prop)
            assert c_prop.logit_temperature == pytest.approx(120.0)

            W_ov = self._build_two_path(rc)
            W_ov.LOGIT_TEMPERATURE = 120.0
            _, c_ov = world_to_jax(W_ov)
            assert c_ov.logit_temperature == 120.0

    def test_set_logit_scale_after_finalize_rechecks_rl_existence(self):
        W = _build_grid_rl()
        W.finalize_scenario()
        with pytest.raises(ValueError, match="Raise logit_scale"):
            W.set_logit_scale(1e-6)
        W2 = _build_grid_rl()
        W2.finalize_scenario()
        with pytest.raises(ValueError, match="Raise logit_scale"):
            W2.LOGIT_SCALE = 1e-6

    @pytest.mark.parametrize("rc", ["duo_logit", "duo_rl"])
    def test_temperature_kwarg_compat_and_precedence(self, rc):
        W_scale = self._build_two_path(rc, logit_scale=1/120)
        W_scale.exec_simulation()
        arr_scale = np.asarray(W_scale.get_link("fast").cum_arrival)

        # logit_temperature alone (float and int): emits warning and matches 1/scale
        with pytest.warns(UserWarning, match="logit_scale"):
            W_tf = self._build_two_path(rc, logit_temperature=120.0)
        assert W_tf.LOGIT_TEMPERATURE == 120.0
        W_tf.exec_simulation()
        np.testing.assert_array_equal(W_tf.get_link("fast").cum_arrival, arr_scale)

        with pytest.warns(UserWarning, match="logit_scale"):
            W_ti = self._build_two_path(rc, logit_temperature=120)
        assert W_ti.LOGIT_TEMPERATURE == 120.0

        with pytest.warns(UserWarning, match="logit_scale"):
            W_tnp = self._build_two_path(rc, logit_temperature=np.int64(120))
        assert W_tnp.LOGIT_TEMPERATURE == 120.0

        # Both logit_scale and logit_temperature specified: logit_temperature wins with warning
        with pytest.warns(UserWarning, match="logit_scale"):
            W_both = self._build_two_path(rc, logit_scale=0.5, logit_temperature=120.0)
        assert W_both.LOGIT_TEMPERATURE == 120.0
        W_both.exec_simulation()
        np.testing.assert_array_equal(W_both.get_link("fast").cum_arrival, arr_scale)

    def test_invalid_values_and_types(self):
        for bad_val in (0, 0.0, -0.1, np.nan, np.inf):
            with pytest.raises(ValueError):
                World(print_mode=0, logit_scale=bad_val)
            with pytest.raises(ValueError):
                World(print_mode=0, logit_temperature=bad_val)
            W = World(print_mode=0)
            with pytest.raises(ValueError):
                W.set_logit_scale(bad_val)
            with pytest.raises(ValueError):
                W.LOGIT_SCALE = bad_val

        for bad_type in (True, False, "0.1", [0.1]):
            with pytest.raises(TypeError):
                World(print_mode=0, logit_scale=bad_type)
            with pytest.raises(TypeError):
                World(print_mode=0, logit_temperature=bad_type)
            W = World(print_mode=0)
            with pytest.raises(TypeError):
                W.set_logit_scale(bad_type)
            with pytest.raises(TypeError):
                W.LOGIT_SCALE = bad_type

        with pytest.raises(TypeError):
            World(print_mode=0, logit_scale=None)
        W = World(print_mode=0)
        with pytest.raises(TypeError):
            W.LOGIT_SCALE = None
