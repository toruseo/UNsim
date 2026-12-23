"""
UNsim: Network Link Transmission Model (LTM) simulator.
"""

import warnings
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import scipy.sparse.linalg
from bisect import bisect_right
from collections import defaultdict
from heapq import heappush, heappop

from .analyzer import Analyzer


def _logit_scale_to_tau(logit_scale, name="logit_scale"):
    """Convert a positive logit scale parameter (1/s) to internal temperature tau (s).

    Parameters
    ----------
    logit_scale : float or int
        Logit scale parameter (1/s).
    name : str, optional
        Parameter name for error messages.

    Returns
    -------
    float
        Internal inverse scale 1 / logit_scale (s).
    """
    if isinstance(logit_scale, (bool, np.bool_)) or not isinstance(logit_scale, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a float or int, got {type(logit_scale).__name__}")
    scale = float(logit_scale)
    if not (0.0 < scale < np.inf):
        raise ValueError(f"{name} must be finite and positive, got {logit_scale!r}")
    return 1.0 / scale


def _resolve_logit_temperature(logit_scale, logit_temperature,
                               scale_name="logit_scale", temp_name="logit_temperature", stacklevel=3):
    """Resolve logit_scale and backward-compatible logit_temperature into internal tau (s).

    When ``logit_temperature`` is not None, it takes precedence with a warning.

    Parameters
    ----------
    logit_scale : float or int
        Logit scale parameter (1/s).
    logit_temperature : float, int, or None
        Deprecated inverse scale parameter (s).
    scale_name : str, optional
        Scale parameter name for messages.
    temp_name : str, optional
        Temperature parameter name for messages.
    stacklevel : int, optional
        Warning stacklevel.

    Returns
    -------
    float
        Internal inverse scale tau (s).
    """
    if logit_temperature is not None:
        if isinstance(logit_temperature, (bool, np.bool_)) or not isinstance(
            logit_temperature, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{temp_name} must be a float or int, got {type(logit_temperature).__name__}")
        tau = float(logit_temperature)
        if not (0.0 < tau < np.inf):
            raise ValueError(f"{temp_name} must be finite and positive, got {logit_temperature!r}")
        warnings.warn(
            f"{temp_name} is deprecated and kept only for backward compatibility; "
            f"use {scale_name} (= 1 / {temp_name}) instead.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return tau
    return _logit_scale_to_tau(logit_scale, name=scale_name)


def equal_tolerance(val, check, rel_tol=0.1, abs_tol=0.0):
    """Check if a value is within tolerance of expected value.

    Parameters
    ----------
    val : float
        Actual value.
    check : float
        Expected value.
    rel_tol : float, optional
        Relative tolerance.
        Default 0.1.
    abs_tol : float, optional
        Absolute tolerance.
        Default 0.0.

    Returns
    -------
    bool
        True if within tolerance.
    """
    if check == 0 and abs_tol == 0:
        abs_tol = 0.1
    return abs(val - check) <= abs(check * rel_tol) + abs_tol


def _interp(array, fractional_index):
    """Linearly interpolate array at a fractional index.

    Parameters
    ----------
    array : list[float]
        Array to interpolate.
    fractional_index : float
        Possibly non-integer index.

    Returns
    -------
    float
        Interpolated value.
    """
    if fractional_index <= 0:
        return array[0]
    max_idx = len(array) - 1
    if fractional_index >= max_idx:
        return array[max_idx]
    i_low = int(fractional_index)
    frac = fractional_index - i_low
    return array[i_low] * (1 - frac) + array[i_low + 1] * frac


_FLAT_TOL = 1e-6  # veh; segments of the cumulative curve narrower than this are treated as flat


def _fifo_lookup(cum_agg, cum_d, value, t_max):
    """Per-destination cumulative counts at a given rank of the aggregate cumulative curve.

    Inverts the piecewise linear curve ``cum_agg`` to find tau <= t_max with cum_agg(tau) = value, and returns cum_d(:, tau).
    This expresses FIFO: the destination composition of vehicles leaving at rank N_D(t) equals the composition at the time they entered, N_U(tau) = N_D(t), so that N_D^s(t) = N_U^s(tau).

    Parameters
    ----------
    cum_agg : sequence[float]
        Aggregate cumulative curve, non-decreasing, indexed by timestep.
    cum_d : np.ndarray
        Per-destination cumulative curves of shape (n_dests, T+1) whose sum over destinations equals ``cum_agg``.
    value : float
        Rank N on the aggregate curve.
    t_max : int
        Largest timestep index allowed for tau.
        Values beyond cum_agg[t_max] are clipped to cum_d[:, t_max].

    Returns
    -------
    np.ndarray
        Per-destination cumulative counts at rank ``value``, shape (n_dests,).
    """
    if t_max <= 0:
        return cum_d[:, 0].copy()
    j = bisect_right(cum_agg, value, 0, t_max + 1) - 1
    j = min(max(j, 0), t_max - 1)
    lo = cum_agg[j]
    hi = cum_agg[j + 1]
    # Segments narrower than _FLAT_TOL vehicles are treated as flat (same rule as the JAX version, where 1/(hi - lo) of a denormal-sized segment would overflow in the backward pass)
    if hi - lo > _FLAT_TOL:
        frac = min(max((value - lo) / (hi - lo), 0.0), 1.0)
    else:
        frac = 0.0
    # Exact endpoints and a + frac*(b-a) form (exact where a == b), so that a destination absent from the segment gets exactly zero: the INM blocks on any positive turning fraction, so rounding dust must not leak into cohorts.
    if frac >= 1.0:
        return cum_d[:, j + 1].copy()
    return cum_d[:, j] + frac * (cum_d[:, j + 1] - cum_d[:, j])


def _cohort_segments(cum_agg, cum_d, r0, r0_d, demand, dt, t_max, P, n_seg):
    """FIFO segments of a sending cohort and their turning fractions.

    The cohort is the vehicles of ranks r0 to r0 + demand*dt on the aggregate cumulative curve ``cum_agg``, in the order in which they leave.
    Vehicles that entered during the same timestep have one destination composition, so the cohort is split at the grid values of ``cum_agg``.
    Each of the first ``n_seg - 1`` segments is the part of one arrival timestep, and the last segment holds the rest of the cohort with its mean composition.
    With ``n_seg = 1`` the whole cohort is one segment.

    Parameters
    ----------
    cum_agg : sequence[float]
        Aggregate cumulative curve, non-decreasing, indexed by timestep.
    cum_d : np.ndarray
        Per-destination cumulative curves of shape (n_dests, T+1) whose sum over destinations equals ``cum_agg``.
    r0 : float
        Rank of the first vehicle of the cohort (the cumulative departures so far).
    r0_d : np.ndarray
        Per-destination cumulative departures so far, shape (n_dests,).
        Their sum is ``r0``.
    demand : float
        Size of the cohort as a flow rate (veh/s).
    dt : float
        Timestep width (s).
    t_max : int
        Largest written timestep index of the curves.
    P : np.ndarray
        Routing matrix of the node, shape (n_dests, n_out).
    n_seg : int
        Number of segments.

    Returns
    -------
    ends : np.ndarray, (n_seg,)
        Flow (veh/s) that has left when each segment is exhausted.
        Non-decreasing, and the last entry is ``demand``.
    tf : np.ndarray, (n_seg, n_out)
        Fraction of the vehicles of each segment that turn to each outlink.
        Rows sum to 1 minus the absorbed fraction (0 when all vehicles are absorbed; equal split for an empty segment).
    """
    K = n_seg
    j0 = bisect_right(cum_agg, r0, 0, t_max + 1) - 1
    j0 = min(max(j0, 0), max(t_max - 1, 0))
    ends = np.empty(K)
    counts = np.empty((K, cum_d.shape[0]))
    g_prev = j0
    for k in range(K - 1):
        g = min(j0 + k + 1, t_max)
        ends[k] = min(max((cum_agg[g] - r0) / dt, 0.0), demand)
        counts[k] = cum_d[:, g] - cum_d[:, g_prev]
        g_prev = g
    ends[K - 1] = demand
    # The last segment starts at a grid value, or at the first vehicle of the cohort if it is the only segment
    start_d = cum_d[:, g_prev] if K > 1 else r0_d
    counts[K - 1] = _fifo_lookup(cum_agg, cum_d, r0 + demand * dt, t_max) - start_d
    counts_pos = np.maximum(counts, 0.0)
    to_out = counts_pos @ P
    total = counts_pos.sum(axis=1, keepdims=True)
    tf = np.where(total > 1e-10, to_out / np.maximum(total, 1e-10), 1.0 / P.shape[1])
    return ends, tf


def _inm_fifo(ends, tf, alpha, supplies, flow_capacity):
    """Incremental Node Model (Floetteroed 2011) on the FIFO segments of the sending cohorts.

    Each inlink sends its segments in order, and the turning fractions of an inlink are those of the segment it is sending.
    An inlink stops when the segment it is sending has vehicles for an outlink without remaining supply.
    The flows into the outlinks therefore equal the flows of the vehicles that leave under FIFO, and no outlink receives more than its supply.

    Parameters
    ----------
    ends : np.ndarray, (I, K)
        Segment ends of each inlink from ``_cohort_segments``.
    tf : np.ndarray, (I, K, J)
        Turning fractions of each segment from ``_cohort_segments``.
    alpha : sequence[float], (I,)
        Merge priorities of the inlinks.
    supplies : sequence[float], (J,)
        Supplies of the outlinks (veh/s).
    flow_capacity : float
        Maximum total flow through the node (veh/s).

    Returns
    -------
    q_in : np.ndarray, (I,)
        Outflow rates of the inlinks.
    q_out : np.ndarray, (J,)
        Inflow rates of the outlinks.
    """
    I, K = ends.shape
    J = len(supplies)
    rows = np.arange(I)
    alpha = np.asarray(alpha, dtype=float)
    # The node flow capacity acts as one more outlink that every vehicle passes
    B_all = np.concatenate([tf, np.ones((I, K, 1))], axis=2)
    Sigma = np.append(np.asarray(supplies, dtype=float), flow_capacity)
    q_in = np.zeros(I)
    q_out = np.zeros(J + 1)
    EPS = 1e-10
    # Turning fractions below EPS_B do not count as "sending to j" in the FIFO blocking rule (see Node._transfer_general)
    EPS_B = 1e-6

    for _ in range(I * K + J + 2):
        k = np.minimum((ends <= q_in[:, None]).sum(axis=1), K - 1)  # segment that each inlink is sending
        seg_end = ends[rows, k]
        B = B_all[rows, k]
        full = q_out >= Sigma - EPS
        d_up = (q_in < ends[:, -1] - EPS) & ~np.any((B > EPS_B) & full[None, :], axis=1)
        if not d_up.any():
            break
        d_down = ~full & np.any(d_up[:, None] & (B > EPS_B), axis=0)
        phi_in = np.where(d_up, alpha, 0.0)
        phi_out = phi_in @ B
        theta_in = np.where(d_up & (phi_in > 1e-15), (seg_end - q_in) / np.maximum(phi_in, 1e-15), np.inf)
        theta_out = np.where(d_down & (phi_out > 1e-15), (Sigma - q_out) / np.maximum(phi_out, 1e-15), np.inf)
        theta = min(theta_in.min(), theta_out.min())
        if theta > 1e17:
            break
        theta = max(theta, 0.0)
        # Inlinks and outlinks that set the step land exactly on the segment end and on the supply
        q_in = np.where(theta_in <= theta, seg_end, q_in + theta * phi_in)
        q_out = np.where(theta_out <= theta, Sigma, q_out + theta * phi_out)

    return q_in, q_out[:J]


RL_INF = 1e15  # sentinel of an unreachable destination in the recursive logit route choice


def rl_backtrack_penalty(ff_cost, link_from, link_to, dest_ids, n_nodes, alpha):
    """Backtrack penalty of the recursive logit route choice, computed once from the free-flow costs.

    pi[o, s] = alpha * max(0, phi[end(o), s] - phi[start(o), s]), where phi[n, s] is the shortest free-flow cost from node n to destination s (Dijkstra on the reversed network).
    Links that move toward the destination have no penalty; every cycle whose potential is not constant has a positive total penalty.

    Parameters
    ----------
    ff_cost : np.ndarray, (n_links,)
        Free-flow link costs (s).
    link_from, link_to : np.ndarray, (n_links,) int
        Start and end node index of each link.
    dest_ids : np.ndarray, (n_dests,) int
        Node index of each destination.
    n_nodes : int
    alpha : float
        Penalty coefficient.

    Returns
    -------
    np.ndarray, (n_links, n_dests)
        Penalty (s).
        ``RL_INF`` for links whose end node cannot reach the destination.
    """
    # Cheapest link of each node pair (a sparse matrix would sum parallel links)
    pair = link_from.astype(np.int64) * n_nodes + link_to
    order = np.lexsort((ff_cost, pair))
    first = np.r_[True, pair[order][1:] != pair[order][:-1]]
    sel = order[first]
    reversed_net = scipy.sparse.csr_matrix((ff_cost[sel], (link_to[sel], link_from[sel])), shape=(n_nodes, n_nodes))
    phi = scipy.sparse.csgraph.dijkstra(reversed_net, indices=dest_ids).T  # (n_nodes, n_dests), inf if unreachable
    phi[np.isinf(phi)] = RL_INF
    pi = alpha * np.maximum(0.0, phi[link_to] - phi[link_from])
    pi[phi[link_to] >= RL_INF] = RL_INF
    return pi


def rl_check_existence(cost_eff, link_from, link_to, dest_ids, n_nodes, tau, rho_max):
    """Check that the recursive logit value function has a fixed point for every destination.

    The weight matrix of destination s on the non-destination nodes is M[n, n'] = sum_{o: n -> n'} exp(-cost_eff[o, s] / tau).
    A fixed point exists iff its spectral radius is below 1.
    Destinations whose maximum row sum is at most ``rho_max`` pass directly (sufficient condition).
    For the others, the Z-matrix A = I - M / rho_max is a nonsingular M-matrix, i.e. the spectral radius of M is below ``rho_max``, iff the solution x of A x = 1 exists and is nonnegative; this sparse solve replaces the eigenvalues.
    The spectral radius is computed only for the error message of a destination that fails.

    Parameters
    ----------
    cost_eff : np.ndarray, (n_links, n_dests)
        Effective free-flow link costs (free-flow time + backtrack penalty).
    link_from, link_to : np.ndarray, (n_links,) int
    dest_ids : np.ndarray, (n_dests,) int
    n_nodes : int
    tau : float
        Inverse of the logit scale parameter (s), i.e. ``1 / logit_scale``.
    rho_max : float
        Safety margin on the spectral radius.

    Raises
    ------
    ValueError
        If the spectral radius of some destination exceeds ``rho_max``.
    """
    w = np.exp(-cost_eff / tau)  # (n_links, n_dests)
    eye = scipy.sparse.identity(n_nodes, format="csc")
    ones = np.ones(n_nodes)
    for di, dest in enumerate(dest_ids):
        wd = w[:, di].copy()
        wd[link_from == dest] = 0.0  # no transitions out of the destination
        if np.bincount(link_from, weights=wd, minlength=n_nodes).max() <= rho_max:
            continue
        M = scipy.sparse.csc_matrix((wd, (link_from, link_to)), shape=(n_nodes, n_nodes))  # parallel links are summed
        x = scipy.sparse.linalg.spsolve(eye - M / rho_max, ones)  # NaN if singular
        if np.all(x >= 0.0):
            continue
        rho = float(np.max(np.abs(np.linalg.eigvals(M.toarray()))))
        if rho > rho_max:
            raise ValueError(
                f"duo_rl: the value function of destination node {int(dest)} has no fixed point within the safety margin "
                f"(spectral radius {rho:.3f} > rl_rho_max={rho_max}). Raise logit_scale or rl_alpha_dial.")


def rl_route_prob_np(cost_eff, link_from, link_to, dest_ids, n_nodes, tau, n_iter):
    """Branching probabilities of the node-based recursive logit (NumPy reference).

    Soft Bellman iteration of the value function V[n, s] = -tau * log sum_{o in out(n)} exp(-(cost_eff[o, s] + V[end(o), s]) / tau) from V = RL_INF (0 at the destination), ``n_iter`` times; then p[o, s] = softmax over out(start(o)) of -(cost_eff[o, s] + V[end(o), s]) / tau.
    The reductions over the outlinks of each node run on a padded (node, slot) layout instead of ufunc.at scatters.

    Parameters
    ----------
    cost_eff : np.ndarray, (n_links, n_dests)
        Effective link costs (s).
    link_from, link_to : np.ndarray, (n_links,) int
    dest_ids : np.ndarray, (n_dests,) int
    n_nodes : int
    tau : float
        Logit temperature (s).
    n_iter : int
        Number of soft Bellman iterations.

    Returns
    -------
    np.ndarray, (n_links, n_dests)
        Fraction of destination-s traffic at node start(o) that takes link o.
    """
    n_dests = len(dest_ids)
    ar = np.arange(n_dests)
    is_dest = np.zeros((n_nodes, n_dests), dtype=bool)
    is_dest[dest_ids, ar] = True
    V = np.where(is_dest, 0.0, RL_INF)

    # Links sorted by start node: the reductions over the outlinks of each node are segment reductions
    order = np.argsort(link_from, kind="stable")
    n_out = np.bincount(link_from, minlength=n_nodes)
    has_out = n_out > 0
    starts = (np.cumsum(n_out) - n_out)[has_out]
    reps = n_out[has_out]
    c_sorted, to_sorted = cost_eff[order], link_to[order]

    def node_logsumexp(V):
        # m: max logit over the outlinks, z: sum of e = exp(logit - m); rows of m and z are the nodes with outlinks
        L = -(c_sorted + V[to_sorted]) / tau
        m = np.maximum.reduceat(L, starts, axis=0)
        e = np.exp(L - np.repeat(m, reps, axis=0))
        return m, np.add.reduceat(e, starts, axis=0), e

    for _ in range(n_iter):
        m, z, _ = node_logsumexp(V)
        V_new = np.full((n_nodes, n_dests), RL_INF)  # nodes without outlinks stay unreachable
        V_new[has_out] = np.minimum(-tau * (m + np.log(z)), RL_INF)
        V = np.where(is_dest, 0.0, V_new)

    _, z, e = node_logsumexp(V)
    p = np.empty_like(e)
    p[order] = e / np.repeat(z, reps, axis=0)
    p[is_dest[link_from]] = 0.0
    return p


class Node:
    """Network node.

    Parameters
    ----------
    W : World
        Parent world.
    name : str
        Node name.
    x : float
        X coordinate for visualization.
    y : float
        Y coordinate for visualization.
    flow_capacity : float, optional
        Maximum flow rate through this node (veh/s).
        Default 1e10 (inactive).
    diverge_ratio : dict[str, float] or None, optional
        Diverge ratios {outlink_name: ratio}.
        Used when auto_diverge=False.
        Ratios for pass-through flow should sum to 1.0.
        None for equal split.
    absorption_ratio : float or None, optional
        Fraction of inflow absorbed (destined for this node).
        0 for pass-through.
        Used when auto_diverge=False.
        None defaults to 0.
    turning_fractions : dict[str, dict[str, float]] or None, optional
        Turning fraction matrix for general nodes (>=2 inlinks, >=2 outlinks).
        Format: {inlink_name: {outlink_name: fraction}}.
        Used by the INM (Incremental Node Model).

    Attributes
    ----------
    inlinks : dict[str, Link]
        Incoming links keyed by name.
    outlinks : dict[str, Link]
        Outgoing links keyed by name.
    demand_queue : float
        Vertical queue length at origin nodes (veh).
    diverge_ratios : dict[str, float]
        Fraction of pass-through flow going to each outlink.
    absorption_ratio : float
        Fraction of inflow destined for this node (0 for pass-through).
    absorbed_count : float
        Cumulative absorbed vehicles (veh).
    """

    def __init__(s, W, name, x, y, flow_capacity=1e10,
                 diverge_ratio=None, absorption_ratio=None,
                 turning_fractions=None):
        s.W = W
        s.name = name
        s.x = x
        s.y = y
        s.flow_capacity = flow_capacity
        s.id = len(W.NODES)
        s.inlinks = {}
        s.outlinks = {}
        s.demand_queue = 0.0
        s.demand_queue_history = []
        s.demand_table = []
        s._user_diverge_ratio = diverge_ratio      # {outlink_name: ratio} or None
        s._user_absorption_ratio = absorption_ratio  # float or None
        s._user_turning_fractions = turning_fractions  # {inlink: {outlink: beta}} or None
        s.diverge_ratios = {}
        s.absorption_ratio = 0.0
        s.absorbed_count = 0.0
        s.turning_fraction_matrix = None  # built by build_turning_fraction_matrix
        s._node_type = None

        W.NODES.append(s)
        W.NODES_NAME_DICT[name] = s

    def node_type(s):
        """Classify node type from link topology.

        Returns
        -------
        str
            One of "origin", "destination", "dummy", "merge", "diverge", "general".
        """
        if s._node_type is not None:
            return s._node_type
        has_in = len(s.inlinks) > 0
        has_out = len(s.outlinks) > 0
        if not has_in and has_out:
            s._node_type = "origin"
        elif has_in and not has_out:
            s._node_type = "destination"
        elif len(s.inlinks) == 1 and len(s.outlinks) == 1:
            s._node_type = "dummy"
        elif len(s.inlinks) >= 2 and len(s.outlinks) == 1:
            s._node_type = "merge"
        elif len(s.inlinks) == 1 and len(s.outlinks) >= 2:
            s._node_type = "diverge"
        else:
            s._node_type = "general"
        return s._node_type

    def get_demand_at(s, t):
        """Get external demand flow rate at time t.

        Parameters
        ----------
        t : float
            Time in seconds.

        Returns
        -------
        float
            Total demand flow rate (veh/s).
        """
        total = 0.0
        for t_start, t_end, flow in s.demand_table:
            if t_start <= t < t_end:
                total += flow
        return total

    def compute_transfer(s, t_index, demands, supplies):
        """Compute flow rates at this node for one timestep.

        Dispatches to the appropriate node model based on node type.

        Parameters
        ----------
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        """
        ntype = s.node_type()
        if ntype == "origin":
            s._transfer_origin(t_index, demands, supplies)
        elif ntype == "destination":
            s._transfer_destination(t_index, demands, supplies)
        elif ntype == "dummy":
            s._transfer_dummy(t_index, demands, supplies)
        elif ntype == "merge":
            s._transfer_merge(t_index, demands, supplies)
        elif ntype == "diverge":
            s._transfer_diverge(t_index, demands, supplies)
        elif ntype == "general":
            s._transfer_general(t_index, demands, supplies)

    def _transfer_origin(s, t_index, demands, supplies):
        """Origin node model with vertical queue.

        Parameters
        ----------
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        """
        dt = s.W.DELTAT
        t = t_index * dt
        external_demand = s.get_demand_at(t)

        if len(s.outlinks) == 1:
            outlink = list(s.outlinks.values())[0]
            effective_demand = external_demand + s.demand_queue / dt
            supply = supplies[outlink]
            flow = min(effective_demand, supply)
            flow = min(flow, s.flow_capacity)
            flow = max(flow, 0)
            outlink.inflow_rate = flow
            s.demand_queue += (external_demand - flow) * dt
            s.demand_queue = max(0.0, s.demand_queue)
        else:
            effective_demand = external_demand + s.demand_queue / dt
            min_flow = effective_demand
            for outlink in s.outlinks.values():
                beta = s.diverge_ratios.get(outlink.name, 0)
                if beta > 0:
                    min_flow = min(min_flow, supplies[outlink] / beta)
            min_flow = min(min_flow, s.flow_capacity)
            flow = max(min(min_flow, effective_demand), 0)
            for outlink in s.outlinks.values():
                beta = s.diverge_ratios.get(outlink.name, 0)
                outlink.inflow_rate = beta * flow
            s.demand_queue += (external_demand - flow) * dt
            s.demand_queue = max(0.0, s.demand_queue)

        s.demand_queue_history.append(s.demand_queue)

    def _transfer_destination(s, t_index, demands, supplies):
        """Destination node model.
        Accepts all incoming demand.

        Parameters
        ----------
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        """
        for inlink in s.inlinks.values():
            inlink.outflow_rate = demands[inlink]
            s.absorbed_count += demands[inlink] * s.W.DELTAT

    def _transfer_dummy(s, t_index, demands, supplies):
        """Dummy node model (1 inlink, 1 outlink) with optional absorption.

        Parameters
        ----------
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        """
        inlink = list(s.inlinks.values())[0]
        outlink = list(s.outlinks.values())[0]
        D = demands[inlink]
        pass_ratio = 1 - s.absorption_ratio

        if pass_ratio > 1e-10:
            flow = min(D, supplies[outlink] / pass_ratio)
        else:
            flow = D
        flow = min(flow, s.flow_capacity)
        flow = max(flow, 0)
        inlink.outflow_rate = flow
        outlink.inflow_rate = flow * pass_ratio
        s.absorbed_count += flow * s.absorption_ratio * s.W.DELTAT

    def _transfer_merge(s, t_index, demands, supplies):
        """Merge node model with optional absorption.
        Uses mid-value formula for 2-link case.

        Parameters
        ----------
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        """
        inlinks = list(s.inlinks.values())
        outlink = list(s.outlinks.values())[0]
        pass_ratio = 1.0 - s.absorption_ratio

        if pass_ratio > 1e-10:
            S = min(supplies[outlink] / pass_ratio, s.flow_capacity)
        else:
            S = s.flow_capacity

        Ds = [demands[l] for l in inlinks]
        total_D = sum(Ds)

        if total_D <= S:
            for i, l in enumerate(inlinks):
                l.outflow_rate = Ds[i]
            total_in = total_D
        else:
            priorities = [l.merge_priority for l in inlinks]
            total_p = sum(priorities)
            alphas = [p / total_p for p in priorities]

            if len(inlinks) == 2:
                D1, D2 = Ds[0], Ds[1]
                a1, a2 = alphas[0], alphas[1]
                q1 = sorted([D1, S - D2, a1 * S])[1]
                q2 = sorted([D2, S - D1, a2 * S])[1]
                q1 = max(q1, 0)
                q2 = max(q2, 0)
                inlinks[0].outflow_rate = q1
                inlinks[1].outflow_rate = q2
                total_in = q1 + q2
            else:
                flows = []
                for i in range(len(inlinks)):
                    flows.append(min(Ds[i], alphas[i] * S))
                total_flow = sum(flows)
                if total_flow < S:
                    remaining = S - total_flow
                    for i in range(len(inlinks)):
                        extra = min(Ds[i] - flows[i], remaining)
                        if extra > 0:
                            flows[i] += extra
                            remaining -= extra
                for i, l in enumerate(inlinks):
                    l.outflow_rate = max(flows[i], 0)
                total_in = sum(l.outflow_rate for l in inlinks)

        outlink.inflow_rate = total_in * pass_ratio
        s.absorbed_count += total_in * s.absorption_ratio * s.W.DELTAT

    def _transfer_diverge(s, t_index, demands, supplies):
        """Diverge node model with optional absorption.
        Splits pass-through flow by diverge ratios.

        Parameters
        ----------
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        """
        inlink = list(s.inlinks.values())[0]
        outlinks = list(s.outlinks.values())
        pass_ratio = 1.0 - s.absorption_ratio

        D = demands[inlink]
        min_flow = D
        for outlink in outlinks:
            beta = s.diverge_ratios.get(outlink.name, 0) * pass_ratio
            if beta > 1e-10:
                min_flow = min(min_flow, supplies[outlink] / beta)
        if s.flow_capacity is not None:
            min_flow = min(min_flow, s.flow_capacity)
        flow = max(min(min_flow, D), 0)

        inlink.outflow_rate = flow
        for outlink in outlinks:
            beta = s.diverge_ratios.get(outlink.name, 0) * pass_ratio
            outlink.inflow_rate = beta * flow
        s.absorbed_count += flow * s.absorption_ratio * s.W.DELTAT

    def build_turning_fraction_matrix(s):
        """Build the I x J turning fraction matrix from user specification or diverge ratios.

        Called by ``World.finalize_scenario()`` for general nodes.
        Uses ``turning_fractions`` when specified and ``auto_diverge=False``, otherwise ``diverge_ratios`` when populated, and defaults to equal split 1/J.
        """
        inlinks_list = list(s.inlinks.values())
        outlinks_list = list(s.outlinks.values())
        I = len(inlinks_list)
        J = len(outlinks_list)

        B = [[0.0] * J for _ in range(I)]

        if s._user_turning_fractions and not s.W.AUTO_DIVERGE:
            in_idx = {l.name: i for i, l in enumerate(inlinks_list)}
            out_idx = {l.name: j for j, l in enumerate(outlinks_list)}
            for in_name, out_dict in s._user_turning_fractions.items():
                i = in_idx.get(in_name)
                if i is None:
                    continue
                for out_name, beta in out_dict.items():
                    j = out_idx.get(out_name)
                    if j is not None:
                        B[i][j] = beta
        elif s.diverge_ratios:
            for i in range(I):
                for j, outlink in enumerate(outlinks_list):
                    B[i][j] = s.diverge_ratios.get(outlink.name, 0.0)
        else:
            equal_share = 1.0 / J if J > 0 else 0.0
            for i in range(I):
                for j in range(J):
                    B[i][j] = equal_share

        s.turning_fraction_matrix = B

    def _transfer_general(s, t_index, demands, supplies):
        """General node model using the Incremental Node Model (Floetteroed 2011).

        Handles arbitrary m-input x n-output nodes with turning fraction matrix B[i][j] and merge priority alpha[i].

        Parameters
        ----------
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        """
        inlinks_list = list(s.inlinks.values())
        outlinks_list = list(s.outlinks.values())
        I = len(inlinks_list)
        J = len(outlinks_list)

        Delta = [demands[l] for l in inlinks_list]
        Sigma = [supplies[l] for l in outlinks_list]
        alpha = [l.merge_priority for l in inlinks_list]
        pass_ratio = 1.0 - s.absorption_ratio
        B = [[b * pass_ratio for b in row] for row in s.turning_fraction_matrix]

        q_in = [0.0] * I
        q_out = [0.0] * J
        EPS = 1e-10
        # Turning fractions below EPS_B do not count as "sending to j" in the FIFO blocking rule, so that numerically negligible per-destination flows cannot block an inlink (keeps Python and JAX results consistent).
        EPS_B = 1e-6

        for _ in range(I + J + 1):
            # D_up: inlinks that can still send flow (FIFO condition)
            D_up = [False] * I
            for i in range(I):
                if q_in[i] >= Delta[i] - EPS:
                    continue
                blocked = False
                for j in range(J):
                    if B[i][j] > EPS_B and q_out[j] >= Sigma[j] - EPS:
                        blocked = True
                        break
                D_up[i] = not blocked

            # D_down: outlinks that can still receive flow from active inlinks
            D_down = [False] * J
            for j in range(J):
                if q_out[j] >= Sigma[j] - EPS:
                    continue
                for i in range(I):
                    if D_up[i] and B[i][j] > EPS_B:
                        D_down[j] = True
                        break

            if not any(D_up):
                break

            # Compute phi (priority-weighted direction)
            phi_in = [alpha[i] if D_up[i] else 0.0 for i in range(I)]
            phi_out = [sum(B[i][j] * phi_in[i] for i in range(I)) for j in range(J)]

            # Compute theta (maximum step size)
            theta = float('inf')
            for i in range(I):
                if D_up[i] and phi_in[i] > 1e-15:
                    theta = min(theta, (Delta[i] - q_in[i]) / phi_in[i])
            for j in range(J):
                if D_down[j] and phi_out[j] > 1e-15:
                    theta = min(theta, (Sigma[j] - q_out[j]) / phi_out[j])

            if theta <= 0 or theta > 1e17:
                break

            # Update flows
            for i in range(I):
                q_in[i] += theta * phi_in[i]
            for j in range(J):
                q_out[j] += theta * phi_out[j]

        # Store results
        for i, link in enumerate(inlinks_list):
            link.outflow_rate = q_in[i]
        for j, link in enumerate(outlinks_list):
            link.inflow_rate = q_out[j]
        s.absorbed_count += max(sum(q_in) - sum(q_out), 0.0) * s.W.DELTAT

    def __repr__(s):
        return f"<Node '{s.name}'>"


class Link:
    """Network link with triangular fundamental diagram.

    Parameters
    ----------
    W : World
        Parent world.
    name : str
        Link name.
    start_node : Node or str
        Upstream node (or its name).
    end_node : Node or str
        Downstream node (or its name).
    length : float
        Link length (m).
    free_flow_speed : float, optional
        Free flow speed u (m/s).
        Default 20.
    jam_density : float, optional
        Jam density kappa (veh/m).
        Default 0.2.
    merge_priority : float, optional
        Merge priority weight at downstream merge nodes.
        Default 1.
    capacity_out : float, optional
        Maximum outflow rate (veh/s).
        Default 1e10 (inactive).
    capacity_in : float, optional
        Maximum inflow rate (veh/s).
        Default 1e10 (inactive).
    capacity : float or None, optional
        Link capacity q* (veh/s).
        Overrides default derivation.
    backward_wave_speed : float or None, optional
        Congestion wave speed w (m/s).
        Overrides default derivation.
    congestion_pricing : callable or None, optional
        Dynamic congestion pricing function.
        Takes time (s) as input, returns toll value in seconds (time equivalent).
        Used as additional cost in DUO route choice.
        Default None (no toll).

    Attributes
    ----------
    u : float
        Free flow speed (m/s).
    w : float
        Congestion wave speed (m/s).
    kappa : float
        Jam density (veh/m).
    q_star : float
        Capacity (veh/s).
    k_star : float
        Critical density (veh/m).
    cum_arrival : list[float]
        Cumulative inflow count N_U at each timestep.
    cum_departure : list[float]
        Cumulative outflow count N_D at each timestep.
    """

    def __init__(s, W, name, start_node, end_node, length,
                 free_flow_speed=20, jam_density=0.2,
                 merge_priority=1, capacity_out=1e10, capacity_in=1e10,
                 capacity=None, backward_wave_speed=None,
                 congestion_pricing=None):
        s.W = W
        s.name = name
        s.length = length
        s.merge_priority = merge_priority
        s.capacity_out = capacity_out
        s.capacity_in = capacity_in

        if isinstance(start_node, str):
            start_node = W.get_node(start_node)
        if isinstance(end_node, str):
            end_node = W.get_node(end_node)
        s.start_node = start_node
        s.end_node = end_node

        start_node.outlinks[name] = s
        end_node.inlinks[name] = s

        s.u = free_flow_speed
        s.tau = W.REACTION_TIME

        if backward_wave_speed is not None:
            s.w = backward_wave_speed
            s.kappa = 1 / (s.tau * s.w) if capacity is None else None
        else:
            s.kappa = jam_density
            s.w = 1 / (s.tau * s.kappa)

        if capacity is not None:
            s.q_star = capacity
            s.capacity = capacity
            # Derive kappa from u, w, q*: q* = u*w*kappa/(u+w) -> kappa = q*(u+w)/(u*w)
            s.kappa = capacity * (s.u + s.w) / (s.u * s.w)
            s.k_star = capacity / s.u
        else:
            s.capacity = s.u * s.w * s.kappa / (s.u + s.w)
            s.q_star = s.capacity
            s.k_star = s.capacity / s.u

        # Record which FD quantities are independent (provenance).
        # "u_kappa_tau": (u, kappa, tau) independent; w and q* derived.
        # "u_w_capacity": (u, w, q*) independent; kappa derived.
        # "u_w_tau": (u, w, tau) independent; kappa and q* derived.
        if capacity is not None:
            s.fd_parameterization = "u_w_capacity"
        elif backward_wave_speed is not None:
            s.fd_parameterization = "u_w_tau"
        else:
            s.fd_parameterization = "u_kappa_tau"

        s.offset_u = None
        s.offset_w = None
        s.cum_arrival = None
        s.cum_departure = None
        s.inflow_rate = 0.0
        s.outflow_rate = 0.0
        # Congestion pricing
        s.congestion_pricing = congestion_pricing

        # DUO per-destination tracking
        s.cum_arrival_d = {}   # {dest_name: [float]}
        s.cum_departure_d = {}
        s.inflow_rate_d = {}   # {dest_name: float} current timestep
        s.outflow_rate_d = {}  # {dest_name: float}

        s.id = len(W.LINKS)
        W.LINKS.append(s)
        W.LINKS_NAME_DICT[name] = s

    def get_toll(s, t):
        """Get congestion toll at time t.

        Parameters
        ----------
        t : float
            Time in seconds.

        Returns
        -------
        float
            Toll value in seconds (time equivalent).
        """
        if s.congestion_pricing is not None:
            return s.congestion_pricing(t)
        return 0.0

    def init_after_scenario(s):
        """Initialize cumulative count arrays and precompute offsets.

        Called by ``World.finalize_scenario()``.
        """
        dt = s.W.DELTAT
        tsize = s.W.TSIZE
        s.offset_u = s.length / (s.u * dt)
        s.offset_w = s.length / (s.w * dt)
        s.cum_arrival = [0.0] * (tsize + 1)
        s.cum_departure = [0.0] * (tsize + 1)

    def compute_demand(s, t_index):
        """Compute sending flow (demand) D_l(t).

        D_l(t) = min{(N_U(t+dt-d/u) - N_D(t)) / dt, q*, capacity_out}

        Parameters
        ----------
        t_index : int
            Current timestep index.

        Returns
        -------
        float
            Demand flow rate (veh/s).
        """
        dt = s.W.DELTAT
        N_U_past = _interp(s.cum_arrival, t_index + 1 - s.offset_u)
        N_D_now = s.cum_departure[t_index]

        D = min((N_U_past - N_D_now) / dt, s.q_star)
        D = max(D, 0)

        D = min(D, s.capacity_out)
        return D

    def compute_supply(s, t_index):
        """Compute receiving flow (supply) S_l(t).

        S_l(t) = min{(N_D(t+dt-d/w) + kappa*d - N_U(t)) / dt, q*, capacity_in}

        Parameters
        ----------
        t_index : int
            Current timestep index.

        Returns
        -------
        float
            Supply flow rate (veh/s).
        """
        dt = s.W.DELTAT
        N_D_past = _interp(s.cum_departure, t_index + 1 - s.offset_w)
        N_U_now = s.cum_arrival[t_index]

        S = min((N_D_past + s.kappa * s.length - N_U_now) / dt, s.q_star)
        S = max(S, 0)

        S = min(S, s.capacity_in)
        return S

    def compute_N(s, t_seconds, x):
        """Compute cumulative count N(t, x) using Newell's simplified KW theory.

        N(t,x) = min{N_U(t - x/u), N_D(t - (d-x)/w) + kappa*(d-x)}

        Parameters
        ----------
        t_seconds : float
            Time in seconds.
        x : float
            Position from upstream end (m).
            0 <= x <= length.

        Returns
        -------
        float
            Cumulative vehicle count.
        """
        dt = s.W.DELTAT
        t_free = t_seconds - x / s.u
        idx_free = t_free / dt
        N_free = _interp(s.cum_arrival, idx_free)

        t_cong = t_seconds - (s.length - x) / s.w
        idx_cong = t_cong / dt
        N_cong = _interp(s.cum_departure, idx_cong) + s.kappa * (s.length - x)

        return min(N_free, N_cong)

    def _compute_state_point(s, t, x):
        """Compute (q, k, v) at a point analytically from Newell's formula.

        Determines free-flow or congested regime, then computes q from the derivative of the active boundary curve.
        k and v follow from the FD.
        This guarantees FD consistency (no numerical differentiation artifacts).

        Parameters
        ----------
        t : float
            Time (s).
        x : float
            Position from upstream end (m).

        Returns
        -------
        q : float
            Flow (veh/s).
        k : float
            Density (veh/m).
        v : float
            Speed (m/s).
        """
        dt = s.W.DELTAT

        # Free-flow branch
        t_free = t - x / s.u
        idx_free = t_free / dt
        N_free = _interp(s.cum_arrival, idx_free)

        # Congested branch
        t_cong = t - (s.length - x) / s.w
        idx_cong = t_cong / dt
        N_cong = _interp(s.cum_departure, idx_cong) + s.kappa * (s.length - x)

        if N_free <= N_cong:
            # Free-flow regime: q = dN_U/dt at the reference time
            if idx_free < 0:
                # Before simulation start: no traffic has arrived here yet
                q = 0
            else:
                i = max(0, min(int(idx_free), len(s.cum_arrival) - 2))
                q = max((s.cum_arrival[i + 1] - s.cum_arrival[i]) / dt, 0)
            q = min(q, s.q_star)
            k = q / s.u
            v = s.u
        else:
            # Congested regime: q = dN_D/dt at the reference time
            if idx_cong < 0:
                # Before simulation start: no departures yet
                q = 0
            else:
                i = max(0, min(int(idx_cong), len(s.cum_departure) - 2))
                q = max((s.cum_departure[i + 1] - s.cum_departure[i]) / dt, 0)
            q = min(q, s.q_star)
            k = s.kappa - q / s.w
            v = q / k if k > 1e-10 else 0
        return q, k, v

    @staticmethod
    def _parse_arg(val, default):
        """Parse a scalar or 2-element range [lo, hi].

        Returns
        -------
        is_range : bool
        lo : float
        hi : float
            For scalars, lo == hi == val.
        """
        if val is None:
            return False, default, default
        a = np.asarray(val, dtype=float)
        if a.ndim == 0:
            v = a.item()
            return False, v, v
        if a.shape == (2,):
            return True, float(a[0]), float(a[1])
        raise ValueError(f"Expected scalar or 2-element range, got shape {a.shape}")

    def q(s, t, x=None):
        """Compute flow rate q = dN/dt (veh/s) using Newell's formula.

        Averages are computed directly from N differences:
        - q([t0,t1], x)         = (N(t1,x) - N(t0,x)) / (t1-t0)
        - q([t0,t1], [x0,x1])   = Edie's q from 4-corner N values.

        Parameters
        ----------
        t : float or list[float]
            Time (s).
            Scalar for a point, [t0, t1] for time-range average.
        x : float or list[float] or None, optional
            Position from upstream end (m).
            Scalar for a point, [x0, x1] for space-range average.
            None for link midpoint.

        Returns
        -------
        float
            Flow rate, or average flow rate over the specified range.
        """
        t_rng, t0, t1 = s._parse_arg(t, None)
        x_rng, x0, x1 = s._parse_arg(x, s.length / 2)

        if t_rng and x_rng:
            # Edie's q = total distance / area, trapezoidal in x
            dt = t1 - t0
            return max(((s.compute_N(t1, x0) - s.compute_N(t0, x0))
                      + (s.compute_N(t1, x1) - s.compute_N(t0, x1))) / (2 * dt), 0)
        elif t_rng:
            # Exact: (N(t1,x) - N(t0,x)) / dt
            return max((s.compute_N(t1, x0) - s.compute_N(t0, x0)) / (t1 - t0), 0)
        elif x_rng:
            # Average of point values at boundaries
            q0 = s._compute_state_point(t0, x0)[0]
            q1 = s._compute_state_point(t0, x1)[0]
            return (q0 + q1) / 2
        else:
            return s._compute_state_point(t0, x0)[0]

    def k(s, t, x=None):
        """Compute density k = -dN/dx (veh/m) using Newell's formula.

        Averages are computed directly from N differences:
        - k(t, [x0,x1])         = (N(t,x0) - N(t,x1)) / (x1-x0)
        - k([t0,t1], [x0,x1])   = Edie's k from 4-corner N values.

        Parameters
        ----------
        t : float or list[float]
            Time (s).
            Scalar for a point, [t0, t1] for time-range average.
        x : float or list[float] or None, optional
            Position from upstream end (m).
            Scalar for a point, [x0, x1] for space-range average.
            None for link midpoint.

        Returns
        -------
        float
            Density, or average density over the specified range.
        """
        t_rng, t0, t1 = s._parse_arg(t, None)
        x_rng, x0, x1 = s._parse_arg(x, s.length / 2)

        if t_rng and x_rng:
            # Edie's k = total time / area, trapezoidal in t
            dx = x1 - x0
            return max(((s.compute_N(t0, x0) - s.compute_N(t0, x1))
                      + (s.compute_N(t1, x0) - s.compute_N(t1, x1))) / (2 * dx), 0)
        elif x_rng:
            # Exact: (N(t,x0) - N(t,x1)) / dx
            return max((s.compute_N(t0, x0) - s.compute_N(t0, x1)) / (x1 - x0), 0)
        elif t_rng:
            # Average of point values at boundaries
            k0 = s._compute_state_point(t0, x0)[1]
            k1 = s._compute_state_point(t1, x0)[1]
            return (k0 + k1) / 2
        else:
            return s._compute_state_point(t0, x0)[1]

    def v(s, t, x=None):
        """Compute speed v = q/k (m/s) using Newell's formula.

        For point queries, uses analytical FD-consistent computation.
        For range queries, v = q_range / k_range (space-mean speed).

        Parameters
        ----------
        t : float or list[float]
            Time (s).
            Scalar for a point, [t0, t1] for time-range average.
        x : float or list[float] or None, optional
            Position from upstream end (m).
            Scalar for a point, [x0, x1] for space-range average.
            None for link midpoint.

        Returns
        -------
        float
            Speed, or average speed over the specified range.
        """
        t_rng, t0, t1 = s._parse_arg(t, None)
        x_rng, x0, x1 = s._parse_arg(x, s.length / 2)
        if not t_rng and not x_rng:
            return s._compute_state_point(t0, x0)[2]
        q_val = s.q(t, x)
        k_val = s.k(t, x)
        return q_val / k_val if k_val > 1e-10 else float(s.u)

    def instantaneous_travel_time(s, t_seconds, method="multipoint", n_segments=10):
        """Compute instantaneous link travel time.

        Parameters
        ----------
        t_seconds : float
            Current time (s).
        method : str, optional
            "avg_density" -- single average density k_avg=(N_U-N_D)/L -> FD -> tau=L/v.
            "multipoint" -- spatial integration with N(t,x) curves (default).
        n_segments : int, optional
            Number of segments for multipoint method.
            Default 10.

        Returns
        -------
        float
            Instantaneous travel time (s).
        """
        if method == "avg_density":
            dt = s.W.DELTAT
            t_idx = int(t_seconds / dt)
            t_idx = max(0, min(t_idx, len(s.cum_arrival) - 1))
            n_on = max(s.cum_arrival[t_idx] - s.cum_departure[t_idx], 0)
            k_avg = n_on / s.length
            k_star = s.q_star / s.u
            if k_avg <= k_star:
                v = s.u
            else:
                v = s.w * (s.kappa - k_avg) / max(k_avg, 1e-10)
            v = max(min(v, s.u), 0.01)
            return s.length / v

        # multipoint: spatial integration
        L = s.length
        dx = L / n_segments
        k_star = s.q_star / s.u
        total_tt = 0.0

        for i in range(n_segments):
            x0 = i * dx
            x1 = (i + 1) * dx
            N0 = s.compute_N(t_seconds, x0)
            N1 = s.compute_N(t_seconds, x1)
            k_seg = max((N0 - N1) / dx, 0)

            if k_seg <= k_star:
                v = s.u
            else:
                v = s.w * (s.kappa - k_seg) / max(k_seg, 1e-10)
            v = max(min(v, s.u), 0.01)
            total_tt += dx / v

        return total_tt

    def __repr__(s):
        return f"<Link '{s.name}'>"


class Demand:
    """One OD traffic demand declaration.

    Returned by ``World.adddemand()`` or ``World.adddemand_path()`` so that each declaration can be referenced individually, e.g. as a differentiation target.

    Parameters
    ----------
    W : World
        Parent world.
    orig : str
        Origin node name.
    dest : str
        Destination node name.
    t_start : float
        Demand start time (s).
    t_end : float
        Demand end time (s).
    flow : float
        Demand flow rate (veh/s).
    path : tuple[str, ...] or None, optional
        Explicit ordered sequence of link names when ``route_choice="path"``.

    Attributes
    ----------
    id : int
        Index of this declaration in ``World.DEMANDS``.
    path : tuple[str, ...] or None
        Explicit link name sequence, or None for OD-routed demands.
    path_id : int or None
        Deduplicated path index assigned by ``World.finalize_scenario()`` when ``route_choice="path"``.
    """

    def __init__(s, W, orig, dest, t_start, t_end, flow, path=None):
        s.W = W
        s.orig = orig
        s.dest = dest
        s.t_start = t_start
        s.t_end = t_end
        s.flow = flow
        s.path = tuple(path) if path is not None else None
        s.path_id = None
        s.id = len(W.DEMANDS)
        W.DEMANDS.append(s)

    def __repr__(s):
        if s.path is not None:
            return f"<Demand {s.orig}->{s.dest} [{s.t_start}, {s.t_end}) flow={s.flow} path={list(s.path)}>"
        return f"<Demand {s.orig}->{s.dest} [{s.t_start}, {s.t_end}) flow={s.flow}>"


class World:
    """Simulation world managing nodes, links, demand, and execution.

    Parameters
    ----------
    name : str, optional
        Scenario name.
    deltat : float or None, optional
        Simulation timestep width (s).
        None (default) for automatic setting as min(d_l/u_l) across all links.
    tmax : float, optional
        Total simulation duration (s).
    print_mode : int, optional
        Print progress messages.
        Default 1.
    save_mode : int, optional
        Save results.
        Default 1.
    reaction_time : float, optional
        Reaction time for FD computation (s).
        Default 1.
    auto_diverge : bool, optional
        If True, automatically compute diverge/absorption ratios from OD demand composition and shortest paths.
        If False (default), use ratios specified in addNode (diverge_ratio, absorption_ratio).
    route_choice : str or None, optional
        "fix", "aon", "duo", "duo_multipoint", "duo_logit" (default), "duo_rl" or "path".
        None is the same as "duo_logit".
        "duo_rl" is the node-based recursive logit: at each node the outlinks are chosen by a logit on link cost + expected minimum cost (logsum) of the downstream node.
        "path" assigns every demand strictly along its explicitly specified link sequence.
    logit_scale : float, optional
        Scale parameter (1/s) of the logit route choice ("duo_logit" and "duo_rl"), multiplying the negative generalized cost in the logit utility.
        Default 1/60.
        This is a behavioral parameter of the route choice model and should be set to reflect realistic driver perception; it is not an optimization hyperparameter to be annealed.
    logit_temperature : float or None, optional
        Deprecated backward-compatibility parameter specifying the inverse scale ``1 / logit_scale`` (s).
        Default None.
        When a float or int is given, it takes precedence over ``logit_scale`` with a warning.
    rl_alpha_dial : float, optional
        "duo_rl" only.
        Coefficient of the backtrack penalty alpha * max(0, phi[end] - phi[start]) added to the cost of each link, where phi is the free-flow shortest time to the destination.
        Default 1.5.
    rl_gamma_adj : float, optional
        "duo_rl" only (JAX).
        Damping factor of the implicit derivative in forward and reverse mode.
        With 1, the derivative is exact when both iterations converge.
        Default 0.99.
    rl_n_iter : int, optional
        "duo_rl" only.
        Number of iterations for the soft Bellman value function and its implicit derivative.
        Default 50.
    rl_rho_max : float, optional
        "duo_rl" only.
        Safety margin of the existence check of the value function: the spectral radius of the free-flow weight matrix of each destination must not exceed it.
        Default 0.9.
    node_fifo : str, optional
        Per-destination allocation at nodes in the destination-aware modes ("aon", "duo", "duo_multipoint", "duo_logit").
        "fix" is a single-commodity model without destination classes, so the option has no effect there.
        "strict" (default): FIFO by the inverse mapping of the cumulative curves, N_D^s(t) = N_U^s(tau), N_U(tau) = N_D(t).
        The node model runs on the FIFO segments of each inlink's sending cohort (vehicles that entered in the same timestep), so the flows into the outlinks follow the vehicles that leave.
        "coarse": lightweight approximation.
        Departures are allocated in proportion to the composition of all vehicles that have entered the link, turning fractions from the composition of the vehicles on the inlinks (shared by all inlinks of a node), and origin queues depart in proportion to the queued composition.
        Does not need the per-destination arrival history and violates FIFO.
    fifo_segments : int, optional
        Number of FIFO segments into which each sending cohort is split in the node model of node_fifo="strict".
        Default 4.
        A cohort with more arrival timesteps keeps its first ``fifo_segments - 1`` ones apart and merges the rest.
        With 1 the whole cohort is one segment (simplified mode): the turning fractions follow the composition of the whole cohort, the node model needs fewer iterations, and the inflow of a link can exceed its supply in the steps in which the composition of a cohort changes.
    duo_travel_time : str, optional
        Link travel times used by the route choice of "duo", "duo_multipoint" and "duo_logit" at each route update.
        "instant": instantaneous travel times at the route update step.
        "average" (default): mean of the instantaneous travel times of the steps after the previous route update up to and including the route update step.

    Attributes
    ----------
    NODES : list[Node]
        All nodes.
    LINKS : list[Link]
        All links.
    analyzer : Analyzer
        Result analyzer (created after finalize_scenario).
    """

    def __init__(s, name="", deltat=None, tmax=2000, print_mode=1,
                 save_mode=1, show_mode=0, reaction_time=1,
                 random_seed=None, auto_diverge=False,
                 route_choice="duo_logit", logit_scale=1/60, logit_temperature=None,
                 node_fifo="strict", duo_travel_time="average", fifo_segments=4,
                 rl_alpha_dial=1.5, rl_gamma_adj=0.99, rl_n_iter=50, rl_rho_max=0.9,
                 **kwargs):
        if node_fifo not in ("strict", "coarse"):
            raise ValueError(f"node_fifo must be 'strict' or 'coarse', got {node_fifo!r}")
        s.NODE_FIFO = node_fifo
        if int(fifo_segments) != fifo_segments or fifo_segments < 1:
            raise ValueError(f"fifo_segments must be a positive integer, got {fifo_segments!r}")
        s.FIFO_SEGMENTS = int(fifo_segments)
        if duo_travel_time not in ("instant", "average"):
            raise ValueError(f"duo_travel_time must be 'instant' or 'average', got {duo_travel_time!r}")
        s.DUO_TRAVEL_TIME = duo_travel_time
        s.NAME = name
        s.DELTAT = deltat  # None = auto-compute in finalize_scenario
        s.TMAX = tmax
        s.REACTION_TIME = reaction_time
        s.AUTO_DIVERGE = auto_diverge
        # Route choice: "fix", "aon", "duo", "duo_multipoint", "duo_logit" (default), "duo_rl", "path"
        if route_choice is None:
            route_choice = "duo_logit"
        if route_choice not in ("fix", "aon", "duo", "duo_multipoint", "duo_logit", "duo_rl", "path"):
            raise ValueError(f"route_choice must be 'fix', 'aon', 'duo', 'duo_multipoint', 'duo_logit', 'duo_rl' or 'path', got {route_choice!r}")
        s.ROUTE_CHOICE = route_choice
        s.LOGIT_TEMPERATURE = _resolve_logit_temperature(logit_scale, logit_temperature)
        s.RL_ALPHA_DIAL = rl_alpha_dial
        s.RL_GAMMA_ADJ = rl_gamma_adj
        s.RL_N_ITER = int(rl_n_iter)
        s.RL_RHO_MAX = rl_rho_max
        s.print_mode = print_mode
        s.save_mode = save_mode

        s.NODES = []
        s.LINKS = []
        s.NODES_NAME_DICT = {}
        s.LINKS_NAME_DICT = {}
        s.demand_info = []
        s.DEMANDS = []

        s.TSIZE = 0
        s.T = 0
        s.TIME = 0.0
        s.finalized = False
        s.analyzer = None

        s._shortest_paths = {}
        s._ff_travel_times = {}
        s._paths = []
        s._path_names = []

    def get_link(s, name):
        """Get a link by name.

        Parameters
        ----------
        name : str or Link
            Link name, or Link object (returned as-is).

        Returns
        -------
        Link
        """
        if isinstance(name, Link):
            return name
        return s.LINKS_NAME_DICT[name]

    def get_node(s, name):
        """Get a node by name.

        Parameters
        ----------
        name : str or Node
            Node name, or Node object (returned as-is).

        Returns
        -------
        Node
        """
        if isinstance(name, Node):
            return name
        return s.NODES_NAME_DICT[name]

    def addNode(s, name, x=0, y=0, flow_capacity=1e10,
                diverge_ratio=None, absorption_ratio=None,
                turning_fractions=None, **kwargs):
        """Add a node to the network.

        Parameters
        ----------
        name : str
            Node name.
        x : float, optional
            X coordinate for visualization.
        y : float, optional
            Y coordinate for visualization.
        flow_capacity : float, optional
            Maximum flow rate through this node (veh/s).
            Default 1e10 (inactive).
        diverge_ratio : dict[str, float] or None, optional
            Diverge ratios {outlink_name: ratio}.
            Used when auto_diverge=False.
        absorption_ratio : float or None, optional
            Fraction of inflow absorbed at this node.
            Used when auto_diverge=False.
        turning_fractions : dict[str, dict[str, float]] or None, optional
            Turning fraction matrix for general nodes.
            Format: {inlink_name: {outlink_name: fraction}}.

        Returns
        -------
        Node
            The created node.
        """
        node = Node(s, name, x, y, flow_capacity=flow_capacity,
                    diverge_ratio=diverge_ratio, absorption_ratio=absorption_ratio,
                    turning_fractions=turning_fractions)
        return node

    def addLink(s, name, start_node, end_node, length,
                free_flow_speed=20, jam_density=0.2,
                merge_priority=1, capacity_out=1e10, capacity_in=1e10,
                capacity=None, backward_wave_speed=None,
                congestion_pricing=None,
                **kwargs):
        """Add a link to the network.

        FD is triangular.
        By default, derived from free_flow_speed, jam_density, and reaction_time.
        Optionally override capacity and/or backward_wave_speed directly; jam_density is then recomputed for consistency.

        Parameters
        ----------
        name : str
            Link name.
        start_node : Node or str
            Upstream node (or its name).
        end_node : Node or str
            Downstream node (or its name).
        length : float
            Link length (m).
        free_flow_speed : float, optional
            Free flow speed u (m/s).
            Default 20.
        jam_density : float, optional
            Jam density kappa (veh/m).
            Default 0.2.
        merge_priority : float, optional
            Merge priority weight.
            Default 1.
        capacity_out : float, optional
            Maximum outflow rate (veh/s).
            Default 1e10 (inactive).
        capacity_in : float, optional
            Maximum inflow rate (veh/s).
            Default 1e10 (inactive).
        capacity : float or None, optional
            Link capacity q* (veh/s).
            Overrides the default q*=u*w*kappa/(u+w).
        backward_wave_speed : float or None, optional
            Congestion wave speed w (m/s).
            Overrides w=1/(tau*kappa).
        congestion_pricing : callable or None, optional
            Dynamic congestion pricing function.
            Takes time (s) as input, returns toll value in seconds (time equivalent).
            Used as additional cost in DUO route choice.
            Default None (no toll).

        Returns
        -------
        Link
            The created link.
        """
        link = Link(s, name, start_node, end_node, length,
                    free_flow_speed=free_flow_speed,
                    jam_density=jam_density,
                    merge_priority=merge_priority,
                    capacity_out=capacity_out,
                    capacity_in=capacity_in,
                    capacity=capacity,
                    backward_wave_speed=backward_wave_speed,
                    congestion_pricing=congestion_pricing)
        return link

    def adddemand(s, orig, dest, t_start, t_end, flow=-1, volume=-1, path=None, **kwargs):
        """Add OD traffic demand, optionally with an explicit link sequence.

        Parameters
        ----------
        orig : str or Node
            Origin node (name or object).
        dest : str or Node
            Destination node (name or object).
        t_start : float
            Demand start time (s).
        t_end : float
            Demand end time (s).
        flow : float, optional
            Demand flow rate (veh/s).
            Specify either flow or volume.
        volume : float, optional
            Total demand volume (veh).
            Converted to flow internally.
        path : sequence[str | Link] or PathRef or None, optional
            Ordered sequence of links from ``orig`` to ``dest`` (used when ``route_choice="path"``).

        Returns
        -------
        Demand
            The created demand declaration.
        """
        if not isinstance(orig, str):
            orig = orig.name
        if not isinstance(dest, str):
            dest = dest.name
        if volume > 0 and flow < 0:
            flow = volume / (t_end - t_start)
        path_names = None
        if path is not None:
            if isinstance(path, (str, bytes)):
                raise ValueError(f"path must be a sequence of links or link names, not a string ({path!r}).")
            raw = path.link_names if hasattr(path, "link_names") else path
            try:
                items = list(raw)
            except TypeError as exc:
                raise ValueError(f"path must be a sequence of links or link names, got {type(path).__name__}.") from exc
            names = []
            for l in items:
                if isinstance(l, Link):
                    names.append(l.name)
                elif isinstance(l, str):
                    names.append(l)
                else:
                    raise ValueError(f"Invalid link reference {l!r} in path.")
            path_names = tuple(names)
            if len(path_names) == 0:
                raise ValueError("path must contain at least one link")
        s.demand_info.append((orig, dest, t_start, t_end, flow))
        return Demand(s, orig, dest, t_start, t_end, flow, path=path_names)

    def adddemand_path(s, path, t_start, t_end, flow=-1, volume=-1):
        """Add traffic demand along an explicit path, inferring origin and destination from its endpoints.

        Parameters
        ----------
        path : sequence[str | Link] or PathRef
            Non-empty ordered sequence of connected links.
        t_start : float
            Demand start time (s).
        t_end : float
            Demand end time (s).
        flow : float, optional
            Demand flow rate (veh/s).
            Specify either flow or volume.
        volume : float, optional
            Total demand volume (veh).
            Converted to flow internally.

        Returns
        -------
        Demand
            The created demand declaration.
        """
        if isinstance(path, (str, bytes)):
            raise ValueError(f"path must be a sequence of links or link names, not a string ({path!r}).")
        raw_seq = path.link_names if hasattr(path, "link_names") else path
        try:
            raw = list(raw_seq)
        except TypeError as exc:
            raise ValueError(f"path must be a sequence of links or link names, got {type(path).__name__}.") from exc
        if len(raw) == 0:
            raise ValueError("path must contain at least one link")
        links = []
        for l in raw:
            if isinstance(l, Link):
                ln = l.name
            elif isinstance(l, str):
                ln = l
            else:
                raise ValueError(f"Invalid link reference {l!r} in path.")
            if ln not in s.LINKS_NAME_DICT:
                raise ValueError(f"Unknown link {ln!r} in path.")
            links.append(s.LINKS_NAME_DICT[ln])
        orig = links[0].start_node.name
        dest = links[-1].end_node.name
        return s.adddemand(orig, dest, t_start, t_end, flow=flow, volume=volume, path=[l.name for l in links])

    def set_toll(s, link, profile):
        """Set a time-dependent congestion pricing toll on a link.

        Parameters
        ----------
        link : Link or str
            Target link (or its name).
        profile : callable
            Function of time (s) returning the toll value in seconds (time equivalent), e.g. an ``api.PiecewiseConstant``.
        """
        s.get_link(link).congestion_pricing = profile

    def set_logit_scale(s, logit_scale):
        """Set the scale parameter of the logit route choice ("duo_logit" and "duo_rl").

        This is a behavioral parameter of the route choice model and should be set to reflect realistic driver perception; it is not an optimization hyperparameter to be annealed.

        Parameters
        ----------
        logit_scale : float
            Logit scale parameter (1/s), must be finite and positive.
        """
        s.LOGIT_TEMPERATURE = _logit_scale_to_tau(logit_scale)
        if s.finalized and s.ROUTE_CHOICE == "duo_rl":
            ff_cost = np.array([l.length / l.u for l in s.LINKS])
            rl_check_existence(ff_cost[:, None] + s._rl_pi, s._duo_link_from_idx, s._duo_link_to_idx,
                               s._rl_dest_ids, len(s.NODES), s.LOGIT_TEMPERATURE, s.RL_RHO_MAX)

    @property
    def LOGIT_SCALE(s):
        """Scale parameter (1/s) of the logit route choice ("duo_logit" and "duo_rl").

        This is a behavioral parameter of the route choice model and is not an optimization hyperparameter to be annealed.

        Returns
        -------
        float
            Current logit scale ``1 / LOGIT_TEMPERATURE`` (1/s).
        """
        return 1.0 / s.LOGIT_TEMPERATURE

    @LOGIT_SCALE.setter
    def LOGIT_SCALE(s, logit_scale):
        s.set_logit_scale(logit_scale)

    def _compute_shortest_paths(s):
        """Compute shortest paths by free-flow time for all OD pairs using Dijkstra."""
        adj = defaultdict(list)
        for link in s.LINKS:
            ff_time = link.length / link.u
            adj[link.start_node.name].append((link.end_node.name, link.name, ff_time))

        od_pairs = set()
        for orig, dest, _, _, _ in s.demand_info:
            od_pairs.add((orig, dest))

        for orig_name, dest_name in od_pairs:
            dist = {orig_name: 0}
            prev = {}
            heap = [(0, orig_name)]
            visited = set()

            while heap:
                d, u = heappop(heap)
                if u in visited:
                    continue
                visited.add(u)
                if u == dest_name:
                    break
                for v, link_name, ff_time in adj[u]:
                    nd = d + ff_time
                    if v not in dist or nd < dist[v]:
                        dist[v] = nd
                        prev[v] = (u, link_name)
                        heappush(heap, (nd, v))

            if dest_name in prev or orig_name == dest_name:
                path = []
                current = dest_name
                while current != orig_name:
                    prev_node, link_name = prev[current]
                    path.append(link_name)
                    current = prev_node
                path.reverse()
                s._shortest_paths[(orig_name, dest_name)] = path
                s._ff_travel_times[(orig_name, dest_name)] = dist.get(dest_name, 0)

    def _get_free_flow_travel_time(s, orig_name, dest_name):
        """Get free-flow travel time for an OD pair.

        Parameters
        ----------
        orig_name : str
            Origin node name.
        dest_name : str
            Destination node name.

        Returns
        -------
        float
            Free-flow travel time (s).
        """
        return s._ff_travel_times.get((orig_name, dest_name), 0)

    def _compute_diverge_and_absorption_ratios(s):
        """Compute diverge ratios and absorption ratios from demand composition.

        For each node with outlinks, determines what fraction of flow is absorbed (destined for this node) vs. passes through to each outlink.
        """
        for node in s.NODES:
            if len(node.outlinks) == 0:
                continue

            outlink_flow = defaultdict(float)
            absorbed_flow = 0.0
            total_flow = 0.0

            for orig, dest, t_start, t_end, flow in s.demand_info:
                path = s._shortest_paths.get((orig, dest), [])
                vol = flow * (t_end - t_start)

                for i, link_name in enumerate(path):
                    link = s.LINKS_NAME_DICT[link_name]
                    if link.end_node == node:
                        total_flow += vol
                        if i + 1 < len(path):
                            next_link_name = path[i + 1]
                            outlink_flow[next_link_name] += vol
                        else:
                            absorbed_flow += vol
                        break

                if orig == node.name:
                    total_flow += vol
                    if path:
                        outlink_flow[path[0]] += vol
                    else:
                        absorbed_flow += vol

            if total_flow > 0:
                node.absorption_ratio = absorbed_flow / total_flow
                pass_through = total_flow - absorbed_flow
                if pass_through > 0 and len(node.outlinks) > 0:
                    for outlink_name in node.outlinks:
                        node.diverge_ratios[outlink_name] = outlink_flow[outlink_name] / pass_through
                else:
                    for outlink_name in node.outlinks:
                        node.diverge_ratios[outlink_name] = 0.0
            elif len(node.outlinks) > 0:
                n_out = len(node.outlinks)
                for outlink_name in node.outlinks:
                    node.diverge_ratios[outlink_name] = 1.0 / n_out

    def _apply_user_diverge_ratios(s):
        """Apply user-specified diverge ratios and absorption ratios from addNode.

        For nodes without user specification, defaults to equal split (diverge) and 0 absorption.
        """
        for node in s.NODES:
            # Absorption ratio
            if node._user_absorption_ratio is not None:
                node.absorption_ratio = node._user_absorption_ratio
            else:
                node.absorption_ratio = 0.0

            # Diverge ratios
            if len(node.outlinks) == 0:
                continue
            if node._user_diverge_ratio is not None:
                for outlink_name in node.outlinks:
                    node.diverge_ratios[outlink_name] = node._user_diverge_ratio.get(outlink_name, 0.0)
            else:
                # Default: equal split
                n_out = len(node.outlinks)
                for outlink_name in node.outlinks:
                    node.diverge_ratios[outlink_name] = 1.0 / n_out

    def _register_demands_to_origins(s):
        """Register demand entries to origin nodes' demand_table.

        Raises
        ------
        ValueError
            If a demand originates from a node that has incoming links.
        """
        for orig, dest, t_start, t_end, flow in s.demand_info:
            orig_node = s.NODES_NAME_DICT[orig]
            if len(orig_node.inlinks) > 0:
                raise ValueError(
                    f"Demand origin node '{orig}' has incoming links ({list(orig_node.inlinks.keys())}); "
                    f"demands from nodes with incoming links are not supported. "
                    f"Create a dedicated origin node connected to '{orig}' via a connector link."
                )
            orig_node.demand_table.append((t_start, t_end, flow))

    def finalize_scenario(s):
        """Finalize scenario setup before simulation.

        If deltat is None, automatically sets it to min(d_l/u_l) across all links.
        Validates deltat constraint and demand origins, initializes arrays, computes shortest paths, diverge/absorption ratios, and creates Analyzer.

        Raises
        ------
        ValueError
            If deltat exceeds d_l/u_l for any link, or if a demand originates from a node with incoming links.
        """
        if s.finalized:
            return

        # Auto-compute deltat if not specified
        if s.DELTAT is None:
            if not s.LINKS:
                s.DELTAT = 1.0
            else:
                s.DELTAT = min(link.length / link.u for link in s.LINKS)

        s.TSIZE = int(s.TMAX / s.DELTAT)

        for link in s.LINKS:
            max_dt = link.length / link.u
            if s.DELTAT > max_dt + 1e-10:
                raise ValueError(
                    f"DELTAT={s.DELTAT} exceeds d/u={max_dt:.2f} for link '{link.name}'. "
                    f"Reduce DELTAT to at most {max_dt:.2f}."
                )

        for link in s.LINKS:
            link.init_after_scenario()

        for node in s.NODES:
            node.node_type()

        # Shortest paths always computed (for free-flow travel time / delay)
        s._compute_shortest_paths()

        if s.AUTO_DIVERGE:
            s._compute_diverge_and_absorption_ratios()
        else:
            s._apply_user_diverge_ratios()

        # Build turning fraction matrices for general nodes (after diverge/absorption ratios)
        for node in s.NODES:
            if node.node_type() == "general":
                node.build_turning_fraction_matrix()
        s._register_demands_to_origins()

        if s.ROUTE_CHOICE != "path" and any(d.path is not None for d in s.DEMANDS):
            raise ValueError(
                f"Explicit demand path requires route_choice='path', got route_choice={s.ROUTE_CHOICE!r}."
            )
        if s.ROUTE_CHOICE == "path":
            s._init_path_routing()

        # DUO / AON initialization (per-destination tracking)
        if s.ROUTE_CHOICE in ("duo", "duo_multipoint", "duo_logit", "duo_rl", "aon"):
            # Sorted for a stable destination-axis ordering across runs.
            s._destinations = sorted(set(dest for _, dest, _, _, _ in s.demand_info))
            s._od_demands = {}  # {(orig, dest): [(t_start, t_end, flow)]}
            for orig, dest, t_start, t_end, flow in s.demand_info:
                s._od_demands.setdefault((orig, dest), []).append((t_start, t_end, flow))
            # Init per-destination cumulative curves for each link
            for link in s.LINKS:
                for dest in s._destinations:
                    link.cum_arrival_d[dest] = np.zeros(s.TSIZE + 1)
                    link.cum_departure_d[dest] = np.zeros(s.TSIZE + 1)

            # Pre-cache node types and classify nodes for DUO dispatch
            s._duo_origin_nodes = []
            s._duo_destination_nodes = []
            s._duo_other_nodes = []
            s._duo_multi_out_nodes = []  # non-origin/dest nodes with >1 outlinks
            for node in s.NODES:
                nt = node.node_type()
                if nt == "origin":
                    s._duo_origin_nodes.append(node)
                elif nt == "destination":
                    s._duo_destination_nodes.append(node)
                else:
                    s._duo_other_nodes.append(node)
                    if len(node.outlinks) > 1:
                        s._duo_multi_out_nodes.append(node)

            # Build reverse adjacency list for Bellman-Ford
            # For each node, list of (link, from_node_name) where link.end_node == node
            s._duo_reverse_adj = {}  # {to_node_name: [(link, from_node_name)]}
            for node in s.NODES:
                s._duo_reverse_adj[node.name] = []
            for link in s.LINKS:
                s._duo_reverse_adj[link.end_node.name].append(
                    (link, link.start_node.name))

            # Node name to index mapping for numpy-based Bellman-Ford
            s._duo_node_names = [n.name for n in s.NODES]
            s._duo_node_idx = {name: i for i, name in enumerate(s._duo_node_names)}
            n_nodes = len(s.NODES)
            n_links = len(s.LINKS)
            # Pre-build link arrays for vectorized BF
            s._duo_link_from_idx = np.array([s._duo_node_idx[l.start_node.name] for l in s.LINKS], dtype=np.int32)
            s._duo_link_to_idx = np.array([s._duo_node_idx[l.end_node.name] for l in s.LINKS], dtype=np.int32)
            s._duo_dest_idx = {d: s._duo_node_idx[d] for d in s._destinations}

            # duo_rl: backtrack penalty from the free-flow costs and existence check of the value function
            if s.ROUTE_CHOICE == "duo_rl":
                dest_ids = np.array([s._duo_dest_idx[d] for d in s._destinations], dtype=np.int32)
                ff_cost = np.array([l.length / l.u for l in s.LINKS])
                s._rl_pi = rl_backtrack_penalty(ff_cost, s._duo_link_from_idx, s._duo_link_to_idx, dest_ids, n_nodes, s.RL_ALPHA_DIAL)
                s._rl_dest_ids = dest_ids
                rl_check_existence(ff_cost[:, None] + s._rl_pi, s._duo_link_from_idx, s._duo_link_to_idx,
                                   dest_ids, n_nodes, s.LOGIT_TEMPERATURE, s.RL_RHO_MAX)

            # Pre-compute link property arrays for vectorized travel time
            n_links = len(s.LINKS)
            s._duo_length_arr = np.array([l.length for l in s.LINKS])
            s._duo_inv_lengths = 1.0 / s._duo_length_arr
            s._duo_u_arr = np.array([l.u for l in s.LINKS])
            s._duo_w_arr = np.array([l.w for l in s.LINKS])
            s._duo_kappa_arr = np.array([l.kappa for l in s.LINKS])
            s._duo_k_stars = np.array([l.k_star for l in s.LINKS])
            s._duo_cum_arr_snapshot = np.empty(n_links)
            s._duo_cum_dep_snapshot = np.empty(n_links)
            # duo_travel_time="average": running sum and sample count of the instantaneous link travel times since the last route update
            s._duo_tt_sum = np.zeros(n_links)
            s._duo_tt_count = 0

            link_name_to_idx = {l.name: i for i, l in enumerate(s.LINKS)}

            # Node index for classified node lists
            node_name_to_idx = s._duo_node_idx
            s._duo_origin_node_idxs = [node_name_to_idx[n.name] for n in s._duo_origin_nodes]
            s._duo_other_node_idxs = [node_name_to_idx[n.name] for n in s._duo_other_nodes]
            s._duo_multi_out_node_idxs = [node_name_to_idx[n.name] for n in s._duo_multi_out_nodes]

            # Pre-compute demand lookup table
            s._duo_orig_demands = {}
            for (orig, dest), entries in s._od_demands.items():
                if orig not in s._duo_orig_demands:
                    s._duo_orig_demands[orig] = {}
                s._duo_orig_demands[orig][dest] = entries

            # Destination name set and index for fast lookup
            s._duo_dest_set = set(s._destinations)
            n_dests = len(s._destinations)
            s._duo_dest_to_idx = {d: i for i, d in enumerate(s._destinations)}
            # Destination node indices for vectorized absorption
            node_name_to_idx_map = {n.name: i for i, n in enumerate(s.NODES)}
            s._duo_dest_node_idxs = np.array(
                [node_name_to_idx_map[d] for d in s._destinations], dtype=np.int32)
            # Absorbed count array (written back to nodes after simulation)
            s._duo_absorbed_arr = np.zeros(len(s.NODES))

            # Global arrays for all links' per-destination tracking
            n_links_total = len(s.LINKS)
            s._duo_all_ca_d = np.zeros((n_links_total, n_dests, s.TSIZE + 1))
            s._duo_all_cd_d = np.zeros((n_links_total, n_dests, s.TSIZE + 1))
            s._duo_all_ifd = np.zeros((n_links_total, n_dests))
            s._duo_all_ofd = np.zeros((n_links_total, n_dests))
            # Give each link a view into the global arrays
            for i, link in enumerate(s.LINKS):
                link._ca_d = s._duo_all_ca_d[i]
                link._cd_d = s._duo_all_cd_d[i]
                link._ifd = s._duo_all_ifd[i]
                link._ofd = s._duo_all_ofd[i]

            # Outlink index lists per node, in node.outlinks order (routing matrices use this order)
            s._duo_node_outlink_ids = [
                [link_name_to_idx[ln] for ln in node.outlinks] for node in s.NODES]

            # Origin vertical queues: per-destination cumulative demand and departure curves
            s._duo_orig_cum_dem = {}      # {orig_name: (n_dests, TSIZE+1)}
            s._duo_orig_cum_dem_agg = {}  # {orig_name: (TSIZE+1,)}
            s._duo_orig_cum_out = {}      # {orig_name: (n_dests, TSIZE+1)}
            for node in s._duo_origin_nodes:
                s._duo_orig_cum_dem[node.name] = np.zeros((n_dests, s.TSIZE + 1))
                s._duo_orig_cum_dem_agg[node.name] = np.zeros(s.TSIZE + 1)
                s._duo_orig_cum_out[node.name] = np.zeros((n_dests, s.TSIZE + 1))

            # Pre-build per-origin demand arrays: {orig_name: np.array of shape (n_dests,)} for each distinct time window
            s._duo_demand_windows = {}  # {orig_name: [(t_start, t_end, demand_arr)]}
            for orig_name, dest_dict in s._duo_orig_demands.items():
                windows = {}  # (t_start, t_end) -> demand_arr
                for dest_name, entries in dest_dict.items():
                    di = s._duo_dest_to_idx.get(dest_name)
                    if di is None:
                        continue
                    for t_start, t_end_d, flow in entries:
                        key = (t_start, t_end_d)
                        if key not in windows:
                            windows[key] = np.zeros(n_dests)
                        windows[key][di] += flow
                s._duo_demand_windows[orig_name] = list(windows.items())

        s.analyzer = Analyzer(s)

        s.finalized = True

    def compile(s, backend="jax", route_update_interval=None, toll_interval=None):
        """Compile the world into an immutable differentiable model.

        Creates a snapshot of the current network, parameters, and demand, and returns a facade for JAX-based simulation, sensitivity analysis, and optimization.
        Later modifications to this World do not affect the returned model.

        Parameters
        ----------
        backend : str, optional
            Simulation backend.
            Only "jax" is supported.
        route_update_interval : float or None, optional
            Route update interval (s) for DUO route choice.
            None (default) uses the built-in default (300 s).
        toll_interval : float or None, optional
            Toll discretization interval (s), independent of the route update interval.
            None couples it to the route update interval.

        Returns
        -------
        DifferentiableWorld
            Compiled model facade.
        """
        from .api import DifferentiableWorld
        return DifferentiableWorld(s, backend=backend,
                                   route_update_interval=route_update_interval,
                                   toll_interval=toll_interval)

    def check_simulation_ongoing(s):
        """Check if there are remaining timesteps to simulate.

        Returns
        -------
        bool
            True if simulation has not reached TMAX.
        """
        if not s.finalized:
            s.finalize_scenario()
        return s.T < s.TSIZE

    def exec_simulation(s, duration_t=None):
        """Run the LTM simulation.

        Executes the main loop: compute demand/supply, apply node models, update cumulative counts.
        For route_choice="duo", runs the DUO reactive assignment loop.

        Parameters
        ----------
        duration_t : float or None, optional
            Duration to simulate (s).
            None runs to completion.
        """
        if not s.finalized:
            s.finalize_scenario()

        if s.ROUTE_CHOICE in ("duo", "duo_multipoint", "duo_logit", "duo_rl", "aon"):
            s._exec_duo(duration_t)
            return
        if s.ROUTE_CHOICE == "path":
            s._exec_path(duration_t)
            return

        if duration_t is not None:
            t_end = min(s.T + int(duration_t / s.DELTAT), s.TSIZE)
        else:
            t_end = s.TSIZE

        while s.T < t_end:
            s.TIME = s.T * s.DELTAT

            demands = {}
            supplies = {}
            for link in s.LINKS:
                demands[link] = link.compute_demand(s.T)
                supplies[link] = link.compute_supply(s.T)

            for link in s.LINKS:
                link.inflow_rate = 0.0
                link.outflow_rate = 0.0

            for node in s.NODES:
                node.compute_transfer(s.T, demands, supplies)

            for link in s.LINKS:
                link.cum_arrival[s.T + 1] = link.cum_arrival[s.T] + s.DELTAT * link.inflow_rate
                link.cum_departure[s.T + 1] = link.cum_departure[s.T] + s.DELTAT * link.outflow_rate

            s.T += 1

        if s.T >= s.TSIZE and s.print_mode:
            print(f" Simulation completed. {s.NAME}")

    def _duo_link_tt(s, t_seconds):
        """Instantaneous travel times of all links.

        Parameters
        ----------
        t_seconds : float
            Time (s).

        Returns
        -------
        np.ndarray, shape (n_links,)
            Instantaneous link travel times (s).
        """
        tt_method = "multipoint" if s.ROUTE_CHOICE == "duo_multipoint" else "avg_density"
        n_links = len(s.LINKS)
        if tt_method == "avg_density":
            # round: t_seconds = T * DELTAT may evaluate to T - 1e-15 in floating point
            t_idx = max(0, min(int(round(t_seconds / s.DELTAT)), s.TSIZE - 1))
            # Vectorized travel time computation
            cum_arr = s._duo_cum_arr_snapshot
            cum_dep = s._duo_cum_dep_snapshot
            for i in range(n_links):
                cum_arr[i] = s.LINKS[i].cum_arrival[t_idx]
                cum_dep[i] = s.LINKS[i].cum_departure[t_idx]
            n_on = np.maximum(cum_arr - cum_dep, 0.0)
            k_avg = n_on * s._duo_inv_lengths
            v = np.where(k_avg <= s._duo_k_stars, s._duo_u_arr,
                         s._duo_w_arr * (s._duo_kappa_arr - k_avg) / np.maximum(k_avg, 1e-10))
            v = np.clip(v, 0.01, s._duo_u_arr)
            return s._duo_length_arr / v
        link_tt_arr = np.empty(n_links)
        for i, link in enumerate(s.LINKS):
            link_tt_arr[i] = link.instantaneous_travel_time(t_seconds, method=tt_method)
        return link_tt_arr

    def _duo_shortest_trees(s, t_seconds, link_tt_arr=None):
        """Compute shortest path trees for all destinations.

        Parameters
        ----------
        t_seconds : float
            Time (s) of the route update (used for the toll and, if ``link_tt_arr`` is None, the travel times).
        link_tt_arr : np.ndarray or None, optional
            Link travel times (n_links,) for the route choice.
            None uses the instantaneous travel times at ``t_seconds``.

        Returns
        -------
        tree_arr : np.ndarray, shape (n_dests, n_nodes), int32
            tree_arr[di, ni] = link index of next hop toward destination di from node ni.
            -1 if unreachable.
        dist_arr : np.ndarray, shape (n_dests, n_nodes), float64
            dist_arr[di, ni] = shortest distance from node ni to dest di.
            Only returned when route_choice is "duo_logit".
        link_cost_arr : np.ndarray, shape (n_links,), float64
            Generalized link cost (travel time + toll).
            Only returned when route_choice is "duo_logit" or "duo_rl".
        """
        if link_tt_arr is None:
            link_tt_arr = s._duo_link_tt(t_seconds)

        # Add congestion pricing toll for generalized cost
        toll_arr = np.array([link.get_toll(t_seconds) for link in s.LINKS])
        link_cost_arr = link_tt_arr + toll_arr

        n_nodes = len(s.NODES)
        n_dests = len(s._destinations)
        from_idx = s._duo_link_from_idx
        to_idx = s._duo_link_to_idx
        max_iter = int(n_nodes**0.5) + 10

        tree_arr = np.full((n_dests, n_nodes), -1, dtype=np.int32)
        dist_arr = np.full((n_dests, n_nodes), 1e15)
        INF = 1e15

        for di in range(n_dests):
            dest_i = s._duo_dest_idx[s._destinations[di]]
            dist = np.full(n_nodes, INF)
            dist[dest_i] = 0.0
            prev_link_idx = np.full(n_nodes, -1, dtype=np.int32)

            for _ in range(max_iter):
                old_dist = dist.copy()
                new_dist = old_dist[to_idx] + link_cost_arr
                improved = new_dist < dist[from_idx]
                if not improved.any():
                    break
                imp_indices = np.where(improved)[0]
                for j in imp_indices:
                    fi = from_idx[j]
                    if new_dist[j] < dist[fi]:
                        dist[fi] = new_dist[j]
                        prev_link_idx[fi] = j

            tree_arr[di] = prev_link_idx
            dist_arr[di] = dist

        if s.ROUTE_CHOICE in ("duo_logit", "duo_rl"):
            return tree_arr, dist_arr, link_cost_arr
        return tree_arr

    def _get_od_demand_at(s, orig_name, dest_name, t):
        """Get OD demand flow rate at time t.

        Parameters
        ----------
        orig_name : str
        dest_name : str
        t : float
            Time (s).

        Returns
        -------
        float
            Demand flow rate (veh/s).
        """
        total = 0.0
        for t_start, t_end, flow in s._od_demands.get((orig_name, dest_name), []):
            if t_start <= t < t_end:
                total += flow
        return total

    def _exec_duo(s, duration_t=None, route_update_interval=None):
        """Run DUO (Dynamic User Optimal) reactive assignment.

        Parameters
        ----------
        duration_t : float or None
            Duration to simulate (s).
            None runs to completion.
        route_update_interval : int or None
            Update shortest paths every N timesteps.
            None defaults to max(1, int(120 / DELTAT)) (~2 minute interval).
        """
        if duration_t is not None:
            t_end = min(s.T + int(duration_t / s.DELTAT), s.TSIZE)
        else:
            t_end = s.TSIZE

        dt = s.DELTAT

        # Route update frequency: default 5 minute interval.
        # "aon" keeps the free-flow shortest paths (the trees computed at t=0 on empty links), matching unsim_diff.simulate_aon.
        if s.ROUTE_CHOICE == "aon":
            route_update_interval = s.TSIZE + 1
        elif route_update_interval is None:
            route_update_interval = max(1, int(300 / dt))

        # Pre-cache local references for inner loop performance
        LINKS = s.LINKS
        destinations = s._destinations
        origin_nodes = s._duo_origin_nodes
        dest_nodes = s._duo_destination_nodes
        other_nodes = s._duo_other_nodes
        multi_out_nodes = s._duo_multi_out_nodes
        n_dests = len(destinations)
        node_name_to_idx = s._duo_node_idx
        outlink_ids = s._duo_node_outlink_ids
        all_ca_d = s._duo_all_ca_d
        all_cd_d = s._duo_all_cd_d
        all_ifd = s._duo_all_ifd
        all_ofd = s._duo_all_ofd
        link_end_idx = s._duo_link_to_idx
        n_links_t = len(LINKS)
        n_nodes_t = len(s.NODES)

        # Pre-build inlink lists
        for node in s.NODES:
            node._inlink_list = list(node.inlinks.values())

        tree_arr = None  # (n_dests, n_nodes) int32
        dist_arr = None  # (n_dests, n_nodes) float, for duo_logit
        link_cost_arr = None  # (n_links,) float, for duo_logit and duo_rl
        route_P = None  # per-node routing matrices (n_dests, n_out)
        use_logit = s.ROUTE_CHOICE in ("duo_logit", "duo_rl")
        strict = (s.NODE_FIFO == "strict")
        tt_average = (s.DUO_TRAVEL_TIME == "average" and s.ROUTE_CHOICE != "aon")

        while s.T < t_end:
            s.TIME = s.T * dt
            t_sec = s.TIME
            T = s.T
            T1 = T + 1

            if s.print_mode and T % max(1, t_end // 20) == 0:
                print(f"  DUO step {T}/{t_end}, t={s.TIME:.0f}s", flush=True)

            # Step 1: Compute aggregate demands/supplies (vectorized LTM)
            demands = {}
            supplies = {}
            for link in LINKS:
                demands[link] = link.compute_demand(T)
                supplies[link] = link.compute_supply(T)

            # Step 2-3: Update shortest path trees and routing matrices periodically
            if tt_average:
                s._duo_tt_sum += s._duo_link_tt(t_sec)
                s._duo_tt_count += 1
            if tree_arr is None or T % route_update_interval == 0:
                link_tt_arr = None
                if tt_average:
                    link_tt_arr = s._duo_tt_sum / s._duo_tt_count
                    s._duo_tt_sum[:] = 0.0
                    s._duo_tt_count = 0
                # aon: travel times of the empty network (t=0), also when resumed via duration_t
                result = s._duo_shortest_trees(0.0 if s.ROUTE_CHOICE == "aon" else t_sec, link_tt_arr)
                if use_logit:
                    tree_arr, dist_arr, link_cost_arr = result
                else:
                    tree_arr = result
                route_P = s._duo_route_matrices(tree_arr, dist_arr, link_cost_arr)

            # Step 4 (coarse): Diverge ratios / turning fractions from the destination composition of all vehicles on the inlinks; all inlinks of a node share the node-level ratios.
            if not strict:
                for node in multi_out_nodes:
                    ni = node_name_to_idx[node.name]
                    P = route_P[ni]
                    n_out = len(outlink_ids[ni])
                    B = node.turning_fraction_matrix
                    agg_to_out = np.zeros(n_out)
                    total = 0.0
                    for inlink in node._inlink_list:
                        send_d = np.maximum(inlink._ca_d[:, T] - inlink._cd_d[:, T], 0.0)
                        agg_to_out += send_d @ P
                        total += send_d.sum()
                    if total > 1e-10:
                        ratios = agg_to_out / total
                    else:
                        ratios = np.full(n_out, 1.0 / n_out)
                    for j, outlink_name in enumerate(node.outlinks):
                        node.diverge_ratios[outlink_name] = ratios[j]
                    if B is not None:
                        for i in range(len(node._inlink_list)):
                            B[i][:] = ratios

            # Step 5: Node models -> aggregate inflow/outflow rates.
            # Origins also write their per-destination outlink inflows into all_ifd.
            for link in LINKS:
                link.inflow_rate = 0.0
                link.outflow_rate = 0.0
            all_ifd[:] = 0.0

            for node in origin_nodes:
                s._duo_transfer_origin(node, T, supplies, route_P[node_name_to_idx[node.name]])
            for node in dest_nodes:
                for inlink in node._inlink_list:
                    inlink.outflow_rate = demands[inlink]
            for node in other_nodes:
                if strict:
                    s._duo_transfer_fifo(node, T, demands, supplies, route_P[node_name_to_idx[node.name]])
                else:
                    prev_abs_cnt = node.absorbed_count
                    prev_abs_rat = node.absorption_ratio
                    node.absorption_ratio = 0.0
                    node.compute_transfer(T, demands, supplies)
                    node.absorption_ratio = prev_abs_rat
                    node.absorbed_count = prev_abs_cnt

            # Step 6: per-destination departures.
            # strict: FIFO from the cumulative curves, N_D^s(T+1) = N_U^s(tau) with N_U(tau) = N_D(T+1).
            # coarse: in proportion to the composition of all vehicles that have entered the link.
            for i in range(n_links_t):
                link = LINKS[i]
                N_D_new = link.cum_departure[T] + dt * link.outflow_rate
                if strict:
                    cd_new = _fifo_lookup(link.cum_arrival, all_ca_d[i], N_D_new, T)
                    all_ofd[i] = (cd_new - all_cd_d[i, :, T]) / dt
                else:
                    N_U = link.cum_arrival[T]
                    all_ofd[i] = all_ca_d[i, :, T] * (link.outflow_rate / N_U if N_U > 1e-10 else 0.0)
                    cd_new = all_cd_d[i, :, T] + dt * all_ofd[i]
                all_cd_d[i, :, T1] = cd_new
                link.cum_departure[T1] = N_D_new

            # Step 7: Route per-destination outflows to downstream links
            # 7a: Gather inlink outflows to nodes (one scatter operation)
            node_arriving = np.zeros((n_nodes_t, n_dests))
            np.add.at(node_arriving, link_end_idx, all_ofd)

            # 7b: Absorb at destinations
            absorbed_counts = s._duo_absorbed_arr
            for di in range(n_dests):
                ni = s._duo_dest_node_idxs[di]
                absorbed_counts[ni] += node_arriving[ni, di] * dt
                node_arriving[ni, di] = 0.0

            # 7c: Route via the routing matrices
            for ni in np.where(node_arriving.sum(axis=1) > 1e-15)[0]:
                P = route_P[ni]
                if P is None:
                    continue
                all_ifd[outlink_ids[ni]] += P.T * node_arriving[ni][None, :]

            # Step 8: Update cumulative arrival counts (departures were set in Step 6)
            all_ca_d[:, :, T1] = all_ca_d[:, :, T] + dt * all_ifd
            agg_arr = all_ifd.sum(axis=1) * dt  # (n_links,)
            for i in range(n_links_t):
                LINKS[i].cum_arrival[T1] = LINKS[i].cum_arrival[T] + agg_arr[i]

            s.T += 1

        # Write back absorbed counts to nodes
        for i, node in enumerate(s.NODES):
            node.absorbed_count += s._duo_absorbed_arr[i]

        # Copy numpy arrays back to dict format for analyzer compatibility
        for link in LINKS:
            for di, dest in enumerate(destinations):
                link.cum_arrival_d[dest] = link._ca_d[di, :]
                link.cum_departure_d[dest] = link._cd_d[di, :]

        if s.T >= s.TSIZE and s.print_mode:
            print(f" Simulation completed (DUO). {s.NAME}")

    def _duo_route_matrices(s, tree_arr, dist_arr, link_cost_arr):
        """Build per-node routing matrices from the current shortest path trees.

        Parameters
        ----------
        tree_arr : np.ndarray, shape (n_dests, n_nodes), int32
            Next-hop link index per destination and node (-1 if unreachable).
        dist_arr : np.ndarray or None
            Shortest distances (n_dests, n_nodes).
            Used for duo_logit only.
        link_cost_arr : np.ndarray or None
            Generalized link costs (n_links,).
            Used for duo_logit only.

        Returns
        -------
        list[np.ndarray or None]
            route_P[ni] has shape (n_dests, n_out) and gives the fraction of destination-d flow leaving node ni through each outlink, ordered as ``s._duo_node_outlink_ids[ni]``.
            None for nodes without outlinks.
            A row is all zeros when the destination is unreachable from the node (hard routing).
        """
        route_P = []
        if s.ROUTE_CHOICE == "duo_rl":
            cost_eff = link_cost_arr[:, None] + s._rl_pi
            p_rl = rl_route_prob_np(cost_eff, s._duo_link_from_idx, s._duo_link_to_idx, s._rl_dest_ids,
                                    len(s.NODES), s.LOGIT_TEMPERATURE, s.RL_N_ITER)  # (n_links, n_dests)
        for ni, oids in enumerate(s._duo_node_outlink_ids):
            if not oids:
                route_P.append(None)
                continue
            oids_arr = np.asarray(oids)
            if s.ROUTE_CHOICE == "duo_rl":
                P = p_rl[oids_arr, :].T
            elif s.ROUTE_CHOICE == "duo_logit":
                costs = link_cost_arr[oids_arr][None, :] + dist_arr[:, s._duo_link_to_idx[oids_arr]]
                costs = costs - costs.min(axis=1, keepdims=True)
                weights = np.exp(-costs / s.LOGIT_TEMPERATURE)
                P = weights / weights.sum(axis=1, keepdims=True)
                P[s._duo_dest_node_idxs == ni, :] = 0.0
            else:
                P = (tree_arr[:, ni][:, None] == oids_arr[None, :]).astype(float)
            route_P.append(P)
        return route_P

    def _duo_transfer_fifo(s, node, t_index, demands, supplies, P):
        """Node model of a node with inlinks and outlinks for DUO with node_fifo="strict".

        Splits the sending cohort of each inlink into FIFO segments and solves the Incremental Node Model on them (``_inm_fifo``).
        Sets the aggregate ``outflow_rate`` of the inlinks and ``inflow_rate`` of the outlinks.

        Parameters
        ----------
        node : Node
            Node with at least one inlink and one outlink.
        t_index : int
            Current timestep index.
        demands : dict[Link, float]
            Demand D_l for each link.
        supplies : dict[Link, float]
            Supply S_l for each link.
        P : np.ndarray, shape (n_dests, n_out)
            Routing matrix of this node from ``_duo_route_matrices``.
        """
        dt = s.DELTAT
        inlinks = node._inlink_list
        outlinks = [s.LINKS[li] for li in s._duo_node_outlink_ids[s._duo_node_idx[node.name]]]
        ends = np.empty((len(inlinks), s.FIFO_SEGMENTS))
        tf = np.empty((len(inlinks), s.FIFO_SEGMENTS, len(outlinks)))
        for i, inlink in enumerate(inlinks):
            ends[i], tf[i] = _cohort_segments(inlink.cum_arrival, inlink._ca_d, inlink.cum_departure[t_index],
                                              inlink._cd_d[:, t_index], demands[inlink], dt, t_index, P, s.FIFO_SEGMENTS)
        q_in, q_out = _inm_fifo(ends, tf, [l.merge_priority for l in inlinks],
                                [supplies[l] for l in outlinks], node.flow_capacity)
        for i, inlink in enumerate(inlinks):
            inlink.outflow_rate = q_in[i]
        for j, outlink in enumerate(outlinks):
            outlink.inflow_rate = q_out[j]

    def _duo_transfer_origin(s, node, t_index, supplies, P):
        """Origin node transfer for DUO with a FIFO vertical queue.

        The queue is represented by per-destination cumulative demand curves N_dem^s and the per-destination cumulative departure curves N_out^s.
        The destination composition of departing vehicles follows FIFO: N_out^s(T+1) = N_dem^s(tau) with N_dem(tau) = N_out(T+1).
        Sets the aggregate ``inflow_rate`` of the outlinks and adds their per-destination inflows to ``s._duo_all_ifd``.

        Parameters
        ----------
        node : Node
            Origin node.
        t_index : int
            Current timestep index.
        supplies : dict[Link, float]
            Supply S_l for each link.
        P : np.ndarray, shape (n_dests, n_out)
            Routing matrix of this node from ``_duo_route_matrices``.
        """
        dt = s.DELTAT
        t = t_index * dt
        T = t_index
        T1 = T + 1
        cum_dem = s._duo_orig_cum_dem[node.name]
        cum_dem_agg = s._duo_orig_cum_dem_agg[node.name]
        cum_out = s._duo_orig_cum_out[node.name]
        oids = s._duo_node_outlink_ids[s._duo_node_idx[node.name]]

        # Demand arriving during [T, T+1)
        rate = np.zeros(cum_dem.shape[0])
        for (t_start, t_end_d), darr in s._duo_demand_windows.get(node.name, []):
            if t_start <= t < t_end_d:
                rate += darr
        cum_dem[:, T1] = cum_dem[:, T] + dt * rate
        cum_dem_agg[T1] = cum_dem_agg[T] + dt * rate.sum()

        # Sending cohort: queued vehicles plus the demand of this step
        send_d = np.maximum(cum_dem[:, T1] - cum_out[:, T], 0.0)
        N_out = cum_out[:, T].sum()
        if s.NODE_FIFO == "strict":
            # The vertical queue is the only inlink of the node model on FIFO segments
            demand = max(cum_dem_agg[T1] - N_out, 0.0) / dt
            ends, tf = _cohort_segments(cum_dem_agg, cum_dem, N_out, cum_out[:, T], demand, dt, T1, P, s.FIFO_SEGMENTS)
            q_in, q_out = _inm_fifo(ends[None], tf[None], [1.0], [supplies[s.LINKS[li]] for li in oids],
                                    node.flow_capacity)
            flow = q_in[0]
            for j, li in enumerate(oids):
                s.LINKS[li].inflow_rate = q_out[j]
        else:
            out_demand = (send_d @ P) / dt  # (n_out,) veh/s
            total_demand = out_demand.sum()

            # Diverge rule: all outlink demands are scaled by the most restrictive supply ratio
            if total_demand > 1e-15:
                min_ratio = min(1.0, node.flow_capacity / total_demand)
                for j, li in enumerate(oids):
                    if out_demand[j] > 1e-15:
                        min_ratio = min(min_ratio, supplies[s.LINKS[li]] / out_demand[j])
                min_ratio = max(min_ratio, 0.0)
            else:
                min_ratio = 0.0
            flow = total_demand * min_ratio
            for j, li in enumerate(oids):
                s.LINKS[li].inflow_rate = out_demand[j] * min_ratio

        # Departure from the vertical queue: FIFO (strict) or proportional to the queued composition (coarse)
        N_out_new = N_out + flow * dt
        if s.NODE_FIFO == "strict":
            cum_out_new = _fifo_lookup(cum_dem_agg, cum_dem, N_out_new, T1)
        else:
            send_total = send_d.sum()
            cum_out_new = cum_out[:, T] + (flow * dt * send_d / send_total if send_total > 1e-15 else 0.0)
        out_d = (cum_out_new - cum_out[:, T]) / dt
        cum_out[:, T1] = cum_out_new
        s._duo_all_ifd[oids] += P.T * out_d[None, :]

        node.demand_queue = max(cum_dem_agg[T1] - N_out_new, 0.0)
        node.demand_queue_history.append(node.demand_queue)

    def _init_path_routing(s):
        """Validate explicit demand paths and build sparse slot tables for ``route_choice="path"``."""
        s._paths = []
        s._path_names = []
        path_to_id = {}

        for idx, d in enumerate(s.DEMANDS):
            if d.path is None or len(d.path) == 0:
                raise ValueError(
                    f"route_choice='path' requires every demand to specify a non-empty path (demand #{idx}: {d.orig}->{d.dest})."
                )
            links = []
            for ln in d.path:
                if ln not in s.LINKS_NAME_DICT:
                    raise ValueError(f"Unknown link {ln!r} in path of demand #{idx}.")
                links.append(s.LINKS_NAME_DICT[ln])
            if links[0].start_node.name != d.orig:
                raise ValueError(
                    f"Path start node '{links[0].start_node.name}' does not match demand origin '{d.orig}'."
                )
            if links[-1].end_node.name != d.dest:
                raise ValueError(
                    f"Path end node '{links[-1].end_node.name}' does not match demand destination '{d.dest}'."
                )
            for k in range(len(links) - 1):
                if links[k].end_node is not links[k + 1].start_node:
                    raise ValueError(
                        f"Disconnected path in demand #{idx}: link '{links[k].name}' ends at "
                        f"'{links[k].end_node.name}', next link '{links[k + 1].name}' starts at '{links[k + 1].start_node.name}'."
                    )
            key = tuple(d.path)
            pid = path_to_id.get(key)
            if pid is None:
                pid = len(s._paths)
                path_to_id[key] = pid
                s._path_names.append(key)
                s._paths.append(tuple(l.id for l in links))
            d.path_id = pid

        s._path_origin_nodes = []
        s._path_dest_nodes = []
        s._path_other_nodes = []
        s._path_multi_out_nodes = []
        for node in s.NODES:
            nt = node.node_type()
            if nt == "origin":
                s._path_origin_nodes.append(node)
            elif nt == "destination":
                s._path_dest_nodes.append(node)
            else:
                s._path_other_nodes.append(node)
                if len(node.outlinks) > 1:
                    s._path_multi_out_nodes.append(node)

        s._path_node_outlink_ids = [[s.LINKS_NAME_DICT[ln].id for ln in node.outlinks] for node in s.NODES]
        outpos = {}
        for oids in s._path_node_outlink_ids:
            for j, lid in enumerate(oids):
                outpos[lid] = j

        n_paths = len(s._paths)
        n_links = len(s.LINKS)
        if n_paths == 0:
            s._path_n_slots = 0
            return

        lens = [len(p) for p in s._paths]
        first = np.cumsum([0] + lens[:-1]).astype(np.int32)
        slot_link = np.concatenate([np.asarray(p, dtype=np.int32) for p in s._paths])
        n_slots = int(slot_link.size)
        slot_next = np.full(n_slots, -1, dtype=np.int32)
        slot_next_outpos = np.full(n_slots, -1, dtype=np.int32)
        for p, links_p in enumerate(s._paths):
            base = int(first[p])
            for k in range(len(links_p) - 1):
                slot_next[base + k] = base + k + 1
                slot_next_outpos[base + k] = outpos[links_p[k + 1]]

        s._path_n_slots = n_slots
        s._path_slot_link = slot_link
        s._path_slot_next = slot_next
        s._path_slot_next_outpos = slot_next_outpos
        s._path_first_slot = first
        s._path_first_outpos = np.array([outpos[p[0]] for p in s._paths], dtype=np.int32)
        s._path_slot_end_node_id = np.array([s.LINKS[int(li)].end_node.id for li in slot_link], dtype=np.int32)

        s._path_cont_slots = np.flatnonzero(slot_next >= 0).astype(np.int32)
        s._path_cont_next = slot_next[s._path_cont_slots]
        s._path_term_slots = np.flatnonzero(slot_next < 0).astype(np.int32)
        s._path_term_end_nodes = s._path_slot_end_node_id[s._path_term_slots]

        s._path_ca_s = np.zeros((n_slots, s.TSIZE + 1))
        s._path_cd_s = np.zeros((n_slots, s.TSIZE + 1))
        s._path_ifs = np.zeros(n_slots)
        s._path_ofs = np.zeros(n_slots)

        s._path_link_slots = []
        s._path_link_P = []
        for li in range(n_links):
            sl_ids = np.flatnonzero(slot_link == li).astype(np.int32)
            s._path_link_slots.append(sl_ids)
            n_out = len(s.LINKS[li].end_node.outlinks)
            if n_out > 0 and sl_ids.size > 0:
                P = np.zeros((sl_ids.size, n_out))
                for r, sl in enumerate(sl_ids):
                    op = int(slot_next_outpos[sl])
                    if op >= 0:
                        P[r, op] = 1.0
                s._path_link_P.append(P)
            else:
                s._path_link_P.append(None)

        path_orig_names = [s.LINKS[p[0]].start_node.name for p in s._paths]
        s._path_orig_pids = {}
        s._path_orig_first_slots = {}
        s._path_orig_P = {}
        s._path_orig_cum_dem = {}
        s._path_orig_cum_dem_agg = {}
        s._path_orig_cum_out = {}
        s._path_orig_windows = {}

        demands_by_orig = defaultdict(list)
        for idx, d in enumerate(s.DEMANDS):
            flow_val = s.demand_info[idx][4] if idx < len(s.demand_info) else d.flow
            demands_by_orig[d.orig].append((d.t_start, d.t_end, flow_val, d.path_id))

        for node in s._path_origin_nodes:
            pids = np.array([p for p, onm in enumerate(path_orig_names) if onm == node.name], dtype=np.int32)
            m_o = int(pids.size)
            s._path_orig_pids[node.name] = pids
            s._path_orig_first_slots[node.name] = first[pids] if m_o > 0 else np.zeros(0, dtype=np.int32)
            n_out = len(node.outlinks)
            P_o = np.zeros((m_o, max(n_out, 1)))
            for r, p in enumerate(pids):
                P_o[r, int(s._path_first_outpos[p])] = 1.0
            s._path_orig_P[node.name] = P_o[:, :n_out]
            s._path_orig_cum_dem[node.name] = np.zeros((m_o, s.TSIZE + 1))
            s._path_orig_cum_dem_agg[node.name] = np.zeros(s.TSIZE + 1)
            s._path_orig_cum_out[node.name] = np.zeros((m_o, s.TSIZE + 1))

            pid_to_local = {int(p): r for r, p in enumerate(pids)}
            windows = {}
            for t0, t1, fl, pid in demands_by_orig.get(node.name, []):
                loc = pid_to_local.get(int(pid))
                if loc is None:
                    continue
                key = (t0, t1)
                if key not in windows:
                    windows[key] = np.zeros(m_o)
                windows[key][loc] += fl
            s._path_orig_windows[node.name] = list(windows.items())

    def _exec_path(s, duration_t=None):
        """Run path-specified LTM assignment (``route_choice="path"``).

        Parameters
        ----------
        duration_t : float or None, optional
            Duration to simulate (s).
            None runs to completion.
        """
        if duration_t is not None:
            t_end = min(s.T + int(duration_t / s.DELTAT), s.TSIZE)
        else:
            t_end = s.TSIZE

        dt = s.DELTAT
        LINKS = s.LINKS
        n_links_t = len(LINKS)

        if s._path_n_slots == 0:
            while s.T < t_end:
                s.TIME = s.T * dt
                for node in s._path_origin_nodes:
                    node.demand_queue = 0.0
                    node.demand_queue_history.append(0.0)
                for link in LINKS:
                    link.cum_arrival[s.T + 1] = link.cum_arrival[s.T]
                    link.cum_departure[s.T + 1] = link.cum_departure[s.T]
                s.T += 1
            if s.T >= s.TSIZE and s.print_mode:
                print(f" Simulation completed (path). {s.NAME}")
            return

        origin_nodes = s._path_origin_nodes
        dest_nodes = s._path_dest_nodes
        other_nodes = s._path_other_nodes
        ca_s = s._path_ca_s
        cd_s = s._path_cd_s
        ifs = s._path_ifs
        ofs = s._path_ofs
        link_slots = s._path_link_slots
        link_P = s._path_link_P
        cont_slots = s._path_cont_slots
        cont_next = s._path_cont_next
        term_slots = s._path_term_slots
        term_end_nodes = s._path_term_end_nodes
        strict = s.NODE_FIFO == "strict"

        for node in s.NODES:
            node._inlink_list = list(node.inlinks.values())

        while s.T < t_end:
            s.TIME = s.T * dt
            T = s.T
            T1 = T + 1

            demands = {}
            supplies = {}
            for link in LINKS:
                demands[link] = link.compute_demand(T)
                supplies[link] = link.compute_supply(T)

            if not strict:
                for node in other_nodes:
                    n_out = len(node.outlinks)
                    if n_out == 0:
                        continue
                    agg_to_out = np.zeros(n_out)
                    total = 0.0
                    for inlink in node._inlink_list:
                        sl_ids = link_slots[inlink.id]
                        if sl_ids.size == 0:
                            continue
                        send_s = np.maximum(ca_s[sl_ids, T] - cd_s[sl_ids, T], 0.0)
                        agg_to_out += send_s @ link_P[inlink.id]
                        total += send_s.sum()
                    pass_total = agg_to_out.sum()
                    if total > 1e-10:
                        node._path_coarse_abs = max(0.0, min(1.0, 1.0 - pass_total / total))
                    else:
                        node._path_coarse_abs = 0.0
                    if n_out > 1:
                        if pass_total > 1e-10:
                            ratios = agg_to_out / pass_total
                        else:
                            ratios = np.full(n_out, 1.0 / n_out)
                        for j, outlink_name in enumerate(node.outlinks):
                            node.diverge_ratios[outlink_name] = ratios[j]
                        B = node.turning_fraction_matrix
                        if B is not None:
                            for i in range(len(node._inlink_list)):
                                B[i][:] = ratios

            for link in LINKS:
                link.inflow_rate = 0.0
                link.outflow_rate = 0.0
            ifs[:] = 0.0

            for node in origin_nodes:
                s._path_transfer_origin(node, T, supplies)
            for node in dest_nodes:
                for inlink in node._inlink_list:
                    inlink.outflow_rate = demands[inlink]
            for node in other_nodes:
                if strict:
                    s._path_transfer_fifo(node, T, demands, supplies)
                else:
                    prev_abs_cnt = node.absorbed_count
                    prev_abs_rat = node.absorption_ratio
                    node.absorption_ratio = getattr(node, "_path_coarse_abs", 0.0)
                    node.compute_transfer(T, demands, supplies)
                    node.absorption_ratio = prev_abs_rat
                    node.absorbed_count = prev_abs_cnt

            for li in range(n_links_t):
                link = LINKS[li]
                N_D_new = link.cum_departure[T] + dt * link.outflow_rate
                sl_ids = link_slots[li]
                if sl_ids.size > 0:
                    if strict:
                        cd_new = _fifo_lookup(link.cum_arrival, ca_s[sl_ids], N_D_new, T)
                        ofs[sl_ids] = (cd_new - cd_s[sl_ids, T]) / dt
                    else:
                        N_U = link.cum_arrival[T]
                        ofs[sl_ids] = ca_s[sl_ids, T] * (link.outflow_rate / N_U if N_U > 1e-10 else 0.0)
                        cd_new = cd_s[sl_ids, T] + dt * ofs[sl_ids]
                    cd_s[sl_ids, T1] = cd_new
                link.cum_departure[T1] = N_D_new

            if cont_slots.size > 0:
                ifs[cont_next] += ofs[cont_slots]
            if term_slots.size > 0:
                for sl, nid in zip(term_slots, term_end_nodes):
                    s.NODES[int(nid)].absorbed_count += ofs[int(sl)] * dt

            ca_s[:, T1] = ca_s[:, T] + dt * ifs
            for li in range(n_links_t):
                sl_ids = link_slots[li]
                inc = ifs[sl_ids].sum() * dt if sl_ids.size > 0 else 0.0
                LINKS[li].cum_arrival[T1] = LINKS[li].cum_arrival[T] + inc

            s.T += 1

        if s.T >= s.TSIZE and s.print_mode:
            print(f" Simulation completed (path). {s.NAME}")

    def _path_transfer_fifo(s, node, t_index, demands, supplies):
        """Node model on FIFO segments for ``route_choice="path"`` with ``node_fifo="strict"``."""
        dt = s.DELTAT
        inlinks = node._inlink_list
        outlinks = [s.LINKS[li] for li in s._path_node_outlink_ids[node.id]]
        n_out = len(outlinks)
        ends = np.empty((len(inlinks), s.FIFO_SEGMENTS))
        tf = np.empty((len(inlinks), s.FIFO_SEGMENTS, n_out))
        for i, inlink in enumerate(inlinks):
            sl_ids = s._path_link_slots[inlink.id]
            if sl_ids.size == 0:
                ends[i] = demands[inlink]
                tf[i] = 1.0 / n_out
            else:
                ends[i], tf[i] = _cohort_segments(
                    inlink.cum_arrival,
                    s._path_ca_s[sl_ids],
                    inlink.cum_departure[t_index],
                    s._path_cd_s[sl_ids, t_index],
                    demands[inlink],
                    dt,
                    t_index,
                    s._path_link_P[inlink.id],
                    s.FIFO_SEGMENTS,
                )
        q_in, q_out = _inm_fifo(
            ends, tf, [l.merge_priority for l in inlinks], [supplies[l] for l in outlinks], node.flow_capacity
        )
        for i, inlink in enumerate(inlinks):
            inlink.outflow_rate = q_in[i]
        for j, outlink in enumerate(outlinks):
            outlink.inflow_rate = q_out[j]

    def _path_transfer_origin(s, node, t_index, supplies):
        """Origin vertical queue transfer for ``route_choice="path"``."""
        dt = s.DELTAT
        t = t_index * dt
        T = t_index
        T1 = T + 1
        pids = s._path_orig_pids[node.name]
        if pids.size == 0:
            node.demand_queue = 0.0
            node.demand_queue_history.append(0.0)
            return

        cum_dem = s._path_orig_cum_dem[node.name]
        cum_dem_agg = s._path_orig_cum_dem_agg[node.name]
        cum_out = s._path_orig_cum_out[node.name]
        P = s._path_orig_P[node.name]
        oids = s._path_node_outlink_ids[node.id]
        first_slots = s._path_orig_first_slots[node.name]

        rate = np.zeros(cum_dem.shape[0])
        for (t_start, t_end_d), darr in s._path_orig_windows.get(node.name, []):
            if t_start <= t < t_end_d:
                rate += darr
        cum_dem[:, T1] = cum_dem[:, T] + dt * rate
        cum_dem_agg[T1] = cum_dem_agg[T] + dt * rate.sum()

        send_p = np.maximum(cum_dem[:, T1] - cum_out[:, T], 0.0)
        N_out = cum_out[:, T].sum()
        if s.NODE_FIFO == "strict":
            demand = max(cum_dem_agg[T1] - N_out, 0.0) / dt
            ends, tf = _cohort_segments(
                cum_dem_agg, cum_dem, N_out, cum_out[:, T], demand, dt, T1, P, s.FIFO_SEGMENTS
            )
            q_in, q_out = _inm_fifo(
                ends[None], tf[None], [1.0], [supplies[s.LINKS[li]] for li in oids], node.flow_capacity
            )
            flow = q_in[0]
            for j, li in enumerate(oids):
                s.LINKS[li].inflow_rate = q_out[j]
        else:
            out_demand = (send_p @ P) / dt
            total_demand = out_demand.sum()
            if total_demand > 1e-15:
                min_ratio = min(1.0, node.flow_capacity / total_demand)
                for j, li in enumerate(oids):
                    if out_demand[j] > 1e-15:
                        min_ratio = min(min_ratio, supplies[s.LINKS[li]] / out_demand[j])
                min_ratio = max(min_ratio, 0.0)
            else:
                min_ratio = 0.0
            flow = total_demand * min_ratio
            for j, li in enumerate(oids):
                s.LINKS[li].inflow_rate = out_demand[j] * min_ratio

        N_out_new = N_out + flow * dt
        if s.NODE_FIFO == "strict":
            cum_out_new = _fifo_lookup(cum_dem_agg, cum_dem, N_out_new, T1)
        else:
            send_total = send_p.sum()
            cum_out_new = cum_out[:, T] + (flow * dt * send_p / send_total if send_total > 1e-15 else 0.0)
        out_p = (cum_out_new - cum_out[:, T]) / dt
        cum_out[:, T1] = cum_out_new
        s._path_ifs[first_slots] += out_p

        node.demand_queue = max(cum_dem_agg[T1] - N_out_new, 0.0)
        node.demand_queue_history.append(node.demand_queue)

    def __repr__(s):
        return f"<World '{s.NAME}'>"
