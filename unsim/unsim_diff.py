"""
UNsim-diff: JAX-based differentiable Network Link Transmission Model simulator.

All simulation internals are pure JAX functions, enabling jax.grad, jax.jit, and jax.lax.scan for automatic differentiation and compilation.

Usage
-----
>>> from unsim import World
>>> from unsim.unsim_diff import world_to_jax, simulate, total_travel_time
>>> W = World(...); W.addNode(...); W.addLink(...); W.adddemand(...)
>>> params, config = world_to_jax(W)
>>> state = simulate(params, config)
>>> ttt = total_travel_time(state, config)
>>> grad_fn = jax.grad(lambda p: total_travel_time(simulate(p, config), config))
>>> grads = grad_fn(params)
"""

import functools
import warnings
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .unsim import (
    rl_backtrack_penalty,
    rl_check_existence,
    _logit_scale_to_tau,
    _resolve_logit_temperature,
)


def _resolve_logit_temperature_jax(config, logit_scale, temperature, stacklevel=3):
    """Resolve optional logit_scale / deprecated temperature in JAX functions into tau (s)."""
    if temperature is not None:
        if isinstance(temperature, jax.Array):
            if temperature.dtype == jnp.bool_:
                raise TypeError("temperature must be a float or int, got bool array")
            warnings.warn(
                "temperature is deprecated and kept only for backward compatibility; "
                "use logit_scale (= 1 / temperature) instead.",
                UserWarning,
                stacklevel=stacklevel,
            )
            return temperature
        return _resolve_logit_temperature(
            1.0, temperature, scale_name="logit_scale", temp_name="temperature", stacklevel=stacklevel + 1
        )
    if logit_scale is not None:
        if isinstance(logit_scale, jax.Array):
            if logit_scale.dtype == jnp.bool_:
                raise TypeError("logit_scale must be a float or int, got bool array")
            return 1.0 / logit_scale
        return _logit_scale_to_tau(logit_scale, name="logit_scale")
    return config.logit_temperature


# ================================================================
# Data structures (NamedTuple PyTrees)
# ================================================================

class PathConfig(NamedTuple):
    """Static sparse slot topology for explicit path assignment (``route_choice="path"``).

    Attributes
    ----------
    n_paths : int
        Number of deduplicated paths.
    n_slots : int
        Total link-position slots across all paths (``sum_p len(p)``).
    max_path_len : int
        Maximum number of links in a single path.
    slot_link : jnp.ndarray, (n_slots,) int32
        Link index of each slot.
    slot_next : jnp.ndarray, (n_slots,) int32
        Next slot index on the same path, or -1 at the last link of a path.
    slot_next_outpos : jnp.ndarray, (n_slots,) int32
        Position of the next link in ``config.node_outlinks`` of the current link's end node, or -1 at path end.
    path_first_slot : jnp.ndarray, (n_paths,) int32
        Starting slot index of each path.
    path_origin_node : jnp.ndarray, (n_paths,) int32
        Origin node index of each path.
    path_origin_idx : jnp.ndarray, (n_paths,) int32
        Index of each path's origin in ``_origin_ids(config)``.
    path_first_outpos : jnp.ndarray, (n_paths,) int32
        Position of each path's first link in ``config.node_outlinks`` of its origin node.
    path_dest_node : jnp.ndarray, (n_paths,) int32
        Destination node index of each path.
    path_links_pad : jnp.ndarray, (n_paths, max_path_len) int32
        Link index sequence of each path padded with -1.
    """
    n_paths: int
    n_slots: int
    max_path_len: int
    slot_link: jnp.ndarray
    slot_next: jnp.ndarray
    slot_next_outpos: jnp.ndarray
    path_first_slot: jnp.ndarray
    path_origin_node: jnp.ndarray
    path_origin_idx: jnp.ndarray
    path_first_outpos: jnp.ndarray
    path_dest_node: jnp.ndarray
    path_links_pad: jnp.ndarray


class NetworkConfig(NamedTuple):
    """Static network topology.
    Pass as static_argnums to jit.

    Attributes
    ----------
    n_nodes : int
    n_links : int
    tsize : int
        Number of simulation timesteps.
    deltat : float
        Timestep width (s).
    max_in : int
        Max inlinks per node (for padding).
    max_out : int
        Max outlinks per node (for padding).
    link_start_node : jnp.ndarray, (n_links,) int32
    link_end_node : jnp.ndarray, (n_links,) int32
    node_inlinks : jnp.ndarray, (n_nodes, max_in) int32, -1 padded
    node_outlinks : jnp.ndarray, (n_nodes, max_out) int32, -1 padded
    node_n_inlinks : jnp.ndarray, (n_nodes,) int32
    node_n_outlinks : jnp.ndarray, (n_nodes,) int32
    node_type : jnp.ndarray, (n_nodes,) int32
        0=origin, 1=destination, 2=dummy, 3=merge, 4=diverge
    link_lengths : jnp.ndarray, (n_links,) float
    """
    n_nodes: int
    n_links: int
    tsize: int
    deltat: float
    max_in: int
    max_out: int
    link_start_node: jnp.ndarray
    link_end_node: jnp.ndarray
    node_inlinks: jnp.ndarray
    node_outlinks: jnp.ndarray
    node_n_inlinks: jnp.ndarray
    node_n_outlinks: jnp.ndarray
    node_type: jnp.ndarray
    link_lengths: jnp.ndarray
    has_general_nodes: bool  # True if any node is type=5 (general/INM)
    # DUO extensions
    n_dests: int
    dest_node_ids: jnp.ndarray   # (n_dests,) int32
    tt_method: str  # "avg_density" or "multipoint"
    route_update_interval: int  # recompute shortest paths every N steps
    window_size: int  # sliding window size for scan carry (ceil(max_offset) + 2)
    n_toll_steps: int  # number of toll discretization steps
    toll_step_size: int  # timesteps per toll step (= route_update_interval)
    use_logit: bool  # True for "duo_logit" soft routing
    logit_temperature: float  # internal inverse scale 1 / logit_scale for logit route choice (s)
    node_fifo: str  # "strict" (FIFO by cumulative-curve inverse mapping) or "coarse" (proportional)
    dtype: str = "float32"  # floating-point type of the simulation arrays ("float32" or "float64")
    tt_average: bool = False  # DUO route choice uses link travel times averaged since the previous route update
    fifo_segments: int = 4  # FIFO segments of a sending cohort in the node model of node_fifo="strict" (1: the whole cohort)
    # Recursive logit ("duo_rl") extensions
    use_rl: bool = False  # True for "duo_rl" node-based recursive logit routing
    rl_pi: jnp.ndarray = None  # (n_links, n_dests) backtrack penalty (s), constant (no gradient)
    rl_gamma_adj: float = 0.99  # damping of the implicit derivative in both modes
    rl_n_iter: int = 50  # iterations for the value function and its implicit derivative
    # Explicit path assignment ("path") extensions
    path_config: PathConfig = None  # static sparse slot topology when route_choice == "path"


class Params(NamedTuple):
    """Differentiable simulation parameters.

    Attributes
    ----------
    u : jnp.ndarray, (n_links,)
        Free flow speed (m/s).
    kappa : jnp.ndarray, (n_links,)
        Jam density (veh/m).
    q_star : jnp.ndarray, (n_links,)
        Capacity (veh/s).
        w is derived as q_star*u/(u*kappa - q_star).
    capacity_out : jnp.ndarray, (n_links,)
        Outflow capacity (veh/s).
        INF for unconstrained.
    capacity_in : jnp.ndarray, (n_links,)
        Inflow capacity (veh/s).
        INF for unconstrained.
    flow_capacity : jnp.ndarray, (n_nodes,)
        Node flow capacity (veh/s).
        INF for unconstrained.
    absorption_ratio : jnp.ndarray, (n_nodes,)
    diverge_ratios : jnp.ndarray, (n_nodes, max_out)
    merge_priority : jnp.ndarray, (n_links,)
    demand_rate : jnp.ndarray, (n_nodes, tsize)
        External demand per timestep at each node.
    turning_fractions : jnp.ndarray, (n_nodes, max_in, max_out)
        Turning fraction matrix for INM general nodes.
    toll : jnp.ndarray, (n_links, n_toll_steps) or (n_dests, n_links, n_toll_steps)
        Congestion pricing toll in seconds (time equivalent) per link per toll step.
        Zero for untolled links.
        With the leading destination axis, traffic to each destination sees its own toll (destination-specific routing cost).
    """
    u: jnp.ndarray
    kappa: jnp.ndarray
    q_star: jnp.ndarray
    capacity_out: jnp.ndarray
    capacity_in: jnp.ndarray
    flow_capacity: jnp.ndarray
    absorption_ratio: jnp.ndarray
    diverge_ratios: jnp.ndarray
    merge_priority: jnp.ndarray
    demand_rate: jnp.ndarray
    turning_fractions: jnp.ndarray
    od_demand_rate: jnp.ndarray  # (n_nodes, n_dests, tsize) per-OD demand for DUO
    toll: jnp.ndarray  # (n_links, n_toll_steps) or (n_dests, n_links, n_toll_steps) congestion pricing toll (s)
    path_demand_rate: jnp.ndarray = None  # (n_paths, tsize) per-path departure rates (veh/s) for route_choice="path"


class LinkState(NamedTuple):
    """Derived link parameters (from Params + Config).

    Attributes
    ----------
    w : jnp.ndarray, (n_links,)
        Congestion wave speed.
    q_star : jnp.ndarray, (n_links,)
        Capacity.
    offset_u : jnp.ndarray, (n_links,)
        Free-flow offset in timesteps.
    offset_w : jnp.ndarray, (n_links,)
        Congestion wave offset in timesteps.
    """
    w: jnp.ndarray
    q_star: jnp.ndarray
    offset_u: jnp.ndarray
    offset_w: jnp.ndarray


class SimState(NamedTuple):
    """Mutable simulation state carried through jax.lax.scan.

    Attributes
    ----------
    cum_arrival : jnp.ndarray, (n_links, tsize+1)
    cum_departure : jnp.ndarray, (n_links, tsize+1)
    demand_queue : jnp.ndarray, (n_nodes,)
    absorbed_count : jnp.ndarray, (n_nodes,)
    demand_queue_history : jnp.ndarray, (n_nodes, tsize)
    """
    cum_arrival: jnp.ndarray
    cum_departure: jnp.ndarray
    demand_queue: jnp.ndarray
    absorbed_count: jnp.ndarray
    demand_queue_history: jnp.ndarray
    # DUO per-destination tracking
    cum_arrival_d: jnp.ndarray    # (n_links, n_dests, tsize+1)
    cum_departure_d: jnp.ndarray  # (n_links, n_dests, tsize+1)
    prev_next_link_ids: jnp.ndarray  # (n_dests, n_nodes) cached shortest path trees


class ScanCarry(NamedTuple):
    """Small carry for jax.lax.scan with sliding window.

    Replaces the full-history SimState as scan carry to reduce reverse-mode AD memory from O(tsize^2 * n_links) to O(tsize * n_links * window_size).

    Attributes
    ----------
    cum_arrival_w : jnp.ndarray, (n_links, window_size+1)
        Sliding window of cumulative arrivals.
        Last column = current time.
    cum_departure_w : jnp.ndarray, (n_links, window_size+1)
        Sliding window of cumulative departures.
        Last column = current time.
    demand_queue : jnp.ndarray, (n_nodes,)
    absorbed_count : jnp.ndarray, (n_nodes,)
    cum_arrival_full : jnp.ndarray, (n_links, tsize+1)
        Full-history aggregate cumulative arrivals (needed by the FIFO inverse mapping, which may look back beyond the window).
    cum_arrival_d : jnp.ndarray, (tsize+1, n_links, n_dests)
        Full-history per-destination cumulative arrivals (time-major, see ``_fifo_lookup_batch``).
    cum_departure_d_cur : jnp.ndarray, (n_links, n_dests)
        Per-destination cumulative departures at current time only.
    orig_out_d : jnp.ndarray, (n_origins, n_dests)
        Per-destination cumulative departures from the origin vertical queues at current time.
    prev_next_link_ids : jnp.ndarray, (n_dests, n_nodes)
        Shortest path trees of the last route update.
    tt_sum : jnp.ndarray, (n_links,)
        Sum of the instantaneous link travel times of the steps since the last route update (stays zero unless ``config.tt_average``).
    """
    cum_arrival_w: jnp.ndarray
    cum_departure_w: jnp.ndarray
    demand_queue: jnp.ndarray
    absorbed_count: jnp.ndarray
    cum_arrival_full: jnp.ndarray
    cum_arrival_d: jnp.ndarray
    cum_departure_d_cur: jnp.ndarray
    orig_out_d: jnp.ndarray
    prev_next_link_ids: jnp.ndarray
    tt_sum: jnp.ndarray


class FwdCarry(NamedTuple):
    """Forward-only carry for jax.lax.scan (no AD tape).

    Uses full-history arrays instead of sliding windows.
    When used without jax.grad, XLA does not retain intermediate carries, eliminating reverse-mode AD memory overhead.

    Attributes
    ----------
    cum_arrival : jnp.ndarray, (n_links, tsize+1)
        Full cumulative arrivals history.
    cum_departure : jnp.ndarray, (n_links, tsize+1)
        Full cumulative departures history.
    demand_queue : jnp.ndarray, (n_nodes,)
    absorbed_count : jnp.ndarray, (n_nodes,)
    cum_arrival_d : jnp.ndarray, (tsize+1, n_links, n_dests)
        Full-history per-destination cumulative arrivals (time-major, see ``_fifo_lookup_batch``).
    cum_departure_d_cur : jnp.ndarray, (n_links, n_dests)
        Per-destination cumulative departures at current time only.
    orig_out_d : jnp.ndarray, (n_origins, n_dests)
        Per-destination cumulative departures from the origin vertical queues at current time.
    prev_next_link_ids : jnp.ndarray, (n_dests, n_nodes)
        Shortest path trees of the last route update.
    tt_sum : jnp.ndarray, (n_links,)
        Sum of the instantaneous link travel times of the steps since the last route update (stays zero unless ``config.tt_average``).
    """
    cum_arrival: jnp.ndarray
    cum_departure: jnp.ndarray
    demand_queue: jnp.ndarray
    absorbed_count: jnp.ndarray
    cum_arrival_d: jnp.ndarray
    cum_departure_d_cur: jnp.ndarray
    orig_out_d: jnp.ndarray
    prev_next_link_ids: jnp.ndarray
    tt_sum: jnp.ndarray


class StepOutput(NamedTuple):
    """Per-step output from scan for SimState reconstruction.

    Attributes
    ----------
    inflow_rates : jnp.ndarray, (n_links,)
    outflow_rates : jnp.ndarray, (n_links,)
    demand_queue : jnp.ndarray, (n_nodes,)
    inflow_d : jnp.ndarray, (n_links, n_dests)
    outflow_d : jnp.ndarray, (n_links, n_dests)
    """
    inflow_rates: jnp.ndarray
    outflow_rates: jnp.ndarray
    demand_queue: jnp.ndarray
    inflow_d: jnp.ndarray
    outflow_d: jnp.ndarray


class AoNFwdCarry(NamedTuple):
    """Forward-only carry for AoN scan (minimal, no BF cache).

    Routes are precomputed before the scan loop, so no need to carry prev_next_link_ids or prev_dists.
    Eliminates per-destination arrays from stacked outputs.

    demand_queue_history is kept in the carry (not stacked outputs) so that the scan output is empty, avoiding all stacked allocations.

    Attributes
    ----------
    cum_arrival : jnp.ndarray, (n_links, tsize+1)
    cum_departure : jnp.ndarray, (n_links, tsize+1)
    demand_queue : jnp.ndarray, (n_nodes,)
    absorbed_count : jnp.ndarray, (n_nodes,)
    cum_arrival_d : jnp.ndarray, (tsize+1, n_links, n_dests)
        Full-history per-destination cumulative arrivals (time-major; needed by the FIFO inverse mapping).
    cum_departure_d_cur : jnp.ndarray, (n_links, n_dests)
        Per-destination cumulative departures at current time only.
    orig_out_d : jnp.ndarray, (n_origins, n_dests)
        Per-destination cumulative departures from the origin vertical queues at current time.
    demand_queue_history : jnp.ndarray, (n_nodes, tsize)
        Full history of demand queues (for total_travel_time).
    """
    cum_arrival: jnp.ndarray
    cum_departure: jnp.ndarray
    demand_queue: jnp.ndarray
    absorbed_count: jnp.ndarray
    cum_arrival_d: jnp.ndarray
    cum_departure_d_cur: jnp.ndarray
    orig_out_d: jnp.ndarray
    demand_queue_history: jnp.ndarray


class PathScanCarry(NamedTuple):
    """Windowed carry for differentiable path-specified simulation (``simulate_path``).

    Attributes
    ----------
    cum_arrival_w : jnp.ndarray, (n_links, window_size+1)
    cum_departure_w : jnp.ndarray, (n_links, window_size+1)
    demand_queue : jnp.ndarray, (n_nodes,)
    absorbed_count : jnp.ndarray, (n_nodes,)
    cum_arrival_full : jnp.ndarray, (n_links, n_hist)
    cum_arrival_s : jnp.ndarray, (n_hist, n_slots)
    cum_departure_s_cur : jnp.ndarray, (n_slots,)
    orig_out_p : jnp.ndarray, (n_paths,)
    """
    cum_arrival_w: jnp.ndarray
    cum_departure_w: jnp.ndarray
    demand_queue: jnp.ndarray
    absorbed_count: jnp.ndarray
    cum_arrival_full: jnp.ndarray
    cum_arrival_s: jnp.ndarray
    cum_departure_s_cur: jnp.ndarray
    orig_out_p: jnp.ndarray


class PathFwdCarry(NamedTuple):
    """Forward-only carry for path-specified simulation (no AD tape).

    Attributes
    ----------
    cum_arrival : jnp.ndarray, (n_links, tsize+1)
    cum_departure : jnp.ndarray, (n_links, tsize+1)
    demand_queue : jnp.ndarray, (n_nodes,)
    absorbed_count : jnp.ndarray, (n_nodes,)
    cum_arrival_s : jnp.ndarray, (n_hist, n_slots)
    cum_departure_s_cur : jnp.ndarray, (n_slots,)
    orig_out_p : jnp.ndarray, (n_paths,)
    demand_queue_history : jnp.ndarray, (n_nodes, tsize)
    """
    cum_arrival: jnp.ndarray
    cum_departure: jnp.ndarray
    demand_queue: jnp.ndarray
    absorbed_count: jnp.ndarray
    cum_arrival_s: jnp.ndarray
    cum_departure_s_cur: jnp.ndarray
    orig_out_p: jnp.ndarray
    demand_queue_history: jnp.ndarray


class PathStepOutput(NamedTuple):
    """Per-step scan output for reconstructing ``SimState`` in ``simulate_path``."""
    cum_arrival: jnp.ndarray
    cum_departure: jnp.ndarray
    demand_queue: jnp.ndarray


# ================================================================
# Helper functions
# ================================================================

def compute_link_state(params, config):
    """Derive FD quantities and offsets from params.

    Parameters
    ----------
    params : Params
    config : NetworkConfig

    Returns
    -------
    LinkState
    """
    q_star = params.q_star
    denom = jnp.where(params.u * params.kappa - q_star > 0.0, params.u * params.kappa - q_star, 1e-10)
    w = q_star * params.u / denom
    safe_w = jnp.where(w > 0.0, w, 1e-10)
    offset_u = config.link_lengths / (params.u * config.deltat)
    offset_w = config.link_lengths / (safe_w * config.deltat)
    return LinkState(w=w, q_star=q_star, offset_u=offset_u, offset_w=offset_w)


def _make_fake_state(carry, config):
    """Build a lightweight SimState from ScanCarry for existing compute functions.

    The returned SimState uses the sliding window as cum_arrival / cum_departure.
    Functions that only access ``[:, t_index]`` or ``interp_batch`` work correctly when called with ``t_index = config.window_size`` (the "current" position).
    """
    n_dests = max(config.n_dests, 1)
    return SimState(
        cum_arrival=carry.cum_arrival_w,
        cum_departure=carry.cum_departure_w,
        demand_queue=carry.demand_queue,
        absorbed_count=carry.absorbed_count,
        demand_queue_history=jnp.zeros((config.n_nodes, 1)),
        cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1)),
        cum_departure_d=jnp.zeros((config.n_links, n_dests, 1)),
        prev_next_link_ids=carry.prev_next_link_ids,
    )


def _make_state_from_fwd_carry(carry, config):
    """Build a lightweight SimState from FwdCarry for compute functions.

    Unlike ``_make_fake_state``, the arrays here are full-history so ``t_index`` passed to compute functions is the absolute timestep.
    """
    n_dests = max(config.n_dests, 1)
    return SimState(
        cum_arrival=carry.cum_arrival,
        cum_departure=carry.cum_departure,
        demand_queue=carry.demand_queue,
        absorbed_count=carry.absorbed_count,
        demand_queue_history=jnp.zeros((config.n_nodes, 1)),
        cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1)),
        cum_departure_d=jnp.zeros((config.n_links, n_dests, 1)),
        prev_next_link_ids=carry.prev_next_link_ids,
    )


# ================================================================
# Derivatives at ties
# ================================================================
# The model is piecewise smooth: min, max, comparisons and interpolation indices switch between branches.
# Where two branches meet (a tie), the one-sided derivatives can differ.
# JAX's own rules differ between operations (0.5/0.5 for jnp.minimum, jnp.maximum and jnp.clip, one branch for jnp.where).
# Mixing them can give a derivative outside every one-sided derivative, e.g. a nonzero derivative of total travel time with respect to a merge priority although total travel time does not depend on it.
# The functions below apply one convention to all ties:
# - at a tie between flow regimes, the derivative follows the branch that is active when every demand is infinitesimally smaller (free flow, demand-limited flow, queues ending, a sending cohort that ends before a grid value of the arrival curve, INM inlinks that reach their demand just before an outlink fills, each with the derivative of its own demand);
# - bounds that the model never crosses (non-negative flows, queues and remaining capacities, the index range of the interpolation) pass the derivative through;
# - operands that differ only by float32 rounding count as tied, so that the rounding of the operands does not decide the branch of the derivative (the float32 tolerances are kept in float64 simulations).
# Forward values are unchanged.

# Relative gap below which two operands count as tied when the derivative branch is chosen.
_TIE_RTOL = 1e-5
# Rounding error of a link demand or supply, in float32 ulps of the cumulative counts it is computed from.
_COUNT_ULPS = 8.0


def _near(a, b):
    """Whether ``a`` and ``b`` are equal up to the relative gap ``_TIE_RTOL``.

    Parameters
    ----------
    a, b : jnp.ndarray
        Broadcastable operands.

    Returns
    -------
    jnp.ndarray of bool
    """
    return jnp.abs(a - b) <= _TIE_RTOL * jnp.maximum(jnp.abs(a), jnp.abs(b))


def _tie_where(take_x, tied, x, y, exact):
    """Value ``exact`` with the derivative of ``x`` where ``take_x`` or ``tied`` holds, else of ``y``.

    Parameters
    ----------
    take_x : jnp.ndarray of bool
        Where the exact computation selects ``x``.
    tied : jnp.ndarray of bool
        Where the selection is a tie whose derivative follows ``x``.
    x, y : jnp.ndarray
        Branches.
    exact : jnp.ndarray
        Forward value (the exact selection between ``x`` and ``y``).

    Returns
    -------
    jnp.ndarray
    """
    sel = jnp.where(jnp.logical_or(take_x, tied), x, y)
    return sel + jax.lax.stop_gradient(exact - sel)


def _tie_min(a, b):
    """``min(a, b)`` whose derivative at a tie is that of ``a``.

    A tie is ``|a - b| <= _TIE_RTOL * max(|a|, |b|)``.

    Parameters
    ----------
    a, b : jnp.ndarray
        Broadcastable operands; ``a`` is the branch whose derivative is used at a tie.

    Returns
    -------
    jnp.ndarray
        ``jnp.minimum(a, b)``.
    """
    return _tie_where(a <= b, _near(a, b), a, b, jnp.minimum(a, b))


def _tie_min_atol(a, b, atol):
    """``min(a, b)`` whose derivative at a tie is that of ``a``, with an absolute tie tolerance.

    A tie is ``|a - b| <= atol`` or ``|a - b| <= _TIE_RTOL * max(|a|, |b|)``.

    Parameters
    ----------
    a, b : jnp.ndarray
        Broadcastable operands; ``a`` is the branch whose derivative is used at a tie.
    atol : jnp.ndarray
        Absolute tolerance, e.g. the rounding error of an operand that is a difference of large counts.

    Returns
    -------
    jnp.ndarray
        ``jnp.minimum(a, b)``.
    """
    tied = jnp.logical_or(_near(a, b), jnp.abs(a - b) <= atol)
    return _tie_where(a <= b, tied, a, b, jnp.minimum(a, b))


def _tie_max(a, b):
    """``max(a, b)`` whose derivative at a tie is that of ``a``.

    A tie is ``|a - b| <= _TIE_RTOL * max(|a|, |b|)``.

    Parameters
    ----------
    a, b : jnp.ndarray
        Broadcastable operands; ``a`` is the branch whose derivative is used at a tie.

    Returns
    -------
    jnp.ndarray
        ``jnp.maximum(a, b)``.
    """
    return _tie_where(a >= b, _near(a, b), a, b, jnp.maximum(a, b))


def _nonneg(x):
    """``max(x, 0)`` for a quantity that is non-negative in exact arithmetic; the derivative is that of ``x``.

    The clamp only removes rounding errors, so the derivative passes through everywhere, also where rounding makes ``x`` slightly negative.

    Parameters
    ----------
    x : jnp.ndarray

    Returns
    -------
    jnp.ndarray
        ``jnp.maximum(x, 0.0)``.
    """
    return x + jax.lax.stop_gradient(jnp.maximum(x, 0.0) - x)


def _damp_tangent(x, factor):
    """``x`` with its derivative multiplied by ``factor``.

    Parameters
    ----------
    x : jnp.ndarray
    factor : float
        1.0 returns ``x`` itself.

    Returns
    -------
    jnp.ndarray
        Same value as ``x``.
    """
    if factor == 1.0:
        return x
    return factor * x + (1.0 - factor) * jax.lax.stop_gradient(x)


def _inm_tie_corrections(theta, phi_in, phi_out, B, rem_dem, rem_sup, d_up, d_down, theta_in, theta_out):
    """Zero-valued terms that give the INM flow update the derivatives of "Derivatives at ties".

    The update is ``qi + theta * phi_in + c_in`` and ``qo + theta * phi_out + c_out``, where ``c_in`` and ``c_out`` are 0 in value.
    Inlinks whose demand is reached at ``theta`` take the derivative of their own remaining demand, also when several are reached together.
    They are reached just before the outlinks that fill at the same ``theta``: the other active inlinks take the derivative of the step at which such an outlink fills with the supply left after those inlinks.
    The outlink increments have the derivative of the turning-fraction sums of the inlink increments, so that the linearization conserves flow at the node.
    Without ties the terms have derivative 0.

    Parameters
    ----------
    theta : jnp scalar
        Step of the iteration.
    phi_in : jnp.ndarray, (max_in,)
        Priorities of the active inlinks, 0 for the others.
    phi_out : jnp.ndarray, (max_out,)
        Turning-fraction sums of ``phi_in``.
    B : jnp.ndarray, (max_in, max_out)
        Turning fractions.
    rem_dem : jnp.ndarray, (max_in,)
        Remaining demand of the inlinks.
    rem_sup : jnp.ndarray, (max_out,)
        Remaining supply of the outlinks.
    d_up : jnp.ndarray of bool, (max_in,)
        Active inlinks.
    d_down : jnp.ndarray of bool, (max_out,)
        Active outlinks.
    theta_in : jnp.ndarray, (max_in,)
        Step at which each active inlink reaches its demand (inf for the others).
    theta_out : jnp.ndarray, (max_out,)
        Step at which each active outlink fills (inf for the others).

    Returns
    -------
    c_in : jnp.ndarray, (max_in,)
    c_out : jnp.ndarray, (max_out,)
    """
    reached = d_up & jnp.isfinite(theta_in) & _near(theta_in, theta)
    filled = d_down & jnp.isfinite(theta_out) & _near(theta_out, theta)
    phi_rest = jnp.sum(B * jnp.where(reached, 0.0, phi_in)[:, None], axis=0)
    fills = filled & (phi_rest > 1e-15)
    sup_rest = rem_sup - jnp.sum(B * jnp.where(reached, rem_dem, 0.0)[:, None], axis=0)
    theta_fill = jnp.min(jnp.where(fills, sup_rest / jnp.where(fills, phi_rest, 1.0), jnp.inf))
    theta_rest = jnp.where(jnp.any(fills), theta_fill, theta)
    d_in = jnp.where(reached, rem_dem, theta_rest * phi_in)
    d_out = jnp.sum(B * d_in[:, None], axis=0)
    inc_in = theta * phi_in
    inc_out = theta * phi_out
    c_in = (d_in - jax.lax.stop_gradient(d_in)) - (inc_in - jax.lax.stop_gradient(inc_in))
    c_out = (d_out - jax.lax.stop_gradient(d_out)) - (inc_out - jax.lax.stop_gradient(inc_out))
    return c_in, c_out


def interp_batch(arrays_2d, frac_indices):
    """Linearly interpolate each row at its fractional index.

    Parameters
    ----------
    arrays_2d : jnp.ndarray, (n, m)
    frac_indices : jnp.ndarray, (n,)

    Returns
    -------
    jnp.ndarray, (n,)
    """
    max_idx = arrays_2d.shape[1] - 1
    # Index range clamp; at the bounds the derivative passes through (see "Derivatives at ties").
    fi = _tie_max(_tie_min(frac_indices, float(max_idx)), 0.0)
    i_low = jnp.floor(fi).astype(jnp.int32)
    i_low = jnp.clip(i_low, 0, max_idx - 1)
    frac = fi - i_low.astype(fi.dtype)
    row_ids = jnp.arange(arrays_2d.shape[0])
    return arrays_2d[row_ids, i_low] * (1.0 - frac) + arrays_2d[row_ids, i_low + 1] * frac


def interp_1d(array_1d, frac_index):
    """Linearly interpolate a 1D array at a fractional index.

    Parameters
    ----------
    array_1d : jnp.ndarray, (m,)
    frac_index : float or jnp scalar

    Returns
    -------
    jnp scalar
    """
    max_idx = array_1d.shape[0] - 1
    # Index range clamp; at the bounds the derivative passes through (see "Derivatives at ties").
    fi = _tie_max(_tie_min(frac_index, float(max_idx)), 0.0)
    i_low = jnp.floor(fi).astype(jnp.int32)
    i_low = jnp.clip(i_low, 0, max_idx - 1)
    frac = fi - i_low.astype(fi.dtype)
    return array_1d[i_low] * (1.0 - frac) + array_1d[i_low + 1] * frac


def differentiable_mid(a, b, c):
    """Mid-value of three scalars: sum - min - max.
    Fully differentiable.

    Parameters
    ----------
    a, b, c : jnp scalar

    Returns
    -------
    jnp scalar
    """
    return a + b + c - jnp.minimum(a, jnp.minimum(b, c)) - jnp.maximum(a, jnp.maximum(b, c))


# ================================================================
# Demand / Supply computation (vectorized over all links)
# ================================================================

def compute_demands(t_index, state, link_state, params, config):
    """Compute demand D_l(t) for all links.

    D_l = min{(N_U(t+1-offset_u) - N_D(t)) / dt, q*, capacity_out}

    Parameters
    ----------
    t_index : int
    state : SimState
    link_state : LinkState
    params : Params
    config : NetworkConfig

    Returns
    -------
    jnp.ndarray, (n_links,)
    """
    dt = config.deltat
    frac_indices = (t_index + 1.0) - link_state.offset_u
    N_U_past = interp_batch(state.cum_arrival, frac_indices)
    N_D_now = state.cum_departure[:, t_index]
    D = (N_U_past - N_D_now) / dt
    # At D == q* the derivative follows the uncongested branch D, and D >= 0 by conservation (see "Derivatives at ties").
    # The tie tolerance covers the float32 rounding of the count difference.
    atol = _COUNT_ULPS * jnp.finfo(jnp.float32).eps * (jnp.abs(N_U_past) + jnp.abs(N_D_now)) / dt
    D = _tie_min_atol(D, link_state.q_star, atol)
    D = _tie_min_atol(D, params.capacity_out, atol)
    D = _nonneg(D)
    return D


def compute_supplies(t_index, state, link_state, params, config):
    """Compute supply S_l(t) for all links.

    S_l = min{(N_D(t+1-offset_w) + kappa*d - N_U(t)) / dt, q*, capacity_in}

    Parameters
    ----------
    t_index : int
    state : SimState
    link_state : LinkState
    params : Params
    config : NetworkConfig

    Returns
    -------
    jnp.ndarray, (n_links,)
    """
    dt = config.deltat
    frac_indices = (t_index + 1.0) - link_state.offset_w
    N_D_past = interp_batch(state.cum_departure, frac_indices)
    N_U_now = state.cum_arrival[:, t_index]
    S = (N_D_past + params.kappa * config.link_lengths - N_U_now) / dt
    # At S == q* the derivative follows the uncongested branch q*, and S >= 0 by the storage limit (see "Derivatives at ties").
    # The tie tolerance covers the float32 rounding of the count difference.
    atol = _COUNT_ULPS * jnp.finfo(jnp.float32).eps * (
        jnp.abs(N_D_past) + params.kappa * config.link_lengths + jnp.abs(N_U_now)) / dt
    S = _tie_min_atol(link_state.q_star, S, atol)
    S = _tie_min_atol(params.capacity_in, S, atol)
    S = _nonneg(S)
    return S


# ================================================================
# Node transfer models
# ================================================================

def _safe_idx(link_ids):
    """Clamp link indices to >= 0 for safe array indexing (padded -1 -> 0)."""
    return jnp.maximum(link_ids, 0)


def compute_node_transfers(t_index, demands, supplies, state, params, config):
    """Compute flow rates at all nodes for one timestep (vectorized).

    All node types are computed simultaneously over all nodes using batched operations, then results are scattered to link-indexed arrays.
    This avoids the sequential fori_loop and enables efficient GPU execution.

    Parameters
    ----------
    t_index : int
    demands : jnp.ndarray, (n_links,)
    supplies : jnp.ndarray, (n_links,)
    state : SimState
    params : Params
    config : NetworkConfig

    Returns
    -------
    inflow_rates : jnp.ndarray, (n_links,)
    outflow_rates : jnp.ndarray, (n_links,)
    new_demand_queue : jnp.ndarray, (n_nodes,)
    new_absorbed : jnp.ndarray, (n_nodes,)
    """
    dt = config.deltat
    n_links = config.n_links
    n_nodes = config.n_nodes
    ntype = config.node_type  # (n_nodes,)
    dq = state.demand_queue   # (n_nodes,)

    # ---- Batch-gather inputs for all nodes ----
    in_lids = config.node_inlinks    # (n_nodes, max_in)
    out_lids = config.node_outlinks  # (n_nodes, max_out)
    safe_in = _safe_idx(in_lids)     # (n_nodes, max_in)
    safe_out = _safe_idx(out_lids)   # (n_nodes, max_out)
    n_in = config.node_n_inlinks     # (n_nodes,)
    n_out = config.node_n_outlinks   # (n_nodes,)

    in_dem = demands[safe_in]        # (n_nodes, max_in)
    out_sup = supplies[safe_out]     # (n_nodes, max_out)
    in_valid = jnp.arange(config.max_in)[None, :] < n_in[:, None]    # (n_nodes, max_in)
    out_valid = jnp.arange(config.max_out)[None, :] < n_out[:, None]  # (n_nodes, max_out)

    fc = params.flow_capacity  # (n_nodes,)

    # ---- Origin (type=0) ----
    ext_demand = params.demand_rate[:, t_index]  # (n_nodes,)
    eff_demand = ext_demand + dq / dt            # (n_nodes,)

    # Single outlink.
    # At a tie the derivative follows the effective demand (no queue forms), and the flow is non-negative by construction (see "Derivatives at ties").
    s0 = out_sup[:, 0]  # (n_nodes,)
    origin_flow_single = _nonneg(_tie_min(_tie_min(eff_demand, s0), fc))

    # Multi outlink
    betas = params.diverge_ratios  # (n_nodes, max_out)
    s_over_b = jnp.where(betas > 1e-10,
                          out_sup / jnp.maximum(betas, 1e-10), jnp.inf)
    s_over_b = jnp.where(out_valid, s_over_b, jnp.inf)
    min_s = jnp.min(s_over_b, axis=1)  # (n_nodes,)
    origin_flow_multi = _nonneg(_tie_min(_tie_min(eff_demand, min_s), fc))

    origin_flow = jnp.where(n_out == 1, origin_flow_single, origin_flow_multi)  # (n_nodes,)
    # The queue update is non-negative because origin_flow <= eff_demand.
    origin_dq = _nonneg(dq + (ext_demand - origin_flow) * dt)          # (n_nodes,)

    # Origin inflows per outlink
    j_out = jnp.arange(config.max_out)[None, :]  # (1, max_out)
    origin_inflows_single = jnp.where(j_out == 0, origin_flow[:, None], 0.0)
    origin_inflows_multi = betas * origin_flow[:, None]
    origin_inflows = jnp.where(
        (n_out == 1)[:, None], origin_inflows_single, origin_inflows_multi)  # (n_nodes, max_out)

    # ---- Destination (type=1) ----
    dest_outflows = in_dem  # (n_nodes, max_in)
    dest_absorbed = jnp.sum(jnp.where(in_valid, in_dem, 0.0), axis=1) * dt  # (n_nodes,)

    # ---- Dummy (type=2) ----
    D_dummy = in_dem[:, 0]  # (n_nodes,)
    pass_ratio = 1.0 - params.absorption_ratio  # (n_nodes,)
    dummy_flow = jnp.where(
        pass_ratio > 1e-10,
        _tie_min(D_dummy, out_sup[:, 0] / jnp.maximum(pass_ratio, 1e-10)),
        D_dummy)
    dummy_flow = _nonneg(_tie_min(dummy_flow, fc))  # (n_nodes,)
    dummy_outflow = dummy_flow
    dummy_inflow = dummy_flow * pass_ratio
    dummy_absorbed = dummy_flow * params.absorption_ratio * dt  # (n_nodes,)

    # ---- Merge (type=3) ----
    S_out_eff = jnp.where(
        pass_ratio > 1e-10,
        out_sup[:, 0] / jnp.where(pass_ratio > 1e-10, pass_ratio, 1.0),
        fc)
    S_merge = jnp.minimum(S_out_eff, fc)  # (n_nodes,)
    total_D = jnp.sum(jnp.where(in_valid, in_dem, 0.0), axis=1)  # (n_nodes,)
    p = jnp.where(in_valid, params.merge_priority[safe_in], 0.0)  # (n_nodes, max_in)
    total_p = jnp.sum(p, axis=1, keepdims=True)
    has_p = total_p > 0.0
    safe_total_p = jnp.where(has_p, total_p, 1.0)
    alphas = jnp.where(has_p, p / safe_total_p, 0.0)

    # Ties (see "Derivatives at ties"): base and extra flows follow the inlink's own demand, the remaining capacity follows its unclamped value, and at total_D == S_merge the uncongested formula is used.
    # rem_S_raw >= 0 because sum(alphas) == 1.
    base_q = _tie_min(in_dem, alphas * S_merge[:, None])
    rem_S_raw = S_merge - jnp.sum(jnp.where(in_valid, base_q, 0.0), axis=1)
    rem_S = _nonneg(rem_S_raw)
    surplus_cap = jnp.where(in_valid, in_dem - base_q, 0.0)
    cum_surplus = jnp.cumsum(surplus_cap, axis=1)
    consumed = cum_surplus - surplus_cap
    avail_rem_raw = rem_S[:, None] - consumed
    avail_rem = _tie_where(avail_rem_raw >= 0.0, _near(rem_S[:, None], consumed), avail_rem_raw, 0.0,
                           jnp.where(avail_rem_raw > 0.0, avail_rem_raw, 0.0))
    extra_q = _tie_min(surplus_cap, avail_rem)
    q_raw = base_q + extra_q
    sum_q_raw = jnp.sum(jnp.where(in_valid, q_raw, 0.0), axis=1, keepdims=True)
    q_cong = q_raw + alphas * (S_merge[:, None] - sum_q_raw)
    q_cong = jnp.where(in_valid, q_cong, 0.0)
    uncongested = total_D[:, None] <= S_merge[:, None]
    merge_q_all = _tie_where(uncongested, _near(total_D[:, None], S_merge[:, None]), in_dem, q_cong,
                             jnp.where(uncongested, in_dem, q_cong))  # (n_nodes, max_in)
    merge_q_in_total = jnp.sum(jnp.where(in_valid, merge_q_all, 0.0), axis=1)  # (n_nodes,)
    merge_q_out = merge_q_in_total * pass_ratio  # (n_nodes,)
    merge_absorbed = merge_q_in_total * params.absorption_ratio * dt  # (n_nodes,)

    # ---- Diverge (type=4) ----
    D_div = in_dem[:, 0]  # (n_nodes,)
    div_betas = params.diverge_ratios * pass_ratio[:, None]  # (n_nodes, max_out)
    div_s_over_b = jnp.where(div_betas > 1e-10,
                              out_sup / jnp.where(div_betas > 1e-10, div_betas, 1.0), jnp.inf)
    div_s_over_b = jnp.where(out_valid, div_s_over_b, jnp.inf)
    div_min_s = jnp.min(div_s_over_b, axis=1)  # (n_nodes,)
    div_flow = _nonneg(_tie_min(_tie_min(D_div, div_min_s), fc))
    div_outflows_per_link = div_betas * div_flow[:, None]  # (n_nodes, max_out)
    div_absorbed = div_flow * params.absorption_ratio * dt  # (n_nodes,)

    # ---- General / INM (type=5) ----
    if config.has_general_nodes:
        inm_alpha_all = params.merge_priority[safe_in]  # (n_nodes, max_in)
        EPS_INM = 1e-10
        # Turning fractions below EPS_B do not count as "sending to j" in the FIFO blocking rule (same rule as Node._transfer_general).
        EPS_B = 1e-6
        max_iter_inm = config.max_in + config.max_out + 1

        def _inm_single(B_i, alpha_i, dem_i, sup_i, iv, ov):
            """INM solver for one node."""
            def inm_body(carry_iter, _):
                qi, qo = carry_iter
                demand_ok = qi < (dem_i - EPS_INM)
                out_full = qo >= (sup_i - EPS_INM)
                blocked = jnp.any(jnp.logical_and(B_i > EPS_B, out_full[None, :]), axis=1)
                d_up = jnp.logical_and(demand_ok, ~blocked)
                d_up = jnp.logical_and(d_up, iv)

                supply_ok = qo < (sup_i - EPS_INM)
                has_active_up = jnp.any(jnp.logical_and(d_up[:, None], B_i > EPS_B), axis=0)
                d_down = jnp.logical_and(supply_ok, has_active_up)
                d_down = jnp.logical_and(d_down, ov)

                any_active = jnp.any(d_up)
                phi_in = jnp.where(d_up, alpha_i, 0.0)
                phi_out = jnp.sum(B_i * phi_in[:, None], axis=0)

                theta_in = jnp.where(
                    jnp.logical_and(d_up, phi_in > 1e-15),
                    (dem_i - qi) / jnp.maximum(phi_in, 1e-15), jnp.inf)
                theta_out = jnp.where(
                    jnp.logical_and(d_down, phi_out > 1e-15),
                    (sup_i - qo) / jnp.maximum(phi_out, 1e-15), jnp.inf)
                theta = jnp.minimum(jnp.min(theta_in), jnp.min(theta_out))
                theta = jnp.where(any_active, theta, 0.0)
                theta = jnp.where(theta > 1e17, 0.0, theta)
                theta = jnp.maximum(theta, 0.0)
                c_in, c_out = _inm_tie_corrections(theta, phi_in, phi_out, B_i, dem_i - qi, sup_i - qo,
                                                   d_up, d_down, theta_in, theta_out)
                return (qi + theta * phi_in + c_in, qo + theta * phi_out + c_out), None

            qi_init = jnp.zeros(config.max_in, dtype=config.dtype)
            qo_init = jnp.zeros(config.max_out, dtype=config.dtype)
            # Unrolled: the loop is short, and unrolling lets the compiler fuse across iterations.
            (inm_q_in, inm_q_out), _ = jax.lax.scan(
                inm_body, (qi_init, qo_init), None, length=max_iter_inm, unroll=True)
            return inm_q_in, inm_q_out

        inm_B_all = params.turning_fractions * pass_ratio[:, None, None]
        inm_q_in_all, inm_q_out_all = jax.vmap(_inm_single)(
            inm_B_all, inm_alpha_all,
            in_dem, out_sup, in_valid, out_valid)  # (n_nodes, max_in), (n_nodes, max_out)
        general_absorbed = _nonneg(
            jnp.sum(jnp.where(in_valid, inm_q_in_all, 0.0), axis=1)
            - jnp.sum(jnp.where(out_valid, inm_q_out_all, 0.0), axis=1)) * dt
    else:
        inm_q_in_all = jnp.zeros((n_nodes, config.max_in), dtype=config.dtype)
        inm_q_out_all = jnp.zeros((n_nodes, config.max_out), dtype=config.dtype)
        general_absorbed = jnp.zeros(n_nodes, dtype=config.dtype)

    # ---- Dispatch by node type: outflows for inlinks (n_nodes, max_in) ----
    j_in = jnp.arange(config.max_in)[None, :]  # (1, max_in)
    nt = ntype[:, None]  # (n_nodes, 1)

    out_val_dest = dest_outflows  # (n_nodes, max_in)
    out_val_dummy = jnp.where(j_in == 0, dummy_outflow[:, None], 0.0)
    out_val_merge = merge_q_all
    out_val_diverge = jnp.where(j_in == 0, div_flow[:, None], 0.0)
    out_val_general = inm_q_in_all

    outflow_per_inlink = jnp.where(nt == 1, out_val_dest,
                         jnp.where(nt == 2, out_val_dummy,
                         jnp.where(nt == 3, out_val_merge,
                         jnp.where(nt == 4, out_val_diverge,
                         jnp.where(nt == 5, out_val_general, 0.0)))))  # (n_nodes, max_in)

    # ---- Dispatch by node type: inflows for outlinks (n_nodes, max_out) ----
    in_val_origin = origin_inflows  # (n_nodes, max_out)
    in_val_dummy = jnp.where(j_out == 0, dummy_inflow[:, None], 0.0)
    in_val_merge = jnp.where(j_out == 0, merge_q_out[:, None], 0.0)
    in_val_diverge = div_outflows_per_link  # (n_nodes, max_out)
    in_val_general = inm_q_out_all

    inflow_per_outlink = jnp.where(nt == 0, in_val_origin,
                         jnp.where(nt == 2, in_val_dummy,
                         jnp.where(nt == 3, in_val_merge,
                         jnp.where(nt == 4, in_val_diverge,
                         jnp.where(nt == 5, in_val_general, 0.0)))))  # (n_nodes, max_out)

    # ---- Scatter to link-indexed arrays ----
    # Each link is inlink of exactly one node and outlink of exactly one node, so there are no write conflicts among valid entries.
    # Mask invalid entries to 0 so .add() on padded index 0 is harmless.
    flat_in_lids = safe_in.ravel()       # (n_nodes * max_in,)
    flat_out_vals = (outflow_per_inlink * in_valid).ravel()  # (n_nodes * max_in,)
    outflows = jnp.zeros(n_links, dtype=config.dtype).at[flat_in_lids].add(flat_out_vals)

    flat_out_lids = safe_out.ravel()     # (n_nodes * max_out,)
    flat_in_vals = (inflow_per_outlink * out_valid).ravel()  # (n_nodes * max_out,)
    inflows = jnp.zeros(n_links, dtype=config.dtype).at[flat_out_lids].add(flat_in_vals)

    # ---- Update demand queue (origin only) ----
    new_dq = jnp.where(ntype == 0, origin_dq, dq)

    # ---- Update absorbed count ----
    abs_inc = jnp.where(ntype == 1, dest_absorbed,
              jnp.where(ntype == 2, dummy_absorbed,
              jnp.where(ntype == 3, merge_absorbed,
              jnp.where(ntype == 4, div_absorbed,
              jnp.where(ntype == 5, general_absorbed, 0.0)))))
    new_abs = state.absorbed_count + abs_inc

    return inflows, outflows, new_dq, new_abs


# ================================================================
# Simulation step and loop
# ================================================================

def simulation_step(carry, t_index, params, link_state, config):
    """One LTM timestep for jax.lax.scan (windowed carry).

    Parameters
    ----------
    carry : ScanCarry
    t_index : jnp scalar int (absolute timestep index)
    params : Params
    link_state : LinkState
    config : NetworkConfig

    Returns
    -------
    (new_carry, StepOutput)
    """
    dt = config.deltat
    W = config.window_size

    # Build fake SimState backed by the sliding window
    fake_state = _make_fake_state(carry, config)

    # Compute demands / supplies using window (W = "current time" in window coords)
    demands = compute_demands(W, fake_state, link_state, params, config)
    supplies = compute_supplies(W, fake_state, link_state, params, config)

    # Node transfers (t_index is absolute -- used for demand_rate lookup)
    inflow_rates, outflow_rates, new_dq, new_abs = compute_node_transfers(
        t_index, demands, supplies, fake_state, params, config)

    # Update sliding window: shift left, append new cumulative column
    new_cum_arr = carry.cum_arrival_w[:, -1] + dt * inflow_rates
    new_cum_dep = carry.cum_departure_w[:, -1] + dt * outflow_rates
    new_arr_w = jnp.concatenate(
        [carry.cum_arrival_w[:, 1:], new_cum_arr[:, None]], axis=1)
    new_dep_w = jnp.concatenate(
        [carry.cum_departure_w[:, 1:], new_cum_dep[:, None]], axis=1)

    n_dests = max(config.n_dests, 1)
    new_carry = ScanCarry(
        cum_arrival_w=new_arr_w,
        cum_departure_w=new_dep_w,
        demand_queue=new_dq,
        absorbed_count=new_abs,
        cum_arrival_full=carry.cum_arrival_full,
        cum_arrival_d=carry.cum_arrival_d,
        cum_departure_d_cur=carry.cum_departure_d_cur,
        orig_out_d=carry.orig_out_d,
        prev_next_link_ids=carry.prev_next_link_ids,
        tt_sum=carry.tt_sum,
    )

    output = StepOutput(
        inflow_rates=inflow_rates,
        outflow_rates=outflow_rates,
        demand_queue=new_dq,
        inflow_d=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
        outflow_d=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
    )
    return new_carry, output


def simulation_step_fwd(carry, t_index, params, link_state, config):
    """One LTM timestep for forward-only jax.lax.scan (full-array carry).

    Uses absolute ``t_index`` into full-history arrays instead of a sliding window.
    Avoids the per-step concatenate/shift of the windowed carry.

    Parameters
    ----------
    carry : FwdCarry
    t_index : jnp scalar int (absolute timestep index)
    params : Params
    link_state : LinkState
    config : NetworkConfig

    Returns
    -------
    (new_carry, StepOutput)
    """
    dt = config.deltat
    n_dests = max(config.n_dests, 1)

    # Build SimState view backed by full-history arrays
    state = _make_state_from_fwd_carry(carry, config)

    # Compute demands / supplies using absolute t_index
    demands = compute_demands(t_index, state, link_state, params, config)
    supplies = compute_supplies(t_index, state, link_state, params, config)

    # Node transfers
    inflow_rates, outflow_rates, new_dq, new_abs = compute_node_transfers(
        t_index, demands, supplies, state, params, config)

    # Update full arrays at t_index + 1
    new_cum_arr = carry.cum_arrival[:, t_index] + dt * inflow_rates
    new_cum_dep = carry.cum_departure[:, t_index] + dt * outflow_rates

    new_carry = FwdCarry(
        cum_arrival=carry.cum_arrival.at[:, t_index + 1].set(new_cum_arr),
        cum_departure=carry.cum_departure.at[:, t_index + 1].set(new_cum_dep),
        demand_queue=new_dq,
        absorbed_count=new_abs,
        cum_arrival_d=carry.cum_arrival_d,
        cum_departure_d_cur=carry.cum_departure_d_cur,
        orig_out_d=carry.orig_out_d,
        prev_next_link_ids=carry.prev_next_link_ids,
        tt_sum=carry.tt_sum,
    )

    output = StepOutput(
        inflow_rates=inflow_rates,
        outflow_rates=outflow_rates,
        demand_queue=new_dq,
        inflow_d=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
        outflow_d=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
    )
    return new_carry, output


@jax.custom_jvp
def _with_tangent_of(value, source):
    """Return ``value`` with the derivative of ``source``.

    ``value`` must be a copy of ``source`` computed elsewhere, equal to it up to floating point rounding.
    The result does not depend on ``source`` in the computation graph, so reverse-mode AD keeps ``value`` instead of ``source``.

    Parameters
    ----------
    value, source : jnp.ndarray
        Arrays of the same shape and inexact dtype.

    Returns
    -------
    jnp.ndarray
    """
    return value


@_with_tangent_of.defjvp
def _with_tangent_of_jvp(primals, tangents):
    """Take the derivative from ``source``.

    The output value is ``value`` itself, not another call of ``_with_tangent_of``: ``jax.lax.scan`` saves a value once for all iterations only if it does not depend on the scan carry.
    Under an outer differentiation ``value`` carries its own outer derivative, which equals that of ``source``.

    Parameters
    ----------
    primals, tangents : tuple
        ``(value, source)`` and their perturbations.

    Returns
    -------
    tuple
        ``value`` and the perturbation of ``source``.
    """
    return primals[0], tangents[1]


def _bridge_tangents(values, sources):
    """Apply ``_with_tangent_of`` to the inexact leaves of two PyTrees of the same structure; other leaves are taken from ``values``."""
    return jax.tree_util.tree_map(
        lambda v, s: _with_tangent_of(v, s) if jnp.issubdtype(v.dtype, jnp.inexact) else v, values, sources)


@jax.custom_jvp
def _without_tangent(x):
    """Return ``x`` as a constant of the innermost differentiation.

    Unlike ``jax.lax.stop_gradient``, an outer differentiation (e.g. the forward mode of a Hessian-vector product) still follows ``x``.

    Parameters
    ----------
    x : jnp.ndarray
        Array of inexact dtype.

    Returns
    -------
    jnp.ndarray
    """
    return x


def _without_tangent_jvp(primals, tangents):
    """Return ``x`` itself, which keeps its outer derivative, with a zero perturbation.

    Parameters
    ----------
    primals, tangents : tuple
        ``(x,)`` and its perturbation.

    Returns
    -------
    tuple
        ``x`` and a symbolic zero.
    """
    return primals[0], jax.custom_derivatives.zero_from_primal(primals[0], symbolic_zeros=True)


_without_tangent.defjvp(_without_tangent_jvp, symbolic_zeros=True)


def _drop_tangents(tree):
    """Apply ``_without_tangent`` to the inexact leaves of a PyTree."""
    return jax.tree_util.tree_map(
        lambda x: _without_tangent(x) if jnp.issubdtype(jnp.result_type(x), jnp.inexact) else x, tree)


class _WriteOnceReader:
    """How a step of ``_scan_with_checkpoint`` reads the write-once fields of the carry.

    ``reader(carry)`` returns the carry from which the step takes its inputs.

    Parameters
    ----------
    final : dict or None
        Final values of the write-once fields by name.
        None: they are not known yet, and the carry is returned as it is.
    with_tangent : bool
        Whether the replaced fields keep the derivative of the carry (``_with_tangent_of``).
    """

    def __init__(self, final=None, with_tangent=False):
        self.final = final
        self.with_tangent = with_tangent

    def __call__(self, carry):
        """Replace the write-once fields of ``carry`` by their final values, if known."""
        if self.final is None:
            return carry
        if not self.with_tangent:
            return carry._replace(**self.final)
        return carry._replace(**{name: _with_tangent_of(value, getattr(carry, name)) for name, value in self.final.items()})


def _scan_with_checkpoint(step_fn, init_carry, tsize, checkpoint_every, write_once=(), read=_WriteOnceReader()):
    """Run a time-loop scan with gradient checkpointing (rematerialization).

    Splits the ``tsize``-step loop into segments of ``checkpoint_every`` steps and runs them twice.
    The first pass is the forward calculation without derivatives (``_without_tangent``) and records the carry at the start of each segment.
    The second pass restarts each segment from its recorded start inside ``jax.checkpoint`` and supplies the derivatives through ``_with_tangent_of``; its values are not used, so it costs no forward calculation.
    Reverse-mode AD then stores only the recorded starts and recomputes the intermediates of one segment at a time during the backward pass.
    Peak residual memory drops from O(tsize) to O(tsize / checkpoint_every + checkpoint_every) per-step residuals, at the cost of roughly one extra forward pass during the backward sweep.

    A write-once field of the carry is an array (e.g. a full history of cumulative counts) of which each entry is written at most once and read only after it is written.
    Its final value can replace its value at any earlier time, so it is stored once instead of once per segment, and the second pass reads it without a working copy.

    Parameters
    ----------
    step_fn : callable
        Scan body ``(carry, t_index, read) -> (new_carry, output)`` where ``t_index`` is the absolute timestep index.
        The step takes its inputs from ``read(carry)`` (``read`` is a ``_WriteOnceReader``), which in the second pass replaces the write-once fields by their final values.
        A step that runs a loop of its own applies ``read`` to the carry of every iteration, or passes it on as ``read`` of a nested ``_scan_with_checkpoint``.
    init_carry : NamedTuple
        Initial scan carry.
    tsize : int
        Total number of timesteps.
    checkpoint_every : int
        Number of timesteps per checkpointed segment.
        Smaller values save more memory but increase recomputation overhead per segment boundary.
        With ``tsize`` or more the loop is one segment and runs without checkpointing.
    write_once : tuple of str, optional
        Names of the write-once fields of the carry.
    read : _WriteOnceReader, optional
        ``read`` of the enclosing loop when this loop is itself a step of ``_scan_with_checkpoint``.

    Returns
    -------
    (final_carry, outputs)
        Identical to ``jax.lax.scan(lambda c, t: step_fn(c, t, read), init_carry, jnp.arange(tsize))``.
    """
    checkpoint_every = int(checkpoint_every)
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be a positive integer")

    def steps(read, carry, t_indices):
        return jax.lax.scan(lambda c, t: step_fn(c, t, read), carry, t_indices)

    if checkpoint_every >= tsize:
        return steps(read, init_carry, jnp.arange(tsize))
    n_seg = tsize // checkpoint_every
    n_main = n_seg * checkpoint_every
    t_starts = jnp.arange(n_seg) * checkpoint_every

    # The first pass takes its inputs, including the arrays that step_fn closes over, without their derivatives: differentiating it would save its intermediates.
    first_pass, closed_over = jax.closure_convert(
        functools.partial(steps, _WriteOnceReader(read.final)), init_carry, jnp.arange(checkpoint_every))
    closed_over = _drop_tangents(closed_over)

    def record(carry, t_start):
        new_carry, output = first_pass(carry, t_start + jnp.arange(checkpoint_every), *closed_over)
        return new_carry, (output, carry._replace(**dict.fromkeys(write_once)))

    carry, (outputs, starts) = jax.lax.scan(record, _drop_tangents(init_carry), t_starts)
    # Final values of the write-once fields: an enclosing second pass supplies them, otherwise they are those of this first pass.
    final = read.final if read.final is not None else {name: getattr(carry, name) for name in write_once}

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def replay_segment(carry, t_start):
        return steps(_WriteOnceReader(final, with_tangent=True), carry, t_start + jnp.arange(checkpoint_every))

    def replay(carry, x):
        start, t_start = x
        return replay_segment(_bridge_tangents(start._replace(**final), carry), t_start)

    carry, outputs = _bridge_tangents((carry, outputs), jax.lax.scan(replay, init_carry, (starts, t_starts)))
    # (n_seg, checkpoint_every, ...) -> (n_seg * checkpoint_every, ...)
    outputs = jax.tree_util.tree_map(
        lambda x: x.reshape((n_main,) + x.shape[2:]), outputs)

    if n_main < tsize:
        # Remainder steps (not checkpointed; at most checkpoint_every - 1)
        carry, out_rem = steps(read, carry, jnp.arange(n_main, tsize))
        outputs = jax.tree_util.tree_map(
            lambda a, b: jnp.concatenate([a, b], axis=0), outputs, out_rem)

    return carry, outputs


def _reconstruct_state(final_carry, outputs, config):
    """Reconstruct full SimState from scan outputs via cumulative sum."""
    dt = config.deltat
    n_dests = max(config.n_dests, 1)

    # outputs arrays have shape (tsize, ...) from scan stacking
    cum_arrival = jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype)
    cum_arrival = cum_arrival.at[:, 1:].set(
        jnp.cumsum(outputs.inflow_rates, axis=0).T * dt)

    cum_departure = jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype)
    cum_departure = cum_departure.at[:, 1:].set(
        jnp.cumsum(outputs.outflow_rates, axis=0).T * dt)

    demand_queue_history = outputs.demand_queue.T  # (tsize, n_nodes) -> (n_nodes, tsize)

    cum_arrival_d = jnp.zeros((config.n_links, n_dests, config.tsize + 1), dtype=config.dtype)
    cum_arrival_d = cum_arrival_d.at[:, :, 1:].set(
        jnp.cumsum(outputs.inflow_d, axis=0).transpose(1, 2, 0) * dt)

    cum_departure_d = jnp.zeros((config.n_links, n_dests, config.tsize + 1), dtype=config.dtype)
    cum_departure_d = cum_departure_d.at[:, :, 1:].set(
        jnp.cumsum(outputs.outflow_d, axis=0).transpose(1, 2, 0) * dt)

    return SimState(
        cum_arrival=cum_arrival,
        cum_departure=cum_departure,
        demand_queue=final_carry.demand_queue,
        absorbed_count=final_carry.absorbed_count,
        demand_queue_history=demand_queue_history,
        cum_arrival_d=cum_arrival_d,
        cum_departure_d=cum_departure_d,
        prev_next_link_ids=final_carry.prev_next_link_ids,
    )


def _build_state_fwd(final_carry, outputs, config):
    """Build SimState from forward-only scan results.

    Uses cum_arrival / cum_departure directly from the carry (already full-history) instead of re-integrating flow rates.
    Per-destination cumulative arrays are still reconstructed from outputs.
    """
    n_dests = max(config.n_dests, 1)
    dt = config.deltat

    demand_queue_history = outputs.demand_queue.T  # (tsize, n_nodes) -> (n_nodes, tsize)

    cum_arrival_d = jnp.zeros((config.n_links, n_dests, config.tsize + 1), dtype=config.dtype)
    cum_arrival_d = cum_arrival_d.at[:, :, 1:].set(
        jnp.cumsum(outputs.inflow_d, axis=0).transpose(1, 2, 0) * dt)

    cum_departure_d = jnp.zeros((config.n_links, n_dests, config.tsize + 1), dtype=config.dtype)
    cum_departure_d = cum_departure_d.at[:, :, 1:].set(
        jnp.cumsum(outputs.outflow_d, axis=0).transpose(1, 2, 0) * dt)

    return SimState(
        cum_arrival=final_carry.cum_arrival,
        cum_departure=final_carry.cum_departure,
        demand_queue=final_carry.demand_queue,
        absorbed_count=final_carry.absorbed_count,
        demand_queue_history=demand_queue_history,
        cum_arrival_d=cum_arrival_d,
        cum_departure_d=cum_departure_d,
        prev_next_link_ids=final_carry.prev_next_link_ids,
    )


def simulate(params, config, differentiable=True, checkpoint_every=None):
    """Run full LTM simulation.

    Parameters
    ----------
    params : Params
    config : NetworkConfig
    differentiable : bool, optional
        If True (default), use windowed carry suitable for jax.grad.
        If False, use full-array carry for faster forward-only evaluation (not compatible with reverse-mode AD).
    checkpoint_every : int or None, optional
        If None (default), no gradient checkpointing (current behavior).
        If a positive integer, split the time loop into segments of this many steps and apply jax.checkpoint to each, reducing peak GPU memory of reverse-mode AD at the cost of extra recomputation in the backward pass.
        Smaller values save more memory.
        Only effective when ``differentiable=True``.

    Returns
    -------
    SimState
        Final simulation state.
    """
    link_state = compute_link_state(params, config)
    n_dests = max(config.n_dests, 1)

    if differentiable:
        W = config.window_size
        init_carry = ScanCarry(
            cum_arrival_w=jnp.zeros((config.n_links, W + 1), dtype=config.dtype),
            cum_departure_w=jnp.zeros((config.n_links, W + 1), dtype=config.dtype),
            demand_queue=jnp.zeros(config.n_nodes, dtype=config.dtype),
            absorbed_count=jnp.zeros(config.n_nodes, dtype=config.dtype),
            # Per-destination arrays are unused in the aggregate LTM: size-1 placeholders
            cum_arrival_full=jnp.zeros((config.n_links, 1), dtype=config.dtype),
            cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
            cum_departure_d_cur=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
            orig_out_d=jnp.zeros((0, n_dests), dtype=config.dtype),
            prev_next_link_ids=jnp.full((n_dests, config.n_nodes), -1, dtype=jnp.int32),
            tt_sum=jnp.zeros(config.n_links, dtype=config.dtype),
        )
        step_fn = functools.partial(simulation_step,
                                    params=params, link_state=link_state, config=config)
        if checkpoint_every is None:
            final_carry, outputs = jax.lax.scan(
                step_fn, init_carry, jnp.arange(config.tsize))
        else:
            final_carry, outputs = _scan_with_checkpoint(
                lambda c, t, read: step_fn(read(c), t), init_carry, config.tsize, checkpoint_every)
        return _reconstruct_state(final_carry, outputs, config)
    else:
        init_carry = FwdCarry(
            cum_arrival=jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype),
            cum_departure=jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype),
            demand_queue=jnp.zeros(config.n_nodes, dtype=config.dtype),
            absorbed_count=jnp.zeros(config.n_nodes, dtype=config.dtype),
            cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
            cum_departure_d_cur=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
            orig_out_d=jnp.zeros((0, n_dests), dtype=config.dtype),
            prev_next_link_ids=jnp.full((n_dests, config.n_nodes), -1, dtype=jnp.int32),
            tt_sum=jnp.zeros(config.n_links, dtype=config.dtype),
        )
        step_fn = functools.partial(simulation_step_fwd,
                                    params=params, link_state=link_state, config=config)
        final_carry, outputs = jax.lax.scan(step_fn, init_carry, jnp.arange(config.tsize))
        return _build_state_fwd(final_carry, outputs, config)


# ================================================================
# Objective functions (differentiable)
# ================================================================

def total_travel_time(state, config):
    """Total travel time (s).
    Differentiable.

    TTT = sum of (N_U(t) - N_D(t)) * dt over all links and timesteps
        + sum of demand_queue * dt over all origins and timesteps.

    Parameters
    ----------
    state : SimState
    config : NetworkConfig

    Returns
    -------
    jnp scalar
    """
    dt = config.deltat
    # n_on_link = N_U - N_D >= 0 by model invariant (departures cannot exceed arrivals).
    # Tiny negatives (~ -1e-5) are float32 artifacts.
    # Omitting jnp.maximum avoids the 0.5-gradient artifact at exact-zero timesteps, which otherwise leaks phantom gradients to unrelated params.
    n_on_link = state.cum_arrival[:, :config.tsize] - state.cum_departure[:, :config.tsize]
    link_ttt = jnp.sum(n_on_link) * dt
    # demand_queue_history is already clamped >= 0 at each simulation step.
    queue_ttt = jnp.sum(state.demand_queue_history) * dt
    return link_ttt + queue_ttt


def trip_completed(state, config):
    """Total completed trips (veh).
    Differentiable.

    Parameters
    ----------
    state : SimState
    config : NetworkConfig

    Returns
    -------
    jnp scalar
    """
    return jnp.sum(state.absorbed_count)


def average_travel_time(state, config):
    """Average travel time per completed trip (s).
    Differentiable.

    Parameters
    ----------
    state : SimState
    config : NetworkConfig

    Returns
    -------
    jnp scalar
    """
    ttt = total_travel_time(state, config)
    completed = jnp.maximum(trip_completed(state, config), 1e-10)
    return ttt / completed


# ================================================================
# Newell state query (post-simulation, differentiable)
# ================================================================

def compute_N(t_seconds, x, link_id, state, params, config):
    """Cumulative count N(t, x) for a link using Newell's formula.
    Differentiable.

    Parameters
    ----------
    t_seconds : float or jnp scalar
    x : float or jnp scalar
        Position from upstream (m).
    link_id : int
    state : SimState
    params : Params
    config : NetworkConfig

    Returns
    -------
    jnp scalar
    """
    dt = config.deltat
    u = params.u[link_id]
    ls = compute_link_state(params, config)
    w = ls.w[link_id]
    d = config.link_lengths[link_id]
    kappa = params.kappa[link_id]

    idx_free = (t_seconds - x / u) / dt
    N_free = interp_1d(state.cum_arrival[link_id], idx_free)

    idx_cong = (t_seconds - (d - x) / w) / dt
    N_cong = interp_1d(state.cum_departure[link_id], idx_cong) + kappa * (d - x)

    # At a tie the derivative follows the free-flow branch (see "Derivatives at ties").
    return _tie_min(N_free, N_cong)


def _invert_search_row(row):
    """Search row of a cumulative curve for ``_invert_lookup``.

    Raises the last point of each plateau by a rounding tolerance, so that a count exceeding the plateau value only by float32 rounding is still found at the plateau onset.
    Scans the whole row, but depends only on the curve: callers that look up the same curve repeatedly compute it once.

    Parameters
    ----------
    row : jnp.ndarray, (m,)
        Cumulative counts, possibly with small rounding-induced decreases.

    Returns
    -------
    jnp.ndarray, (m,)
        Non-decreasing row used only for segment selection (no gradient).
    """
    row = jax.lax.stop_gradient(row)
    eps = jnp.finfo(row.dtype).eps
    row_mono = jax.lax.cummax(row)
    plateau_tol = jnp.maximum(jnp.asarray(_FLAT_TOL, dtype=row.dtype), 8.0 * eps * jnp.abs(row_mono[:-1]))
    next_flat = (row_mono[1:] - row_mono[:-1]) <= plateau_tol
    is_plateau = jnp.concatenate([jnp.array([False]), next_flat[1:], jnp.array([True])]) & (row_mono > row_mono[0])
    ulp_tol = jnp.maximum(64.0, 0.25 * float(row.shape[0])) * eps * jnp.abs(row_mono)
    return jax.lax.cummax(jnp.where(is_plateau, row_mono + ulp_tol, row_mono))


def _invert_lookup(row, row_search, values):
    """Inverse lookup of counts on a cumulative curve whose search row is given.
    Differentiable.

    Selects the earliest segment reaching each count (``side="left"``), so unused or emptied links map to the plateau onset and ``_tie_max`` yields the free-flow exit time.
    Derivatives are zero on flat segments and for out-of-range counts, and pass straight through the clip on rising segments.

    Parameters
    ----------
    row : jnp.ndarray, (m,)
        Cumulative counts.
    row_search : jnp.ndarray, (m,)
        ``_invert_search_row(row)``.
    values : jnp.ndarray, any shape
        Target cumulative counts.

    Returns
    -------
    jnp.ndarray, same shape as values
        Fractional indices.
    """
    n = row.shape[0]
    eps = jnp.finfo(row.dtype).eps
    idx = jnp.clip(jnp.searchsorted(row_search, values, side="left"), 1, n - 1)
    lo = idx - 1
    a_lo = row[lo]
    a_hi = row[idx]
    diff = a_hi - a_lo
    tol = jnp.maximum(jnp.asarray(_FLAT_TOL, dtype=row.dtype), 64.0 * eps * (jnp.abs(a_hi) + 1.0))
    is_flat = diff <= tol
    above_end = values > row_search[-1]
    out_of_range = (values <= row[0]) | above_end
    safe_diff = jnp.where(is_flat, 1.0, diff)
    raw = jnp.where(above_end, 1.0, jnp.where(is_flat, 0.0, (values - a_lo) / safe_diff))
    clamped = jnp.clip(raw, 0.0, 1.0)
    frac = jnp.where(is_flat | out_of_range, clamped, raw + jax.lax.stop_gradient(clamped - raw))
    res = lo.astype(row.dtype) + frac
    return jnp.where(
        is_flat | out_of_range,
        jnp.clip(res, 0.0, float(n - 1)),
        res + jax.lax.stop_gradient(jnp.clip(res, 0.0, float(n - 1)) - res),
    )


def invert_interp_1d(array_1d, value):
    """Find the earliest fractional index where a monotonically non-decreasing array reaches *value*.

    This is the inverse of ``interp_1d``: given a target value, find the fractional index *t* such that ``interp_1d(array_1d, t) ~ value``.
    Uses ``searchsorted`` for segment selection and explicit linear interpolation for the differentiable part.

    Parameters
    ----------
    array_1d : jnp.ndarray, (m,)
        Monotonically non-decreasing 1-D array (e.g. cumulative departures).
    value : float or jnp scalar
        Target cumulative count.

    Returns
    -------
    jnp scalar
        Fractional index (multiply by ``dt`` to obtain time in seconds).
    """
    return _invert_lookup(array_1d, _invert_search_row(array_1d), value)


def link_exit_time(link_id, t_enter, state, params, config, dep_search=None):
    """Compute the time a virtual vehicle exits a link.
    Differentiable.

    Uses Newell's formula: t_exit = max(t_enter + d/u, invert(cum_departure, N)) where N = cum_arrival(t_enter).

    Parameters
    ----------
    link_id : int
        Link index.
    t_enter : float or jnp scalar
        Time entering the link's upstream end (s).
    state : SimState
    params : Params
    config : NetworkConfig
    dep_search : jnp.ndarray, (n_links, m), optional
        ``_invert_search_row`` of every row of ``state.cum_departure``, for callers that evaluate many entry times.
        None (default) computes the row of this link here.

    Returns
    -------
    jnp scalar
        Exit time from the link's downstream end (s).
    """
    dt = config.deltat
    d = config.link_lengths[link_id]
    u = params.u[link_id]

    # Cumulative count at upstream at t_enter
    N = interp_1d(state.cum_arrival[link_id], t_enter / dt)

    # Free-flow constraint
    t_freeflow = t_enter + d / u

    # Queuing constraint
    row = state.cum_departure[link_id]
    row_search = _invert_search_row(row) if dep_search is None else dep_search[link_id]
    t_queue = _invert_lookup(row, row_search, N) * dt

    # At a tie the derivative follows the free-flow branch (see "Derivatives at ties").
    return _tie_max(t_freeflow, t_queue)


def travel_time(path_link_ids, t_depart, state, params, config):
    """Compute travel time of a virtual vehicle along a fixed path.
    Differentiable.

    Chains ``link_exit_time`` over an ordered sequence of links.
    The path must be specified explicitly (no shortest-path search).

    Parameters
    ----------
    path_link_ids : list[int] or tuple[int]
        Ordered link indices forming the path from origin to destination.
    t_depart : float or jnp scalar
        Departure time (s).
    state : SimState
    params : Params
    config : NetworkConfig

    Returns
    -------
    jnp scalar
        Travel time (s).
    """
    t_current = jnp.asarray(t_depart, dtype=config.dtype)
    for lid in path_link_ids:
        t_current = link_exit_time(lid, t_current, state, params, config)
    return t_current - t_depart


# ================================================================
# Autodiff-compatible travel time (soft route choice)
# ================================================================

def invert_interp_batch(arrays_2d, values):
    """Find fractional indices where rows of a 2D array reach target values.

    Batch version of ``invert_interp_1d``: for each row *i*, find the fractional index *t_i* such that ``arrays_2d[i, t_i] ~ values[i]``.

    Parameters
    ----------
    arrays_2d : jnp.ndarray, (K, m)
        Each row is monotonically non-decreasing (e.g. cumulative departures).
    values : jnp.ndarray, (K,)
        Target cumulative counts per row.

    Returns
    -------
    jnp.ndarray, (K,)
        Fractional indices (multiply by ``dt`` to obtain time in seconds).
    """
    return jax.vmap(invert_interp_1d)(arrays_2d, values)


def link_exit_time_batch(link_ids, t_enters, state, params, config, dep_search=None):
    """Compute exit times for multiple links simultaneously.
    Differentiable.

    Batch version of ``link_exit_time`` using vectorized operations.

    Parameters
    ----------
    link_ids : jnp.ndarray, (K,) int32
        Link indices.
    t_enters : jnp.ndarray, (K,) float
        Entry times per link (s).
    state : SimState
    params : Params
    config : NetworkConfig
    dep_search : jnp.ndarray, (n_links, m), optional
        See ``link_exit_time``.

    Returns
    -------
    jnp.ndarray, (K,) float
        Exit times (s).
    """
    dt = config.deltat
    d = config.link_lengths[link_ids]
    u = params.u[link_ids]

    # Cumulative count at upstream at t_enter
    N = interp_batch(state.cum_arrival[link_ids], t_enters / dt)

    # Free-flow constraint
    t_freeflow = t_enters + d / u

    # Queuing constraint
    rows = state.cum_departure[link_ids]
    rows_search = jax.vmap(_invert_search_row)(rows) if dep_search is None else dep_search[link_ids]
    t_queue = jax.vmap(_invert_lookup)(rows, rows_search, N) * dt

    # At a tie the derivative follows the free-flow branch (see "Derivatives at ties").
    return _tie_max(t_freeflow, t_queue)


def compute_link_cost_from_state(t_depart, state, params, config, dest_node=None):
    """Compute generalized link costs from post-simulation state.
    Differentiable.

    Recomputes a ``LinkState`` and instantaneous travel times at ``t_depart``, then adds the toll component.

    Parameters
    ----------
    t_depart : float or jnp scalar
        Departure time (s).
    state : SimState
    params : Params
    config : NetworkConfig
    dest_node : int, optional
        Destination node ID whose toll is used.
        Required when ``params.toll`` is destination-specific.

    Returns
    -------
    link_cost : jnp.ndarray, (n_links,)
        Generalized link cost (travel time + toll, in seconds).
    link_tt : jnp.ndarray, (n_links,)
        Instantaneous link travel time (s) without toll.
    """
    link_state = compute_link_state(params, config)
    t_index = jnp.clip(
        jnp.floor(t_depart / config.deltat).astype(jnp.int32),
        0, config.tsize - 1)
    link_tt = compute_instantaneous_tt(
        t_index, state, link_state, params, config, method=config.tt_method)
    toll_step = jnp.minimum(
        t_index // config.toll_step_size, config.n_toll_steps - 1)
    if params.toll.ndim == 3:
        current_toll = params.toll[jnp.argmax(config.dest_node_ids == dest_node), :, toll_step]
    else:
        current_toll = params.toll[:, toll_step]
    return link_tt + current_toll, link_tt


def travel_time_soft(origin_node, dest_node, t_depart, state, params, config,
                     logit_scale=None, temperature=None, max_hops=None):
    """Expected travel time with soft route choice.
    Fully differentiable.

    Propagates a probability distribution over nodes through the network using logit softmax routing probabilities and Newell-based congestion-aware link exit times.
    The gradient captures both congestion effects and route-switching effects.

    Parameters
    ----------
    origin_node : int
        Origin node ID.
    dest_node : int
        Destination node ID.
    t_depart : float or jnp scalar
        Departure time (s).
    state : SimState
        Post-simulation state (from ``simulate``, ``simulate_duo``, etc.).
    params : Params
    config : NetworkConfig
    logit_scale : float or None, optional
        Logit scale parameter (1/s).
        Higher values approach deterministic shortest-path routing.
        This is a behavioral parameter of the route choice model and should be set to reflect realistic driver perception; it is not an optimization hyperparameter to be annealed.
        Defaults to ``1 / config.logit_temperature``.
    temperature : float or None, optional
        Deprecated backward-compatibility parameter specifying ``1 / logit_scale`` (s).
        When given, it takes precedence over ``logit_scale`` with a warning.
    max_hops : int or None, optional
        Maximum propagation hops.
        Defaults to ``config.n_nodes``.

    Returns
    -------
    jnp scalar
        Expected travel time (s).
    """
    tau = _resolve_logit_temperature_jax(config, logit_scale, temperature)
    n_hops = max_hops if max_hops is not None else config.n_nodes
    n_nodes = config.n_nodes
    max_out = config.max_out

    # --- 1. Link costs at departure time ---
    link_cost, _ = compute_link_cost_from_state(t_depart, state, params, config, dest_node)

    # --- 2. Bellman-Ford shortest distances to dest_node ---
    dists, _ = bellman_ford_reverse(link_cost, dest_node, config)

    # --- 3. Logit routing probabilities at all nodes ---
    safe_outlinks = jnp.maximum(config.node_outlinks, 0)   # (n_nodes, max_out)
    outlink_valid = config.node_outlinks >= 0               # (n_nodes, max_out)
    outlink_end = config.link_end_node[safe_outlinks]       # (n_nodes, max_out)
    safe_end = jnp.maximum(outlink_end, 0)

    dist_from_end = dists[safe_end]                         # (n_nodes, max_out)
    cost_via = link_cost[safe_outlinks] + dist_from_end     # (n_nodes, max_out)

    INF = 1e15
    has_out = config.node_n_outlinks > 0                    # (n_nodes,)
    logits = jnp.where(outlink_valid, -cost_via / tau, -INF)
    logits = jnp.where(has_out[:, None], logits, 0.0)
    route_probs = jax.nn.softmax(logits, axis=-1)           # (n_nodes, max_out)

    # --- 4. Node probability propagation ---
    prob_init = jnp.zeros(n_nodes, dtype=config.dtype).at[origin_node].set(1.0)
    tw_init = jnp.zeros(n_nodes, dtype=config.dtype).at[origin_node].set(
        jnp.asarray(t_depart, dtype=config.dtype))

    # Precompute downstream node ids for scatter-add
    flat_end = safe_end.reshape(-1)                         # (n_nodes * max_out,)
    flat_valid = outlink_valid.reshape(-1)                  # (n_nodes * max_out,)
    flat_lids = safe_outlinks.reshape(-1)                   # (n_nodes * max_out,)

    # Computed once here because it scans all timesteps and does not depend on the hop
    dep_search = jax.vmap(_invert_search_row)(state.cum_departure)

    def hop_fn(_, carry):
        prob, t_weighted, acc_prob, acc_time = carry

        # Expected arrival time at each node.
        # Use safe divisor: replace near-zero prob with 1.0 to avoid 1/eps gradient explosion in the backward pass.
        safe_prob = jnp.where(prob > 1e-8, prob, 1.0)
        t_arr = t_weighted / safe_prob                      # (n_nodes,)

        # Batch link_exit_time for all (node, outlink) pairs
        flat_t_enter = jnp.repeat(t_arr, max_out)          # (n_nodes * max_out,)
        flat_exit = link_exit_time_batch(
            flat_lids, flat_t_enter, state, params, config, dep_search=dep_search)
        exit_times = flat_exit.reshape(n_nodes, max_out)    # (n_nodes, max_out)

        # Stop gradient on exit_times for near-zero-probability nodes to prevent NaN from large invert_interp gradients on flat cumulative curves at irrelevant (node, time) pairs.
        active = (prob > 1e-8)[:, None]                     # (n_nodes, 1)
        exit_times = jnp.where(
            active, exit_times, jax.lax.stop_gradient(exit_times))

        # Transfer probability and weighted time along each outlink
        transfer_p = prob[:, None] * route_probs            # (n_nodes, max_out)
        transfer_p = jnp.where(outlink_valid, transfer_p, 0.0)
        transfer_t = transfer_p * exit_times                # (n_nodes, max_out)

        # Scatter-add to downstream nodes
        flat_tp = transfer_p.reshape(-1)
        flat_tt = transfer_t.reshape(-1)

        new_prob = jnp.zeros(n_nodes, dtype=config.dtype).at[flat_end].add(
            jnp.where(flat_valid, flat_tp, 0.0))
        new_tw = jnp.zeros(n_nodes, dtype=config.dtype).at[flat_end].add(
            jnp.where(flat_valid, flat_tt, 0.0))

        # Absorb at destination
        dest_p = new_prob[dest_node]
        dest_t = new_tw[dest_node]
        acc_prob = acc_prob + dest_p
        acc_time = acc_time + dest_t
        new_prob = new_prob.at[dest_node].set(0.0)
        new_tw = new_tw.at[dest_node].set(0.0)

        return (new_prob, new_tw, acc_prob, acc_time)

    init = (prob_init, tw_init,
            jnp.zeros((), dtype=config.dtype), jnp.zeros((), dtype=config.dtype))
    _, _, final_acc_prob, final_acc_time = jax.lax.fori_loop(
        0, n_hops, hop_fn, init)

    return final_acc_time / jnp.maximum(final_acc_prob, 1e-30) - t_depart


def logsum_travel_time(origin_node, dest_node, t_depart, state, params, config,
                       logit_scale=None, temperature=None):
    """Expected minimum travel time via the logsum Bellman equation.
    Differentiable.

    Uses the logsum (log-sum-exp) formula from random utility theory::

        V(dest) = 0
        V(n) = -tau * log( sum_o exp(-(c_o + V(end_o)) / tau) )

    where ``c_o`` is the generalized cost of outlink *o* and ``tau = 1 / logit_scale``.
    This is equivalent to "soft Bellman-Ford" and gives the expected perceived cost under the logit route choice model.

    Parameters
    ----------
    origin_node : int
        Origin node ID.
    dest_node : int
        Destination node ID.
    t_depart : float or jnp scalar
        Departure time (s), used to evaluate instantaneous link costs.
    state : SimState
    params : Params
    config : NetworkConfig
    logit_scale : float or None, optional
        Logit scale parameter (1/s).
        This is a behavioral parameter of the route choice model and should be set to reflect realistic driver perception; it is not an optimization hyperparameter to be annealed.
        Defaults to ``1 / config.logit_temperature``.
    temperature : float or None, optional
        Deprecated backward-compatibility parameter specifying ``1 / logit_scale`` (s).
        When given, it takes precedence over ``logit_scale`` with a warning.

    Returns
    -------
    jnp scalar
        Expected perceived travel time (s).
    """
    tau = _resolve_logit_temperature_jax(config, logit_scale, temperature)
    n_nodes = config.n_nodes
    INF = 1e15

    link_cost, _ = compute_link_cost_from_state(t_depart, state, params, config, dest_node)

    safe_outlinks = jnp.maximum(config.node_outlinks, 0)   # (n_nodes, max_out)
    outlink_valid = config.node_outlinks >= 0
    outlink_end = config.link_end_node[safe_outlinks]
    safe_end = jnp.maximum(outlink_end, 0)
    has_out = config.node_n_outlinks > 0                    # (n_nodes,)

    V = jnp.full(n_nodes, INF, dtype=config.dtype).at[dest_node].set(0.0)

    def relax(V, _):
        cost_via = link_cost[safe_outlinks] + V[safe_end]   # (n_nodes, max_out)
        logits = jnp.where(outlink_valid, -cost_via / tau, -INF)
        logits = jnp.where(has_out[:, None], logits, -INF)
        # V_new(n) = -tau * logsumexp(-cost_via / tau)
        V_new = -tau * jax.nn.logsumexp(logits, axis=-1)    # (n_nodes,)
        V_new = jnp.where(has_out, V_new, INF)
        V_new = V_new.at[dest_node].set(0.0)
        return jnp.minimum(V, V_new), None

    max_iter = int(n_nodes**0.5) + 2
    V_final, _ = jax.lax.scan(relax, V, None, length=max_iter)
    return V_final[origin_node]


def travel_time_auto(origin_node, dest_node, t_depart, state, params, config):
    """Travel time along the auto-derived shortest path.
    Partially differentiable.

    Extracts the shortest path from a Bellman-Ford tree computed on instantaneous link costs at ``t_depart``, then chains ``link_exit_time`` along that path for a congestion-aware travel time.

    The path selection itself is **not** differentiable (discrete argmin), so the gradient only captures congestion effects along the fixed route, not route-switching effects.
    For full differentiability use ``travel_time_soft``.

    Parameters
    ----------
    origin_node : int
        Origin node ID.
    dest_node : int
        Destination node ID.
    t_depart : float or jnp scalar
        Departure time (s).
    state : SimState
    params : Params
    config : NetworkConfig

    Returns
    -------
    jnp scalar
        Travel time (s).
    """
    link_cost, _ = compute_link_cost_from_state(t_depart, state, params, config, dest_node)
    _, next_link_ids = bellman_ford_reverse(link_cost, dest_node, config)
    # Stop gradient on the discrete route choice
    next_link_ids = jax.lax.stop_gradient(next_link_ids)

    max_path = config.n_nodes

    # Extract path via fori_loop (JIT compatible)
    def extract_step(i, carry):
        path, current_node, done = carry
        lid = next_link_ids[current_node]
        safe_lid = jnp.maximum(lid, 0)
        next_nd = config.link_end_node[safe_lid]
        valid = (~done) & (lid >= 0)
        path = jnp.where(valid, path.at[i].set(lid), path)
        current_node = jnp.where(valid, next_nd, current_node)
        done = done | (~valid) | (next_nd == dest_node)
        return (path, current_node, done)

    path_init = jnp.full(max_path, -1, dtype=jnp.int32)
    path, _, _ = jax.lax.fori_loop(
        0, max_path, extract_step,
        (path_init, jnp.int32(origin_node), jnp.bool_(False)))

    # Chain link_exit_time over valid path entries
    dep_search = jax.vmap(_invert_search_row)(state.cum_departure)

    def chain_step(i, t_current):
        lid = path[i]
        safe_lid = jnp.maximum(lid, 0)
        t_next = link_exit_time(safe_lid, t_current, state, params, config, dep_search=dep_search)
        return jnp.where(lid >= 0, t_next, t_current)

    t_final = jax.lax.fori_loop(0, max_path, chain_step, jnp.asarray(t_depart, dtype=config.dtype))
    return t_final - t_depart


# ================================================================
# Multi-commodity (per-destination) FIFO step shared by DUO / AoN
# ================================================================

_FLAT_TOL = 1e-6  # veh; segments of the cumulative curve narrower than this are treated as flat


def _fifo_search(curves, values, t_max, right=True):
    """Count matching ranks on the written prefix of each cumulative curve.

    Parameters
    ----------
    curves : jnp.ndarray, (n, tsize + 1)
        Cumulative counts through t_max, possibly with small rounding-induced decreases.
    values : jnp.ndarray, (n,)
        One rank per curve.
    t_max : int or jnp scalar
        Last written column, inclusive.
    right : bool
        Insert after equal counts if true, before them otherwise.

    Returns
    -------
    jnp.ndarray, (n,)
        Number of entries before each insertion.
    """
    # Binary search can skip valid entries when a float32 plateau decreases by one ulp.
    # Mask the comparison directly to avoid building a copy of the history padded with infinity.
    compare = jnp.less_equal if right else jnp.less
    written = jnp.arange(curves.shape[1]) <= t_max
    return jnp.sum(compare(curves, values[:, None]) & written, axis=1)


def _fifo_lookup_batch(cum_agg, cum_d, values, t_max):
    """Per-destination cumulative counts at a given rank of each aggregate cumulative curve.

    JAX counterpart of ``unsim._fifo_lookup``, vectorized over rows.
    Inverts the piecewise linear curve cum_agg[i] to find tau <= t_max with cum_agg[i](tau) = values[i] and returns cum_d[i, :, tau].
    Entries of ``cum_agg`` beyond ``t_max`` are not yet written and are ignored in the search.
    The derivative summed over destinations equals the derivative of the rank, also where the rank hits a grid value, reaches the end of the written range or lies on a flat segment.

    Parameters
    ----------
    cum_agg : jnp.ndarray, (n, T+1)
        Aggregate cumulative curves, non-decreasing up to t_max.
    cum_d : jnp.ndarray, (T+1, n, k)
        Per-destination cumulative curves whose sum over k equals cum_agg.
        Time-major layout: the scan carry holding this array is then updated and scatter-added in place by XLA, in the forward and the backward pass.
        With the time axis last, XLA assigns a non-default layout to the carry and the backward pass copies and transposes the whole array at every timestep.
    values : jnp.ndarray, (n,)
        Rank N on each aggregate curve.
    t_max : jnp scalar int
        Largest timestep index allowed for tau.

    Returns
    -------
    jnp.ndarray, (n, k)
    """
    n = cum_agg.shape[0]
    j = _fifo_search(cum_agg, values, t_max) - 1
    j = jnp.clip(j, 0, jnp.maximum(t_max - 1, 0))
    rows = jnp.arange(n)
    lo = cum_agg[rows, j]
    hi = cum_agg[rows, j + 1]
    # Segments narrower than FLAT_TOL vehicles are treated as flat: the interpolation error is below FLAT_TOL, and 1/(hi - lo) in the backward pass stays finite in float32 (denormal-sized segments arise from underflowing logit probabilities).
    valid = (hi - lo) > _FLAT_TOL
    frac_raw = jnp.where(valid, (values - lo) / jnp.where(valid, hi - lo, 1.0), 0.0)[:, None]
    frac = jnp.clip(frac_raw, 0.0, 1.0)
    # Exact endpoints and a + frac*(b-a) form, exact where a == b (see unsim._fifo_lookup).
    # Columns j and j+1 are fetched by one gather: the VJP of each gather from the full-history array materializes an array of that size per scan step.
    both = cum_d[jnp.stack([j, j + 1], axis=-1), rows[:, None], :]  # (n, 2, k)
    lo_d = both[:, 0, :]
    hi_d = both[:, 1, :]
    out = jnp.where(frac >= 1.0, hi_d, lo_d + frac * (hi_d - lo_d))
    # The value is out; the derivative is that of lin (see "Derivatives at ties").
    # lin interpolates on segment j with the unclipped fraction.
    # On a flat segment it adds the change of the rank, split by the composition of the segment p-1..p through which the curve reached the plateau (the last vehicles in FIFO order).
    # The derivative of lin summed over destinations is the derivative of the rank, whereas the clip of out halves it at a grid value and the endpoint and flat branches take it from hi_d or lo_d alone.
    p = jnp.maximum(_fifo_search(cum_agg, lo - _FLAT_TOL, t_max, right=False), 1)
    last = jax.lax.stop_gradient(cum_d[jnp.stack([p - 1, p], axis=-1), rows[:, None], :])  # (n, 2, k)
    rise = last[:, 1, :] - last[:, 0, :]
    total = jnp.sum(rise, axis=1, keepdims=True)
    share = jnp.where(total > _FLAT_TOL, rise / jnp.where(total > _FLAT_TOL, total, 1.0), 1.0 / rise.shape[1])
    lin = lo_d + frac_raw * (hi_d - lo_d) + jnp.where(valid[:, None], 0.0, (values - lo)[:, None] * share)
    return jax.lax.stop_gradient(out) + (lin - jax.lax.stop_gradient(lin))


def _cohort_segments_batch(cum_agg, cum_d, r0, r0_d, demands, dt, t_max, n_seg):
    """FIFO segments of the sending cohorts and their per-destination vehicle counts.

    JAX counterpart of ``unsim._cohort_segments``, vectorized over rows (without the routing).
    The cohort of row i is the vehicles of ranks r0[i] to r0[i] + demands[i]*dt on cum_agg[i].
    It is split at the grid values of cum_agg[i]: each of the first ``n_seg - 1`` segments is the part of one arrival timestep, and the last segment holds the rest of the cohort.
    With ``n_seg = 1`` the whole cohort is one segment.
    A segment that ends exactly at the end of the cohort has the derivative of the demand, and the per-destination counts at the end of the cohort take the derivative of the interpolation on the arrival segment in which the cohort ends when every demand is slightly smaller (see "Derivatives at ties").

    Parameters
    ----------
    cum_agg : jnp.ndarray, (n, T+1)
        Aggregate cumulative curves, non-decreasing up to t_max.
    cum_d : jnp.ndarray, (T+1, n, k)
        Per-destination cumulative curves whose sum over k equals cum_agg (time-major, see ``_fifo_lookup_batch``).
    r0 : jnp.ndarray, (n,)
        Rank of the first vehicle of each cohort.
    r0_d : jnp.ndarray, (n, k)
        Per-destination cumulative departures so far.
        Their sum over k is ``r0``.
    demands : jnp.ndarray, (n,)
        Size of each cohort as a flow rate (veh/s).
    dt : float
        Timestep width (s).
    t_max : jnp scalar int
        Largest written timestep index of the curves.
    n_seg : int
        Number of segments.

    Returns
    -------
    ends : jnp.ndarray, (n, n_seg)
        Flow (veh/s) that has left when each segment is exhausted.
        Non-decreasing, and the last column is ``demands``.
    counts : jnp.ndarray, (n, n_seg, k)
        Vehicles of each destination in each segment (up to a common factor within a segment).
    """
    K = n_seg
    n = cum_agg.shape[0]
    rows = jnp.arange(n)
    r1 = r0 + dt * demands
    j_max = jnp.maximum(t_max - 1, 0)
    # Arrival segment in which the cohort ends.
    # A cohort that ends exactly at a grid value where the curve rises takes the segment before it, where it ends when every demand is slightly smaller.
    # The value is the same array entry.
    # Plateaus keep segment j: the per-destination curves can differ along a float32 plateau of the aggregate.
    j = jnp.clip(_fifo_search(cum_agg, r1, t_max) - 1, 0, j_max)
    j_prev = jnp.maximum(j - 1, 0)
    use_left = (j > 0) & (cum_agg[rows, j] == r1) & (cum_agg[rows, j] - cum_agg[rows, j_prev] > _FLAT_TOL)
    j = jnp.where(use_left, j_prev, j)
    lo = cum_agg[rows, j]
    hi = cum_agg[rows, j + 1]
    valid = (hi - lo) > _FLAT_TOL
    frac_raw = jnp.where(valid, (r1 - lo) / jnp.where(valid, hi - lo, 1.0), 0.0)[:, None]
    frac = jnp.clip(frac_raw, 0.0, 1.0)
    cols = jnp.stack([j, j + 1], axis=-1)
    if K > 1:
        # Grid columns j0 .. j0+K-1: the arrival segment in which the cohort starts and the K-1 grid values after its start
        j0 = jnp.clip(_fifo_search(cum_agg, r0, t_max) - 1, 0, j_max)
        g = jnp.minimum(j0[:, None] + jnp.arange(K)[None, :], t_max)  # (n, K)
        cols = jnp.concatenate([cols, g], axis=1)
    # One gather for all columns: the VJP of each gather from the full-history array materializes an array of that size per scan step.
    got = cum_d[cols, rows[:, None], :]  # (n, 2 or K+2, k)
    lo_d = got[:, 0, :]
    hi_d = got[:, 1, :]
    # Counts at the end of the cohort: the value is out; the derivative is that of the interpolation with the unclipped fraction.
    out = jnp.where(frac >= 1.0, hi_d, lo_d + frac * (hi_d - lo_d))
    lin = lo_d + frac_raw * (hi_d - lo_d)
    end_d = jax.lax.stop_gradient(out) + (lin - jax.lax.stop_gradient(lin))
    if K == 1:
        # One segment: the whole cohort, from its first vehicle
        return demands[:, None], _nonneg(end_d - r0_d)[:, None, :]
    grid_d = got[:, 2:, :]  # (n, K, k)
    # The counts are non-negative by FIFO wherever the segment is not empty; the clamp passes the derivative through.
    counts = _nonneg(jnp.concatenate(
        [grid_d[:, 1:, :] - grid_d[:, :-1, :], (end_d - grid_d[:, -1, :])[:, None, :]], axis=1))
    # Segment ends in flow units, limited to the cohort.
    # At a tie the derivative is that of the demand.
    # The tie tolerance covers the float32 rounding of the count difference.
    grid_rank = cum_agg[rows[:, None], g[:, 1:]]  # (n, K-1)
    atol = _COUNT_ULPS * jnp.finfo(jnp.float32).eps * (jnp.abs(grid_rank) + jnp.abs(r0)[:, None]) / dt
    ends = _nonneg(_tie_min_atol(demands[:, None], (grid_rank - r0[:, None]) / dt, atol))
    return jnp.concatenate([ends, demands[:, None]], axis=1), counts


# Iterations of the FIFO node model that always run; the others run only if an inlink of some node is still active after them.
# One iteration is enough when the first outlink that fills stops every inlink of the node (or no outlink fills).
_INM_FIRST = 1


# Saving the node inputs keeps the same forward calculation when an outer checkpoint recomputes a route interval.
@functools.partial(jax.checkpoint, prevent_cse=False)
def _inm_fifo_batch(ends, tf, alpha, sup, fc, iv, ov):
    """Incremental Node Model on the FIFO segments of the sending cohorts, for all nodes.

    JAX counterpart of ``unsim._inm_fifo``, with the same flows.
    ``unsim._inm_fifo`` advances from event to event, an event being the end of a segment of an inlink or the fill of an outlink.
    Here one iteration covers all segment ends up to the next fill.
    Between two fills each inlink sends its segments one after another at the rate of its priority, up to the first segment that sends to a full outlink.
    The inflow of each outlink is then a piecewise linear function of the step, and the step at which the next outlink fills is solved directly.
    An iteration without a fill is the last one, so that at most ``max_out + 2`` iterations are needed (``max_out + 1`` fills, the node capacity included).
    The first ``_INM_FIRST`` iterations always run; the others run only if an inlink of some node is still active after them.
    Segment ends of several inlinks that coincide before the fill do not affect the derivatives.

    Parameters
    ----------
    ends : jnp.ndarray, (n_nodes, max_in, K)
        Segment ends of each inlink (veh/s); the last column is the demand.
    tf : jnp.ndarray, (n_nodes, max_in, K, max_out)
        Turning fractions of each segment.
    alpha : jnp.ndarray, (n_nodes, max_in)
        Merge priorities.
    sup : jnp.ndarray, (n_nodes, max_out)
        Supplies of the outlinks.
    fc : jnp.ndarray, (n_nodes,)
        Flow capacities of the nodes.
    iv : jnp.ndarray of bool, (n_nodes, max_in)
        Valid inlinks.
    ov : jnp.ndarray of bool, (n_nodes, max_out)
        Valid outlinks.

    Returns
    -------
    jnp.ndarray, (n_nodes, max_in)
        Outflow rates of the inlinks.
    """
    n_nodes, max_in, K = ends.shape
    max_out = sup.shape[1]
    P = max_in * K
    sg = jax.lax.stop_gradient
    EPS_INM = 1e-10
    # Turning fractions below EPS_B do not count as "sending to j" in the FIFO blocking rule (same rule as unsim._inm_fifo).
    EPS_B = 1e-6
    # The node flow capacity acts as one more outlink that every vehicle passes
    B_all_n = jnp.concatenate([tf, jnp.ones((n_nodes, max_in, K, 1), dtype=tf.dtype)], axis=3)
    sigma_n = jnp.concatenate([sup, fc[:, None]], axis=1)
    ov1_n = jnp.concatenate([ov, jnp.ones((n_nodes, 1), dtype=bool)], axis=1)
    dem_n = ends[:, :, -1]

    # An empty segment is skipped: its end is the end of the segment before it, also in the derivative
    cols = [jnp.zeros((n_nodes, max_in), dtype=ends.dtype)]
    for k in range(K):
        cols.append(jnp.where(ends[:, :, k] <= cols[-1], cols[-1], ends[:, :, k]))
    starts_n = jnp.stack(cols[:-1], axis=2)
    ends_n = jnp.stack(cols[1:], axis=2)

    def limits(qi, qo, ends, starts, B_all, alpha, sigma, iv, ov1):
        # Flow that each inlink of one node can send before it reaches a segment that sends to a full outlink
        q2 = qi[:, None]
        sends = B_all > EPS_B
        out_full = jnp.logical_and(qo >= (sigma - EPS_INM), ov1)
        seg_blocked = jnp.any(jnp.logical_and(sends, out_full[None, None, :]), axis=2)
        pos = jnp.where(starts > q2, starts, q2)
        lim = jnp.min(jnp.where(jnp.logical_and(seg_blocked, ends > pos), pos, ends[:, -1:]), axis=1)
        active = iv & (qi < lim - EPS_INM) & (alpha > 1e-15)
        return sends, out_full, lim, active

    def inm_body(carry_iter, ends, starts, B_all, alpha, sigma, iv, ov1):
        # One iteration for one node: up to the step at which the next outlink fills
        qi, qo = carry_iter
        dem = ends[:, -1]
        q2 = qi[:, None]
        sends, out_full, lim, active = limits(qi, qo, ends, starts, B_all, alpha, sigma, iv, ov1)
        # Pieces: the part of each segment between the flow sent so far and the limit.
        # Piece (i, k) is sent from step t0 to step t1 and adds to outlink j at the rate alpha[i] * B_all[i, k, j].
        l2 = lim[:, None]
        a = jnp.where(starts <= q2, q2, jnp.where(starts >= l2, l2, starts))
        b = jnp.where(ends <= q2, q2, jnp.where(ends >= l2, l2, ends))
        on = active[:, None] & (b > a)
        seg_len = jnp.where(on, b - a, 0.0)
        off = a - q2
        al = jnp.where(active, alpha, 1.0)[:, None]
        t0 = jnp.where(on, off / al, 0.0)
        t1 = jnp.where(on, (b - q2) / al, 0.0)
        rem = sigma - qo
        # Outlinks that can fill: not full, and some piece sends to them
        cand = ov1 & ~out_full & jnp.any(on[:, :, None] & sends, axis=(0, 1))

        # Interval of the step between two piece ends in which the first outlink fills (values only).
        # G[m, j] is the inflow of outlink j when piece m ends.
        T = sg(t1).reshape(P)
        X = jnp.clip(jnp.broadcast_to(sg(al), (max_in, K)).reshape(P)[None, :] * T[:, None] - sg(off).reshape(P)[None, :],
                     0.0, sg(seg_len).reshape(P)[None, :])
        G = jnp.sum(X[:, :, None] * sg(B_all).reshape(P, max_out + 1)[None, :, :], axis=1)
        before = jnp.all(jnp.logical_or(~cand[None, :], G < sg(rem)[None, :]), axis=1)
        T_lo = jnp.max(jnp.where(before, T, 0.0))
        T_hi = jnp.min(jnp.where(before, jnp.inf, T))

        def fill_step(done, act):
            # Step at which each outlink fills when the pieces ``done`` are sent in full and the pieces ``act`` are being sent
            num = (rem - jnp.sum(jnp.where(done[:, :, None], B_all * seg_len[:, :, None], 0.0), axis=(0, 1))
                   + jnp.sum(jnp.where(act[:, :, None], B_all * off[:, :, None], 0.0), axis=(0, 1)))
            slope = jnp.sum(jnp.where(act[:, :, None], B_all * al[:, :, None], 0.0), axis=(0, 1))
            ok = cand & (slope > 1e-15)
            return jnp.where(ok, num / jnp.where(ok, slope, 1.0), jnp.inf)

        theta_out = fill_step(on & (t1 <= T_lo), on & (t0 <= T_lo) & (t1 > T_lo))
        theta = sg(jnp.clip(jnp.min(theta_out), T_lo, T_hi))
        any_fill = jnp.isfinite(theta)
        th = jnp.where(any_fill, theta, 0.0)
        # Flow sent at the step (value).
        # Without a fill every inlink reaches its limit.
        # The ends of the pieces that are sent in full by the step are met exactly.
        passed = jnp.max(jnp.where(on & (t1 <= th), b, q2), axis=1)
        x = sg(jnp.where(any_fill, jnp.minimum(jnp.maximum(qi + jnp.where(active, alpha, 0.0) * th, passed), lim), lim))

        # Derivatives (see "Derivatives at ties").
        # A piece that ends at the step of the fill is sent in full just before the fill, and its inlink takes the derivative of the piece end.
        # Exception: a piece that sends to an outlink that fills, and that is not the end of the demand, is stopped by the outlink, whichever comes first, and its inlink takes the derivative of the step at which the outlink fills.
        # That step has the derivative of the fill with the supply left after the pieces that are sent in full.
        full_hi = jnp.any((~before & (T == T_hi))[:, None] & (G >= sg(rem)[None, :]), axis=0)
        filled = cand & any_fill & ((jnp.isfinite(theta_out) & ((theta_out <= th) | _near(theta_out, th)))
                                    | (full_hi & (th >= T_hi)))
        near_end = on & _near(t1, th)
        stopped = near_end & jnp.any(sends & filled[None, None, :], axis=2) & ~_near(b, dem[:, None])
        reached = near_end & ~stopped
        done = on & (((t1 < th) & ~near_end) | reached)
        act = on & ~done & (t0 < th) & ~_near(t0, th)
        theta_d = fill_step(done, act)
        fills = filled & jnp.isfinite(theta_d)
        theta_fill = jnp.where(jnp.any(fills), jnp.min(jnp.where(fills, theta_d, jnp.inf)), 0.0)
        q_run = qi + jnp.where(active, alpha, 0.0) * (th + (theta_fill - sg(theta_fill)))
        stopped_i = jnp.any(stopped, axis=1)
        reached_i = jnp.any(reached, axis=1) & ~stopped_i
        end_i = jnp.where(reached_i, jnp.max(jnp.where(reached, b, -jnp.inf), axis=1), 0.0)
        use_run = any_fill & (stopped_i | ~(reached_i | (x >= lim)))
        d_in = jnp.where(use_run, q_run, jnp.where(any_fill & reached_i, end_i, lim))
        qi_new = jnp.where(active, d_in + sg(x - d_in), qi)
        # The outlink increments are the turning-fraction sums of the inlink increments, so that the linearization conserves flow at the node.
        # A piece at whose end the inlink is stopped counts as being sent, so that its part has the derivative of the inlink flow.
        x2 = sg(qi_new)[:, None]
        sent = jnp.where(on & (b <= x2) & ~stopped, seg_len, jnp.where(on & (a < x2), qi_new[:, None] - a, 0.0))
        qo_new = qo + jnp.sum(B_all * sent[:, :, None], axis=(0, 1))
        # Outlinks that fill land exactly on the supply (value only)
        qo_new = qo_new + sg(jnp.where(filled, sigma, qo_new) - qo_new)
        return qi_new, qo_new

    consts = (ends_n, starts_n, B_all_n, alpha, sigma_n, iv, ov1_n)

    def run(carry, n_iter, unroll=True):
        # Unrolled for the always-executed prefix so the compiler can fuse across iterations.
        # In the conditional tail, unroll=False keeps a while loop so XLA's simplify-conditional
        # pass (ConditionalToSelect) does not unconditionally inline and evaluate the backward branch.
        return jax.lax.scan(lambda c, _: (jax.vmap(inm_body)(c, *consts), None), carry, None, length=n_iter, unroll=unroll)[0]

    # An inlink without demand sends nothing (value 0).
    # Its outflow takes the derivative of its demand, i.e. of the flow that an infinitesimal demand would send, unless an outlink has no supply; the outlinks take the matching derivative, so that the other inlinks see the supply that is left (see "Derivatives at ties").
    B_first = B_all_n[:, :, 0, :]
    no_supply = jnp.logical_and(sigma_n <= EPS_INM, ov1_n)
    idle = iv & (dem_n <= EPS_INM) & ~jnp.any(jnp.logical_and(B_first > EPS_B, no_supply[:, None, :]), axis=2)
    qi_init = jnp.where(idle, dem_n - sg(dem_n), 0.0)
    qo_init = jnp.sum(B_first * qi_init[:, :, None], axis=1)
    n_total = max_out + 2
    n_first = min(_INM_FIRST, n_total)
    carry = run((qi_init, qo_init), n_first)
    if n_total > n_first:
        # Iterations without an active inlink change neither the flows nor their derivatives.
        # jax.checkpoint: reverse-mode differentiation recomputes these iterations in the backward pass instead of keeping their intermediate values, which would be written at every timestep even when the iterations do not run.
        more = jnp.any(jax.vmap(lambda *args: limits(*args)[3])(*carry, *consts))
        carry = jax.lax.cond(more, jax.checkpoint(lambda c: run(c, n_total - n_first, unroll=False), prevent_cse=False), lambda c: c, carry)
    return carry[0]


def _single_exit_origin_flow(demand, supply, capacity):
    """Solve the vertical queue with one exit, including the INM idle and tie rules.

    Parameters
    ----------
    demand, supply, capacity : jnp.ndarray
        Queued demand, receiving supply and node capacity in veh/s.

    Returns
    -------
    jnp.ndarray
        Total departure rate before the per-destination FIFO lookup.
    """
    limit = jnp.minimum(supply, capacity)
    idle = demand - jax.lax.stop_gradient(demand)
    return jnp.where(limit <= 1e-10, 0.0, jnp.where(demand <= 1e-10, idle, _tie_min(demand, limit)))


def _fifo_node_groups(config):
    """Group nodes by degree at trace time to limit padding in the quadratic INM step.

    Parameters
    ----------
    config : NetworkConfig
        Static topology.

    Returns
    -------
    list of tuples
        Node indices and the padded input and output widths for each group.
    """
    ni = np.asarray(config.node_n_inlinks)
    no = np.asarray(config.node_n_outlinks)
    small = (ni <= 5) & (no <= 4)
    groups = []
    for mask in (small, ~small):
        ids = np.flatnonzero(mask & (ni > 0)).astype(np.int32)
        if ids.size:
            groups.append((ids, int(ni[ids].max()), max(1, int(no[ids].max()))))
    return groups


def _fifo_node_model(t_index, demands, supplies, cum_dep_cur, demand_queue, params, config, route_match,
                     cum_arrival_full, cum_arrival_d, cum_departure_d_cur, orig_out_d, od_cum, od_cum_agg, origin_ids,
                     route_prob=None):
    """Aggregate node models of one DUO timestep with ``config.node_fifo == "strict"``.

    Mirrors ``World._duo_transfer_fifo`` and the strict branch of ``World._duo_transfer_origin``.
    Origins have one virtual inlink and can skip segmentation if each has one exit.
    Other nodes run the Incremental Node Model in groups with similar degrees.

    Parameters
    ----------
    t_index : jnp scalar int
        Absolute timestep index.
    demands, supplies : jnp.ndarray, (n_links,)
    cum_dep_cur : jnp.ndarray, (n_links,)
        Aggregate cumulative departures at t_index.
    demand_queue : jnp.ndarray, (n_nodes,)
        Vertical queues of the origins at t_index.
    params : Params
        ``demand_rate`` must be the per-origin sum of ``od_demand_rate``.
    config : NetworkConfig
    route_match : jnp.ndarray, (n_dests, n_nodes, max_out)
    cum_arrival_full : jnp.ndarray, (n_links, tsize+1)
    cum_arrival_d : jnp.ndarray, (tsize+1, n_links, n_dests)
    cum_departure_d_cur : jnp.ndarray, (n_links, n_dests)
    orig_out_d : jnp.ndarray, (n_origins, n_dests)
    od_cum : jnp.ndarray, (tsize+1, n_origins, n_dests)
    od_cum_agg : jnp.ndarray, (n_origins, tsize+1)
    origin_ids : jnp.ndarray, (n_origins,) int32
    route_prob : jnp.ndarray or None, (n_links, n_dests)
        Link probabilities used for turning fractions when available.

    Returns
    -------
    outflows : jnp.ndarray, (n_links,)
        Aggregate outflow rates of the links.
    orig_flow : jnp.ndarray, (n_origins,)
        Aggregate departure rates of the origin vertical queues.
    new_dq : jnp.ndarray, (n_nodes,)
    """
    dt = config.deltat
    # Cohort segments of the links
    ends_l, counts_l = _cohort_segments_batch(
        cum_arrival_full, cum_arrival_d, cum_dep_cur, cum_departure_d_cur, demands, dt, t_index, config.fifo_segments)
    ext_demand = params.demand_rate[origin_ids, t_index]
    dq = demand_queue[origin_ids]
    origin_demand = ext_demand + dq / dt

    # Turning fractions of each segment (rows sum to 1 minus the absorbed fraction; equal split for an empty segment)
    n_out = config.node_n_outlinks[:, None]
    equal_split = jnp.where(jnp.arange(config.max_out)[None, :] < n_out, 1.0 / jnp.maximum(n_out, 1), 0.0)  # (n_nodes, max_out)

    def segment_tf(counts, node_ids):
        if route_prob is None:
            P = route_match[:, node_ids, :].transpose(1, 2, 0)  # (n, max_out, n_dests)
        else:
            P = _slot_route_prob(route_prob, config, node_ids)
        # Reduce the trailing destination axis in both the forward and rematerialized passes.
        # A matrix product can use reduced-precision inputs on GPU.
        to_out = jnp.sum(counts[:, :, None, :] * P[:, None, :, :], axis=-1)  # (n, K, max_out)
        total = jnp.sum(counts, axis=-1, keepdims=True)
        return jnp.where(total > 1e-10, to_out / jnp.where(total > 1e-10, total, 1.0), equal_split[node_ids][:, None, :])

    if route_prob is not None:
        # The backward pass recomputes P from the saved route_prob instead of saving P per inlink (P is 9x the size of route_prob in Chicago-Sketch)
        segment_tf = jax.checkpoint(segment_tf)
    tf_l = segment_tf(counts_l, config.link_end_node)
    outflows = jnp.zeros(config.n_links, dtype=config.dtype)
    for ids, width_in, width_out in _fifo_node_groups(config):
        incoming = config.node_inlinks[ids, :width_in]
        outgoing = config.node_outlinks[ids, :width_out]
        valid = incoming >= 0
        idx = jnp.maximum(incoming, 0)
        ends = ends_l[idx] * valid[:, :, None]
        tf = tf_l[idx, :, :width_out] * valid[:, :, None, None]
        q = _inm_fifo_batch(ends, tf, params.merge_priority[idx], supplies[jnp.maximum(outgoing, 0)],
                            params.flow_capacity[ids], valid, outgoing >= 0)
        outflows = outflows.at[idx.ravel()].add((q * valid).ravel())

    exits = config.node_outlinks[origin_ids]
    if np.all(np.asarray(config.node_n_outlinks)[np.asarray(config.node_type) == 0] == 1):
        orig_flow = _single_exit_origin_flow(origin_demand, supplies[exits[:, 0]], params.flow_capacity[origin_ids])
    else:
        ends_o, counts_o = _cohort_segments_batch(
            od_cum_agg, od_cum, jnp.sum(orig_out_d, axis=1), orig_out_d, origin_demand, dt, t_index + 1, config.fifo_segments)
        alpha = jnp.ones((origin_ids.size, 1), dtype=config.dtype)
        orig_flow = _inm_fifo_batch(ends_o[:, None], segment_tf(counts_o, origin_ids)[:, None], alpha,
                                    supplies[jnp.maximum(exits, 0)], params.flow_capacity[origin_ids],
                                    jnp.ones_like(alpha, dtype=bool), exits >= 0)[:, 0]
    # The queue update is non-negative because orig_flow does not exceed the queue plus the demand of this step.
    new_dq = demand_queue.at[origin_ids].set(_nonneg(dq + (ext_demand - orig_flow) * dt))
    return outflows, orig_flow, new_dq


def _n_hist(config):
    """Length of the per-destination arrival history kept in the carry: full (strict) or current only (coarse)."""
    return config.tsize + 1 if config.node_fifo == "strict" else 1


def _hist_indices(config, t_index):
    """Columns of the per-destination arrival history for the current and next time."""
    if config.node_fifo == "strict":
        return t_index, t_index + 1
    return 0, 0


def _origin_ids(config):
    """Indices of origin-type nodes as a static int32 array."""
    return jnp.array(np.nonzero(np.asarray(config.node_type) == 0)[0], dtype=jnp.int32)


def _origin_cumulative_demand(params, config, origin_ids):
    """Cumulative OD demand curves of the origin nodes.

    N_dem^s(t) = dt * sum_{t' < t} od_demand_rate[o, s, t'], the demand that has arrived at the origin's vertical queue by timestep t.

    Returns
    -------
    od_cum : jnp.ndarray, (tsize+1, n_origins, n_dests)
        Time-major, see ``_fifo_lookup_batch``.
    od_cum_agg : jnp.ndarray, (n_origins, tsize+1)
    """
    od = params.od_demand_rate[origin_ids, :config.n_dests, :].transpose(2, 0, 1)  # (tsize, n_origins, n_dests)
    od_cum = jnp.concatenate(
        [jnp.zeros((1, od.shape[1], od.shape[2]), dtype=config.dtype),
         jnp.cumsum(od, axis=0) * config.deltat], axis=0)
    return od_cum, jnp.sum(od_cum, axis=2).T


def _duo_commodity_step(t_index, demands, supplies, state, cum_dep_cur, cum_arr_cur, ca_d_cur, params,
                        config, route_match, cum_arrival_full, cum_arrival_d,
                        cum_departure_d_cur, orig_out_d, od_cum, od_cum_agg, origin_ids, route_prob=None):
    """Node models and per-destination transfer of one DUO timestep.

    Mirrors Steps 4-7 of ``World._exec_duo``: aggregate node models, per-destination departures on links and on the origin vertical queues, and routing of the per-destination outflows to the downstream links.
    With ``config.node_fifo == "strict"`` the node models run on the FIFO segments of the sending cohorts (``_fifo_node_model``) and departures follow FIFO, N_D^s(t+1) = N_U^s(tau) with N_U(tau) = N_D(t+1); with ``"coarse"`` they are proportional to the composition of all vehicles that have entered the link, turning fractions use the vehicles on the inlinks (shared by all inlinks), and origin queues depart in proportion to the queued composition.

    Parameters
    ----------
    t_index : jnp scalar int
        Absolute timestep index.
    demands, supplies : jnp.ndarray, (n_links,)
    state : SimState
        View used by ``compute_node_transfers`` (demand queue and absorbed counts).
    cum_dep_cur : jnp.ndarray, (n_links,)
        Aggregate cumulative departures at t_index.
    cum_arr_cur : jnp.ndarray, (n_links,)
        Aggregate cumulative arrivals at t_index.
    ca_d_cur : jnp.ndarray, (n_links, n_dests)
        Per-destination cumulative arrivals at t_index.
    params : Params
        ``demand_rate`` must be the per-origin sum of ``od_demand_rate``.
    config : NetworkConfig
    route_match : jnp.ndarray, (n_dests, n_nodes, max_out)
        Fraction of destination-d flow leaving each node through each outlink.
    cum_arrival_full : jnp.ndarray, (n_links, tsize+1)
    cum_arrival_d : jnp.ndarray, (tsize+1, n_links, n_dests)
    cum_departure_d_cur : jnp.ndarray, (n_links, n_dests)
    orig_out_d : jnp.ndarray, (n_origins, n_dests)
    od_cum : jnp.ndarray, (tsize+1, n_origins, n_dests)
    od_cum_agg : jnp.ndarray, (n_origins, tsize+1)
    origin_ids : jnp.ndarray, (n_origins,) int32
    route_prob : jnp.ndarray or None, (n_links, n_dests)
        Branching probabilities in link order for logit and recursive logit.

    Returns
    -------
    inflow_d : jnp.ndarray, (n_links, n_dests)
    outflow_d : jnp.ndarray, (n_links, n_dests)
    outflows : jnp.ndarray, (n_links,)
        Aggregate outflow rates from the node models.
    new_dq : jnp.ndarray, (n_nodes,)
    new_absorbed : jnp.ndarray, (n_nodes,)
    new_cum_departure_d_cur : jnp.ndarray, (n_links, n_dests)
    new_orig_out_d : jnp.ndarray, (n_origins, n_dests)
    """
    dt = config.deltat
    n_links = config.n_links
    n_nodes = config.n_nodes
    n_dests = config.n_dests

    # Each link occurs once.
    # Distinct out-of-bounds indices drop padding updates in the backward pass and avoid contention at link 0.
    padding = n_links + jnp.arange(config.node_inlinks.size).reshape(config.node_inlinks.shape)
    inlinks = jnp.where(config.node_inlinks >= 0, config.node_inlinks, padding)
    safe_outlinks = jnp.maximum(config.node_outlinks, 0)  # (n_nodes, max_out)
    outlink_valid = config.node_outlinks >= 0

    strict = config.node_fifo == "strict"
    if strict:
        # Aggregate node models on the FIFO segments of the sending cohorts
        outflows, orig_flow, new_dq = _fifo_node_model(
            t_index, demands, supplies, cum_dep_cur, state.demand_queue, params, config, route_match,
            cum_arrival_full, cum_arrival_d, cum_departure_d_cur, orig_out_d, od_cum, od_cum_agg, origin_ids, route_prob)
        # Per-destination departures of links
        N_D_new = cum_dep_cur + dt * outflows
        cd_new = _fifo_lookup_batch(cum_arrival_full, cum_arrival_d, N_D_new, t_index)
        outflow_d = (cd_new - cum_departure_d_cur) / dt
    else:
        n_out = config.node_n_outlinks[:, None]
        equal_split = jnp.where(
            jnp.arange(config.max_out)[None, :] < n_out,
            1.0 / jnp.maximum(n_out, 1), 0.0)  # (n_nodes, max_out)
        # coarse: composition of all vehicles on the link
        send_d = _nonneg(ca_d_cur - cum_departure_d_cur)
        # Origin vertical queues: queued vehicles plus the demand of this step
        send_orig = _nonneg(od_cum[t_index + 1] - orig_out_d)  # (n_origins, n_dests)
        send_orig_dense = jnp.zeros((n_nodes, n_dests), dtype=config.dtype).at[origin_ids].set(send_orig)

        # Aggregate diverge ratios, shared by all inlinks of a node
        inlink_send = send_d.at[inlinks].get(mode="fill", fill_value=0.0, unique_indices=True)
        to_out = jnp.einsum("nid,dno->nio", inlink_send, route_match)  # (n_nodes, max_in, max_out)
        agg_to_out = jnp.sum(to_out, axis=1) + jnp.einsum("nd,dno->no", send_orig_dense, route_match)
        total = jnp.sum(inlink_send, axis=(1, 2))[:, None] + jnp.sum(send_orig_dense, axis=1, keepdims=True)
        duo_diverge = jnp.where(total > 1e-10, agg_to_out / jnp.where(total > 1e-10, total, 1.0), equal_split)
        duo_tf = jnp.broadcast_to(duo_diverge[:, None, :], (n_nodes, config.max_in, config.max_out))
        params_duo = params._replace(
            diverge_ratios=duo_diverge,
            turning_fractions=duo_tf,
            absorption_ratio=jnp.zeros_like(params.absorption_ratio))

        # Aggregate node models
        inflows, outflows, new_dq, _ = compute_node_transfers(
            t_index, demands, supplies, state, params_duo, config)
        orig_flow = jnp.sum(inflows[safe_outlinks[origin_ids]] * outlink_valid[origin_ids], axis=1)

        # Per-destination departures of links
        ratio = jnp.where(cum_arr_cur[:, None] > 1e-10,
                          ca_d_cur / jnp.maximum(cum_arr_cur[:, None], 1e-10), 0.0)
        outflow_d = outflows[:, None] * ratio
        cd_new = cum_departure_d_cur + dt * outflow_d

    # Per-destination departures of the origin vertical queues
    if strict:
        N_out_new = jnp.sum(orig_out_d, axis=1) + dt * orig_flow
        out_new = _fifo_lookup_batch(od_cum_agg, od_cum, N_out_new, t_index + 1)
    else:
        send_total = jnp.sum(send_orig, axis=1, keepdims=True)
        share = jnp.where(send_total > 1e-15, send_orig / jnp.maximum(send_total, 1e-15), 0.0)
        # Empty queue and no demand in this step (send_total = 0): orig_flow * share would drop the derivative of orig_flow (share = 0).
        # The departures stay 0 and take the derivative of the queue, i.e. the whole queue departs, as in the origin model whose ties follow the uncongested branch (see "Derivatives at ties").
        send_raw = od_cum[t_index + 1] - orig_out_d
        out_new = orig_out_d + jnp.where(send_total > 1e-15, dt * orig_flow[:, None] * share,
                                         send_raw - jax.lax.stop_gradient(send_raw))
    orig_out_rate = (out_new - orig_out_d) / dt  # (n_origins, n_dests)

    # Route per-destination flows to the downstream links
    inlink_outflow_d = outflow_d.at[inlinks].get(mode="fill", fill_value=0.0, unique_indices=True)
    node_arriving = jnp.sum(inlink_outflow_d, axis=1).at[origin_ids].add(orig_out_rate)

    dest_mask = (config.dest_node_ids[None, :] == jnp.arange(n_nodes)[:, None])  # (n_nodes, n_dests)
    absorb_per_node = jnp.sum(jnp.where(dest_mask, node_arriving, 0.0), axis=1)
    new_absorbed = state.absorbed_count + absorb_per_node * dt
    node_arriving = jnp.where(dest_mask, 0.0, node_arriving)

    if route_prob is not None:
        # Each link has exactly one slot at its start node.
        inflow_d = node_arriving[config.link_start_node] * route_prob
    else:
        routed = node_arriving[:, :, None] * route_match.transpose(1, 0, 2)  # (n_nodes, n_dests, max_out)
        flat_routed = routed.transpose(0, 2, 1).reshape(-1, n_dests) * outlink_valid.reshape(-1)[:, None]
        inflow_d = jnp.zeros((n_links, n_dests), dtype=config.dtype).at[safe_outlinks.reshape(-1)].add(flat_routed)

    return inflow_d, outflow_d, outflows, new_dq, new_absorbed, cd_new, out_new


# ================================================================
# AON (All-or-Nothing) -> fixed route simulation
# ================================================================

def _aon_simulation_step_fwd(carry, t_index, params, link_state, config,
                              route_match, origin_ids, od_cum, od_cum_agg):
    """One AoN timestep for forward-only jax.lax.scan (minimal carry).

    Uses precomputed ``route_match`` instead of running Bellman-Ford or computing travel times at each step.
    Does not output per-destination arrays.

    Parameters
    ----------
    carry : AoNFwdCarry
    t_index : jnp scalar int (absolute timestep index)
    params : Params
        Slim params with od_demand_rate zeroed out and demand_rate set to the per-origin OD demand sum.
    link_state : LinkState
    config : NetworkConfig
    route_match : jnp.ndarray, (n_dests, n_nodes, max_out)
        Precomputed routing indicator (hard 0/1 for AoN).
    origin_ids : jnp.ndarray, (n_origins,) int32
        Indices of origin nodes.
    od_cum : jnp.ndarray, (tsize+1, n_origins, n_dests)
    od_cum_agg : jnp.ndarray, (n_origins, tsize+1)
        Cumulative OD demand curves from ``_origin_cumulative_demand``.

    Returns
    -------
    (AoNFwdCarry, None)
    """
    dt = config.deltat
    n_links = config.n_links
    n_nodes = config.n_nodes
    n_dests = config.n_dests

    # Build SimState view backed by full-history arrays
    state = SimState(
        cum_arrival=carry.cum_arrival,
        cum_departure=carry.cum_departure,
        demand_queue=carry.demand_queue,
        absorbed_count=carry.absorbed_count,
        demand_queue_history=jnp.zeros((n_nodes, 1)),
        cum_arrival_d=jnp.zeros((n_links, n_dests, 1)),
        cum_departure_d=jnp.zeros((n_links, n_dests, 1)),
        prev_next_link_ids=jnp.zeros((n_dests, n_nodes), dtype=jnp.int32),
    )

    demands = compute_demands(t_index, state, link_state, params, config)
    supplies = compute_supplies(t_index, state, link_state, params, config)

    ht, ht1 = _hist_indices(config, t_index)
    ca_d_cur = carry.cum_arrival_d[ht]
    inflow_d, outflow_d, outflows, new_dq, new_absorbed, cd_new, out_new = _duo_commodity_step(
        t_index, demands, supplies, state, carry.cum_departure[:, t_index],
        carry.cum_arrival[:, t_index], ca_d_cur, params,
        config, route_match, carry.cum_arrival, carry.cum_arrival_d,
        carry.cum_departure_d_cur, carry.orig_out_d, od_cum, od_cum_agg, origin_ids)

    new_cum_arr_d = ca_d_cur + dt * inflow_d
    new_cum_arr = carry.cum_arrival[:, t_index] + dt * jnp.sum(inflow_d, axis=1)
    new_cum_dep = carry.cum_departure[:, t_index] + dt * outflows

    new_carry = AoNFwdCarry(
        cum_arrival=carry.cum_arrival.at[:, t_index + 1].set(new_cum_arr),
        cum_departure=carry.cum_departure.at[:, t_index + 1].set(new_cum_dep),
        demand_queue=new_dq,
        absorbed_count=new_absorbed,
        cum_arrival_d=carry.cum_arrival_d.at[ht1].set(new_cum_arr_d),
        cum_departure_d_cur=cd_new,
        orig_out_d=out_new,
        demand_queue_history=carry.demand_queue_history.at[:, t_index].set(new_dq),
    )

    # No per-step output -- everything is in the carry
    return new_carry, None


def _build_state_aon_fwd(final_carry, config, next_link_ids):
    """Build SimState from AoN forward-only scan results.

    Per-destination cumulative arrays are set to minimal dummies since they are not needed for total_travel_time / trip_completed and would consume O(n_links * n_dests * tsize) memory.

    Parameters
    ----------
    final_carry : AoNFwdCarry
    config : NetworkConfig
    next_link_ids : jnp.ndarray, (n_dests, n_nodes)

    Returns
    -------
    SimState
    """
    n_dests = max(config.n_dests, 1)

    return SimState(
        cum_arrival=final_carry.cum_arrival,
        cum_departure=final_carry.cum_departure,
        demand_queue=final_carry.demand_queue,
        absorbed_count=final_carry.absorbed_count,
        demand_queue_history=final_carry.demand_queue_history,
        cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        cum_departure_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        prev_next_link_ids=next_link_ids,
    )


def simulate_aon(params, config, differentiable=True, checkpoint_every=None):
    """Run AON simulation with routes fixed at free-flow shortest paths.

    Per-destination tracking is maintained internally so that traffic is correctly absorbed at destination nodes.

    When ``differentiable=False``, uses a forward-only path that eliminates per-destination arrays from scan outputs.
    The carry still holds the per-destination cumulative arrival history (tsize+1 x n_links x n_dests), which the FIFO inverse mapping needs.
    The returned SimState has minimal dummy arrays for ``cum_arrival_d`` / ``cum_departure_d``.

    When ``differentiable=True``, falls back to ``simulate_duo`` with routes frozen at t=0.

    Parameters
    ----------
    params : Params
    config : NetworkConfig
    differentiable : bool, optional
        If True (default), supports jax.grad w.r.t. params.
        If False, use memory-optimized forward-only evaluation.
    checkpoint_every : int or None, optional
        Gradient checkpointing segment length passed to ``simulate_duo`` when ``differentiable=True``.
        See ``simulate_duo``.
        Ignored when ``differentiable=False``.

    Returns
    -------
    SimState
    """
    if differentiable:
        # Fall back to DUO with routes frozen at t=0.
        config_aon = config._replace(route_update_interval=config.tsize + 1)
        return simulate_duo(params, config_aon, differentiable=True,
                            checkpoint_every=checkpoint_every)

    # --- Memory-optimized forward-only path ---
    link_state = compute_link_state(params, config)
    n_dests = config.n_dests

    # Precompute free-flow travel times and run Bellman-Ford once
    ff_tt = config.link_lengths / params.u  # free-flow travel time
    _, bf_preds = bellman_ford_all_dests(ff_tt, config)
    next_link_ids = bf_preds  # (n_dests, n_nodes) int32

    # Precompute route_match (static for entire simulation)
    safe_outlinks = jnp.maximum(config.node_outlinks, 0)  # (n_nodes, max_out)
    outlink_valid = config.node_outlinks >= 0  # (n_nodes, max_out)
    route_match = (
        (next_link_ids[:, :, None] == safe_outlinks[None, :, :])
        & outlink_valid[None, :, :]
    ).astype(config.dtype)  # (n_dests, n_nodes, max_out)

    # Compact cumulative OD demand: only origin nodes to save memory
    origin_ids = _origin_ids(config)
    od_cum, od_cum_agg = _origin_cumulative_demand(params, config, origin_ids)

    # Slim params: od_demand_rate zeroed to free memory, demand_rate = per-origin OD demand sum
    slim_params = params._replace(
        demand_rate=jnp.sum(params.od_demand_rate[:, :n_dests, :], axis=1),
        od_demand_rate=jnp.zeros((config.n_nodes, 1, 1), dtype=config.dtype))

    # Initialize minimal carry (demand_queue_history in carry, not output)
    init_carry = AoNFwdCarry(
        cum_arrival=jnp.zeros((config.n_links, config.tsize + 1),
                               dtype=config.dtype),
        cum_departure=jnp.zeros((config.n_links, config.tsize + 1),
                                 dtype=config.dtype),
        demand_queue=jnp.zeros(config.n_nodes, dtype=config.dtype),
        absorbed_count=jnp.zeros(config.n_nodes, dtype=config.dtype),
        cum_arrival_d=jnp.zeros((_n_hist(config), config.n_links, n_dests),
                                 dtype=config.dtype),
        cum_departure_d_cur=jnp.zeros((config.n_links, n_dests),
                                       dtype=config.dtype),
        orig_out_d=jnp.zeros((origin_ids.shape[0], n_dests), dtype=config.dtype),
        demand_queue_history=jnp.zeros((config.n_nodes, config.tsize),
                                        dtype=config.dtype),
    )

    step_fn = functools.partial(
        _aon_simulation_step_fwd,
        params=slim_params, link_state=link_state, config=config,
        route_match=route_match, origin_ids=origin_ids,
        od_cum=od_cum, od_cum_agg=od_cum_agg)
    final_carry, _ = jax.lax.scan(step_fn, init_carry, jnp.arange(config.tsize))

    return _build_state_aon_fwd(final_carry, config, next_link_ids)


# ================================================================
# Explicit Path Assignment (route_choice="path") -- JAX differentiable
# ================================================================

def _fifo_lookup_slots(cum_agg, cum_item, values, item_row, n_per_row, t_max):
    """Per-slot (or per-path) cumulative counts at given ranks on aggregate curves.

    Sparse counterpart of ``_fifo_lookup_batch`` where each column ``i`` of
    time-major ``cum_item`` belongs to aggregate row ``item_row[i]``.
    Preserves exact tie and plateau derivative conservation via a single gather.

    Parameters
    ----------
    cum_agg : jnp.ndarray, (n_rows, T+1)
    cum_item : jnp.ndarray, (T+1, n_items)
    values : jnp.ndarray, (n_rows,)
    item_row : jnp.ndarray, (n_items,) int32
    n_per_row : jnp.ndarray, (n_rows,)
    t_max : jnp scalar int

    Returns
    -------
    jnp.ndarray, (n_items,)
    """
    n = cum_agg.shape[0]
    m = cum_item.shape[1]
    rows = jnp.arange(n)
    items = jnp.arange(m)
    j = jnp.clip(_fifo_search(cum_agg, values, t_max) - 1, 0, jnp.maximum(t_max - 1, 0))
    lo = cum_agg[rows, j]
    hi = cum_agg[rows, j + 1]
    valid = (hi - lo) > _FLAT_TOL
    frac_raw = jnp.where(valid, (values - lo) / jnp.where(valid, hi - lo, 1.0), 0.0)
    frac = jnp.clip(frac_raw, 0.0, 1.0)

    cols_2 = jnp.stack([j, j + 1], axis=-1)[item_row]
    both = cum_item[cols_2, items[:, None]]
    lo_s = both[:, 0]
    hi_s = both[:, 1]
    fi = frac[item_row]
    fi_raw = frac_raw[item_row]
    out = jnp.where(fi >= 1.0, hi_s, lo_s + fi * (hi_s - lo_s))

    p = jnp.maximum(_fifo_search(cum_agg, lo - _FLAT_TOL, t_max, right=False), 1)
    p_cols = jnp.stack([p - 1, p], axis=-1)[item_row]
    last = jax.lax.stop_gradient(cum_item[p_cols, items[:, None]])
    rise = last[:, 1] - last[:, 0]
    tot_row = jax.ops.segment_sum(rise, item_row, num_segments=n)
    tot_i = tot_row[item_row]
    eq_share = 1.0 / jnp.maximum(n_per_row[item_row], 1.0)
    share = jnp.where(tot_i > _FLAT_TOL, rise / jnp.where(tot_i > _FLAT_TOL, tot_i, 1.0), eq_share)
    lin = lo_s + fi_raw * (hi_s - lo_s) + jnp.where(valid[item_row], 0.0, (values - lo)[item_row] * share)
    return jax.lax.stop_gradient(out) + (lin - jax.lax.stop_gradient(lin))


def _cohort_segments_slots(cum_agg, cum_item, r0, r0_item, demands, item_row, dt, t_max, n_seg):
    """Split sending cohorts into grid-aligned FIFO segments for sparse path slots.

    Sparse counterpart of ``_cohort_segments_batch`` using a single combined
    gather from ``cum_item`` and exact tie-derivative rules.

    Parameters
    ----------
    cum_agg : jnp.ndarray, (n_rows, T+1)
    cum_item : jnp.ndarray, (T+1, n_items)
    r0 : jnp.ndarray, (n_rows,)
    r0_item : jnp.ndarray, (n_items,)
    demands : jnp.ndarray, (n_rows,)
    item_row : jnp.ndarray, (n_items,) int32
    dt : float
    t_max : jnp scalar int
    n_seg : int

    Returns
    -------
    ends : jnp.ndarray, (n_rows, n_seg)
    counts : jnp.ndarray, (n_items, n_seg)
    """
    K = int(n_seg)
    n = cum_agg.shape[0]
    m = cum_item.shape[1]
    rows = jnp.arange(n)
    items = jnp.arange(m)
    r1 = r0 + dt * demands
    j_max = jnp.maximum(t_max - 1, 0)
    j = jnp.clip(_fifo_search(cum_agg, r1, t_max) - 1, 0, j_max)
    j_prev = jnp.maximum(j - 1, 0)
    use_left = (j > 0) & (cum_agg[rows, j] == r1) & (cum_agg[rows, j] - cum_agg[rows, j_prev] > _FLAT_TOL)
    j = jnp.where(use_left, j_prev, j)
    lo = cum_agg[rows, j]
    hi = cum_agg[rows, j + 1]
    valid = (hi - lo) > _FLAT_TOL
    frac_raw = jnp.where(valid, (r1 - lo) / jnp.where(valid, hi - lo, 1.0), 0.0)
    frac = jnp.clip(frac_raw, 0.0, 1.0)
    cols = jnp.stack([j, j + 1], axis=-1)
    if K > 1:
        j0 = jnp.clip(_fifo_search(cum_agg, r0, t_max) - 1, 0, j_max)
        g = jnp.minimum(j0[:, None] + jnp.arange(K)[None, :], t_max)
        cols = jnp.concatenate([cols, g], axis=1)

    got = cum_item[cols[item_row], items[:, None]]
    lo_s = got[:, 0]
    hi_s = got[:, 1]
    fi = frac[item_row]
    fi_raw = frac_raw[item_row]
    out = jnp.where(fi >= 1.0, hi_s, lo_s + fi * (hi_s - lo_s))
    lin = lo_s + fi_raw * (hi_s - lo_s)
    end_s = jax.lax.stop_gradient(out) + (lin - jax.lax.stop_gradient(lin))
    if K == 1:
        return demands[:, None], _nonneg(end_s - r0_item)[:, None]
    grid_s = got[:, 2:]
    counts = _nonneg(
        jnp.concatenate([grid_s[:, 1:] - grid_s[:, :-1], (end_s - grid_s[:, -1])[:, None]], axis=1)
    )
    grid_rank = cum_agg[rows[:, None], g[:, 1:]]
    atol = _COUNT_ULPS * jnp.finfo(jnp.float32).eps * (jnp.abs(grid_rank) + jnp.abs(r0)[:, None]) / dt
    ends_pre = _nonneg(_tie_min_atol(demands[:, None], (grid_rank - r0[:, None]) / dt, atol))
    return jnp.concatenate([ends_pre, demands[:, None]], axis=1), counts


def _path_commodity_step(
    t_index,
    demands,
    supplies,
    state,
    cum_dep_cur,
    cum_arr_cur,
    ca_s_cur,
    params,
    config,
    pc,
    cum_arrival_full,
    cum_arrival_s,
    cum_departure_s_cur,
    orig_out_p,
    path_cum,
    orig_cum_agg,
    origin_ids,
    single_exit_origins,
    slots_per_link,
    paths_per_orig,
):
    """Node models and per-slot transfer of one path-specified timestep."""
    dt = config.deltat
    A = config.n_links
    N = config.n_nodes
    K_seg = int(config.fifo_segments)
    dtype = config.dtype
    n_orig = origin_ids.shape[0]

    n_out = config.node_n_outlinks[:, None]
    equal_split = jnp.where(jnp.arange(config.max_out)[None, :] < n_out, 1.0 / jnp.maximum(n_out, 1), 0.0)
    has_next = pc.slot_next >= 0
    nxt = jnp.maximum(pc.slot_next, 0)
    nxt_pos = jnp.maximum(pc.slot_next_outpos, 0)
    slot_end_node = config.link_end_node[pc.slot_link]
    exits = config.node_outlinks[origin_ids]
    safe_outlinks = jnp.maximum(config.node_outlinks, 0)
    outlink_valid = config.node_outlinks >= 0

    strict = config.node_fifo == "strict"
    if strict:
        ends_l, counts_s = _cohort_segments_slots(
            cum_arrival_full, cum_arrival_s, cum_dep_cur, cum_departure_s_cur, demands, pc.slot_link, dt, t_index, K_seg
        )
        to_out_l = (
            jnp.zeros((A, config.max_out, K_seg), dtype=dtype)
            .at[pc.slot_link, nxt_pos, :]
            .add(jnp.where(has_next[:, None], counts_s, 0.0))
            .transpose(0, 2, 1)
        )
        total_l = jax.ops.segment_sum(counts_s, pc.slot_link, num_segments=A)[:, :, None]
        equal_split_links = equal_split[config.link_end_node][:, None, :]
        tf_l = jnp.where(total_l > 1e-10, to_out_l / jnp.where(total_l > 1e-10, total_l, 1.0), equal_split_links)

        outflows = jnp.zeros(A, dtype=dtype)
        for ids, width_in, width_out in _fifo_node_groups(config):
            incoming = config.node_inlinks[ids, :width_in]
            outgoing = config.node_outlinks[ids, :width_out]
            valid_in = incoming >= 0
            idx = jnp.maximum(incoming, 0)
            ends = ends_l[idx] * valid_in[:, :, None]
            tf = tf_l[idx, :, :width_out] * valid_in[:, :, None, None]
            q = _inm_fifo_batch(
                ends,
                tf,
                params.merge_priority[idx],
                supplies[jnp.maximum(outgoing, 0)],
                params.flow_capacity[ids],
                valid_in,
                outgoing >= 0,
            )
            outflows = outflows.at[idx.ravel()].add((q * valid_in).ravel())

        ext_demand = params.demand_rate[origin_ids, t_index]
        dq = state.demand_queue[origin_ids]
        origin_demand = ext_demand + dq / dt
        if single_exit_origins:
            orig_flow = _single_exit_origin_flow(origin_demand, supplies[exits[:, 0]], params.flow_capacity[origin_ids])
        else:
            orig_r0 = jax.ops.segment_sum(orig_out_p, pc.path_origin_idx, num_segments=n_orig)
            ends_o, counts_p = _cohort_segments_slots(
                orig_cum_agg, path_cum, orig_r0, orig_out_p, origin_demand, pc.path_origin_idx, dt, t_index + 1, K_seg
            )
            to_out_o = (
                jnp.zeros((n_orig, config.max_out, K_seg), dtype=dtype)
                .at[pc.path_origin_idx, pc.path_first_outpos, :]
                .add(counts_p)
                .transpose(0, 2, 1)
            )
            total_o = jax.ops.segment_sum(counts_p, pc.path_origin_idx, num_segments=n_orig)[:, :, None]
            equal_split_orig = equal_split[origin_ids][:, None, :]
            tf_o = jnp.where(total_o > 1e-10, to_out_o / jnp.where(total_o > 1e-10, total_o, 1.0), equal_split_orig)
            alpha_o = jnp.ones((n_orig, 1), dtype=dtype)
            orig_flow = _inm_fifo_batch(
                ends_o[:, None],
                tf_o[:, None],
                alpha_o,
                supplies[jnp.maximum(exits, 0)],
                params.flow_capacity[origin_ids],
                jnp.ones_like(alpha_o, dtype=bool),
                exits >= 0,
            )[:, 0]
        new_dq = state.demand_queue.at[origin_ids].set(_nonneg(dq + (ext_demand - orig_flow) * dt))

        N_D_new = cum_dep_cur + dt * outflows
        cds_new = _fifo_lookup_slots(cum_arrival_full, cum_arrival_s, N_D_new, pc.slot_link, slots_per_link, t_index)
        out_s = (cds_new - cum_departure_s_cur) / dt

        orig_r0_cur = jax.ops.segment_sum(orig_out_p, pc.path_origin_idx, num_segments=n_orig)
        n_out_new = orig_r0_cur + dt * orig_flow
        out_p_new = _fifo_lookup_slots(orig_cum_agg, path_cum, n_out_new, pc.path_origin_idx, paths_per_orig, t_index + 1)
    else:
        send_s = _nonneg(ca_s_cur - cum_departure_s_cur)
        send_orig_p = _nonneg(path_cum[t_index + 1] - orig_out_p)

        link_send_tot = jax.ops.segment_sum(send_s, pc.slot_link, num_segments=A)
        link_to_out = (
            jnp.zeros((A, config.max_out), dtype=dtype)
            .at[pc.slot_link, nxt_pos]
            .add(jnp.where(has_next, send_s, 0.0))
        )
        node_send_tot = jax.ops.segment_sum(link_send_tot, config.link_end_node, num_segments=N)
        node_to_out = jax.ops.segment_sum(link_to_out, config.link_end_node, num_segments=N)

        orig_to_out = (
            jnp.zeros((n_orig, config.max_out), dtype=dtype)
            .at[pc.path_origin_idx, pc.path_first_outpos]
            .add(send_orig_p)
        )
        orig_send_tot = jax.ops.segment_sum(send_orig_p, pc.path_origin_idx, num_segments=n_orig)

        agg_to_out = node_to_out.at[origin_ids].add(orig_to_out)
        total_node = node_send_tot.at[origin_ids].add(orig_send_tot)
        pass_total = jnp.sum(agg_to_out, axis=1)

        abs_rat = jnp.where(
            total_node > 1e-10,
            jnp.clip(1.0 - pass_total / jnp.where(total_node > 1e-10, total_node, 1.0), 0.0, 1.0),
            0.0,
        )
        abs_rat = jnp.where(config.node_type == 0, 0.0, abs_rat)
        div_rat = jnp.where(
            pass_total[:, None] > 1e-10,
            agg_to_out / jnp.where(pass_total[:, None] > 1e-10, pass_total[:, None], 1.0),
            equal_split,
        )
        tf_coarse = jnp.broadcast_to(div_rat[:, None, :], (N, config.max_in, config.max_out))
        params_coarse = params._replace(
            diverge_ratios=div_rat,
            turning_fractions=tf_coarse,
            absorption_ratio=abs_rat,
        )

        inflows, outflows, new_dq, _ = compute_node_transfers(t_index, demands, supplies, state, params_coarse, config)
        orig_flow = jnp.sum(inflows[safe_outlinks[origin_ids]] * outlink_valid[origin_ids], axis=1)

        arr_for_slot = cum_arr_cur[pc.slot_link]
        ratio_s = jnp.where(arr_for_slot > 1e-10, ca_s_cur / jnp.maximum(arr_for_slot, 1e-10), 0.0)
        out_s = outflows[pc.slot_link] * ratio_s
        cds_new = cum_departure_s_cur + dt * out_s

        orig_tot_p = orig_send_tot[pc.path_origin_idx]
        share_p = jnp.where(orig_tot_p > 1e-15, send_orig_p / jnp.maximum(orig_tot_p, 1e-15), 0.0)
        send_raw_p = path_cum[t_index + 1] - orig_out_p
        out_p_new = orig_out_p + jnp.where(
            orig_tot_p > 1e-15,
            dt * orig_flow[pc.path_origin_idx] * share_p,
            send_raw_p - jax.lax.stop_gradient(send_raw_p),
        )

    orig_rate = (out_p_new - orig_out_p) / dt
    in_s = jnp.zeros(pc.n_slots, dtype=dtype).at[nxt].add(jnp.where(has_next, out_s, 0.0))
    in_s = in_s.at[pc.path_first_slot].add(orig_rate)
    link_in = jax.ops.segment_sum(in_s, pc.slot_link, num_segments=A)
    new_absorbed = state.absorbed_count + jax.ops.segment_sum(
        jnp.where(has_next, 0.0, out_s), slot_end_node, num_segments=N
    ) * dt
    return in_s, link_in, outflows, new_dq, new_absorbed, cds_new, out_p_new


def _path_simulation_step(
    carry,
    t_index,
    params,
    link_state,
    config,
    pc,
    origin_ids,
    path_cum,
    orig_cum_agg,
    single_exit_origins,
    slots_per_link,
    paths_per_orig,
):
    """One path-specified timestep for ``jax.lax.scan`` (windowed carry)."""
    dt = config.deltat
    W = config.window_size
    n_dests = max(config.n_dests, 1)
    fake_state = SimState(
        cum_arrival=carry.cum_arrival_w,
        cum_departure=carry.cum_departure_w,
        demand_queue=carry.demand_queue,
        absorbed_count=carry.absorbed_count,
        demand_queue_history=jnp.zeros((config.n_nodes, 1), dtype=config.dtype),
        cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        cum_departure_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        prev_next_link_ids=jnp.zeros((n_dests, config.n_nodes), dtype=jnp.int32),
    )

    demands = compute_demands(W, fake_state, link_state, params, config)
    supplies = compute_supplies(W, fake_state, link_state, params, config)

    ht, ht1 = _hist_indices(config, t_index)
    ca_s_cur = carry.cum_arrival_s[ht]
    in_s, link_in, outflows, new_dq, new_absorbed, cds_new, out_p_new = _path_commodity_step(
        t_index,
        demands,
        supplies,
        fake_state,
        carry.cum_departure_w[:, -1],
        carry.cum_arrival_w[:, -1],
        ca_s_cur,
        params,
        config,
        pc,
        carry.cum_arrival_full,
        carry.cum_arrival_s,
        carry.cum_departure_s_cur,
        carry.orig_out_p,
        path_cum,
        orig_cum_agg,
        origin_ids,
        single_exit_origins,
        slots_per_link,
        paths_per_orig,
    )

    new_ca_s = ca_s_cur + dt * in_s
    new_cum_arr = carry.cum_arrival_w[:, -1] + dt * link_in
    new_cum_dep = carry.cum_departure_w[:, -1] + dt * outflows

    new_carry = PathScanCarry(
        cum_arrival_w=jnp.concatenate([carry.cum_arrival_w[:, 1:], new_cum_arr[:, None]], axis=1),
        cum_departure_w=jnp.concatenate([carry.cum_departure_w[:, 1:], new_cum_dep[:, None]], axis=1),
        demand_queue=new_dq,
        absorbed_count=new_absorbed,
        cum_arrival_full=carry.cum_arrival_full.at[:, ht1].set(new_cum_arr),
        cum_arrival_s=carry.cum_arrival_s.at[ht1].set(new_ca_s),
        cum_departure_s_cur=cds_new,
        orig_out_p=out_p_new,
    )
    out = PathStepOutput(cum_arrival=new_cum_arr, cum_departure=new_cum_dep, demand_queue=new_dq)
    return new_carry, out


def _path_simulation_step_fwd(
    carry,
    t_index,
    params,
    link_state,
    config,
    pc,
    origin_ids,
    path_cum,
    orig_cum_agg,
    single_exit_origins,
    slots_per_link,
    paths_per_orig,
):
    """One path-specified timestep for forward-only ``jax.lax.scan``."""
    dt = config.deltat
    n_dests = max(config.n_dests, 1)
    state = SimState(
        cum_arrival=carry.cum_arrival,
        cum_departure=carry.cum_departure,
        demand_queue=carry.demand_queue,
        absorbed_count=carry.absorbed_count,
        demand_queue_history=jnp.zeros((config.n_nodes, 1), dtype=config.dtype),
        cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        cum_departure_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        prev_next_link_ids=jnp.zeros((n_dests, config.n_nodes), dtype=jnp.int32),
    )

    demands = compute_demands(t_index, state, link_state, params, config)
    supplies = compute_supplies(t_index, state, link_state, params, config)

    ht, ht1 = _hist_indices(config, t_index)
    ca_s_cur = carry.cum_arrival_s[ht]
    in_s, link_in, outflows, new_dq, new_absorbed, cds_new, out_p_new = _path_commodity_step(
        t_index,
        demands,
        supplies,
        state,
        carry.cum_departure[:, t_index],
        carry.cum_arrival[:, t_index],
        ca_s_cur,
        params,
        config,
        pc,
        carry.cum_arrival,
        carry.cum_arrival_s,
        carry.cum_departure_s_cur,
        carry.orig_out_p,
        path_cum,
        orig_cum_agg,
        origin_ids,
        single_exit_origins,
        slots_per_link,
        paths_per_orig,
    )

    new_ca_s = ca_s_cur + dt * in_s
    new_cum_arr = carry.cum_arrival[:, t_index] + dt * link_in
    new_cum_dep = carry.cum_departure[:, t_index] + dt * outflows

    new_carry = PathFwdCarry(
        cum_arrival=carry.cum_arrival.at[:, t_index + 1].set(new_cum_arr),
        cum_departure=carry.cum_departure.at[:, t_index + 1].set(new_cum_dep),
        demand_queue=new_dq,
        absorbed_count=new_absorbed,
        cum_arrival_s=carry.cum_arrival_s.at[ht1].set(new_ca_s),
        cum_departure_s_cur=cds_new,
        orig_out_p=out_p_new,
        demand_queue_history=carry.demand_queue_history.at[:, t_index].set(new_dq),
    )
    return new_carry, None


def simulate_path(params, config, differentiable=True, checkpoint_every=None):
    """Run LTM simulation with explicit path-specified traffic assignment (``route_choice="path"``).

    Supports differentiation with respect to both physical network parameters
    (``u``, ``kappa``, ``q_star``, capacities, merge priorities) and time-dependent
    path departure rates ``params.path_demand_rate``, as well as ``checkpoint_every``
    rematerialization and ``node_fifo`` in ``("strict", "coarse")``.

    Parameters
    ----------
    params : Params
        Must hold ``path_demand_rate`` of shape ``(n_paths, tsize)``.
    config : NetworkConfig
        Must hold ``path_config`` (built by ``world_to_jax`` when ``route_choice="path"``).
    differentiable : bool, optional
        If True (default), uses windowed carry compatible with ``jax.grad``.
        If False, uses memory-optimized forward-only carry without stacked outputs.
    checkpoint_every : int or None, optional
        Gradient checkpointing segment length in timesteps when ``differentiable=True``.

    Returns
    -------
    SimState
    """
    pc = config.path_config
    if pc is None:
        raise ValueError("simulate_path requires config.path_config (compile World with route_choice='path').")

    n_dests = max(config.n_dests, 1)
    if pc.n_paths == 0:
        zero_params = params._replace(demand_rate=jnp.zeros((config.n_nodes, config.tsize), dtype=config.dtype))
        return simulate(zero_params, config, differentiable=differentiable, checkpoint_every=checkpoint_every)

    dt = config.deltat
    link_state = compute_link_state(params, config)
    origin_ids = _origin_ids(config)
    n_orig = int(origin_ids.shape[0])
    n_hist = _n_hist(config)
    single_exit_origins = bool(
        np.all(np.asarray(config.node_n_outlinks)[np.asarray(config.node_type) == 0] == 1)
    )

    h = params.path_demand_rate
    path_cum = jnp.concatenate([jnp.zeros((1, pc.n_paths), dtype=config.dtype), jnp.cumsum(h.T, axis=0) * dt], axis=0)
    orig_cum_agg = jax.ops.segment_sum(path_cum.T, pc.path_origin_idx, num_segments=n_orig)
    demand_rate = jnp.zeros((config.n_nodes, config.tsize), dtype=config.dtype).at[pc.path_origin_node].add(h)
    params_sim = params._replace(
        demand_rate=demand_rate,
        od_demand_rate=jnp.zeros((config.n_nodes, 1, 1), dtype=config.dtype),
    )

    slots_per_link = jnp.bincount(pc.slot_link, length=config.n_links).astype(config.dtype)
    paths_per_orig = jnp.bincount(pc.path_origin_idx, length=max(n_orig, 1)).astype(config.dtype)

    if differentiable:
        W = config.window_size
        init_carry = PathScanCarry(
            cum_arrival_w=jnp.zeros((config.n_links, W + 1), dtype=config.dtype),
            cum_departure_w=jnp.zeros((config.n_links, W + 1), dtype=config.dtype),
            demand_queue=jnp.zeros(config.n_nodes, dtype=config.dtype),
            absorbed_count=jnp.zeros(config.n_nodes, dtype=config.dtype),
            cum_arrival_full=jnp.zeros((config.n_links, n_hist), dtype=config.dtype),
            cum_arrival_s=jnp.zeros((n_hist, pc.n_slots), dtype=config.dtype),
            cum_departure_s_cur=jnp.zeros(pc.n_slots, dtype=config.dtype),
            orig_out_p=jnp.zeros(pc.n_paths, dtype=config.dtype),
        )
        step_fn = functools.partial(
            _path_simulation_step,
            params=params_sim,
            link_state=link_state,
            config=config,
            pc=pc,
            origin_ids=origin_ids,
            path_cum=path_cum,
            orig_cum_agg=orig_cum_agg,
            single_exit_origins=single_exit_origins,
            slots_per_link=slots_per_link,
            paths_per_orig=paths_per_orig,
        )
        if checkpoint_every is None:
            final_carry, outputs = jax.lax.scan(step_fn, init_carry, jnp.arange(config.tsize))
        else:
            # Strict FIFO appends one row per timestep to the arrival histories and reads only written rows.
            write_once = ("cum_arrival_full", "cum_arrival_s") if config.node_fifo == "strict" else ()
            final_carry, outputs = _scan_with_checkpoint(
                lambda c, t, read: step_fn(read(c), t), init_carry, config.tsize, checkpoint_every, write_once)

        cum_arrival = jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype).at[:, 1:].set(
            outputs.cum_arrival.T
        )
        cum_departure = jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype).at[:, 1:].set(
            outputs.cum_departure.T
        )
        return SimState(
            cum_arrival=cum_arrival,
            cum_departure=cum_departure,
            demand_queue=final_carry.demand_queue,
            absorbed_count=final_carry.absorbed_count,
            demand_queue_history=outputs.demand_queue.T,
            cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
            cum_departure_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
            prev_next_link_ids=jnp.full((n_dests, config.n_nodes), -1, dtype=jnp.int32),
        )

    init_carry = PathFwdCarry(
        cum_arrival=jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype),
        cum_departure=jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype),
        demand_queue=jnp.zeros(config.n_nodes, dtype=config.dtype),
        absorbed_count=jnp.zeros(config.n_nodes, dtype=config.dtype),
        cum_arrival_s=jnp.zeros((n_hist, pc.n_slots), dtype=config.dtype),
        cum_departure_s_cur=jnp.zeros(pc.n_slots, dtype=config.dtype),
        orig_out_p=jnp.zeros(pc.n_paths, dtype=config.dtype),
        demand_queue_history=jnp.zeros((config.n_nodes, config.tsize), dtype=config.dtype),
    )
    step_fn_fwd = functools.partial(
        _path_simulation_step_fwd,
        params=params_sim,
        link_state=link_state,
        config=config,
        pc=pc,
        origin_ids=origin_ids,
        path_cum=path_cum,
        orig_cum_agg=orig_cum_agg,
        single_exit_origins=single_exit_origins,
        slots_per_link=slots_per_link,
        paths_per_orig=paths_per_orig,
    )
    final_carry, _ = jax.lax.scan(step_fn_fwd, init_carry, jnp.arange(config.tsize))
    return SimState(
        cum_arrival=final_carry.cum_arrival,
        cum_departure=final_carry.cum_departure,
        demand_queue=final_carry.demand_queue,
        absorbed_count=final_carry.absorbed_count,
        demand_queue_history=final_carry.demand_queue_history,
        cum_arrival_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        cum_departure_d=jnp.zeros((config.n_links, n_dests, 1), dtype=config.dtype),
        prev_next_link_ids=jnp.full((n_dests, config.n_nodes), -1, dtype=jnp.int32),
    )


def path_travel_times(state, params, config, path_links_pad=None):
    """Compute FIFO experienced travel times for all paths across all departure timesteps.
    Differentiable.

    Evaluates the Newell FIFO link exit table once over ``(n_links, tsize)`` and chains link traversal times backward over ``max_path_len`` with linear time-grid interpolation.
    Unused or emptied links return exact free-flow travel times.

    Follows the same travel-time definition as ``unsim_diff.travel_time``.
    Travel time is measured from entry into the upstream end of each path's first link at ``t_k = k * deltat``, so waiting time in the vertical demand queue at the origin node is not included.
    For vehicles that do not finish exiting before the simulation horizon ``tmax = tsize * deltat``, link exit times are truncated at the horizon ``tmax`` (returning a finite horizon-truncated value rather than ``inf``).

    Parameters
    ----------
    state : SimState
        Post-simulation state from ``simulate_path``, ``simulate_duo``, ``simulate_aon``, or ``simulate``.
    params : Params
    config : NetworkConfig
    path_links_pad : jnp.ndarray or sequence[sequence[int]] or None, optional
        Link index sequences of shape ``(n_paths, max_len)`` padded with -1, or a Python sequence of link-index lists.
        None (default) uses ``config.path_config.path_links_pad``.

    Returns
    -------
    jnp.ndarray, (n_paths, tsize)
        Experienced link-chain travel times (s) for first-link entries at ``t_k = k * deltat`` (excluding origin vertical-queue waiting time and truncated at ``tmax`` if not exited by ``tmax``).
    """
    if path_links_pad is None:
        if config.path_config is None:
            raise ValueError("path_links_pad must be provided when config.path_config is None.")
        pad = config.path_config.path_links_pad
    elif isinstance(path_links_pad, (list, tuple)):
        if len(path_links_pad) == 0:
            return jnp.zeros((0, config.tsize), dtype=config.dtype)
        max_l = max(len(p) for p in path_links_pad)
        arr = np.full((len(path_links_pad), max_l), -1, dtype=np.int32)
        for idx, p in enumerate(path_links_pad):
            arr[idx, : len(p)] = np.asarray(p, dtype=np.int32)
        pad = jnp.asarray(arr)
    else:
        pad = jnp.asarray(path_links_pad, dtype=jnp.int32)

    n_paths = int(pad.shape[0])
    K = int(config.tsize)
    if n_paths == 0 or pad.shape[1] == 0:
        return jnp.zeros((n_paths, K), dtype=config.dtype)

    dt = float(config.deltat)
    dtype = config.dtype
    ks = jnp.arange(K, dtype=dtype)
    tgrid = ks * dt
    ff = config.link_lengths / params.u
    tq = jax.vmap(invert_interp_1d)(state.cum_departure, state.cum_arrival[:, :K]) * dt
    E = _tie_max(tgrid[None, :] + ff[:, None], tq)
    lt = E - tgrid[None, :]

    j_raw = E / dt
    j = jnp.clip(j_raw, ks[None, :] + 1.0, float(K))
    i0 = jnp.clip(jnp.floor(j).astype(jnp.int32), 0, K - 1)
    f_clamped = j - i0.astype(dtype)
    in_bounds = (j_raw >= ks[None, :] + 1.0) & (j_raw <= float(K))
    f_raw = j_raw - jax.lax.stop_gradient(i0.astype(dtype))
    f = jnp.where(in_bounds, f_raw + jax.lax.stop_gradient(f_clamped - f_raw), f_clamped)

    valid = pad >= 0
    safe = jnp.maximum(pad, 0)
    ff_suffix = jnp.cumsum(jnp.where(valid, ff[safe], 0.0)[:, ::-1], axis=1)[:, ::-1]

    def body(R, pos):
        a = safe[:, pos]
        ii = i0[a]
        ff_w = f[a]
        nxt = lt[a] + jnp.take_along_axis(R, ii, axis=1) * (1.0 - ff_w) + jnp.take_along_axis(R, ii + 1, axis=1) * ff_w
        Rn = jnp.concatenate([nxt, ff_suffix[:, pos][:, None]], axis=1)
        return jnp.where(valid[:, pos][:, None], Rn, R), None

    R0 = jnp.zeros((n_paths, K + 1), dtype=dtype)
    R, _ = jax.lax.scan(body, R0, jnp.arange(pad.shape[1])[::-1])
    return R[:, :K]


# ================================================================
# DUO (Dynamic User Optimal) -- JAX differentiable
# ================================================================

def _compute_tt_avg_density(t_index, state, link_state, params, config):
    """Average-density method: k_avg = (N_U-N_D)/L -> FD -> tau = L/v."""
    n_on_link = state.cum_arrival[:, t_index] - state.cum_departure[:, t_index]
    k_avg = _nonneg(n_on_link) / config.link_lengths
    k_star = link_state.q_star / params.u
    # Use k_safe to prevent division-by-zero in backward pass.
    # jnp.where evaluates both branches, so 0 * grad(w*kappa/0) = NaN.
    k_safe = jnp.maximum(k_avg, 1e-10)
    v_cong = link_state.w * (params.kappa - k_safe) / k_safe
    v = jnp.where(k_avg <= k_star, params.u, v_cong)
    v = jnp.clip(v, 0.01, params.u)
    return config.link_lengths / v


def _compute_tt_multipoint(t_index, state, link_state, params, config,
                            n_segments=10):
    """Multi-point spatial integration: tau = sum(dx / v_i) from N(t,x) curves."""
    L = config.link_lengths
    dx = L / n_segments
    k_star = link_state.q_star / params.u

    total_tt = jnp.zeros(config.n_links, dtype=config.dtype)

    for i in range(n_segments):
        frac0 = i / n_segments
        frac1 = (i + 1) / n_segments

        t_free0 = t_index * 1.0 - frac0 * link_state.offset_u
        N_free0 = interp_batch(state.cum_arrival, jnp.clip(t_free0, 0.0, config.tsize))
        t_cong0 = t_index * 1.0 - (1.0 - frac0) * link_state.offset_w
        N_cong0 = interp_batch(state.cum_departure, jnp.clip(t_cong0, 0.0, config.tsize)) + params.kappa * L * (1.0 - frac0)
        N0 = _tie_min(N_free0, N_cong0)

        t_free1 = t_index * 1.0 - frac1 * link_state.offset_u
        N_free1 = interp_batch(state.cum_arrival, jnp.clip(t_free1, 0.0, config.tsize))
        t_cong1 = t_index * 1.0 - (1.0 - frac1) * link_state.offset_w
        N_cong1 = interp_batch(state.cum_departure, jnp.clip(t_cong1, 0.0, config.tsize)) + params.kappa * L * (1.0 - frac1)
        N1 = _tie_min(N_free1, N_cong1)

        k_seg = _nonneg((N0 - N1) / dx)

        is_free = k_seg <= k_star
        v_cong = jnp.where(k_seg > 1e-10,
                            link_state.w * (params.kappa - k_seg) / k_seg, params.u)
        v = jnp.where(is_free, params.u, v_cong)
        v = jnp.clip(v, 0.01, params.u)

        total_tt = total_tt + dx / v

    return total_tt


def compute_instantaneous_tt(t_index, state, link_state, params, config,
                              method="multipoint"):
    """Compute instantaneous travel time for all links.

    Parameters
    ----------
    t_index : int
    state : SimState
    link_state : LinkState
    params : Params
    config : NetworkConfig
    method : str
        "avg_density" -- k_avg=(N_U-N_D)/L -> FD -> tau=L/v.
        "multipoint" -- spatial integration with N(t,x) curves (default).

    Returns
    -------
    jnp.ndarray, (n_links,)
        Instantaneous travel time per link (s).
    """
    if method == "avg_density":
        return _compute_tt_avg_density(t_index, state, link_state, params, config)
    return _compute_tt_multipoint(t_index, state, link_state, params, config)


def bellman_ford_reverse(link_tt, dest_id, config):
    """Reverse Bellman-Ford from one or more destinations.

    The values are those of ``_bellman_ford_relax``.
    The derivative of ``dist`` with respect to ``link_tt`` is not taken through the relaxation iterations: the tangent of ``dist[n]`` is the sum of the tangents of ``link_tt`` along the path from ``n`` to the destination in the returned tree ``next_link_id``, accumulated by pointer doubling.
    This rule is linear in the tangent, so forward mode, reverse mode and higher orders are all available.
    It equals the derivative of the iterations when the iterations have converged and no equal-cost paths exist; at equal-cost paths it follows the single path of the returned tree.

    Parameters
    ----------
    link_tt : jnp.ndarray, (n_links,) or (n_dests, n_links)
        Positive link travel times, shared or one row per destination.
    dest_id : int or jnp.ndarray, (n_dests,)
        Destination node ID or vector of IDs.
    config : NetworkConfig

    Returns
    -------
    dist : jnp.ndarray, (..., n_nodes) float
        Shortest distance from each node to destination.
    next_link_id : jnp.ndarray, (..., n_nodes) int32
        For each node, the link ID to take toward dest.
        -1 if unreachable.
    """
    # The tree is acyclic for positive link_tt, so its depth is below n_nodes
    n_rounds = max(1, int(np.ceil(np.log2(config.n_nodes))))

    @jax.custom_jvp
    def bf(link_tt, dest_id):
        return _bellman_ford_relax(link_tt, dest_id, config)

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def tree_sum(pred, tangent):
        """Sum cost tangents along each path, rebuilding successor indices in the backward pass.

        Parameters
        ----------
        pred : jnp.ndarray, (..., n_nodes)
            Next link toward each destination.
        tangent : jnp.ndarray, (..., n_links)
            Shared or destination-specific link cost tangents.

        Returns
        -------
        jnp.ndarray, (..., n_nodes)
            Distance tangents in the same order as pred.
        """
        valid = pred >= 0
        safe_pred = jnp.maximum(pred, 0)
        edge = tangent[safe_pred] if tangent.ndim == 1 else jnp.take_along_axis(tangent, safe_pred, axis=1)
        acc = jnp.where(valid, edge, 0.0)
        succ = jnp.where(valid, config.link_end_node[safe_pred], jnp.arange(config.n_nodes))
        for _ in range(n_rounds):
            acc = acc + jnp.take_along_axis(acc, succ, axis=-1)
            succ = jnp.take_along_axis(succ, succ, axis=-1)
        return acc

    @bf.defjvp
    def bf_jvp(primals, tangents):
        dist, pred = bf(*primals)
        return (dist, pred), (tree_sum(pred, tangents[0]), np.zeros(pred.shape, dtype=jax.dtypes.float0))

    return bf(link_tt, jnp.asarray(dest_id))


def _bellman_ford_relax(link_tt, dest_id, config):
    """Relaxation iterations of reverse Bellman-Ford.

    Reduce over outgoing slots, retaining the previous tree on equal distances.
    Keep destinations contiguous so each downstream node lookup reads a row.

    Parameters
    ----------
    link_tt : jnp.ndarray, (n_links,) or (n_dests, n_links)
        Link travel times.
    dest_id : int or jnp.ndarray, (n_dests,)
        Destination node ID or vector of IDs.
    config : NetworkConfig

    Returns
    -------
    dist : jnp.ndarray, (..., n_nodes) float
        Shortest distance from each node to destination.
    next_link_id : jnp.ndarray, (..., n_nodes) int32
        For each node, the link ID to take toward dest.
        -1 if unreachable.
    """
    INF = 1e15
    dist = jnp.where(jnp.arange(config.n_nodes)[:, None] == dest_id, 0.0, INF).astype(config.dtype)
    pred = jnp.full(dist.shape, -1, dtype=jnp.int32)

    links = config.node_outlinks
    safe = jnp.maximum(links, 0)
    ends = config.link_end_node[safe]
    costs = link_tt[safe][..., None] if link_tt.ndim == 1 else link_tt.T[safe]
    links = links[..., None]

    def relax_iteration(carry, _):
        dist, pred = carry
        new_dist = jnp.where(links >= 0, dist[ends] + costs, jnp.inf)
        best_dist = jnp.min(new_dist, axis=1)
        improved = best_dist < dist
        # Among simultaneous improvements the lowest link ID wins, independent of slot order.
        achieved = new_dist <= best_dist[:, None] + 1e-12
        best_pred = jnp.min(jnp.where(achieved, links, config.n_links), axis=1)
        pred = jnp.where(improved, best_pred, pred)
        dist = jnp.where(improved, best_dist, dist)

        return (dist, pred), None

    # Road networks are roughly planar: diameter ~ sqrt(n), so limit iterations (same bound as World._duo_shortest_trees)
    max_iter = int(config.n_nodes**0.5) + 10
    (dist, pred), _ = jax.lax.scan(relax_iteration, (dist, pred), None, length=max_iter, unroll=8)
    if jnp.ndim(dest_id) == 0:
        return dist[:, 0], pred[:, 0]
    return dist.T, pred.T


def bellman_ford_all_dests(link_tt, config):
    """Compute shortest path trees for all destinations.

    Parameters
    ----------
    link_tt : jnp.ndarray, (n_links,) or (n_dests, n_links)
        Link costs, common to all destinations or one row per destination.
    config : NetworkConfig

    Returns
    -------
    dists : jnp.ndarray, (n_dests, n_nodes) float
        Shortest distances from each node to each destination.
    next_link_ids : jnp.ndarray, (n_dests, n_nodes) int32
    """
    return bellman_ford_reverse(link_tt, config.dest_node_ids, config)


def _duo_route_tt(t_index, link_tt, tt_sum, config):
    """Link travel times used by the DUO route choice and the updated running sum.

    With ``config.tt_average`` the route choice at a route update step uses the mean of the instantaneous link travel times of the steps after the previous route update up to and including the current step (``route_update_interval`` samples; one sample at t_index = 0).
    Otherwise it uses the instantaneous travel times of the current step.

    Parameters
    ----------
    t_index : jnp scalar int
    link_tt : jnp.ndarray, (n_links,)
        Instantaneous link travel times of the current step.
    tt_sum : jnp.ndarray, (n_links,)
        Sum of the instantaneous link travel times of the steps since the last route update.
    config : NetworkConfig

    Returns
    -------
    route_tt : jnp.ndarray, (n_links,)
        Travel times for the route choice.
        Only valid at route update steps when averaging.
    new_tt_sum : jnp.ndarray, (n_links,)
    """
    if not config.tt_average:
        return link_tt, tt_sum
    acc = tt_sum + link_tt
    n_samples = jnp.where(t_index == 0, 1, config.route_update_interval)
    is_update = (t_index % config.route_update_interval) == 0
    return acc / n_samples, jnp.where(is_update, 0.0, acc)


def _link_outlink_slot(config):
    """Outlink slot index of each link at its start node.

    Parameters
    ----------
    config : NetworkConfig

    Returns
    -------
    jnp.ndarray, (n_links,) int32
        Slot index k such that ``config.node_outlinks[link_start_node[l], k] == l``.
    """
    out = config.node_outlinks
    return jnp.argmax(out[config.link_start_node] == jnp.arange(config.n_links)[:, None], axis=1)


def _slot_route_prob(route_prob, config, node_ids):
    """Link branching probabilities in the routing layout of the given nodes.

    Parameters
    ----------
    route_prob : jnp.ndarray, (n_links, n_dests)
    config : NetworkConfig
    node_ids : jnp.ndarray, (n,) int

    Returns
    -------
    jnp.ndarray, (n, max_out, n_dests)
        P[i, k, d] = route_prob[node_outlinks[node_ids[i], k], d].
        Padding slots take an appended zero row instead of a mask, so no mask is kept for the gradient.
    """
    prob = jnp.concatenate([route_prob, jnp.zeros((1, route_prob.shape[1]), dtype=route_prob.dtype)])
    outlinks = jnp.where(config.node_outlinks >= 0, config.node_outlinks, config.n_links)
    return prob[outlinks[node_ids]]


# ================================================================
# Node-based recursive logit ("duo_rl")
# ================================================================

def _rl_is_dest(config):
    """is_dest[n, s] = node n is destination s.
    (n_nodes, n_dests) bool."""
    return jnp.arange(config.n_nodes)[:, None] == config.dest_node_ids[None, :]


_RL_UNROLL = 5  # unrolled iterations of the soft Bellman and adjoint loops (fewer kernel launches on GPU)


def _rl_outlink_pad(config):
    """Padded outlink layout (node, slot) of the recursive logit.

    The per-node reductions run on this layout as gathers and sums over the slots, which XLA fuses, instead of scatters over the links.

    Returns
    -------
    safe : jnp.ndarray, (n_nodes, max_out) int32
        Link of each slot (0 for padding).
    valid : jnp.ndarray, (n_nodes, max_out, 1) bool
        Slot holds a link.
    end : jnp.ndarray, (n_nodes, max_out) int32
        End node of the link of each slot.
    slot : jnp.ndarray, (n_links,) int32
        Slot of each link at its start node.
    """
    out = config.node_outlinks
    safe = jnp.maximum(out, 0)
    return safe, (out >= 0)[:, :, None], config.link_end_node[safe], _link_outlink_slot(config)


def _rl_forward(cost_eff, config):
    """Branching probabilities of the recursive logit by finite soft Bellman iteration.

    V[s, s] = 0 and V[n, s] = -tau * log sum_{o in out(n)} exp(-(cost_eff[o, s] + V[end(o), s]) / tau), iterated ``config.rl_n_iter`` times from V = 1e15 (unreachable sentinel).
    Nodes whose outlinks all lead to unreachable nodes stay at the sentinel.
    Then p[o, s] = softmax over out(start(o)) of -(cost_eff[o, s] + V[end(o), s]) / tau.
    No gradient flows through this function (see ``rl_route_prob``).

    Parameters
    ----------
    cost_eff : jnp.ndarray, (n_links, n_dests)
        Effective link costs (generalized cost + backtrack penalty).
    config : NetworkConfig

    Returns
    -------
    jnp.ndarray, (n_links, n_dests)
    """
    INF = 1e15
    tau = config.logit_temperature
    safe, valid, end, slot = _rl_outlink_pad(config)
    is_dest = _rl_is_dest(config)
    c_pad = cost_eff[safe]  # (n_nodes, max_out, n_dests)

    def node_logsumexp(V):
        # qmin: min link value Q over the outlinks (inf for nodes without outlinks); z: sum of e = exp(-(Q - qmin) / tau)
        # Q is normalized before the division by tau: Q - qmin is exactly 0 at the min link, so e = 1 and z >= 1 there.
        # Normalizing the logits -Q / tau instead lets XLA CPU contract the product and the subtraction into an FMA, which leaves a rounding residual that overflows exp at Q = 1e15.
        Q = jnp.where(valid, c_pad + V[end], jnp.inf)
        qmin = jnp.min(Q, axis=1)
        e = jnp.where(valid, jnp.exp(-(Q - jnp.where(jnp.isfinite(qmin), qmin, 0.0)[:, None]) / tau), 0.0)
        return qmin, jnp.sum(e, axis=1), e

    def body(V, _):
        qmin, z, _ = node_logsumexp(V)
        V_new = qmin - tau * jnp.log(z)
        V_new = jnp.where(jnp.isfinite(V_new), jnp.minimum(V_new, INF), INF)
        return jnp.where(is_dest, 0.0, V_new), None

    V0 = jnp.where(is_dest, 0.0, INF).astype(cost_eff.dtype)
    V, _ = jax.lax.scan(body, V0, None, length=config.rl_n_iter, unroll=_RL_UNROLL)
    _, z, e = node_logsumexp(V)
    p_pad = e / jnp.where(z > 0, z, 1.0)[:, None]  # z = 0 only at nodes without outlinks
    p = p_pad[config.link_start_node, slot]
    return jnp.where(is_dest[config.link_start_node], 0.0, p)


def _rl_backward(p, pbar, config):
    """Vector-Jacobian product of the recursive logit probabilities with respect to the effective costs.

    Implicit differentiation at the fixed point: the softmax Jacobian gives the gradient Qbar of the link values Q = cost_eff + V[end]; the adjoint of the value function follows the linear iteration lam[n] = g[n] + gamma * sum_{o in in(n)} p[o] * lam[start(o)] with g[n] = sum_{o in in(n)} Qbar[o], run ``config.rl_n_iter`` times with damping ``config.rl_gamma_adj`` (1: exact at the fixed point).

    Parameters
    ----------
    p : jnp.ndarray, (n_links, n_dests)
        Branching probabilities of the forward pass.
    pbar : jnp.ndarray, (n_links, n_dests)
        Gradient with respect to ``p``.
    config : NetworkConfig

    Returns
    -------
    jnp.ndarray, (n_links, n_dests)
        Gradient with respect to the effective link costs.
    """
    tau = config.logit_temperature
    start = config.link_start_node
    safe_out, out_valid, _, _ = _rl_outlink_pad(config)
    safe_in = jnp.maximum(config.node_inlinks, 0)  # (n_nodes, max_in)
    in_valid = (config.node_inlinks >= 0)[:, :, None]
    is_dest = _rl_is_dest(config)
    inner = jnp.sum(jnp.where(out_valid, (p * pbar)[safe_out], 0.0), axis=1)  # (n_nodes, n_dests)
    Qbar = -(p / tau) * (pbar - inner[start])
    Qbar = jnp.where(is_dest[start], 0.0, Qbar)
    g = jnp.where(is_dest, 0.0, jnp.sum(jnp.where(in_valid, Qbar[safe_in], 0.0), axis=1))
    p_in = jnp.where(in_valid, p[safe_in], 0.0)  # (n_nodes, max_in, n_dests)
    start_in = start[safe_in]

    def body(lam, _):
        lam_new = g + config.rl_gamma_adj * jnp.sum(p_in * lam[start_in], axis=1)
        return jnp.where(is_dest, 0.0, lam_new), None

    lam, _ = jax.lax.scan(body, g, None, length=config.rl_n_iter, unroll=_RL_UNROLL)
    return Qbar + p * lam[start]


def rl_route_prob(link_cost, config):
    """Recursive logit branching probabilities with an implicit-function-theorem gradient.

    The primal iterates the soft Bellman equation without an AD tape.
    The JVP transposes the linear map from probability cotangents to cost cotangents in ``_rl_backward``.
    Both modes use the same finite iteration and damping, so they approximate the fixed-point derivative.
    The backtrack penalty ``config.rl_pi`` is a constant.

    Parameters
    ----------
    link_cost : jnp.ndarray, (n_links,) or (n_dests, n_links)
        Generalized link costs (travel time + toll), common to all destinations or one row per destination.
    config : NetworkConfig

    Returns
    -------
    jnp.ndarray, (n_links, n_dests)
        p[o, s]: fraction of destination-s traffic at node start(o) that takes link o.
    """
    cost_ls = link_cost[:, None] if link_cost.ndim == 1 else link_cost.T
    cost_eff = cost_ls + config.rl_pi

    @jax.custom_jvp
    def prob(c):
        return _rl_forward(c, config)

    @functools.partial(jax.checkpoint, prevent_cse=False)
    def tangent(p, dc):
        """Apply the transposed adjoint, saving only p for reverse mode.

        Parameters
        ----------
        p, dc : jnp.ndarray, (n_links, n_dests)
            Branching probabilities and effective cost tangents.

        Returns
        -------
        jnp.ndarray, (n_links, n_dests)
            Branching probability tangents.
        """
        # The adjoint is linear in pbar, so its derivative at zero is the adjoint itself.
        _, transpose = jax.vjp(lambda pbar: _rl_backward(p, pbar, config), jnp.zeros_like(p))
        return transpose(dc)[0]

    @prob.defjvp
    def prob_jvp(primals, tangents):
        p = prob(*primals)
        return p, tangent(p, tangents[0])

    return prob(cost_eff)


def _duo_route_update(t_state, t_index, state, tt_sum, params, link_state, config, grad_damping=1.0):
    """Route choice of the route-update interval that starts at ``t_index``.

    The route-choice travel times (instantaneous, or averaged with ``config.tt_average``) plus the toll of the interval give the link costs.
    Bellman-Ford on them gives the trees and distances that the routing matrices are built from; "duo_rl" gives the recursive logit branching probabilities instead.
    The result is used unchanged for every timestep of the interval.

    Parameters
    ----------
    t_state : int or jnp scalar int
        Index of the current time in the cumulative arrays of ``state`` (``config.window_size`` for a windowed state, ``t_index`` for a full-history state).
    t_index : jnp scalar int
        Absolute timestep index of the start of the interval.
    state : SimState
    tt_sum : jnp.ndarray, (n_links,)
        Sum of the instantaneous link travel times of the steps since the last route update.
    params : Params
    link_state : LinkState
    config : NetworkConfig
    grad_damping : float, optional
        Factor of the derivative of the instantaneous link travel times (see ``simulate_duo``).

    Returns
    -------
    next_link_ids : jnp.ndarray or None, (n_dests, n_nodes) int32
        Shortest path trees (None in "duo_rl").
    route_match : jnp.ndarray, (n_dests, n_nodes, max_out)
    route_prob : jnp.ndarray or None, (n_links, n_dests)
        Branching probabilities in link order for logit and recursive logit.
    new_tt_sum : jnp.ndarray, (n_links,)
    """
    link_tt = _damp_tangent(compute_instantaneous_tt(t_state, state, link_state, params, config,
                                                     method=config.tt_method), grad_damping)
    link_tt, new_tt_sum = _duo_route_tt(t_index, link_tt, tt_sum, config)
    toll_step = jnp.minimum(
        t_index // config.toll_step_size,
        config.n_toll_steps - 1
    )
    link_cost = link_tt + params.toll[..., toll_step]  # (n_links,), or (n_dests, n_links) for a destination-specific toll
    if config.use_rl:
        route_prob = rl_route_prob(link_cost, config)
        return None, _duo_route_match(None, None, link_cost, config, route_prob), route_prob, new_tt_sum
    dists, next_link_ids = bellman_ford_all_dests(link_cost, config)
    if not config.use_logit:
        # Stop gradient on distances when not used for logit routing
        dists = jax.lax.stop_gradient(dists)
    route_match = _duo_route_match(next_link_ids, dists, link_cost, config)
    route_prob = None
    if config.use_logit:
        slot = _link_outlink_slot(config)
        route_prob = route_match[:, config.link_start_node, slot].T
    return next_link_ids, route_match, route_prob, new_tt_sum


def _duo_step_tt_sum(t_index, t_state, state, tt_sum, params, link_state, config, grad_damping=1.0):
    """Running sum of the instantaneous link travel times after one timestep (``config.tt_average`` only).

    At the first timestep of an interval ``_duo_route_update`` has already reset ``tt_sum`` to zero, and ``_duo_route_tt`` returns zero again there, as in a route update step.

    Parameters
    ----------
    t_index : jnp scalar int
    t_state : int or jnp scalar int
        Index of the current time in the cumulative arrays of ``state``.
    state : SimState
    tt_sum : jnp.ndarray, (n_links,)
    params : Params
    link_state : LinkState
    config : NetworkConfig
    grad_damping : float, optional
        Factor of the derivative of the instantaneous link travel times (see ``simulate_duo``).

    Returns
    -------
    jnp.ndarray, (n_links,)
    """
    if not config.tt_average:
        return tt_sum
    link_tt = _damp_tangent(compute_instantaneous_tt(t_state, state, link_state, params, config,
                                                     method=config.tt_method), grad_damping)
    return _duo_route_tt(t_index, link_tt, tt_sum, config)[1]


def _scan_route_intervals(update_fn, step_fn, init_carry, config, checkpoint_every=None, write_once=()):
    """Run the DUO time loop as a scan over route-update intervals with a scan over timesteps inside.

    Routes change only every ``config.route_update_interval`` timesteps.
    Computing them in the outer loop keeps the travel-time, Bellman-Ford and routing-matrix computations, and their reverse-mode residuals, out of the timesteps without a route update.

    Parameters
    ----------
    update_fn : callable
        ``(carry, t_index) -> (carry, route)``, called at the first timestep of each interval.
        ``route`` holds the route choice of the interval.
    step_fn : callable
        ``(carry, t_index, route) -> (carry, output)``, one timestep.
    init_carry : NamedTuple
    config : NetworkConfig
    checkpoint_every : int or None, optional
        Gradient checkpointing segment length in timesteps.
        If it is at least one interval, it is rounded down to whole intervals and the segments contain the route updates.
        If it is shorter than an interval, each interval is one segment, and the timesteps inside it are split into segments of this length.
    write_once : tuple of str, optional
        Names of the write-once fields of the carry (see ``_scan_with_checkpoint``).

    Returns
    -------
    (final_carry, outputs)
        ``outputs`` is stacked over the ``config.tsize`` timesteps.
    """
    if checkpoint_every is not None:
        checkpoint_every = int(checkpoint_every)
        if checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be a positive integer")
    tsize = config.tsize
    interval = min(config.route_update_interval, tsize)
    n_full = tsize // interval

    def run_interval(carry, t_start, n_steps, read=_WriteOnceReader()):
        carry, route = update_fn(read(carry), t_start)

        def step(c, t, read=read):
            return step_fn(read(c), t_start + t, route)

        if checkpoint_every is None:
            return jax.lax.scan(step, carry, jnp.arange(n_steps))
        return _scan_with_checkpoint(step, carry, n_steps, checkpoint_every, write_once, read)

    def full_interval(carry, i, read=_WriteOnceReader()):
        return run_interval(carry, i * interval, interval, read)

    if checkpoint_every is None:
        carry, outputs = jax.lax.scan(full_interval, init_carry, jnp.arange(n_full))
    else:
        carry, outputs = _scan_with_checkpoint(
            full_interval, init_carry, n_full, max(checkpoint_every // interval, 1), write_once)
    # (n_full, interval, ...) -> (n_full * interval, ...)
    outputs = jax.tree_util.tree_map(
        lambda x: x.reshape((n_full * interval,) + x.shape[2:]), outputs)

    n_rem = tsize - n_full * interval
    if n_rem > 0:
        carry, out_rem = run_interval(carry, n_full * interval, n_rem)
        outputs = jax.tree_util.tree_map(
            lambda a, b: jnp.concatenate([a, b], axis=0), outputs, out_rem)

    return carry, outputs


def duo_simulation_step(carry, t_index, params, link_state, config,
                        origin_ids, od_cum, od_cum_agg, route_match, route_prob=None, grad_damping=1.0):
    """One DUO timestep for jax.lax.scan (windowed carry).

    Parameters
    ----------
    carry : ScanCarry
    t_index : jnp scalar int (absolute timestep index)
    params : Params
        ``demand_rate`` must be the per-origin sum of ``od_demand_rate``.
    link_state : LinkState
    config : NetworkConfig
    origin_ids : jnp.ndarray, (n_origins,) int32
    od_cum : jnp.ndarray, (tsize+1, n_origins, n_dests)
    od_cum_agg : jnp.ndarray, (n_origins, tsize+1)
        Cumulative OD demand curves from ``_origin_cumulative_demand``.
    route_match : jnp.ndarray, (n_dests, n_nodes, max_out)
        Routing matrices of the current route-update interval from ``_duo_route_update``.
    route_prob : jnp.ndarray or None, (n_links, n_dests)
        Link probabilities of the current route-update interval for logit and recursive logit.
    grad_damping : float, optional
        Factor of the derivatives of the supplies and the instantaneous link travel times (see ``simulate_duo``).

    Returns
    -------
    (new_carry, StepOutput)
    """
    dt = config.deltat
    W = config.window_size

    # Build fake SimState backed by the sliding window
    fake_state = _make_fake_state(carry, config)

    # LTM demands/supplies (W = "current time" in window coords)
    demands = compute_demands(W, fake_state, link_state, params, config)
    supplies = _damp_tangent(compute_supplies(W, fake_state, link_state, params, config), grad_damping)

    # Running sum of travel times for the next route update (tt_average only)
    new_tt_sum = _duo_step_tt_sum(t_index, W, fake_state, carry.tt_sum, params, link_state, config, grad_damping)

    # Node models, FIFO departures by destination, routing
    ht, ht1 = _hist_indices(config, t_index)
    ca_d_cur = carry.cum_arrival_d[ht]
    inflow_d, outflow_d, outflows, new_dq, new_absorbed, cd_new, out_new = _duo_commodity_step(
        t_index, demands, supplies, fake_state, carry.cum_departure_w[:, -1],
        carry.cum_arrival_w[:, -1], ca_d_cur, params,
        config, route_match, carry.cum_arrival_full, carry.cum_arrival_d,
        carry.cum_departure_d_cur, carry.orig_out_d, od_cum, od_cum_agg, origin_ids, route_prob)

    # Update cumulative counts (sliding window and full history)
    new_cum_arr_d = ca_d_cur + dt * inflow_d
    new_cum_arr = carry.cum_arrival_w[:, -1] + dt * jnp.sum(inflow_d, axis=1)
    new_cum_dep = carry.cum_departure_w[:, -1] + dt * outflows

    new_arr_w = jnp.concatenate(
        [carry.cum_arrival_w[:, 1:], new_cum_arr[:, None]], axis=1)
    new_dep_w = jnp.concatenate(
        [carry.cum_departure_w[:, 1:], new_cum_dep[:, None]], axis=1)

    new_carry = ScanCarry(
        cum_arrival_w=new_arr_w,
        cum_departure_w=new_dep_w,
        demand_queue=new_dq,
        absorbed_count=new_absorbed,
        cum_arrival_full=carry.cum_arrival_full.at[:, ht1].set(new_cum_arr),
        cum_arrival_d=carry.cum_arrival_d.at[ht1].set(new_cum_arr_d),
        cum_departure_d_cur=cd_new,
        orig_out_d=out_new,
        prev_next_link_ids=carry.prev_next_link_ids,
        tt_sum=new_tt_sum,
    )

    output = StepOutput(
        inflow_rates=jnp.sum(inflow_d, axis=1),
        outflow_rates=outflows,
        demand_queue=new_dq,
        inflow_d=inflow_d,
        outflow_d=outflow_d,
    )
    return new_carry, output


@jax.custom_jvp
def _route_softmax(logits):
    """Normalize logit utilities along the outlink axis.

    Parameters
    ----------
    logits : jnp.ndarray
        Utilities with outlinks on the last axis.

    Returns
    -------
    jnp.ndarray
        Outlink probabilities of the same shape.
    """
    return jax.nn.softmax(logits, axis=-1)


@_route_softmax.defjvp
def _route_softmax_jvp(primals, tangents):
    """Keep only the probabilities for differentiation.

    Saving the exponentials and their sum separately changes the GPU reduction order between the forward and rematerialized softmax on Chicago-Sketch.

    Parameters
    ----------
    primals, tangents : tuple
        Logits and their perturbations, each in a one-element tuple.

    Returns
    -------
    tuple
        Probabilities and their directional derivatives.
    """
    p = _route_softmax(primals[0])
    dx = tangents[0]
    return p, p * (dx - jnp.sum(p * dx, axis=-1, keepdims=True))


def _duo_route_match(next_link_ids, dists, link_cost, config, route_prob=None):
    """Routing matrices route_match[d, n, o]: fraction of destination-d flow leaving node n through outlink o.

    Hard routing follows the shortest path trees.
    Logit routing uses softmax of -(link cost + distance from the outlink's end node) / temperature.
    Recursive logit routing gathers the link branching probabilities ``route_prob``.

    Parameters
    ----------
    next_link_ids : jnp.ndarray, (n_dests, n_nodes) int32
    dists : jnp.ndarray, (n_dests, n_nodes)
    link_cost : jnp.ndarray, (n_links,) or (n_dests, n_links)
    config : NetworkConfig
    route_prob : jnp.ndarray or None, (n_links, n_dests)
        Recursive logit branching probabilities (``config.use_rl`` only).

    Returns
    -------
    jnp.ndarray, (n_dests, n_nodes, max_out)
    """
    safe_outlinks = jnp.maximum(config.node_outlinks, 0)  # (n_nodes, max_out)
    outlink_valid = config.node_outlinks >= 0  # (n_nodes, max_out)

    if config.use_rl:
        return _slot_route_prob(route_prob, config, jnp.arange(config.n_nodes)).transpose(2, 0, 1)

    if config.use_logit:
        # Soft logit routing: cost_via_outlink = link_cost + dist_to_dest_from_end_node
        outlink_end_nodes = config.link_end_node[safe_outlinks]  # (n_nodes, max_out)
        safe_end_nodes = jnp.maximum(outlink_end_nodes, 0)
        dist_from_end = dists[:, safe_end_nodes]  # (n_dests, n_nodes, max_out)
        cost_via = link_cost[..., safe_outlinks] + dist_from_end  # (n_dests, n_nodes, max_out)
        # Mask invalid outlinks; use 0 logit for nodes with no outlinks to avoid softmax([-inf,...]) = NaN
        INF = 1e15
        cost_via = jnp.where(outlink_valid[None, :, :], cost_via, INF)
        logits = -cost_via / config.logit_temperature
        has_outlinks = config.node_n_outlinks > 0  # (n_nodes,)
        logits = jnp.where(
            ~has_outlinks[None, :, None],
            0.0,  # no outlinks: uniform (value irrelevant, absorbed before routing)
            jnp.where(outlink_valid[None, :, :], logits, -INF))
        probs = _route_softmax(logits)  # (n_dests, n_nodes, max_out)
        is_dest = jnp.arange(config.n_nodes)[None, :] == config.dest_node_ids[:, None]  # (n_dests, n_nodes)
        return jnp.where(is_dest[:, :, None], 0.0, probs)

    # Hard routing: route_match[d, n, o] = (next_link_ids[d, n] == outlinks[n, o])
    route_match = (next_link_ids[:, :, None] == safe_outlinks[None, :, :]) & outlink_valid[None, :, :]
    return route_match.astype(config.dtype)


def duo_simulation_step_fwd(carry, t_index, params, link_state, config,
                            origin_ids, od_cum, od_cum_agg, route_match, route_prob=None, grad_damping=1.0):
    """One DUO timestep for forward-only jax.lax.scan (full-array carry).

    Uses absolute ``t_index`` into full-history arrays instead of a sliding window.
    Otherwise identical to ``duo_simulation_step``.

    Parameters
    ----------
    carry : FwdCarry
    t_index : jnp scalar int (absolute timestep index)
    params : Params
        ``demand_rate`` must be the per-origin sum of ``od_demand_rate``.
    link_state : LinkState
    config : NetworkConfig
    origin_ids : jnp.ndarray, (n_origins,) int32
    od_cum : jnp.ndarray, (tsize+1, n_origins, n_dests)
    od_cum_agg : jnp.ndarray, (n_origins, tsize+1)
        Cumulative OD demand curves from ``_origin_cumulative_demand``.
    route_match : jnp.ndarray, (n_dests, n_nodes, max_out)
        Routing matrices of the current route-update interval from ``_duo_route_update``.
    route_prob : jnp.ndarray or None, (n_links, n_dests)
        Link probabilities of the current route-update interval for logit and recursive logit.
    grad_damping : float, optional
        Factor of the derivatives of the supplies and the instantaneous link travel times (see ``simulate_duo``).

    Returns
    -------
    (new_carry, StepOutput)
    """
    dt = config.deltat

    # Build SimState view backed by full-history arrays
    state = _make_state_from_fwd_carry(carry, config)

    # LTM demands/supplies (absolute t_index)
    demands = compute_demands(t_index, state, link_state, params, config)
    supplies = _damp_tangent(compute_supplies(t_index, state, link_state, params, config), grad_damping)

    # Running sum of travel times for the next route update (tt_average only)
    new_tt_sum = _duo_step_tt_sum(t_index, t_index, state, carry.tt_sum, params, link_state, config, grad_damping)

    # Node models, FIFO departures by destination, routing
    ht, ht1 = _hist_indices(config, t_index)
    ca_d_cur = carry.cum_arrival_d[ht]
    inflow_d, outflow_d, outflows, new_dq, new_absorbed, cd_new, out_new = _duo_commodity_step(
        t_index, demands, supplies, state, carry.cum_departure[:, t_index],
        carry.cum_arrival[:, t_index], ca_d_cur, params,
        config, route_match, carry.cum_arrival, carry.cum_arrival_d,
        carry.cum_departure_d_cur, carry.orig_out_d, od_cum, od_cum_agg, origin_ids, route_prob)

    # Update cumulative counts at t_index + 1
    new_cum_arr_d = ca_d_cur + dt * inflow_d
    new_cum_arr = carry.cum_arrival[:, t_index] + dt * jnp.sum(inflow_d, axis=1)
    new_cum_dep = carry.cum_departure[:, t_index] + dt * outflows

    new_carry = FwdCarry(
        cum_arrival=carry.cum_arrival.at[:, t_index + 1].set(new_cum_arr),
        cum_departure=carry.cum_departure.at[:, t_index + 1].set(new_cum_dep),
        demand_queue=new_dq,
        absorbed_count=new_absorbed,
        cum_arrival_d=carry.cum_arrival_d.at[ht1].set(new_cum_arr_d),
        cum_departure_d_cur=cd_new,
        orig_out_d=out_new,
        prev_next_link_ids=carry.prev_next_link_ids,
        tt_sum=new_tt_sum,
    )

    output = StepOutput(
        inflow_rates=jnp.sum(inflow_d, axis=1),
        outflow_rates=outflows,
        demand_queue=new_dq,
        inflow_d=inflow_d,
        outflow_d=outflow_d,
    )
    return new_carry, output


def simulate_duo(params, config, differentiable=True, checkpoint_every=None, grad_damping=1.0):
    """Run DUO simulation.

    Parameters
    ----------
    params : Params
    config : NetworkConfig
    differentiable : bool, optional
        If True (default), use windowed carry suitable for jax.grad.
        If False, use full-array carry for faster forward-only evaluation (not compatible with reverse-mode AD).
    checkpoint_every : int or None, optional
        If None (default), no gradient checkpointing (current behavior).
        If a positive integer, split the time loop into segments of this many steps and apply jax.checkpoint to each, reducing peak GPU memory of reverse-mode AD at the cost of extra recomputation in the backward pass.
        Smaller values save more memory.
        Only effective when ``differentiable=True``.
        Values of at least ``config.route_update_interval`` are rounded down to a multiple of it (see ``_scan_route_intervals``).
    grad_damping : float, optional
        Factor in [0, 1] of the derivatives of the link supplies and of the instantaneous link travel times of the route choice.
        The returned state does not depend on it.
        1.0 (default) gives the exact derivatives and should be used unless they explode.
        In deep congestion these two quantities feed small changes of the state back into the flows and can amplify them exponentially in time, so that the exact gradient becomes too large and too irregular for an optimization.
        A value below 1 weakens this feedback in the derivatives only; 0 removes it.
        The result is then not the derivative of the simulation: it does not agree with finite differences and there is no guarantee that it is a descent direction or that it stays bounded.
        Choose the value by experiment; where the exact gradient does not explode, a damped one can give a worse optimum.

    Returns
    -------
    SimState
    """
    grad_damping = float(grad_damping)
    if not 0.0 <= grad_damping <= 1.0:
        raise ValueError("grad_damping must be in [0, 1]")
    link_state = compute_link_state(params, config)
    n_dests = config.n_dests

    # Origin vertical queues: cumulative OD demand curves; the aggregate demand seen by the origin node model is the per-origin sum of the OD demand.
    origin_ids = _origin_ids(config)
    od_cum, od_cum_agg = _origin_cumulative_demand(params, config, origin_ids)
    params = params._replace(
        demand_rate=jnp.sum(params.od_demand_rate[:, :n_dests, :], axis=1))
    n_origins = origin_ids.shape[0]
    n_hist = _n_hist(config)

    def route_update(carry, t_state, t_index, state):
        # Route choice of the interval; the carry keeps the trees (unchanged in "duo_rl") and the reset tt_sum
        next_link_ids, route_match, route_prob, tt_sum = _duo_route_update(
            t_state, t_index, state, carry.tt_sum, params, link_state, config, grad_damping)
        if next_link_ids is not None:
            carry = carry._replace(prev_next_link_ids=next_link_ids)
        return carry._replace(tt_sum=tt_sum), (route_match, route_prob)

    if differentiable:
        W = config.window_size
        init_carry = ScanCarry(
            cum_arrival_w=jnp.zeros((config.n_links, W + 1), dtype=config.dtype),
            cum_departure_w=jnp.zeros((config.n_links, W + 1), dtype=config.dtype),
            demand_queue=jnp.zeros(config.n_nodes, dtype=config.dtype),
            absorbed_count=jnp.zeros(config.n_nodes, dtype=config.dtype),
            cum_arrival_full=jnp.zeros((config.n_links, n_hist), dtype=config.dtype),
            cum_arrival_d=jnp.zeros((n_hist, config.n_links, n_dests), dtype=config.dtype),
            cum_departure_d_cur=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
            orig_out_d=jnp.zeros((n_origins, n_dests), dtype=config.dtype),
            prev_next_link_ids=jnp.full((n_dests, config.n_nodes), -1, dtype=jnp.int32),
            tt_sum=jnp.zeros(config.n_links, dtype=config.dtype),
        )

        def update_fn(carry, t_index):
            return route_update(carry, W, t_index, _make_fake_state(carry, config))

        def step_fn(carry, t_index, route):
            return duo_simulation_step(carry, t_index, params, link_state, config,
                                       origin_ids, od_cum, od_cum_agg, *route, grad_damping=grad_damping)

        # Strict FIFO appends one row per timestep to the arrival histories and reads only written rows.
        write_once = ("cum_arrival_full", "cum_arrival_d") if config.node_fifo == "strict" else ()
        final_carry, outputs = _scan_route_intervals(
            update_fn, step_fn, init_carry, config, checkpoint_every, write_once)
        return _reconstruct_state(final_carry, outputs, config)
    else:
        init_carry = FwdCarry(
            cum_arrival=jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype),
            cum_departure=jnp.zeros((config.n_links, config.tsize + 1), dtype=config.dtype),
            demand_queue=jnp.zeros(config.n_nodes, dtype=config.dtype),
            absorbed_count=jnp.zeros(config.n_nodes, dtype=config.dtype),
            cum_arrival_d=jnp.zeros((n_hist, config.n_links, n_dests), dtype=config.dtype),
            cum_departure_d_cur=jnp.zeros((config.n_links, n_dests), dtype=config.dtype),
            orig_out_d=jnp.zeros((n_origins, n_dests), dtype=config.dtype),
            prev_next_link_ids=jnp.full((n_dests, config.n_nodes), -1, dtype=jnp.int32),
            tt_sum=jnp.zeros(config.n_links, dtype=config.dtype),
        )

        def update_fn(carry, t_index):
            return route_update(carry, t_index, t_index, _make_state_from_fwd_carry(carry, config))

        def step_fn(carry, t_index, route):
            return duo_simulation_step_fwd(carry, t_index, params, link_state, config,
                                           origin_ids, od_cum, od_cum_agg, *route, grad_damping=grad_damping)

        final_carry, outputs = _scan_route_intervals(update_fn, step_fn, init_carry, config)
        return _build_state_fwd(final_carry, outputs, config)


# ================================================================
# World -> JAX conversion
# ================================================================

def world_to_jax(W, dtype="float32"):
    """Convert a finalized World to JAX PyTree structures.

    Parameters
    ----------
    W : World
        Must have finalize_scenario() called.
    dtype : str, optional
        Floating-point type of the simulation, "float32" (default) or "float64".
        "float64" turns on ``jax_enable_x64`` for the whole process; float32 simulations still run in float32 afterwards.

    Returns
    -------
    params : Params
    config : NetworkConfig
    """
    if dtype not in ("float32", "float64"):
        raise ValueError(f"dtype must be 'float32' or 'float64', got {dtype!r}")
    if dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    np_dtype = np.dtype(dtype)
    if not W.finalized:
        W.finalize_scenario()

    n_nodes = len(W.NODES)
    n_links = len(W.LINKS)
    tsize = W.TSIZE
    dt = W.DELTAT

    max_in = max((len(n.inlinks) for n in W.NODES), default=1)
    max_out = max((len(n.outlinks) for n in W.NODES), default=1)
    max_in = max(max_in, 1)
    max_out = max(max_out, 1)

    link_start = np.array([l.start_node.id for l in W.LINKS], dtype=np.int32)
    link_end = np.array([l.end_node.id for l in W.LINKS], dtype=np.int32)

    node_inlinks = np.full((n_nodes, max_in), -1, dtype=np.int32)
    node_outlinks = np.full((n_nodes, max_out), -1, dtype=np.int32)
    node_n_in = np.zeros(n_nodes, dtype=np.int32)
    node_n_out = np.zeros(n_nodes, dtype=np.int32)

    for node in W.NODES:
        for j, link in enumerate(node.inlinks.values()):
            node_inlinks[node.id, j] = link.id
        node_n_in[node.id] = len(node.inlinks)
        for j, link in enumerate(node.outlinks.values()):
            node_outlinks[node.id, j] = link.id
        node_n_out[node.id] = len(node.outlinks)

    type_map = {"origin": 0, "destination": 1, "dummy": 2, "merge": 3, "diverge": 4, "general": 5}
    node_type = np.array([type_map[n.node_type()] for n in W.NODES], dtype=np.int32)

    # Demand rate per timestep
    # Match Python's check: t_start <= t_index*dt < t_end
    # i_start: first t_index where t_start <= t_index*dt -> ceil(t_start/dt)
    # i_end: first t_index where t_index*dt >= t_end -> ceil(t_end/dt)
    demand_rate = np.zeros((n_nodes, tsize), dtype=np_dtype)
    for node in W.NODES:
        for t_start, t_end, flow in node.demand_table:
            i_start = max(int(np.ceil(t_start / dt - 1e-10)), 0)
            i_end = min(int(np.ceil(t_end / dt - 1e-10)), tsize)
            demand_rate[node.id, i_start:i_end] += flow

    # Diverge ratios
    diverge_ratios = np.zeros((n_nodes, max_out), dtype=np_dtype)
    for node in W.NODES:
        for j, link_name in enumerate(node.outlinks):
            diverge_ratios[node.id, j] = node.diverge_ratios.get(link_name, 0.0)

    # Turning fraction matrix (n_nodes, max_in, max_out)
    tf = np.zeros((n_nodes, max_in, max_out), dtype=np_dtype)
    for node in W.NODES:
        if node.turning_fraction_matrix is not None:
            # General node with explicit turning fractions
            for i_row in range(len(node.turning_fraction_matrix)):
                for j_col in range(len(node.turning_fraction_matrix[i_row])):
                    tf[node.id, i_row, j_col] = node.turning_fraction_matrix[i_row][j_col]
        else:
            # Build from node type: merge->B[i][0]=1, diverge->B[0][j]=ratio, dummy->B[0][0]=pass
            ntype = node.node_type()
            inlinks_list = list(node.inlinks.values())
            outlinks_list = list(node.outlinks.values())
            I = len(inlinks_list)
            J = len(outlinks_list)
            if ntype == "merge":
                for ii in range(I):
                    tf[node.id, ii, 0] = 1.0
            elif ntype == "diverge":
                for jj, ln in enumerate(outlinks_list):
                    tf[node.id, 0, jj] = node.diverge_ratios.get(ln.name, 0.0)
            elif ntype == "dummy":
                tf[node.id, 0, 0] = 1.0 - node.absorption_ratio
            elif J > 0:
                eq = 1.0 / J if J > 0 else 0.0
                for ii in range(I):
                    for jj in range(J):
                        tf[node.id, ii, jj] = eq

    # Link parameters
    u = np.array([l.u for l in W.LINKS], dtype=np_dtype)
    kappa = np.array([l.kappa for l in W.LINKS], dtype=np_dtype)
    merge_priority = np.array([l.merge_priority for l in W.LINKS], dtype=np_dtype)
    capacity_out = np.array([l.capacity_out for l in W.LINKS], dtype=np_dtype)
    capacity_in = np.array([l.capacity_in for l in W.LINKS], dtype=np_dtype)
    flow_capacity = np.array([n.flow_capacity for n in W.NODES], dtype=np_dtype)
    absorption_ratio = np.array([n.absorption_ratio for n in W.NODES], dtype=np_dtype)
    lengths = np.array([l.length for l in W.LINKS], dtype=np_dtype)

    # DUO: destinations and per-OD demand (sorted for a stable ordering across runs)
    destinations = sorted(set(dest for _, dest, _, _, _ in W.demand_info)) if W.demand_info else []
    dest_ids = np.array([W.NODES_NAME_DICT[d].id for d in destinations], dtype=np.int32) if destinations else np.array([0], dtype=np.int32)
    n_dests = max(len(destinations), 1)

    # Per-OD demand rate: (n_nodes, n_dests, tsize)
    od_demand_rate = np.zeros((n_nodes, n_dests, tsize), dtype=np_dtype)
    dest_idx_map = {d: i for i, d in enumerate(destinations)}
    for orig, dest, t_start, t_end, flow in W.demand_info:
        oid = W.NODES_NAME_DICT[orig].id
        did = dest_idx_map.get(dest)
        if did is not None:
            i_start = max(int(np.ceil(t_start / dt - 1e-10)), 0)
            i_end = min(int(np.ceil(t_end / dt - 1e-10)), tsize)
            od_demand_rate[oid, did, i_start:i_end] += flow

    # Travel time method depends on route_choice
    tt_method = "multipoint" if W.ROUTE_CHOICE == "duo_multipoint" else "avg_density"

    # Sliding window size: max lookback for interp_batch + safety margin
    w_speeds = np.array([l.w for l in W.LINKS], dtype=np_dtype)
    offset_u_vals = lengths / (u * dt)
    offset_w_vals = lengths / (w_speeds * dt)
    max_offset = max(float(np.max(offset_u_vals)), float(np.max(offset_w_vals)))
    window_size = min(int(np.ceil(max_offset)) + 2, tsize)

    # Discretize congestion pricing toll at route_update_interval cadence
    route_update_interval = max(1, int(300 / float(dt)))
    n_toll_steps = max(1, int(np.ceil(tsize / route_update_interval)))
    toll_arr = np.zeros((n_links, n_toll_steps), dtype=np_dtype)
    for i, link in enumerate(W.LINKS):
        if link.congestion_pricing is not None:
            for k in range(n_toll_steps):
                t_sec = k * route_update_interval * dt
                toll_arr[i, k] = link.get_toll(t_sec)

    # duo_rl: backtrack penalty from the free-flow costs and existence check of the value function
    use_rl = (W.ROUTE_CHOICE == "duo_rl")
    rl_pi = None
    if use_rl:
        ff_cost = (lengths / u).astype(np.float64)
        rl_pi = rl_backtrack_penalty(ff_cost, link_start, link_end, dest_ids, n_nodes, W.RL_ALPHA_DIAL)
        rl_check_existence(ff_cost[:, None] + rl_pi, link_start, link_end, dest_ids, n_nodes,
                           W.LOGIT_TEMPERATURE, W.RL_RHO_MAX)
        rl_pi = jnp.array(rl_pi.astype(np_dtype))

    # Explicit path assignment ("path"): build static PathConfig and per-path departure rates
    path_config = None
    if W.ROUTE_CHOICE == "path":
        n_paths = len(W._paths)
        origin_node_ids = np.nonzero(node_type == 0)[0]
        oid_to_orig_idx = {int(nid): idx for idx, nid in enumerate(origin_node_ids)}
        outpos = {}
        for nid in range(n_nodes):
            for j, lid in enumerate(node_outlinks[nid]):
                if lid >= 0:
                    outpos[int(lid)] = j
        if n_paths == 0:
            path_config = PathConfig(
                n_paths=0,
                n_slots=0,
                max_path_len=0,
                slot_link=jnp.zeros(0, dtype=jnp.int32),
                slot_next=jnp.zeros(0, dtype=jnp.int32),
                slot_next_outpos=jnp.zeros(0, dtype=jnp.int32),
                path_first_slot=jnp.zeros(0, dtype=jnp.int32),
                path_origin_node=jnp.zeros(0, dtype=jnp.int32),
                path_origin_idx=jnp.zeros(0, dtype=jnp.int32),
                path_first_outpos=jnp.zeros(0, dtype=jnp.int32),
                path_dest_node=jnp.zeros(0, dtype=jnp.int32),
                path_links_pad=jnp.zeros((0, 0), dtype=jnp.int32),
            )
            path_demand_rate = np.zeros((0, tsize), dtype=np_dtype)
        else:
            lens = [len(p) for p in W._paths]
            max_len = max(lens)
            first_slot = np.cumsum([0] + lens[:-1]).astype(np.int32)
            slot_link = np.concatenate([np.asarray(p, dtype=np.int32) for p in W._paths])
            n_slots = int(slot_link.size)
            slot_next = np.full(n_slots, -1, dtype=np.int32)
            slot_next_outpos = np.full(n_slots, -1, dtype=np.int32)
            pad = np.full((n_paths, max_len), -1, dtype=np.int32)
            p_orig_node = np.empty(n_paths, dtype=np.int32)
            p_orig_idx = np.empty(n_paths, dtype=np.int32)
            p_first_out = np.empty(n_paths, dtype=np.int32)
            p_dest_node = np.empty(n_paths, dtype=np.int32)
            for pid, links_p in enumerate(W._paths):
                pad[pid, : len(links_p)] = links_p
                base = int(first_slot[pid])
                for k in range(len(links_p) - 1):
                    slot_next[base + k] = base + k + 1
                    slot_next_outpos[base + k] = outpos[int(links_p[k + 1])]
                onid = int(link_start[links_p[0]])
                p_orig_node[pid] = onid
                p_orig_idx[pid] = oid_to_orig_idx[onid]
                p_first_out[pid] = outpos[int(links_p[0])]
                p_dest_node[pid] = int(link_end[links_p[-1]])

            path_config = PathConfig(
                n_paths=n_paths,
                n_slots=n_slots,
                max_path_len=max_len,
                slot_link=jnp.array(slot_link),
                slot_next=jnp.array(slot_next),
                slot_next_outpos=jnp.array(slot_next_outpos),
                path_first_slot=jnp.array(first_slot),
                path_origin_node=jnp.array(p_orig_node),
                path_origin_idx=jnp.array(p_orig_idx),
                path_first_outpos=jnp.array(p_first_out),
                path_dest_node=jnp.array(p_dest_node),
                path_links_pad=jnp.array(pad),
            )
            path_demand_rate = np.zeros((n_paths, tsize), dtype=np_dtype)
            for idx, d in enumerate(W.DEMANDS):
                flow_val = W.demand_info[idx][4] if idx < len(W.demand_info) else d.flow
                i_start = max(int(np.ceil(d.t_start / dt - 1e-10)), 0)
                i_end = min(int(np.ceil(d.t_end / dt - 1e-10)), tsize)
                path_demand_rate[d.path_id, i_start:i_end] += flow_val
    else:
        path_demand_rate = np.zeros((0, tsize), dtype=np_dtype)

    config = NetworkConfig(
        n_nodes=n_nodes, n_links=n_links, tsize=tsize, deltat=float(dt),
        max_in=max_in, max_out=max_out,
        link_start_node=jnp.array(link_start),
        link_end_node=jnp.array(link_end),
        node_inlinks=jnp.array(node_inlinks),
        node_outlinks=jnp.array(node_outlinks),
        node_n_inlinks=jnp.array(node_n_in),
        node_n_outlinks=jnp.array(node_n_out),
        node_type=jnp.array(node_type),
        link_lengths=jnp.array(lengths),
        has_general_nodes=bool(5 in node_type),
        n_dests=n_dests,
        dest_node_ids=jnp.array(dest_ids),
        tt_method=tt_method,
        route_update_interval=route_update_interval,
        window_size=window_size,
        n_toll_steps=n_toll_steps,
        toll_step_size=route_update_interval,
        use_logit=(W.ROUTE_CHOICE == "duo_logit"),
        logit_temperature=float(getattr(W, 'LOGIT_TEMPERATURE', 60.0)),
        node_fifo=getattr(W, "NODE_FIFO", "strict"),
        tt_average=(getattr(W, "DUO_TRAVEL_TIME", "instant") == "average"),
        fifo_segments=getattr(W, "FIFO_SEGMENTS", 4),
        dtype=dtype,
        use_rl=use_rl,
        rl_pi=rl_pi,
        rl_gamma_adj=float(getattr(W, "RL_GAMMA_ADJ", 0.99)),
        rl_n_iter=int(getattr(W, "RL_N_ITER", 50)),
        path_config=path_config,
    )

    params = Params(
        u=jnp.array(u),
        kappa=jnp.array(kappa),
        q_star=jnp.array(np.array([l.q_star for l in W.LINKS], dtype=np_dtype)),
        capacity_out=jnp.array(capacity_out),
        capacity_in=jnp.array(capacity_in),
        flow_capacity=jnp.array(flow_capacity),
        absorption_ratio=jnp.array(absorption_ratio),
        diverge_ratios=jnp.array(diverge_ratios),
        merge_priority=jnp.array(merge_priority),
        demand_rate=jnp.array(demand_rate),
        turning_fractions=jnp.array(tf),
        od_demand_rate=jnp.array(od_demand_rate),
        toll=jnp.array(toll_arr),
        path_demand_rate=jnp.array(path_demand_rate),
    )

    return params, config
