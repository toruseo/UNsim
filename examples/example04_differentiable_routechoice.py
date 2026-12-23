"""
Example: differentiable simulation with DUO logit route choice (object-oriented API).

See example03c_differentiable_with_finite_routechoice.py for the same analyses with the low-level JAX API.

Computes gradients of several travel-time metrics with respect to the
capacity (q*) of link "fast2" and validates them against finite differences:
- TTT_all       : total travel time over all links
- avg_TT_*      : average travel time on each link (fast1, fast2, slow1, slow2)
- OD travel times for several departure times (orig -> dest, shortest path)
- Path travel times along explicit fixed paths (fast and slow)

Requires JAX: pip install jax[cpu]
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unsim import World
from unsim.api import SimResult
import jax
import jax.numpy as jnp

# --- Build scenario (uses default route_choice="duo_logit", duo_travel_time="average") ---

W = World(name="", deltat=5, tmax=4000, print_mode=0)
W.addNode("orig", 0, 0)
W.addNode("mid1", 1, 1)
W.addNode("mid2", 1, -1)
W.addNode("dest", 2, 0)
fast1 = W.addLink("fast1", "orig", "mid1", length=1000, free_flow_speed=20, capacity=0.8)
fast2 = W.addLink("fast2", "mid1", "dest", length=500, free_flow_speed=20, capacity=0.6)
slow1 = W.addLink("slow1", "orig", "mid2", length=1000, free_flow_speed=10, capacity=0.8)
slow2 = W.addLink("slow2", "mid2", "dest", length=500, free_flow_speed=10, capacity=0.8)
W.adddemand("orig", "dest", 0, 3000, 0.6)
W.adddemand("orig", "dest", 500, 2000, 0.2)

# --- Compile and run ---

M = W.compile(backend="jax")
R0 = M.run()

cap_fast2 = M.parameter(fast2, "capacity")
fast_path = M.path([fast1, fast2])
slow_path = M.path([slow1, slow2])
all_links = [fast1, fast2, slow1, slow2]


def avg_tt_link_fn(link):
    """Build objective: per-link average travel time (s/veh)."""
    def fn(R):
        tsize = R.config.tsize
        n_on = R.link(link).cum_arrival()[:tsize] - R.link(link).cum_departure()[:tsize]
        ttt = jnp.sum(n_on) * R.config.deltat
        n_used = R.link(link).cum_departure()[tsize]
        return ttt / jnp.maximum(n_used, 1e-10)
    return fn


ttt_all_fn = lambda R: R.metrics.total_travel_time()
ttt_all_val = float(ttt_all_fn(R0))
avg_tt_vals = {l.name: float(avg_tt_link_fn(l)(R0)) for l in all_links}

print("Base simulation (DUO logit, object-oriented API):")
print(f"  TTT_all       = {ttt_all_val:10.1f} s")
for l in all_links:
    print(f"  avg_TT_{l.name:<5} = {avg_tt_vals[l.name]:10.2f} s/veh")

# --- AD: gradients w.r.t. fast2.capacity (u_w_capacity: u, w fixed; kappa derived) ---

_, g_ttt = M.objective(ttt_all_fn).value_and_gradient(wrt=[cap_fast2], jit=True)
grad_ttt_all = float(g_ttt[cap_fast2])

grad_avg_tt = {}
for l in all_links:
    _, g_l = M.objective(avg_tt_link_fn(l)).value_and_gradient(wrt=[cap_fast2], jit=True)
    grad_avg_tt[l.name] = float(g_l[cap_fast2])

cap0 = float(fast2.capacity)
print(f"\nAD: d(.)/d(fast2.capacity) at capacity = {cap0:.3f} veh/s")
print(f"  dTTT_all        / dcap = {grad_ttt_all:12.2f}")
for l in all_links:
    print(f"  d(avg_TT_{l.name:<5})/ dcap = {grad_avg_tt[l.name]:12.4f}")

# --- AD: OD travel time (shortest-path) for several departure times ---

t_departs = [100.0, 1500.0]

grad_od_tt = {}
print("\nAD: d(OD_TT)/d(fast2.capacity)  (orig -> dest, shortest path)")
print(f"  {'t_depart':>10}  {'TT (s)':>10}  {'dTT/dcap':>12}")
print(f"  {'-'*10}  {'-'*10}  {'-'*12}")
for t in t_departs:
    obj = M.objective(lambda R, t=t: R.od("orig", "dest").travel_time(t, method="auto"))
    tt, g = obj.value_and_gradient(wrt=[cap_fast2], jit=True)
    grad_od_tt[t] = float(g[cap_fast2])
    print(f"  {t:>10.0f}  {float(tt):>10.1f}  {grad_od_tt[t]:>12.4f}")

# --- AD: travel time along explicit fixed paths (fast vs slow) ---

grad_path_tt = {}
for path_name, path_ref in (("fast (fast1->fast2)", fast_path),
                            ("slow (slow1->slow2)", slow_path)):
    print(f"\nAD: d(path_TT)/d(fast2.capacity)  path = {path_name}")
    print(f"  {'t_depart':>10}  {'TT (s)':>10}  {'dTT/dcap':>12}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*12}")
    for t in t_departs:
        obj = M.objective(lambda R, p=path_ref, t=t: R.path(p).travel_time(t))
        tt, g = obj.value_and_gradient(wrt=[cap_fast2], jit=True)
        grad_path_tt[(path_name, t)] = float(g[cap_fast2])
        print(f"  {t:>10.0f}  {float(tt):>10.1f}  {grad_path_tt[(path_name, t)]:>12.4f}")

# --- Finite difference validation of all AD gradients ---
# Under fast2's (u, w, capacity) parameterization, varying capacity holds u and w
# fixed and updates kappa = capacity * (u + w) / (u * w).

deltas = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]

base_params = M.raw.params
config = M.raw.config
fast2_id = fast2.id
u_f2 = float(fast2.u)
w_f2 = float(fast2.w)


@jax.jit
def _sim_with_cap(cap):
    new_q = base_params.q_star.at[fast2_id].set(cap)
    new_kappa = base_params.kappa.at[fast2_id].set(cap * (u_f2 + w_f2) / (u_f2 * w_f2))
    p = base_params._replace(q_star=new_q, kappa=new_kappa)
    state = M.raw.simulate(p, config, differentiable=False)
    return state, p


def eval_result(delta):
    """Run forward simulation at capacity = cap0 + delta and wrap as SimResult."""
    state, p = _sim_with_cap(cap0 + delta)
    return SimResult(state, p, M)


def print_finited_comparison(label, ad_val, eval_fn):
    """Print AD vs FiniteD (forward/backward/central) table.

    Parameters
    ----------
    label : str
    ad_val : float
        AD gradient value.
    eval_fn : callable
        eval_fn(delta) returns f(x0 + delta). delta=0 gives the base value.
    """
    f0 = eval_fn(0.0)
    print(f"\n  {label}:  AD = {ad_val:.6f}")
    print(f"    {'delta':>8}  {'forward':>12}  {'backward':>12}  {'central':>12}"
          f"  {'err(fwd)':>10}  {'err(bwd)':>10}  {'err(cent)':>10}")
    print(f"    {'-'*8}  {'-'*12}  {'-'*12}  {'-'*12}"
          f"  {'-'*10}  {'-'*10}  {'-'*10}")
    for delta in deltas:
        fp = eval_fn(delta)
        fm = eval_fn(-delta)
        fwd = (fp - f0) / delta
        bwd = (f0 - fm) / delta
        ctr = (fp - fm) / (2 * delta)
        def rel(v):
            if abs(ad_val) > 1e-10:
                return f"{abs(v - ad_val) / abs(ad_val):.2e}"
            return f"{'N/A':>10}"
        print(f"    {delta:>8.0e}  {fwd:>12.6f}  {bwd:>12.6f}  {ctr:>12.6f}"
              f"  {rel(fwd):>10}  {rel(bwd):>10}  {rel(ctr):>10}")


print(f"\n{'='*70}")
print("  AD vs FiniteD: validation of all gradients (cap perturbation)")
print(f"{'='*70}")

# Cache perturbed SimResults across all metrics
results_cache = {0.0: eval_result(0.0)}
for d in deltas:
    results_cache[d] = eval_result(d)
    results_cache[-d] = eval_result(-d)

# (1) TTT_all w.r.t. fast2.capacity
print("\n--- (1) dTTT_all/d(fast2.capacity) ---")
print_finited_comparison("TTT_all", grad_ttt_all, lambda d: float(ttt_all_fn(results_cache[d])))

# (2) avg_TT_link w.r.t. fast2.capacity (fast1 / fast2 / slow1 / slow2)
print("\n--- (2) d(avg_TT_link)/d(fast2.capacity) ---")
for l in all_links:
    fn = avg_tt_link_fn(l)
    print_finited_comparison(f"avg_TT_{l.name}", grad_avg_tt[l.name],
                             lambda d, fn=fn: float(fn(results_cache[d])))

# (3) OD travel time (shortest-path, orig->dest) w.r.t. fast2.capacity
print("\n--- (3) d(OD_TT, shortest-path)/d(fast2.capacity) ---")
for t in t_departs:
    print_finited_comparison(
        f"OD_TT, t={t:.0f}s", grad_od_tt[t],
        lambda d, t=t: float(results_cache[d].od("orig", "dest").travel_time(t, method="auto")),
    )

# (4) Path travel times (fast/slow, fixed route) w.r.t. fast2.capacity
print("\n--- (4) d(path_TT)/d(fast2.capacity) ---")
for path_name, short_name, path_ref in (("fast (fast1->fast2)", "fast", fast_path),
                                        ("slow (slow1->slow2)", "slow", slow_path)):
    for t in t_departs:
        print_finited_comparison(
            f"{short_name}, t={t:.0f}s", grad_path_tt[(path_name, t)],
            lambda d, p=path_ref, t=t: float(results_cache[d].path(p).travel_time(t)),
        )
