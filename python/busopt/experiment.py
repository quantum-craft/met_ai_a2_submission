"""Verified C++ plans and controlled comparisons on one fixed daily demand sample."""
from __future__ import annotations

import csv
import json
import math
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from .bounds import brute_force
from .model import Model
from .network import legal_sites, save_net_instance
from .planning import check_plan, close_road, direct_route, fees, subset, validate_city
from .solve import build_solution
from .verify import verify_solution


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def cpp_plan(inst, exe, iterations, seed):
    """The input might be restricted/temporarily repriced. Check the corresponding problem first."""
    if not exe.is_file():
        raise FileNotFoundError("Build the solver first: cmake -P cpp/build.cmake")
    with tempfile.TemporaryDirectory(prefix="busplan-") as tmp:
        save_net_instance(inst, tmp)
        command = [str(exe.resolve()), "solve", ".", "--iterations", str(iterations), "--seed", str(seed)]
        proc = subprocess.run(command, cwd=tmp, capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode(errors="replace") + proc.stdout.decode(errors="replace"))
        sol = json.loads(proc.stdout)
    result = verify_solution(inst, sol)
    if not result["ok"]:
        raise ValueError(result["errors"])
    return sol


def solve_case(inst, exe, iterations, seed, method="joint"):
    validate_city(inst)
    if method == "joint":
        sol = cpp_plan(inst, exe, iterations, seed)
    elif method in ("route_first", "stops_first"):
        model = Model(inst)
        local = {int(s): j for j, s in enumerate(model.sites)}
        if method == "route_first":
            # Lock the actual path, not just its length. Every subset can be served in path order.
            path = direct_route(inst)
            position = {a: i for i, a in enumerate(path)}
            ids = np.flatnonzero(np.isin(inst.site_arc, path))
            first = cpp_plan(subset(inst, ids), exe, iterations, seed)
            chosen = sorted(ids[first["sites"]], key=lambda s: position[inst.site_arc[s]])
            order = [local[s] for s in chosen]
        else:
            # Feasible driving is still required when its monetary coefficient is zero.
            first = cpp_plan(replace(inst, beta_bus=0.0), exe, iterations, seed)
            chosen = [local[s] for s in first["sites"]]
            if len(chosen) > 15:
                raise ValueError("the exact ordering baseline supports up to 15 stops")
            _, order = model.best_order(chosen)
        # Always reprice with the actual model. This includes an empty stop set.
        sol = build_solution(model, order)
        if method == "route_first":
            sol["route_arcs"] = path
        sol.update(status="FEASIBLE", upper_bound=sol["cost"]["total"],
                   selection_iterations=first["iterations"], selection_enumerated=first["enumerated"])
    else:
        raise ValueError("unknown comparison method")
    check_plan(inst, sol)
    return sol


def scenario(city, *, k=None, beta=None, gamma=None, fixed=None, close=None):
    """Change only the stated parameters; never resample passengers for a comparison."""
    p = city.source["planning"].copy()
    if fixed is not None:
        p["fixed"] = fixed
    inst = replace(city, K=city.K if k is None else k, beta_bus=city.beta_bus if beta is None else beta,
                   gamma_walk=city.gamma_walk if gamma is None else gamma, source=dict(city.source, planning=p),
                   site_cost=fees(city, p["fixed"], p["slope_factor"]))
    return validate_city(inst) if close is None else close_road(inst, close)


def measurements(inst, sol):
    raw = check_plan(inst, sol)
    assignments = sol["assignment"]
    m = Model(inst)
    positions = {s: j for j, s in enumerate(m.sites)}
    per = np.array([m.c0[i] if s == -1 else m.C[i, positions[s]] for i, s in enumerate(assignments)])
    return dict(k=inst.K, stops=len(sol["sites"]), beta=inst.beta_bus, gamma=inst.gamma_walk,
                fixed=inst.source["planning"]["fixed"], setup=raw["setup"],
                drive=inst.beta_bus * raw["drive"], walk=inst.gamma_walk * raw["walk"], total=raw["total"],
                metres=raw["drive"], direct_m=m.direct, at_A=assignments.count(-1),
                mean_s=float(per.mean()), p95_s=float(np.percentile(per, 95)), max_s=float(per.max()))


def study_cases(city):
    # Choose the segment before evaluating solutions: the middle arc by index on the shortest path.
    path = direct_route(city)
    yield "open", "joint", city
    closed = close_road(city, path[len(path) // 2])
    for k in (0, 1, 2, 4, 6, 8, 10, 12):
        yield f"cap_{k}", "joint", replace(closed, K=k)
    for method in ("route_first", "stops_first"):
        yield method, method, closed
    for factor in (0.25, 4.0):
        yield f"beta_x{factor:g}", "joint", scenario(closed, beta=closed.beta_bus * factor)
    yield "fee_x4", "joint", scenario(closed, fixed=closed.source["planning"]["fixed"] * 4)
    # At 48 candidates and K=4, C++ takes its heuristic path, not its enumeration path.
    legal = np.flatnonzero(legal_sites(closed))
    if len(legal) < 48:
        raise ValueError("study needs at least 48 legal sites")
    sampled = legal[np.linspace(0, len(legal)-1, num=48, dtype=int)]
    yield "small", "joint", subset(closed, sampled, K=4)


def study(city, folder, exe=None, iterations=100, seed=0):
    """With exe=None, replay all stored routes and the exhaustive reference, without C++."""
    replay = exe is None
    if not replay:
        folder.mkdir(parents=True, exist_ok=True)
    rows = []
    sweep = []
    comparable = {}
    base_settings = None
    for name, method, inst in study_cases(city):
        path = folder / (name + ".json")
        if replay:
            record = json.loads(path.read_text(encoding="utf-8"))
            sol = record["solution"]
            settings = (record["seed"], record["iteration_limit"])
            if base_settings is None:
                base_settings = settings
            if settings != base_settings:
                raise ValueError("different search settings within a comparison")
            if record["method"] != method or record["closed_arcs"] != inst.source["planning"]["closed_arcs"]:
                raise ValueError(f"wrong scenario in {name}")
        else:
            sol = solve_case(inst, exe, iterations, seed, method)
            record = dict(method=method, seed=seed, iteration_limit=iterations,
                          closed_arcs=inst.source["planning"]["closed_arcs"], solution=sol)
        if sol.get("status") != "FEASIBLE":
            raise ValueError("study must report feasible plans without unsupported proof claims")
        metrics = measurements(inst, sol)
        if method == "route_first" and sol["route_arcs"] != direct_route(inst):
            raise ValueError("fixed path changed")
        if name == "small":
            best, _, info = brute_force(Model(inst))
            if not info["enumerated"] or sol["enumerated"]:
                raise ValueError("expected independent enumeration versus C++ heuristic")
            if replay and (not math.isclose(record["optimum"], best, rel_tol=1e-9)
                           or record["permutations"] != info["work"]):
                raise ValueError("wrong small-case optimum")
            record.update(optimum=best, permutations=info["work"])
            print(f'  Python exhaustive search: {best:.4f} across {info["work"]} orders')
        row = {"case": name, **metrics}
        rows.append(row)
        if name not in ("small", "open"):
            comparable[name] = (inst, sol)
        print(f'{name:14} {metrics["stops"]:2}/{inst.K:2}   {metrics["total"]:11.4f}   verified', flush=True)
        if name.startswith("cap_"):
            sweep.append(row)
        if not replay:
            write_json(path, record)
            if name == "cap_8":
                from .figures import plot_map
                plot_map(inst, sol, folder / "route.png", closed_arcs=record["closed_arcs"])
    # An order from another policy is a valid comparator on the same closed network
    # if it respects the new cap. Reprice its actual stops, length and walking time.
    for name, (inst, sol) in comparable.items():
        if not name.startswith(("cap_", "beta_", "fee_")):
            continue
        for source, (_, other) in comparable.items():
            if len(other["sites"]) > inst.K:
                continue
            alt = (sum(inst.site_cost[other["sites"]]) + inst.beta_bus * other["cost"]["drive"]
                   + inst.gamma_walk * other["cost"]["walk"])
            if alt < sol["cost"]["total"] - 1e-6:
                print(f"Notice: {source} is cheaper on {name} ({alt:.4f}); retained original run")
    table = folder / "costs.csv"
    if replay:
        with table.open(encoding="utf-8", newline="") as f:
            saved = list(csv.DictReader(f))
        if len(saved) != len(rows):
            raise ValueError("wrong number of rows")
        for row, other in zip(rows, saved):
            if row["case"] != other["case"] or any(
                not math.isclose(float(other[key]), value, rel_tol=1e-9, abs_tol=1e-9)
                for key, value in row.items() if key != "case"
            ):
                raise ValueError(f'table differs from recomputed costs for {row["case"]}')
    else:
        with table.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        from .figures import plot_sweep
        plot_sweep(sweep, folder / "caps.png")
    return rows


def check_bound(city, results, path, seconds=None):
    """Bind a lower bound to the specific cap-8 plan, using no solver claims at replay."""
    import time
    from .lp_proof import replay
    from .solve import _RouteProof, _prices

    inst = next(inst for name, _, inst in study_cases(city) if name == "cap_8")
    sol = json.loads((results / "cap_8.json").read_text(encoding="utf-8"))["solution"]
    upper = check_plan(inst, sol)["total"]
    if seconds is not None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("positive proof time required")
        model = Model(inst)
        local = {int(s): j for j, s in enumerate(model.sites)}
        order = [local[s] for s in sol["sites"]]
        proof = _RouteProof(model)
        _, prices, _ = _prices(model, upper)
        proof.attempt(sol, order, prices[min(model.K, model.S)], time.perf_counter() + seconds)
        evidence = {}
        proof.export(evidence)
        data = {k: v for k, v in evidence.items() if k in ("lp_certificate", "lp_split")}
        if "lp_certificate" not in data:
            raise RuntimeError("no verified bound in this time budget")
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) not in ({"lp_certificate"}, {"lp_certificate", "lp_split"}):
            raise ValueError("expected a certificate for the cap-8 plan")
    interval = replay(inst, dict(sol, **data))
    if seconds is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, data)
    print(f'Checked lower bound {interval["lower"]:.6f}, upper bound {interval["upper"]:.6f}, '
          f'gap {interval["gap_percent"]:.4f}%')
    return interval
