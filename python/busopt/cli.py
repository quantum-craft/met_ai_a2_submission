"""Command line for data preparation and network solving.

For the daily policy and examples use run.py. The commands below are general utilities.
The data-generation chain (a 3D world, then the network problem abstracted from it):
    python -m busopt world --seed 1 --out out/world1 [--size 5000 --res 5 --block 100] [--plot world1.png]
    python -m busopt abstract out/world1 --out instances/town1 [--stride 1 --passengers 100 --k 8 ...]
    python -m busopt check instances/town1
    python -m busopt plot instances/town1 --world out/world1 --out town1.png
    python -m busopt solve instances/town1 --time 600 --out town1_solution.json [--world out/world1 --plot sol.png]
    python -m busopt verify instances/town1 town1_solution.json

The simple grid model (kept for hand-checkable cases):
    python -m busopt generate --seed 3 --out instances/grid3 [--rows 48 --cols 64 --passengers 100 --k 6 ...]
    python -m busopt check instances/grid3
    python -m busopt plot instances/grid3 --out grid3.png

Run with the project's interpreter and `python/` on PYTHONPATH.
Exit codes of `check`: 0 = OK, 2 = INVALID_INPUT, 3 = INFEASIBLE.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .check import check_instance_dir
from .generator import GenParams, generate
from .instance import STATUS_INFEASIBLE, STATUS_INVALID_INPUT, InvalidInput, Options, unsupported_features
from .io import load_instance, save_instance
from .network import NetOptions, check_net_instance_dir, instance_kind, load_net_instance, save_net_instance

EXIT = {STATUS_INVALID_INPUT: 2, STATUS_INFEASIBLE: 3}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="busopt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate an instance and write it to a folder")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--rows", type=int, default=GenParams.rows)
    g.add_argument("--cols", type=int, default=GenParams.cols)
    g.add_argument("--cell-size", type=float, default=GenParams.cell_size)
    g.add_argument("--passengers", type=int, default=GenParams.n_passengers)
    g.add_argument("--k", type=int, default=GenParams.K)
    g.add_argument("--beta", type=float, default=GenParams.beta_bus)
    g.add_argument("--gamma", type=float, default=GenParams.gamma_walk)
    g.add_argument("--zones", type=int, default=GenParams.n_zones)
    g.add_argument("--one-way", type=int, default=GenParams.n_one_way)
    g.add_argument("--no-walk-to-b", action="store_true", help="passengers must use a stop")
    g.add_argument("--no-endpoint-stops", action="store_true", help="no stop on the cells of A and B")

    w = sub.add_parser("world", help="generate a procedural 3D world")
    w.add_argument("--out", required=True)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--size", type=float, default=5000.0, help="side of the square world, metres")
    w.add_argument("--res", type=float, default=5.0, help="sampling of terrain and street centre lines, metres")
    w.add_argument("--block", type=float, default=100.0, help="typical distance between junctions, metres")
    w.add_argument("--plot", help="also write a map to this file")

    a = sub.add_parser("abstract", help="turn a world into a network problem (the algorithm input)")
    a.add_argument("world")
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--stride", type=int, default=1)
    a.add_argument("--passengers", type=int, default=100)
    a.add_argument("--origins", type=int, default=35)
    a.add_argument("--k", type=int, default=8)
    a.add_argument("--beta", type=float, default=20.0)
    a.add_argument("--gamma", type=float, default=1.0)
    a.add_argument("--drive-metric", choices=("time", "length"), default="time")
    a.add_argument("--walk-metric", choices=("network", "euclidean"), default="network")
    a.add_argument("--no-walk-to-b", action="store_true")
    a.add_argument("--no-endpoint-stops", action="store_true")

    so = sub.add_parser("solve", help="solve a network problem; writes a verified solution with bounds")
    so.add_argument("folder")
    so.add_argument("--out", required=True)
    so.add_argument("--time", type=float, default=3600.0, help="time budget of the whole run in seconds")
    so.add_argument("--proof-time", type=float,
                    help="total seconds for LP attempts and group proof, 0 disables both. "
                         "Large timed runs default to a quarter of --time, up to 900 s")
    so.add_argument("--lp", choices=("auto", "on", "off"), default="auto",
                    help="LP certificates: auto on supported non-enumerated problems with 50+ legal sites, "
                         "on before enumeration, off to skip")
    so.add_argument("--seed", type=int, default=0)
    so.add_argument("--iters", type=int,
                    help="fixed total ILS rounds before proof, no automatic resumption. "
                         "Omit for large timed runs to resume after an inconclusive LP")
    so.add_argument("--world", help="the world folder, for --plot")
    so.add_argument("--plot", help="draw the solution to this file")

    ve = sub.add_parser("verify", help="check a solution file against its instance, independently of the solver")
    ve.add_argument("folder")
    ve.add_argument("solution")
    ve.add_argument("--require-certificate", action="store_true",
                    help="also require that the saved LP witness proves the stated tolerance")

    c = sub.add_parser("check", help="validate an instance folder and test for infeasibility")
    c.add_argument("folder")

    p = sub.add_parser("plot", help="draw an instance")
    p.add_argument("folder")
    p.add_argument("--out", required=True)
    p.add_argument("--world", help="the world folder (needed to draw a network problem)")

    args = ap.parse_args(argv)
    if args.cmd == "world":
        from .world import WorldParams, generate_world, save_world
        world = generate_world(WorldParams(seed=args.seed, size_m=args.size, res_m=args.res, block_m=args.block))
        save_world(world, args.out)
        print(f"written {args.out}: " + json.dumps(world.summary()))
        if args.plot:
            from .viz_world import plot_world
            plot_world(world, args.plot)
            print(f"written {args.plot}")
        return 0
    if args.cmd == "abstract":
        from .abstraction import AbstractParams, abstract, describe
        from .world import load_world
        params = AbstractParams(seed=args.seed, stride=args.stride, n_passengers=args.passengers,
                                n_origins=args.origins, K=args.k, beta_bus=args.beta, gamma_walk=args.gamma,
                                drive_metric=args.drive_metric, stops_on_endpoints=not args.no_endpoint_stops,
                                options=NetOptions(walk_metric=args.walk_metric,
                                                   walk_to_B_allowed=not args.no_walk_to_b))
        try:
            inst, report = abstract(load_world(args.world), params)
        except ValueError as exc:
            print(f"cannot abstract: {exc}")
            return 1
        save_net_instance(inst, args.out)
        with open(os.path.join(args.out, "abstraction_report.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print(f"written {args.out}")
        print(describe(report))
        return 0
    if args.cmd in ("solve", "verify"):
        from .solve import load_solution, save_solution, solve
        from .verify import verify_solution
        try:
            inst = load_net_instance(args.folder)
        except InvalidInput as exc:
            print(f"{STATUS_INVALID_INPUT}\n  {exc}")
            return EXIT[STATUS_INVALID_INPUT]
        if args.cmd == "verify":
            try:
                report = verify_solution(inst, load_solution(args.solution))
            except (OSError, ValueError) as exc:
                print(f"REJECTED\n  {exc}")
                return 4
            interval = report.get("certificate")
            if args.require_certificate and not (interval and interval["within_1e_9"]):
                report["ok"] = False
                report["errors"].append("a replayable LP certificate within tolerance is required")
            print("VERIFIED route and cost" if report["ok"] else "REJECTED")
            if report["ok"]:
                if interval and interval["within_1e_9"]:
                    print("  optimality VERIFIED within tolerance by replayed LP certificate")
                elif interval:
                    print("  optimality NOT VERIFIED (LP bound still has a gap)")
                else:
                    print("  optimality NOT VERIFIED (no replayable LP certificate)")
            for line in report["errors"] + report["warnings"]:
                print("  " + line)
            if report["cost"]:
                print("  " + json.dumps(report["cost"]))
            if interval:
                print("  LP interval " + json.dumps(interval))
            return 0 if report["ok"] else 4
        import faulthandler
        try:
            faulthandler.enable()                           # a crash in native code leaves a trace on stderr
        except (OSError, ValueError):                       # stderr is not a real file (captured output)
            pass
        try:
            sol = solve(inst, time_budget=args.time, seed=args.seed, max_iters=args.iters, proof_time=args.proof_time,
                        checkpoint=args.out, lp=args.lp)
        except ValueError as exc:
            print(f"cannot solve: {exc}")
            return 1
        save_solution(sol, args.out)
        print(sol["status"])
        if "schedule" in sol:
            plan = sol["schedule"]
            print(f"  ILS {plan['initial_iterations']} initial + {plan['resumed_iterations']} resumed rounds; "
                  f"LP stages {plan['lp_stage_seconds']:.2f} s of {plan['proof_budget']:.2f} s proof budget")
        if "lp_attempts" in sol:
            for i, attempt in enumerate(sol["lp_attempts"], 1):
                print(f"  LP attempt {i} " + json.dumps(attempt))
        elif "lp" in sol:
            print("  LP " + json.dumps(sol["lp"]))
        for reason in sol.get("reasons", []):
            print("  " + reason)
        if "upper_bound" in sol:
            print(f"  cost {sol['upper_bound']:.2f} (setup {sol['cost']['setup']:.2f}, drive {sol['cost']['drive']:.2f}, "
                  f"walk {sol['cost']['walk']:.2f}); lower bound {sol['lower_bound']:.2f}; gap {sol['gap_percent']:.6g}%")
            if "lp_certificate" in sol:
                interval = sol.get("lp_split", sol["lp_certificate"])["interval"]
                print(f"  LP interval [{interval['lower']}, {interval['upper']}], "
                      f"conservative gap {interval['gap_percent']:.6g}%")
            print(f"  stops {sol['sites']}; {sol['search']['iterations']} ILS rounds; {sol['seconds']:.1f} s in all")
            proof = sol.get("proof") or sol.get("proof_attempt")
            if proof:
                done = proof.get("reason") or ("finished" if proof.get("finished", True) else "stopped by the time limit")
                print(f"  proof by {proof['kind']}: {done}")
        if args.plot and "sites" in sol:
            if not args.world:
                print("pass --world WORLD_FOLDER to draw the solution")
                return 1
            from .viz_world import plot_solution
            from .world import load_world
            plot_solution(inst, load_world(args.world), sol, args.plot)
            print(f"written {args.plot}")
        return EXIT.get(sol["status"], 0)
    if args.cmd in ("check", "plot") and instance_kind(args.folder) == "network":
        if args.cmd == "check":
            res = check_net_instance_dir(args.folder)
            print(res.status)
            for reason in res.reasons:
                print("  " + reason)
            for key, value in res.info.items():
                print(f"  {key}: {value}")
            return EXIT.get(res.status, 0)
        if not args.world:
            print("a network problem is drawn on its world: pass --world WORLD_FOLDER")
            return 1
        from .viz_world import plot_network
        from .world import load_world
        try:
            inst = load_net_instance(args.folder)
        except InvalidInput as exc:
            print(f"{STATUS_INVALID_INPUT}\n  {exc}")
            return EXIT[STATUS_INVALID_INPUT]
        plot_network(inst, load_world(args.world), args.out)
        print(f"written {args.out}")
        return 0
    if args.cmd == "generate":
        params = GenParams(seed=args.seed, rows=args.rows, cols=args.cols, cell_size=args.cell_size,
                           n_passengers=args.passengers, K=args.k, beta_bus=args.beta, gamma_walk=args.gamma,
                           n_zones=args.zones, n_one_way=args.one_way,
                           options=Options(walk_to_B_allowed=not args.no_walk_to_b,
                                           stops_on_endpoints=not args.no_endpoint_stops))
        inst = generate(params)
        save_instance(inst, args.out)
        print(f"written {args.out}: {inst.rows} x {inst.cols}, {inst.n_passengers} passengers, K = {inst.K}")
        return 0
    if args.cmd == "check":
        res = check_instance_dir(args.folder)
        print(res.status)
        for reason in res.reasons:
            print("  " + reason)
        for key, value in res.info.items():
            print(f"  {key}: {value}")
        if res.ok:
            for item in unsupported_features(load_instance(args.folder)):
                print("  not yet supported by the solver: " + item)
        return EXIT.get(res.status, 0)
    try:
        inst = load_instance(args.folder)
    except InvalidInput as exc:
        print(f"{STATUS_INVALID_INPUT}\n  {exc}")
        return EXIT[STATUS_INVALID_INPUT]
    from .viz import plot_instance
    plot_instance(inst, args.out)
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
