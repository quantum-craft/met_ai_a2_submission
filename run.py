"""Run from any working directory. All default paths are relative to this repository."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))

from busopt.experiment import check_bound, measurements, scenario, solve_case, study, write_json
from busopt.network import load_net_instance, save_net_instance
from busopt.planning import build_city, check_plan, direct_route, validate_city

CITY = ROOT / "examples" / "city"
EXE = ROOT / "cpp" / "build" / ("busopt_cpp.exe" if os.name == "nt" else "busopt_cpp")


def parse():
    parser = argparse.ArgumentParser(description="Daily cost of an A to B bus service")
    commands = parser.add_subparsers(dest="action", required=True)
    gen = commands.add_parser("generate", help="create a synthetic city and freeze demand")
    gen.add_argument("--world", type=int, default=201)
    gen.add_argument("--out", type=Path, default=ROOT / "out" / "city")
    run = commands.add_parser("solve", help="plan, check and draw a route")
    run.add_argument("--k", type=int, help="maximum number of new stops, including zero")
    run.add_argument("--beta", type=float, help="daily cost per metre of bus route")
    run.add_argument("--gamma", type=float, help="cost per passenger-second walked")
    run.add_argument("--fixed", type=float, help="daily fee per stop on level ground")
    run.add_argument("--close", default="middle", help="middle (default), none, or bus arc ID")
    run.add_argument("--method", choices=["joint", "route_first", "stops_first"], default="joint")
    run.add_argument("--out", type=Path, default=ROOT / "out" / "plan")
    run.add_argument("--no-plot", action="store_true")
    check = commands.add_parser("verify", help="recompute a saved plan from its network and itinerary")
    check.add_argument("folder", type=Path, nargs="?", default=ROOT / "out" / "plan")
    compare = commands.add_parser("study", help="run the comparisons on the same city")
    compare.add_argument("--out", type=Path, default=ROOT / "out" / "study")
    audit = commands.add_parser("audit", help="verify all submitted plans and recompute the cost table")
    audit.add_argument("--results", type=Path, default=ROOT / "results")
    audit.add_argument("--certificate", type=Path, help="override the optional bound.json in the results folder")
    bound = commands.add_parser("bound", help="generate a lower-bound certificate for the cap-8 plan")
    bound.add_argument("--seconds", type=float, default=120)
    bound.add_argument("--results", type=Path, default=ROOT / "results")
    bound.add_argument("--out", type=Path, default=ROOT / "out" / "bound.json")
    for cmd in (run, compare, audit, bound):
        cmd.add_argument("--city", type=Path, default=CITY)
    for cmd in (run, compare):
        cmd.add_argument("--exe", type=Path, default=EXE)
        cmd.add_argument("--iterations", type=int, default=100)
        cmd.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse()
    if args.action == "generate":
        inst = build_city(args.world)
        save_net_instance(inst, args.out)
        print(f"Saved {inst.n_sites} candidate locations to {args.out}")
        return
    if args.action == "verify":
        inst = load_net_instance(args.folder / "instance")
        sol = json.loads((args.folder / "solution.json").read_text(encoding="utf-8"))
        print("Verified:", check_plan(inst, sol))
        return
    city = validate_city(load_net_instance(args.city))
    if args.action == "bound":
        check_bound(city, args.results, args.out, args.seconds)
        return
    if args.action == "audit":
        study(city, args.results)
        cert = args.certificate or args.results / "bound.json"
        if args.certificate or cert.exists() or args.results.resolve() == ROOT / "results":
            check_bound(city, args.results, cert)
        print("All routes, assignments and table values verified.")
        return
    if args.action == "study":
        study(city, args.out, args.exe, args.iterations, args.seed)
        return
    if args.close == "middle":
        path = direct_route(city)
        arc = path[len(path) // 2]
    else:
        arc = None if args.close == "none" else int(args.close)
    inst = scenario(city, k=args.k, beta=args.beta, gamma=args.gamma, fixed=args.fixed, close=arc)
    sol = solve_case(inst, args.exe, args.iterations, args.seed, args.method)
    metrics = measurements(inst, sol)
    args.out.mkdir(parents=True, exist_ok=True)
    save_net_instance(inst, args.out / "instance")
    write_json(args.out / "solution.json", sol)
    if not args.no_plot:
        from busopt.figures import plot_map
        plot_map(inst, sol, args.out / "route.png", closed_arcs=inst.source["planning"]["closed_arcs"])
    print(f'Verified {args.method}: {metrics["stops"]}/{inst.K} new stops, '
          f'boarding at A: {metrics["at_A"]}, {metrics["metres"]:.1f} m')
    print(f'Daily cost = {metrics["setup"]:.2f} setup + {metrics["drive"]:.2f} driving + '
          f'{metrics["walk"]:.2f} walking = {metrics["total"]:.2f}')
    print("Saved to", args.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as err:
        sys.exit(f"Error: {err}")
