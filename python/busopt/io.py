"""Reading and writing instances: a folder with `instance.json` and `.npy` layers.

Everything raw is stored exactly: arrays as .npy (C order, no pickle), numbers in JSON with Python's
shortest round-trip representation, so a load after a save gives back identical values.
Any deviation from the format raises InvalidInput; unknown keys are rejected, never ignored.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .instance import FORMAT_VERSION, OPTION_NAMES, Instance, InvalidInput, Options

JSON_NAME = "instance.json"
LAYER_FILES = {  # layer -> (file name, required)
    "drive_cost": ("drive_cost.npy", True),
    "stop_cost": ("stop_cost.npy", True),
    "bus_forbidden": ("bus_forbidden.npy", True),
    "stop_forbidden": ("stop_forbidden.npy", True),
    "walk_forbidden": ("walk_forbidden.npy", False),
    "walk_cost": ("walk_cost.npy", False),
    "drive_exit_mask": ("drive_exit_mask.npy", False),
}
PASSENGER_FILE = "passengers.npy"
TOP_KEYS = ("version", "grid", "layers", "A", "B", "passengers", "K", "k_mode", "weights", "options")


def _save_array(path: str, a: np.ndarray) -> None:
    with open(path, "wb") as fh:
        np.save(fh, np.ascontiguousarray(a), allow_pickle=False)


def save_instance(inst: Instance, folder: str) -> None:
    inst.validate()
    os.makedirs(folder, exist_ok=True)
    layers = {}
    for name, (fname, _required) in LAYER_FILES.items():
        a = getattr(inst, name)
        if a is None:
            layers[name] = None
            stale = os.path.join(folder, fname)
            if os.path.exists(stale):
                os.remove(stale)
        else:
            _save_array(os.path.join(folder, fname), a)
            layers[name] = fname
    _save_array(os.path.join(folder, PASSENGER_FILE), inst.passengers)
    doc = {
        "version": FORMAT_VERSION,
        "grid": {"rows": int(inst.rows), "cols": int(inst.cols), "cell_size": float(inst.cell_size),
                 "connectivity": int(inst.connectivity)},
        "layers": layers,
        "A": [int(v) for v in inst.A],
        "B": [int(v) for v in inst.B],
        "passengers": PASSENGER_FILE,
        "K": int(inst.K),
        "k_mode": inst.k_mode,
        "weights": {"beta_bus": float(inst.beta_bus), "gamma_walk": float(inst.gamma_walk)},
        "options": {name: getattr(inst.options, name) for name in OPTION_NAMES},
    }
    with open(os.path.join(folder, JSON_NAME), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=2, allow_nan=False)
        fh.write("\n")


def _keys(obj, name: str, allowed, required=None) -> None:
    if not isinstance(obj, dict):
        raise InvalidInput(name, "must be a JSON object")
    unknown = sorted(set(obj) - set(allowed))
    if unknown:
        raise InvalidInput(f"{name}.{unknown[0]}" if name else unknown[0], "unknown field")
    missing = [k for k in (allowed if required is None else required) if k not in obj]
    if missing:
        raise InvalidInput(f"{name}.{missing[0]}" if name else missing[0], "missing field")


def _load_array(folder: str, field_name: str, fname) -> np.ndarray:
    if not isinstance(fname, str) or not fname or os.path.basename(fname) != fname or not fname.endswith(".npy"):
        raise InvalidInput(field_name, "must be the name of a .npy file inside the instance folder")
    path = os.path.join(folder, fname)
    if not os.path.isfile(path):
        raise InvalidInput(field_name, f"file {fname} not found")
    try:
        return np.load(path, allow_pickle=False)
    except Exception as exc:  # corrupt or pickled file
        raise InvalidInput(field_name, f"cannot read {fname}: {exc}") from None


def load_instance(folder: str) -> Instance:
    path = os.path.join(folder, JSON_NAME)
    if not os.path.isfile(path):
        raise InvalidInput(JSON_NAME, "file not found")
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh, parse_constant=lambda name: (_ for _ in ()).throw(ValueError(f"{name} is not allowed")))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidInput(JSON_NAME, f"not valid JSON: {exc}") from None

    _keys(doc, "", TOP_KEYS)
    if doc["version"] != FORMAT_VERSION or isinstance(doc["version"], bool):
        raise InvalidInput("version", f"this reader understands version {FORMAT_VERSION} only")
    grid = doc["grid"]
    _keys(grid, "grid", ("rows", "cols", "cell_size", "connectivity"))
    layers = doc["layers"]
    _keys(layers, "layers", tuple(LAYER_FILES), required=[k for k, (_, req) in LAYER_FILES.items() if req])
    weights = doc["weights"]
    _keys(weights, "weights", ("beta_bus", "gamma_walk"))
    opts = doc["options"]
    _keys(opts, "options", OPTION_NAMES, required=())

    arrays = {}
    for name, (_fname, required) in LAYER_FILES.items():
        ref = layers.get(name)
        if ref is None:
            if required:
                raise InvalidInput(f"layers.{name}", "this layer is required")
            arrays[name] = None
        else:
            arrays[name] = _load_array(folder, f"layers.{name}", ref)
    passengers = _load_array(folder, "passengers", doc["passengers"])

    def cell(name):
        v = doc[name]
        if not isinstance(v, list) or len(v) != 2:
            raise InvalidInput(name, "must be [row, col]")
        return tuple(v)

    inst = Instance(
        rows=grid["rows"], cols=grid["cols"], cell_size=grid["cell_size"], connectivity=grid["connectivity"],
        drive_cost=arrays["drive_cost"], stop_cost=arrays["stop_cost"],
        bus_forbidden=arrays["bus_forbidden"], stop_forbidden=arrays["stop_forbidden"],
        walk_forbidden=arrays["walk_forbidden"], walk_cost=arrays["walk_cost"],
        drive_exit_mask=arrays["drive_exit_mask"],
        A=cell("A"), B=cell("B"), passengers=passengers, K=doc["K"], k_mode=doc["k_mode"],
        beta_bus=weights["beta_bus"], gamma_walk=weights["gamma_walk"], options=Options(**opts),
    )
    if isinstance(inst.cell_size, int) and not isinstance(inst.cell_size, bool):
        inst.cell_size = float(inst.cell_size)
    for name in ("beta_bus", "gamma_walk"):
        v = getattr(inst, name)
        if isinstance(v, int) and not isinstance(v, bool):
            setattr(inst, name, float(v))
    return inst.validate()
