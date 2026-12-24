"""busopt: bus route and stop planning. Python layer (reference implementation, data, checks, plots)."""
import os as _os

# One thread for the linear-algebra library. The solver gains nothing from more (its products are small), and
# long runs crashed with an access violation while the library's thread pool was in use.
# Set the variable yourself before importing to choose otherwise.
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .check import CheckResult, check_feasibility, check_instance, check_instance_dir
from .generator import GenParams, generate
from .instance import (DIRS, DIR_NAMES, FORMAT_VERSION, STATUS_INFEASIBLE, STATUS_INVALID_INPUT, STATUS_OK,
                       Instance, InvalidInput, Options, to_fixed, unsupported_features)
from .io import load_instance, save_instance
from .network import (NetInstance, NetOptions, check_net_feasibility, check_net_instance, check_net_instance_dir,
                      load_net_instance, save_net_instance)
from .world import World, WorldParams, generate_world, load_world, save_world
from .abstraction import AbstractParams, abstract

__all__ = [
    "CheckResult", "check_feasibility", "check_instance", "check_instance_dir", "GenParams", "generate",
    "DIRS", "DIR_NAMES", "FORMAT_VERSION", "STATUS_INFEASIBLE", "STATUS_INVALID_INPUT", "STATUS_OK",
    "Instance", "InvalidInput", "Options", "to_fixed", "unsupported_features", "load_instance", "save_instance",
    "NetInstance", "NetOptions", "check_net_feasibility", "check_net_instance", "check_net_instance_dir",
    "load_net_instance", "save_net_instance", "World", "WorldParams", "generate_world", "load_world", "save_world",
    "AbstractParams", "abstract",
]
