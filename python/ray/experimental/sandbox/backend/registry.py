"""Selection of the sandbox backend that ``SandboxRuntime`` runs on.

gVisor is the default. A ``backend`` argument (of ``SandboxRuntime``,
``create`` and ``restore``, or a REST create request) or the
``RAY_SANDBOX_BACKEND`` environment variable selects another: ``gvisor``,
``substrate`` (Agent Substrate, see ``backend/substrate.py``), or an import
path ``package.module:ClassName`` of a ``BaseSandboxBackend`` subclass. The
backend is built with no arguments.
"""

import importlib
import os
from typing import Any, Callable, Dict, Optional

RAY_SANDBOX_BACKEND_ENV = "RAY_SANDBOX_BACKEND"
DEFAULT_BACKEND = "gvisor"
# Imported only when selected: substrate needs the optional ate-env-rl SDK.
BUILTIN_BACKENDS = {
    "gvisor": "ray.experimental.sandbox.backend.gvisor:GVisorSandboxBackend",
    "substrate": "ray.experimental.sandbox.backend.substrate:SubstrateSandboxBackend",
}


def load_import_path(path: str) -> Any:
    """Return the object that a ``package.module:attr.sub`` path names."""
    module_name, _, attr = path.partition(":")
    if not module_name or not attr:
        raise ValueError(f"Invalid sandbox backend import path {path!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def backend_name(name: Optional[str] = None) -> str:
    """Return the name of the backend that ``name`` selects, without importing it.

    Args:
        name: Backend name; None reads ``RAY_SANDBOX_BACKEND`` and falls back
            to ``gvisor``.

    Returns:
        A built-in name in lower case, or a ``module:Class`` import path.

    Raises:
        ValueError: ``name`` is neither.
    """
    if name is None:
        name = os.environ.get(RAY_SANDBOX_BACKEND_ENV, "").strip() or DEFAULT_BACKEND
    name = name.strip()
    if ":" in name:
        module_name, _, attr = name.partition(":")
        if not module_name or not attr:
            raise ValueError(f"Invalid sandbox backend import path {name!r}")
        return name
    if name.lower() not in BUILTIN_BACKENDS:
        raise ValueError(
            f"Unknown sandbox backend {name!r}: not one of "
            f"{sorted(BUILTIN_BACKENDS)} and not a 'module:Class' import path"
        )
    return name.lower()


def resolve_backend_factory(name: Optional[str] = None) -> Callable[[], Any]:
    """Return the class (or factory) of the named backend.

    Args:
        name: Backend name; None reads ``RAY_SANDBOX_BACKEND`` and falls back
            to ``gvisor``.

    Returns:
        A callable that builds the backend.
    """
    name = backend_name(name)
    return load_import_path(BUILTIN_BACKENDS.get(name, name))


def checkpoint_handle_info(checkpoint: str) -> Optional[Dict[str, Any]]:
    """Describe a ``substrate://`` checkpoint handle, for scheduling a restore.

    Args:
        checkpoint: A checkpoint path or handle.

    Returns:
        ``{"remote": True, "cpu": ..., "memory": ...}`` for a handle, or None
        if ``checkpoint`` isn't one.
    """
    scheme, sep, _ = str(checkpoint).partition("://")
    if not sep or scheme.lower() != "substrate":
        return None
    # The module imports without the SDK.
    from ray.experimental.sandbox.backend.substrate import handle_info

    return handle_info(str(checkpoint))
