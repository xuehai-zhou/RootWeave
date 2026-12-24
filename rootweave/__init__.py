"""Crown-based tracing lives in rootweave.v5. The top-level API retains v3 behavior."""

from importlib import import_module

_V3_EXPORTS = {
    "AutoEndpointResult": ".auto_endpoints",
    "PipelineConfig": ".config",
    "detect_taproot_endpoints": ".auto_endpoints",
    "run": ".pipeline",
    "run_phase1_only": ".pipeline",
}
__all__ = list(_V3_EXPORTS)


def __getattr__(name: str):
    """Load the optional legacy stack only when a v3 entry point is requested."""
    if name not in _V3_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_V3_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
