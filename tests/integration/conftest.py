"""
conftest.py for integration tests.

Mocks heavy external service dependencies that are not installed in the test
environment so that importing the orchestrator and worker modules does not fail
at collection time.

These mocks are installed into ``sys.modules`` at the very first import of this
conftest (pytest loads conftest files before collecting the test modules in the
same directory). The orchestrator/worker test files themselves mock the
*behavior* of these services via ``@patch``; here we only prevent the
``ModuleNotFoundError`` that would otherwise abort test collection.

Only modules that are genuinely missing are mocked (``setdefault`` is not used
because we want to skip already-installed packages such as numpy/networkx).
"""
import sys
import importlib.util
from unittest.mock import MagicMock


def _is_installed(module_name: str) -> bool:
    """Return True if a top-level package can be resolved on sys.path."""
    return importlib.util.find_spec(module_name) is not None


def _make_module_mock(name: str) -> MagicMock:
    """Create a MagicMock that behaves like an importable package.

    Setting ``__path__`` makes Python treat it as a regular package so that
    ``from <pkg>.<sub> import X`` style imports resolve against ``sys.modules``.
    """
    mock = MagicMock()
    mock.__name__ = name
    mock.__path__ = []  # marks it as a package
    mock.__spec__ = None
    return mock


def _install_mock(name: str) -> None:
    """Install a mock for ``name`` and any missing parent packages.

    Submodules (e.g. ``deepeval.metrics``) are also pre-registered so that
    ``from deepeval.metrics import GEval`` works without touching the (absent)
    real package.
    """
    parts = name.split(".")
    for i in range(len(parts)):
        sub = ".".join(parts[: i + 1])
        # Only mock if this exact module isn't already loaded/installable.
        if sub in sys.modules:
            continue
        if i == 0 and _is_installed(sub):
            # Real top-level package exists; don't shadow it.
            continue
        sys.modules[sub] = _make_module_mock(sub)


# Top-level packages that are not installed in the test environment but are
# imported transitively by src.pipeline.orchestrator / src.worker.
_MISSING_PACKAGES = [
    "neo4j",
    "langchain_neo4j",
    "pika",
    "deepeval",
    "igraph",
    "leidenalg",
    "community",
    "hdbscan",
    "umap",
]

# Submodules imported via ``from <pkg>.<sub> import ...``. These must be present
# in sys.modules even when their parent is mocked, otherwise Python raises
# ModuleNotFoundError for the submodule path.
_MISSING_SUBMODULES = [
    "deepeval.metrics",
    "deepeval.test_case",
    "deepeval.models",
]

for _pkg in _MISSING_PACKAGES + _MISSING_SUBMODULES:
    _install_mock(_pkg)
