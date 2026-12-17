import gc
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True, scope="module")
def _free_jax_compile_caches():
    """MJX tests compile large programs; on an 8 GB CPU box a single pytest process ran out of memory once they piled
    up across test modules. Drop JAX's compile caches after each module (no-op when jax isn't imported)."""
    yield
    if "jax" in sys.modules:
        sys.modules["jax"].clear_caches()
        try:
            from hera.mjx.evaluation import clear_evaluators
            clear_evaluators()
        except Exception:
            pass
    gc.collect()
