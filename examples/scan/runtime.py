"""Public Git checkout uses dependencies installed by requirements.txt."""
from contextlib import contextmanager
from importlib.util import find_spec


@contextmanager
def libraries():
    for module in ("numpy", "scipy", "matplotlib", "PIL"):
        if find_spec(module) is None:
            raise RuntimeError(f"Missing {module}. Install the repository requirements.txt.")
    yield "interpreter"
