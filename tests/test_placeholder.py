"""Smoke tests verifying the pyoptex package imports and basic utilities work."""

import subprocess
import sys

import numpy as np


def test_import():
    import pyoptex  # noqa: F401


def test_version():
    import pyoptex

    assert isinstance(pyoptex.__version__, str)
    parts = pyoptex.__version__.split(".")
    assert len(parts) >= 2


def test_numpy_available():
    arr = np.array([1.0, 2.0, 3.0])
    assert arr.sum() == 6.0


def test_set_seed_root_export():
    """set_seed is importable from pyoptex, and importing pyoptex does not load numba before set_nb_cores."""
    import pyoptex
    from pyoptex._seed import set_seed

    assert pyoptex.set_seed is set_seed
    code = "import sys; from pyoptex.utils.runtime import set_nb_cores; assert 'numba' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
