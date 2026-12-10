# Define the version number
__version__ = "1.2.1"

__all__ = ["__version__", "set_seed"]


def __getattr__(name):
    # set_seed is imported on first use: importing it here would load numba whenever any pyoptex module is
    # imported, before pyoptex.utils.runtime.set_nb_cores can limit its threads
    if name == "set_seed":
        from ._seed import set_seed

        globals()["set_seed"] = set_seed
        return set_seed
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
