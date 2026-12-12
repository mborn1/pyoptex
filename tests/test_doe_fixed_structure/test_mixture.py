import re
from multiprocessing.reduction import ForkingPickler

import numpy as np
import pandas as pd
import pytest

from pyoptex._seed import set_seed
from pyoptex.doe.fixed_structure import Factor, create_fixed_structure_design, create_parameters, default_fn
from pyoptex.doe.fixed_structure.init import init_random
from pyoptex.doe.fixed_structure.metric import Dopt
from pyoptex.utils.model import mixture_model2Y2X, mixture_scheffe_model, mixtureY2X, model2Y2X, partial_rsm_names
from tests._helpers import assert_frame_equal, load_reference


def test_mixture():
    ref = load_reference("doe_fixed_structure/mixture")
    set_seed(42)

    nruns = 20
    factors = [
        Factor("A", type="mixture", levels=np.arange(0, 1.001, 0.05)),
        Factor("B", type="mixture", levels=np.arange(0, 1.001, 0.05)),
        Factor("C", type="mixture", levels=np.arange(0.2, 0.501, 0.05)),
    ]
    assert [str(f.name) for f in factors] == ref["factor_names"]
    assert nruns == ref["nruns"]

    Y2X = mixtureY2X(factors, mixture_effects=(("A", "B", "C"), "tfi"))
    metric = Dopt()

    n_tries = 10
    fn = default_fn(factors, metric, Y2X)
    params = create_parameters(factors, fn, nruns)

    Y, state = create_fixed_structure_design(params, n_tries=n_tries)
    Y["D"] = 1 - Y.sum(axis=1)

    assert list(Y.shape) == ref["Y_shape"]
    assert Y.columns.tolist() == ref["Y_columns"]
    np.testing.assert_allclose(state.metric, ref["metric"], rtol=1e-6)
    assert_frame_equal(Y, {"shape": ref["Y_shape"], "columns": ref["Y_columns"], "data": ref["Y_values"]})

    # The Y2X function can go to worker processes: the copy gives the same model matrix
    restored = ForkingPickler.loads(ForkingPickler.dumps(Y2X))
    np.testing.assert_array_equal(restored(state.Y), Y2X(state.Y))


def test_mixture_region_sampling():
    """The I-optimal moments sample the mixture region: each component within the range of its levels, the shares
    summing to 1, and uniformly. Without bounds, every share of 4 components is 1/4 on average. With two components
    of 0 to 5% next to six of 0 to 100% (narrow ones from their box, the others from the simplex), a narrow share has
    the uniform mean 0.02369 = integral of x (1 - x - y)^6 / integral of (1 - x - y)^6 over [0, 0.05]^2. The mixed
    set uses 200,000 samples, so that an error of one in the exponent of the acceptance step (about 1%) is detected."""
    set_seed(42)
    for factors, n, mean, rtol, mean_square in (
        (
            [Factor("A", type="mixture", levels=[0.5, 0.8]), Factor("B", type="mixture", levels=[0, 0.1]), Factor("T")],
            20000,
            None,
            None,
            None,
        ),
        (
            [Factor(f"X{i}", type="mixture", levels=[0, 0.05 if i < 2 else 1]) for i in range(8)],
            200000,
            0.02369,
            0.005,
            None,
        ),
        ([Factor(f"X{i}", type="mixture", levels=[0, 1]) for i in range(3)], 20000, 0.25, 0.02, 0.1),
    ):
        Y2X = model2Y2X(partial_rsm_names({str(f.name): "lin" for f in factors}), factors)
        params = create_parameters(factors, default_fn(factors, Dopt(), Y2X), 20)
        Y = init_random(params, n, complete=True)
        mixture = Y[:, [f.is_mixture for f in factors]]
        shares = np.column_stack([mixture, 1 - mixture.sum(axis=1)])
        lower = [min(f.levels) for f in factors if f.is_mixture]
        upper = [max(f.levels) for f in factors if f.is_mixture]
        assert np.all((mixture >= lower) & (mixture <= upper)) and np.all(shares[:, -1] >= -1e-6)
        if mean is not None:
            np.testing.assert_allclose(shares[:, 0].mean(), mean, rtol=rtol)
        if mean_square is not None:
            # Uniform on the simplex of 4 shares: mean square 1/10 (a less spread distribution gives less)
            np.testing.assert_allclose(np.mean(shares**2, axis=0), mean_square, rtol=0.03)


_MIXTURE_FACTORS = [Factor(name, type="mixture") for name in "ABC"] + [Factor("P")]


def _with_term(model, **powers):
    """The model with one more term."""
    return pd.concat([model, pd.DataFrame([{col: powers.get(col, 0) for col in model.columns}])], ignore_index=True)


def test_mixture_model2Y2X_edited_model():
    """
    The Scheffé model of three mixture factors, a process factor and their crossings (mixture_scheffe_model),
    with the blend A * B dropped: the same model matrix as mixtureY2X without that term's column.
    """
    model = mixture_scheffe_model((("A", "B", "C"), "tfi"), {"P": "lin"}, "lin", mcomp="D")
    blend = np.flatnonzero((model["A"] == 1) & (model["B"] == 1) & (model.drop(columns=["A", "B"]) == 0).all(axis=1))
    assert len(blend) == 1
    edited = model.drop(index=blend)

    # An encoded design of a few runs: the components (fractions of A, B and C, D the rest) and P
    rng = np.random.default_rng(1)
    Y = np.column_stack((rng.dirichlet(np.ones(4), size=6)[:, :3], rng.uniform(-1, 1, size=6)))
    full = mixtureY2X(_MIXTURE_FACTORS, (("A", "B", "C"), "tfi"), {"P": "lin"}, "lin")(Y)
    np.testing.assert_allclose(mixture_model2Y2X(edited, _MIXTURE_FACTORS)(Y), np.delete(full, blend, axis=1))


@pytest.mark.parametrize(
    ("model", "terms"),
    [
        # An intercept next to all the components: A + B + C + D = 1
        (_with_term(mixture_scheffe_model((("A", "B", "C"), "lin"), {"P": "lin"}, mcomp="D")), "A, B, C, D, cst"),
        # A^2 next to all of A's blends: A^2 = A (1 - B - C - D)
        (
            _with_term(mixture_scheffe_model((("A", "B", "C"), "tfi"), {"P": "lin"}, mcomp="D"), A=2),
            "A, A * B, A * C, A * D, A^2",
        ),
        # A process main effect next to all its crossings with the components: P = P (A + B + C + D)
        (
            _with_term(mixture_scheffe_model((("A", "B", "C"), "lin"), {"P": "lin"}, "lin", mcomp="D"), P=1),
            "P * D, A * P, B * P, C * P, P",
        ),
    ],
    ids=["intercept", "square", "process"],
)
def test_mixture_model2Y2X_dependent_terms(model, terms):
    """Terms that are linearly dependent on the mixture cannot all be estimated: the error names them."""
    with pytest.raises(AssertionError, match=re.escape(f"The terms {terms} are linearly dependent on a mixture")):
        mixture_model2Y2X(model, _MIXTURE_FACTORS)


def test_mixture_model2Y2X_categorical_crossing():
    """
    Two components (A and the omitted one) crossed with a 3-level categorical process factor are estimable, so the
    check accepts the model: one column per component and two per crossing. With too few check points, or levels
    that are not all sampled often enough, such a crossing looks like a dependency.
    """
    factors = [Factor("A", type="mixture"), Factor("C", type="categorical", levels=list("xyz"))]
    Y2X = mixtureY2X(factors, (("A",), "lin"), {"C": "lin"}, "lin")
    Y = np.array([[0.2, 1, 0], [0.5, 0, 1], [0.7, -1, -1]])
    assert Y2X(Y).shape == (3, 2 + 2 * 2)
