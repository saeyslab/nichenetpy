# type: ignore

"""
Tests of the choice of one solution from a Pareto front (weighted stress function method), with fronts for which the
right choice is known: symmetric fronts, more weight on an objective, and invariances (order of the solutions, order
of the objectives, rescaling of the objectives for the normalized version). The objectives are maximized.
"""

import itertools

import numpy as np
import pytest

from nichenetpy.parameter_optimization import (
    choose_pareto_optimal_solution,
    choose_pareto_optimal_solution_normalized,
    weighted_stress_function,
)

# linear front x1 + x2 = 1
LINEAR_FRONT = [(x, 1 - x) for x in np.linspace(0, 1, 101).tolist()]
# quarter circle x1^2 + x2^2 = 1
CIRCLE_FRONT = [(np.cos(t), np.sin(t)) for t in np.linspace(0, np.pi / 2, 91).tolist()]


@pytest.mark.parametrize("choose", [choose_pareto_optimal_solution, choose_pareto_optimal_solution_normalized])
def test_equal_weights_symmetric_front_middle(choose):
    np.testing.assert_allclose(LINEAR_FRONT[choose(LINEAR_FRONT, [1, 1])], (0.5, 0.5))
    np.testing.assert_allclose(CIRCLE_FRONT[choose(CIRCLE_FRONT, [1, 1])], (np.sqrt(0.5), np.sqrt(0.5)))


def test_three_objectives_symmetric_front_middle():
    # the simplex x1 + x2 + x3 = 1 on a grid that contains (1/3, 1/3, 1/3)
    grid = np.linspace(0, 1, 31).tolist()
    front = [(a, b, 1 - a - b) for a, b in itertools.product(grid, repeat=2) if a + b <= 1 + 1e-12]
    np.testing.assert_allclose(front[choose_pareto_optimal_solution(front, [1, 1, 1])], (1 / 3, 1 / 3, 1 / 3))


@pytest.mark.parametrize("front", [LINEAR_FRONT, CIRCLE_FRONT])
def test_more_weight_better_objective(front):
    # more weight on objective 1 gives a solution that is better on objective 1 (and the extreme weights don't give
    # the middle)
    chosen = [
        front[choose_pareto_optimal_solution(front, [w, 1 - w])][0] for w in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)
    ]
    assert all(a < b for a, b in itertools.pairwise(chosen))


def test_weights_scale_invariant():
    # only the relative weights matter
    assert choose_pareto_optimal_solution(CIRCLE_FRONT, [0.3, 0.7]) == choose_pareto_optimal_solution(
        CIRCLE_FRONT, [3, 7]
    )


@pytest.mark.parametrize("choose", [choose_pareto_optimal_solution, choose_pareto_optimal_solution_normalized])
def test_order_of_solutions(choose):
    perm = np.random.default_rng(0).permutation(len(CIRCLE_FRONT)).tolist()
    shuffled = [CIRCLE_FRONT[i] for i in perm]
    np.testing.assert_allclose(shuffled[choose(shuffled, [0.3, 0.7])], CIRCLE_FRONT[choose(CIRCLE_FRONT, [0.3, 0.7])])


@pytest.mark.parametrize("choose", [choose_pareto_optimal_solution, choose_pareto_optimal_solution_normalized])
def test_swap_objectives_and_weights(choose):
    swapped = [(b, a) for a, b in CIRCLE_FRONT]
    np.testing.assert_allclose(
        swapped[choose(swapped, [0.7, 0.3])][::-1], CIRCLE_FRONT[choose(CIRCLE_FRONT, [0.3, 0.7])]
    )


def test_normalized_affine_invariant():
    # min-max normalization: rescaling and shifting an objective doesn't change the choice
    scaled = [(10 * a + 3, 0.1 * b - 2) for a, b in CIRCLE_FRONT]
    assert choose_pareto_optimal_solution_normalized(scaled, [0.3, 0.7]) == choose_pareto_optimal_solution_normalized(
        CIRCLE_FRONT, [0.3, 0.7]
    )


def test_normalized_equals_choice_on_normalized_values():
    # by definition: min-max normalize every objective, then choose
    front = [(0.2 + 0.5 * a, 3 * b) for a, b in CIRCLE_FRONT]
    values = np.array(front)
    normalized = (values - values.min(axis=0)) / (values.max(axis=0) - values.min(axis=0))
    assert choose_pareto_optimal_solution_normalized(front, [0.6, 0.4]) == choose_pareto_optimal_solution(
        normalized.tolist(), [0.6, 0.4]
    )


def test_normalized_ignores_objectives_without_variance():
    # the second objective has the same value for every solution: the choice is the one made on the other objectives,
    # with their weights
    with_constant = [(a, 0.5, b) for a, b in CIRCLE_FRONT]
    assert choose_pareto_optimal_solution_normalized(
        with_constant, [0.3, 0.9, 0.7]
    ) == choose_pareto_optimal_solution_normalized(CIRCLE_FRONT, [0.3, 0.7])


def test_normalized_no_variance_first_solution():
    assert choose_pareto_optimal_solution_normalized([(0.5, 0.2), (0.5, 0.2), (0.5, 0.2)], [1, 1]) == 0


@pytest.mark.parametrize("choose", [choose_pareto_optimal_solution, choose_pareto_optimal_solution_normalized])
def test_weights_not_changed(choose):
    weights = [2, 6]
    choose(CIRCLE_FRONT, weights)
    assert weights == [2, 6]
    weights = np.array([2.0, 6.0])
    choose(CIRCLE_FRONT, weights)
    np.testing.assert_array_equal(weights, [2.0, 6.0])


@pytest.mark.parametrize("choose", [choose_pareto_optimal_solution, choose_pareto_optimal_solution_normalized])
def test_generators(choose):
    # objective values and weights may be generators (iterated once)
    assert choose((s for s in CIRCLE_FRONT), (w for w in (0.3, 0.7))) == choose(CIRCLE_FRONT, [0.3, 0.7])


def test_single_solution():
    assert choose_pareto_optimal_solution([(0.4, 0.6)], [1, 1]) == 0


@pytest.mark.parametrize("w", [0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95])
def test_stress_function_shape(w):
    # the stress of an objective goes down as its value goes up: strictly decreasing on [0, 1], continuous at the
    # change of formula (x = w), and 0 for the best value 1
    f = weighted_stress_function(w)
    values = np.array([f(x) for x in np.linspace(0, 1, 10001).tolist()])
    assert np.all(np.diff(values) < 0)
    assert f(w - 1e-9) == pytest.approx(f(w + 1e-9), abs=1e-6)
    assert f(1) == pytest.approx(0, abs=1e-12)


def test_stress_function_more_weight_more_stress():
    # at the same value, an objective with more weight has more stress (so it is pushed up more)
    for x in (0.1, 0.3, 0.5, 0.7, 0.9):
        stresses = [weighted_stress_function(w)(x) for w in (0.1, 0.3, 0.5, 0.7, 0.9)]
        assert all(a < b for a, b in itertools.pairwise(stresses))


@pytest.mark.parametrize("args", [(5, [1, 1]), (LINEAR_FRONT, 1)])
def test_wrong_types(args):
    with pytest.raises(TypeError):
        choose_pareto_optimal_solution(*args)
