"""Learned one-pass heuristic of Lecture 2, equation (8).

At step i, with remaining capacity b_i:
    x_i = floor( (b_i / a_i) * phi_theta(s_i) ),   phi_theta(s_i) in [0, 1]
    s_i = [1, c_i / a_i, c_i / b_i, a_i / b_i, b_i / b]
phi = 1 everywhere gives back greedy.

Every state function takes (value, weight, remaining, capacity, first_value, first_weight),
where (first_value, first_weight) is the densest item; the lecture state ignores it.
"""

import math
import random

from knapsack_problem import build_instance, greedy, minimal_scale


def compute_state(value, weight, remaining, capacity, first_value, first_weight):
    """State s_i of the lecture: [1, c_i/a_i, c_i/b_i, a_i/b_i, b_i/b]."""
    return [
        1.0,
        value / weight,
        value / remaining,
        weight / remaining,
        remaining / capacity,
    ]


def compute_state_with_waste(value, weight, remaining, capacity, first_value, first_weight):
    """Lecture state plus the wasted fraction (b_i mod a_i) / b_i.

    The waste is the part of the remaining capacity that stays unused if we
    take the item as many times as possible. On the trap it is about 0.5,
    on the items of the optimum about 0, whatever the scale M.
    """
    waste = (remaining % weight) / remaining
    lecture_state = compute_state(value, weight, remaining, capacity, first_value, first_weight)
    return lecture_state + [waste]


def compute_unit_free_state(value, weight, remaining, capacity, first_value, first_weight):
    """State with the waste, where no component depends on the unit of the values.

    c_i/a_i becomes the relative density (c_i/a_i) / (c_1/a_1), in (0, 1];
    c_i/b_i becomes c_i / (c_1/a_1 * b_i): the value of item i compared to what
    the densest item would bring in the same room.
    Both are computed from integer products, so multiplying every value by
    the same integer gives exactly the same state.
    """
    relative_density = (value * first_weight) / (weight * first_value)
    relative_value = (value * first_weight) / (first_value * remaining)
    waste = (remaining % weight) / remaining
    return [
        1.0,
        relative_density,
        relative_value,
        weight / remaining,
        remaining / capacity,
        waste,
    ]


def compute_fill_and_waste_state(value, weight, remaining, capacity, first_value, first_weight):
    """State [1, b_i / b, waste], used only in the ablation of the report."""
    return [1.0, remaining / capacity, (remaining % weight) / remaining]


def compute_waste_state(value, weight, remaining, capacity, first_value, first_weight):
    """Final state [1, (b_i mod a_i) / b_i]: the waste alone."""
    return [1.0, (remaining % weight) / remaining]


def state_dimension(state_function):
    """Number of components of the states produced by state_function."""
    return len(state_function(1, 1, 1, 1, 1, 1))


def scalar_product(theta, state):
    total = 0.0
    for theta_component, state_component in zip(theta, state):
        total += theta_component * state_component
    return total


def sigmoid(z):
    """1 / (1 + e^-z), written to avoid overflow for very negative z."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def sigmoid_policy(theta, state):
    """phi(s) = sigmoid(theta^T s)."""
    return sigmoid(scalar_product(theta, state))


def clipped_relu_policy(theta, state):
    """phi(s) = clip(1 - ReLU(theta^T s), 0, 1)."""
    relu = max(scalar_product(theta, state), 0.0)
    return min(max(1.0 - relu, 0.0), 1.0)


def learned_heuristic(values, weights, capacity, theta, policy, state_function=compute_state):
    """One pass over the items (sorted by density), equation (8).

    policy is sigmoid_policy or clipped_relu_policy, state_function is
    compute_state (lecture), compute_state_with_waste or compute_unit_free_state.
    Returns (quantities, total_value).
    """
    first_value, first_weight = values[0], weights[0]
    quantities = []
    remaining = capacity
    for value, weight in zip(values, weights):
        if remaining == 0:
            copies = 0  # bag full: nothing fits, and the state would divide by 0
        else:
            state = state_function(value, weight, remaining, capacity, first_value, first_weight)
            fraction = policy(theta, state)
            copies = math.floor(remaining / weight * fraction)
            copies = min(copies, remaining // weight)
        quantities.append(copies)
        remaining -= copies * weight

    total_value = 0
    for value, copies in zip(values, quantities):
        total_value += value * copies
    return quantities, total_value


def fast_waste_heuristic(weights, capacity, theta):
    """Same decisions as learned_heuristic(..., clipped_relu_policy, compute_waste_state),
    rewritten to need fewer operations and no division by b_i.

    With r = b_i mod a_i and z = theta_0 + theta_1 * r / b_i, equation (8) gives
    x_i = floor((b_i / a_i)(1 - z)) = floor((alpha * b_i - theta_1 * r) / a_i),
    alpha = 1 - theta_0, when 0 < z < 1. Bounding the result by 0 and by
    q = b_i // a_i gives back the cases phi = 1 (z <= 0) and phi = 0 (z >= 1),
    and x_i = 0 when b_i = 0.
    When the numerator is positive, int() is the floor; when it is <= 0, x_i = 0.
    Returns the quantities.
    """
    alpha = 1.0 - theta[0]
    beta = theta[1]
    quantities = []
    remaining = capacity
    for weight in weights:
        max_copies = remaining // weight
        leftover = remaining % weight
        numerator = alpha * remaining - beta * leftover
        if numerator <= 0:
            copies = 0
        else:
            copies = int(numerator / weight)
            if copies > max_copies:
                copies = max_copies
        quantities.append(copies)
        remaining -= weight * copies
    return quantities


def check_fast_heuristic_is_equivalent(trials=20000, seed=0):
    """fast_waste_heuristic must give exactly the quantities of equation (8)."""
    rng = random.Random(seed)
    for _ in range(trials):
        item_count = rng.randint(1, 20)
        capacity = rng.randint(1, 2000)
        weights = [rng.randint(1, capacity) for _ in range(item_count)]
        values = [rng.randint(1, 3 * weight) for weight in weights]  # unused by the decisions
        theta = [rng.uniform(-100, 100), rng.uniform(-100, 100)]
        expected, _ = learned_heuristic(values, weights, capacity, theta,
                                        clipped_relu_policy, compute_waste_state)
        assert fast_waste_heuristic(weights, capacity, theta) == expected, (weights, capacity, theta)
    print(f"fast heuristic: same quantities as equation (8) on {trials} random instances")


def check_full_policy_gives_greedy(max_item_count=15, max_scale=80):
    """With phi = 1 everywhere, the heuristic must return greedy's solution."""
    states = [compute_state, compute_state_with_waste, compute_unit_free_state,
              compute_waste_state]
    for item_count in range(4, max_item_count + 1):
        for scale in range(minimal_scale(item_count), max_scale + 1):
            values, weights, capacity, _, _ = build_instance(scale, item_count)
            expected = greedy(values, weights, capacity)
            for state_function in states:
                dimension = state_dimension(state_function)
                theta_clipped_relu = [0.0] * dimension               # 1 - ReLU(0) = 1
                theta_sigmoid = [50.0] + [0.0] * (dimension - 1)     # sigmoid(50) = 1.0
                assert learned_heuristic(values, weights, capacity, theta_clipped_relu,
                                         clipped_relu_policy, state_function) == expected
                assert learned_heuristic(values, weights, capacity, theta_sigmoid,
                                         sigmoid_policy, state_function) == expected
    print("phi = 1 gives greedy on every instance tested (all states)")


def check_outputs_are_feasible(trials=3000, seed=0):
    """With random theta, every solution of equation (8) must fit in the knapsack."""
    rng = random.Random(seed)
    states = [compute_state, compute_unit_free_state, compute_waste_state]
    for _ in range(trials):
        item_count = rng.randint(4, 15)
        scale = rng.randint(minimal_scale(item_count), 200)
        values, weights, capacity, _, _ = build_instance(scale, item_count)
        for state_function in states:
            theta = [rng.uniform(-10, 10) for _ in range(state_dimension(state_function))]
            for policy in (sigmoid_policy, clipped_relu_policy):
                quantities, _ = learned_heuristic(values, weights, capacity, theta, policy,
                                                  state_function)
                assert min(quantities) >= 0
                assert sum(q * w for q, w in zip(quantities, weights)) <= capacity
    print(f"equation (8): every solution is feasible ({trials} random instances and theta)")


def check_unit_free_state_is_invariant(trials=2000, seed=0):
    """Multiplying every value by the same integer must not change the solution."""
    rng = random.Random(seed)
    for _ in range(trials):
        item_count = rng.randint(4, 15)
        scale = rng.randint(minimal_scale(item_count), 300)
        values, weights, capacity, _, _ = build_instance(scale, item_count)
        theta = [rng.uniform(-20, 20) for _ in range(6)]
        factor = rng.randint(2, 1000)
        scaled_values = [value * factor for value in values]
        for policy in (sigmoid_policy, clipped_relu_policy):
            quantities, _ = learned_heuristic(values, weights, capacity, theta, policy,
                                              compute_unit_free_state)
            scaled_quantities, _ = learned_heuristic(scaled_values, weights, capacity, theta,
                                                     policy, compute_unit_free_state)
            assert quantities == scaled_quantities, (scale, item_count, factor)
    print("unit-free state: same solution when every value is multiplied by a constant")


def main():
    check_full_policy_gives_greedy()
    check_outputs_are_feasible()
    check_unit_free_state_is_invariant()
    check_fast_heuristic_is_equivalent()


if __name__ == "__main__":
    main()
