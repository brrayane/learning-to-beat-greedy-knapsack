"""Unbounded knapsack: a family of instances where greedy is close to half the optimum.

Family (parameters scale = M and item_count = n), capacity 2M:
    item 1 (trap)        weight M + 2           value M + 3
    item 2 (j)           weight M - 1           value M - 1
    item 3 (k)           weight M + 1           value M + 1
    items 4..n (fillers) weight M - n + i - 2   value 1
Greedy value: M + 4. Optimum: items 2 and 3 once, value 2M.
Also: a numerical check of the structural proposition of the report (any instance
with a greedy ratio close to 1/2 has at most 2 heavy copies in its optimum).
"""

import random


def minimal_scale(item_count):
    """Smallest scale for which the instance belongs to the family."""
    return max(2 * item_count - 5, 5)


def build_instance(scale, item_count):
    """Return (values, weights, capacity, optimal_quantities, optimal_value)."""
    if item_count < 4:
        raise ValueError("item_count must be at least 4")
    if scale < minimal_scale(item_count):
        raise ValueError(
            f"scale must be at least {minimal_scale(item_count)}: "
            "below, filler weights break the closed-form solution"
        )

    values = [scale + 3, scale - 1, scale + 1]
    weights = [scale + 2, scale - 1, scale + 1]
    for i in range(4, item_count + 1):
        values.append(1)
        weights.append(scale - item_count + i - 2)
    capacity = 2 * scale

    optimal_quantities = [0, 1, 1] + [0] * (item_count - 3)
    optimal_value = 2 * scale
    return values, weights, capacity, optimal_quantities, optimal_value


def greedy(values, weights, capacity):
    """Greedy of the lecture, items already sorted by decreasing density.

    Returns (quantities, total_value).
    """
    quantities = []
    remaining = capacity
    for weight in weights:
        copies = remaining // weight
        quantities.append(copies)
        remaining -= copies * weight

    total_value = 0
    for value, copies in zip(values, quantities):
        total_value += value * copies
    return quantities, total_value


def exact_optimum(values, weights, capacity):
    """Optimal value by dynamic programming.

    best[c] is the best value reachable with a bag of capacity c.
    """
    best = [0] * (capacity + 1)
    for c in range(1, capacity + 1):
        for value, weight in zip(values, weights):
            if weight <= c and best[c - weight] + value > best[c]:
                best[c] = best[c - weight] + value
    return best[capacity]


def exact_solution(values, weights, capacity):
    """Optimal value and one optimal solution, by the same dynamic programming.

    choice[c] is the item added last in the best solution for capacity c,
    or -1 if that solution is the one of capacity c - 1.
    Returns (optimal_value, quantities).
    """
    best = [0] * (capacity + 1)
    choice = [-1] * (capacity + 1)
    for c in range(1, capacity + 1):
        best[c] = best[c - 1]
        for item, (value, weight) in enumerate(zip(values, weights)):
            if weight <= c and best[c - weight] + value > best[c]:
                best[c] = best[c - weight] + value
                choice[c] = item
    quantities = [0] * len(values)
    c = capacity
    while c > 0:
        if choice[c] == -1:
            c -= 1
        else:
            quantities[choice[c]] += 1
            c -= weights[choice[c]]
    return best[capacity], quantities


def random_hard_looking_instance(rng):
    """Arbitrary small sorted instance whose first item weighs more than half the
    capacity and is slightly denser than 1 (to get greedy ratios close to 1/2).
    Returns (values, weights, capacity)."""
    capacity = rng.randint(10, 80)
    first_weight = rng.randint(capacity // 2 + 1, capacity)
    items = [(first_weight + rng.randint(1, 3), first_weight)]
    for _ in range(rng.randint(1, 7)):
        weight = rng.randint(1, capacity)
        items.append((rng.randint(1, weight + 2), weight))
    items.sort(key=lambda item: item[0] / item[1], reverse=True)
    values = [value for value, _ in items]
    weights = [weight for _, weight in items]
    return values, weights, capacity


def check_proposition_on(values, weights, capacity):
    """Check the structural proposition of the report on one instance.

    It applies when the first item fits and greedy_ratio < 2/3. With
    eps = greedy_ratio - 1/2, the factor 4 eps / (1 - 2 eps) equals
    (2 g - opt) / (opt - g), g = greedy value, opt = optimal value.
    With room = capacity - weights[0], we check:
    (a) greedy takes item 1 once;
    (b) every item with weight <= room has density <= factor * density of item 1;
    (c) the optimum has at most 2 copies of items heavier than room, and the
        lighter items bring at most 2 * factor * opt.
    Inequalities are multiplied by their denominators (integer arithmetic).
    Returns False if the proposition does not apply.
    """
    if weights[0] > capacity:
        return False
    greedy_quantities, g = greedy(values, weights, capacity)
    opt, optimal_quantities = exact_solution(values, weights, capacity)
    if 3 * g >= 2 * opt:
        return False
    factor_numerator, factor_denominator = 2 * g - opt, opt - g
    room = capacity - weights[0]

    assert greedy_quantities[0] == 1, weights                                      
    heavy_copies, light_value = 0, 0
    for value, weight, copies in zip(values, weights, optimal_quantities):
        if weight > room:
            heavy_copies += copies
        else:
            assert (value * weights[0] * factor_denominator
                    <= factor_numerator * values[0] * weight), weights            
            light_value += value * copies
    assert heavy_copies <= 2, weights                                             
    assert light_value * factor_denominator <= 2 * factor_numerator * opt, weights
    return True


def check_exact_solution(trials=3000, seed=3):
    """exact_solution must return a feasible solution whose value is exact_optimum."""
    rng = random.Random(seed)
    for _ in range(trials):
        item_count, capacity = rng.randint(1, 8), rng.randint(1, 120)
        weights = [rng.randint(1, capacity) for _ in range(item_count)]
        values = [rng.randint(1, 50) for _ in range(item_count)]
        optimal_value, quantities = exact_solution(values, weights, capacity)
        assert optimal_value == exact_optimum(values, weights, capacity)
        assert sum(q * w for q, w in zip(quantities, weights)) <= capacity
        assert sum(q * v for q, v in zip(quantities, values)) == optimal_value
    print(f"exact_solution consistent with exact_optimum on {trials} random instances")


def check_structural_proposition(trials=300000, seed=1):
    """The proposition on random instances with greedy ratio < 2/3."""
    rng = random.Random(seed)
    applicable = 0
    for _ in range(trials):
        if check_proposition_on(*random_hard_looking_instance(rng)):
            applicable += 1
    print(f"structural proposition verified on {applicable} random instances "
          f"with greedy ratio < 2/3")


def verify_family(max_item_count=15, max_scale=80):
    """Compare the closed form with greedy and with the dynamic programming."""
    for item_count in range(4, max_item_count + 1):
        for scale in range(minimal_scale(item_count), max_scale + 1):
            values, weights, capacity, _, optimal_value = build_instance(scale, item_count)
            _, greedy_value = greedy(values, weights, capacity)
            assert greedy_value == scale + 4, (scale, item_count, greedy_value)
            dp_value = exact_optimum(values, weights, capacity)
            assert dp_value == optimal_value, (scale, item_count, dp_value)
    print("closed form verified for every item_count and scale tested")


def print_ratios(item_count, scales):
    """Show the greedy ratio getting closer to 1/2 as scale grows.
    Lecture(2): M --> +inf 
    """
    for scale in scales:
        values, weights, capacity, _, optimal_value = build_instance(scale, item_count)
        _, greedy_value = greedy(values, weights, capacity)
        ratio = greedy_value / optimal_value
        print(f"n = {item_count}  M = {scale:>6}  greedy = {greedy_value:>6}  "
              f"optimum = {optimal_value:>6}  ratio = {ratio:.4f}")


def main():
    print_ratios(item_count=10, scales=[15, 20, 50, 100, 1000, 10000])
    verify_family()
    check_exact_solution()
    check_structural_proposition()


if __name__ == "__main__":
    main()
