"""Part 3: count elementary operations of greedy and of the final learned heuristic.

Counting convention (unit-cost RAM model), the same for both algorithms:
    arithmetic     + - * /, integer division //, mod, floor      1 each
    comparison     < <= ==, max or min of two numbers            1 each
    array access   one read or one write of weights[i], theta[k], quantities[i]
    loop control   the test i < n and the increment i += 1        reported apart
Free: assignments of simple variables, function calls, allocating the output list.
Only the construction of x is counted (not the final value sum c^T x), for both.
Items are already sorted, as stated in the assignment: sorting is not counted.
"""

import platform
import random
import time

from learned_heuristic import fast_waste_heuristic


def new_counts():
    return {"arithmetic": 0, "comparison": 0, "array access": 0, "loop control": 0}


def counted_greedy(weights, capacity):
    """Greedy of Lecture 2, with every operation counted. Returns (quantities, counts)."""
    counts = new_counts()
    item_count = len(weights)
    quantities = [0] * item_count
    remaining = capacity
    i = 0
    while True:
        counts["loop control"] += 1
        if not i < item_count:
            break
        weight = weights[i]
        counts["array access"] += 1
        copies = remaining // weight
        counts["arithmetic"] += 1
        quantities[i] = copies
        counts["array access"] += 1
        remaining = remaining - weight * copies
        counts["arithmetic"] += 2
        i += 1
        counts["loop control"] += 1
    return quantities, counts


def counted_fast_heuristic(weights, capacity, theta):
    """fast_waste_heuristic with every operation counted. Returns (quantities, counts)."""
    counts = new_counts()
    alpha = 1.0 - theta[0]
    beta = theta[1]
    counts["array access"] += 2              
    counts["arithmetic"] += 1

    item_count = len(weights)
    quantities = [0] * item_count
    remaining = capacity
    i = 0
    while True:
        counts["loop control"] += 1
        if not i < item_count:
            break
        weight = weights[i]
        counts["array access"] += 1
        max_copies = remaining // weight
        leftover = remaining % weight
        counts["arithmetic"] += 2
        numerator = alpha * remaining - beta * leftover
        counts["arithmetic"] += 3
        counts["comparison"] += 1            
        if numerator <= 0:
            copies = 0
        else:
            copies = int(numerator / weight)
            counts["arithmetic"] += 2        
            counts["comparison"] += 1    
            if copies > max_copies:
                copies = max_copies
        quantities[i] = copies
        counts["array access"] += 1
        remaining = remaining - weight * copies
        counts["arithmetic"] += 2
        i += 1
        counts["loop control"] += 1   
    return quantities, counts


def total(counts, with_loop_control):
    """Sum of the counts, with or without the loop control."""
    operations = counts["arithmetic"] + counts["comparison"] + counts["array access"]
    if with_loop_control:
        operations += counts["loop control"]
    return operations


def greedy_quantities(weights, capacity):
    """Greedy without counting (for wall-clock timing)."""
    quantities = []
    remaining = capacity
    for weight in weights:
        copies = remaining // weight
        quantities.append(copies)
        remaining -= weight * copies
    return quantities


def random_weights(item_count, rng):
    capacity = rng.randint(10 * item_count, 100 * item_count)
    weights = [rng.randint(1, capacity) for _ in range(item_count)]
    return weights, capacity


def worst_case_weights(item_count, rng):
    """Weights 3^(n-1), ..., 3, 1 and capacity 3^n - 1.

    At every step b_i = 3 a_i - 1, so r_i = a_i - 1 and r_i / b_i is about 1/3:
    the numerator alpha * b_i - theta_1 * r_i stays positive when 3 alpha > theta_1
    (true for the final theta), so the longest branch is taken at every item.
    Numbers grow like 3^n, so keep n <= 300 (floats overflow near 3^640).
    """
    weights = [3 ** (item_count - 1 - k) for k in range(item_count)]
    return weights, 3 ** item_count - 1


def print_operation_counts(theta, sizes, rng, make_weights):
    """Exact counts for both algorithms; also checks the counted versions are correct."""
    print(f"inputs: {make_weights.__name__}")
    print(f"{'n':>7} {'greedy':>9} {'learned':>9} {'ratio':>7}   "
          f"{'greedy':>9} {'learned':>9} {'ratio':>7}")
    print(f"{'':>7} {'(with loop control)':>27}   {'(without loop control)':>27}")
    for item_count in sizes:
        weights, capacity = make_weights(item_count, rng)
        greedy_x, greedy_counts = counted_greedy(weights, capacity)
        learned_x, learned_counts = counted_fast_heuristic(weights, capacity, theta)
        assert greedy_x == greedy_quantities(weights, capacity)
        assert learned_x == fast_waste_heuristic(weights, capacity, theta)

        with_loop = (total(greedy_counts, True), total(learned_counts, True))
        without_loop = (total(greedy_counts, False), total(learned_counts, False))
        print(f"{item_count:>7} {with_loop[0]:>9} {with_loop[1]:>9} "
              f"{with_loop[1] / with_loop[0]:>7.3f}   "
              f"{without_loop[0]:>9} {without_loop[1]:>9} "
              f"{without_loop[1] / without_loop[0]:>7.3f}")
    print(f"detail for n = {sizes[-1]}: greedy  {greedy_counts}")
    print(f"{'':>{len(str(sizes[-1])) + 15}}learned {learned_counts}")


def seconds_per_call(function, repetitions):
    start = time.perf_counter()
    for _ in range(repetitions):
        function()
    return (time.perf_counter() - start) / repetitions


def print_wall_clock_times(theta, sizes, rng, repetitions=200):
    """Average wall-clock time of one run (pure Python, so interpreter overhead included)."""
    print(f"hardware: {platform.processor() or platform.machine()}, "
          f"Python {platform.python_version()}, {platform.system()} {platform.release()}")
    print(f"{'n':>7} {'greedy (us)':>12} {'learned (us)':>13} {'ratio':>7}")
    for item_count in sizes:
        weights, capacity = random_weights(item_count, rng)
        greedy_time = seconds_per_call(lambda: greedy_quantities(weights, capacity), repetitions)
        learned_time = seconds_per_call(lambda: fast_waste_heuristic(weights, capacity, theta),
                                        repetitions)
        print(f"{item_count:>7} {1e6 * greedy_time:>12.1f} {1e6 * learned_time:>13.1f} "
              f"{learned_time / greedy_time:>7.2f}")


def main():
    """Quick demo with the final theta printed by run_all.py (the counts do not depend on
    theta, except that the worst-case input needs 3 * (1 - theta_0) > theta_1)."""
    theta = [-1.852, 5.194]
    print(f"theta = {theta}\n")
    sizes = [1, 2, 10, 100, 1000, 10000, 100000]
    print_operation_counts(theta, sizes, random.Random(0), random_weights)
    print()
    print_operation_counts(theta, [1, 2, 10, 100, 300], random.Random(0), worst_case_weights)
    print()
    print_wall_clock_times(theta, [10, 100, 1000, 10000], random.Random(1))


if __name__ == "__main__":
    main()
