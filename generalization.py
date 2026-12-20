"""Generalization of the learned heuristic beyond the training instances.

Test sets:
    1. family, held out      same family and ranges as training, another seed
    2. family, larger        n from 20 to 50, M up to 100 000 (never seen in training)
    3. lecture example       2 items, b = 2m (Lecture 2)
    4. uniform random        random weights, values = weight * random factor
    5. strongly correlated   value = weight + constant (classic hard knapsack benchmark)
    6. anti-family           family weights, but items j and k have density 1/2,
                             so taking the trap (what greedy does) is optimal
    7. inverse correlated    weight = value + constant (another classic benchmark)
    8. large uniform         n from 50 to 100, capacity up to 5000
Sets 3, 6, 7 and 8 come from generators never used in training.
Optimal values come from the closed form (sets 1, 2) or the dynamic program.
"""

import random
import statistics

from knapsack_problem import build_instance, exact_optimum, greedy, minimal_scale
from learned_heuristic import learned_heuristic
from training import sample_family_instances, average, bootstrap_confidence_interval


# Test sets. Every instance is (values, weights, capacity, optimal_quantities, optimal_value);
# optimal_quantities is None when only the value is known.

def sort_by_density(values, weights):
    """Return (values, weights) sorted by decreasing value / weight."""
    items = sorted(zip(values, weights), key=lambda item: item[0] / item[1], reverse=True)
    return [value for value, _ in items], [weight for _, weight in items]


def with_exact_optimum(values, weights, capacity):
    """Instance tuple whose optimal value is computed by dynamic programming."""
    return values, weights, capacity, None, exact_optimum(values, weights, capacity)


def larger_family_instances(instance_count, seed):
    return sample_family_instances(instance_count, seed, min_items=20, max_items=50,
                                   max_scale=100000)


def lecture_instances(instance_count, seed):
    """Two items: (2m + 1, m + 1) and (2m - 1, m), capacity 2m."""
    rng = random.Random(seed)
    instances = []
    for _ in range(instance_count):
        m = rng.randint(2, 500)
        values, weights, capacity = [2 * m + 1, 2 * m - 1], [m + 1, m], 2 * m
        instances.append((values, weights, capacity, [0, 2], 4 * m - 2))
    return instances


def uniform_random_instances(instance_count, seed):
    """n in [10, 20], capacity in [100, 1000], weights in [1, capacity],
    values = weight * a factor in [0.5, 1.5]."""
    rng = random.Random(seed)
    instances = []
    for _ in range(instance_count):
        item_count = rng.randint(10, 20)
        capacity = rng.randint(100, 1000)
        weights = [rng.randint(1, capacity) for _ in range(item_count)]
        values = [max(1, round(weight * rng.uniform(0.5, 1.5))) for weight in weights]
        values, weights = sort_by_density(values, weights)
        instances.append(with_exact_optimum(values, weights, capacity))
    return instances


def strongly_correlated_instances(instance_count, seed, weight_range=100):
    """n in [10, 20], weights in [1, weight_range], value = weight + weight_range / 10,
    capacity in [100, 1000]."""
    rng = random.Random(seed)
    instances = []
    for _ in range(instance_count):
        item_count = rng.randint(10, 20)
        capacity = rng.randint(100, 1000)
        weights = [rng.randint(1, weight_range) for _ in range(item_count)]
        values = [weight + weight_range // 10 for weight in weights]
        values, weights = sort_by_density(values, weights)
        instances.append(with_exact_optimum(values, weights, capacity))
    return instances


def inverse_strongly_correlated_instances(instance_count, seed, value_range=100):
    """Classic benchmark (Pisinger): values in [1, value_range], weight = value +
    value_range / 10, n in [10, 20], capacity in [100, 1000]. Never used in training."""
    rng = random.Random(seed)
    instances = []
    for _ in range(instance_count):
        item_count = rng.randint(10, 20)
        capacity = rng.randint(100, 1000)
        values = [rng.randint(1, value_range) for _ in range(item_count)]
        weights = [value + value_range // 10 for value in values]
        values, weights = sort_by_density(values, weights)
        instances.append(with_exact_optimum(values, weights, capacity))
    return instances


def large_uniform_instances(instance_count, seed):
    """Like uniform_random_instances but larger than anything seen in training:
    n in [50, 100], capacity in [1000, 5000]."""
    rng = random.Random(seed)
    instances = []
    for _ in range(instance_count):
        item_count = rng.randint(50, 100)
        capacity = rng.randint(1000, 5000)
        weights = [rng.randint(1, capacity) for _ in range(item_count)]
        values = [max(1, round(weight * rng.uniform(0.5, 1.5))) for weight in weights]
        values, weights = sort_by_density(values, weights)
        instances.append(with_exact_optimum(values, weights, capacity))
    return instances


def anti_family_instances(instance_count, seed):
    """Family weights, but j and k are worth half their weight: the trap is the right choice."""
    rng = random.Random(seed)
    instances = []
    for _ in range(instance_count):
        item_count = rng.randint(10, 20)
        scale = rng.randint(minimal_scale(item_count), 300)
        values, weights, capacity, _, _ = build_instance(scale, item_count)
        values[1] = weights[1] // 2
        values[2] = weights[2] // 2
        values, weights = sort_by_density(values, weights)
        instances.append(with_exact_optimum(values, weights, capacity))
    return instances


def mixed_training_instances():
    """Option B: the 50 family instances of option A, plus 25 uniform random and
    25 strongly correlated instances, with seeds different from the test sets.
    The lecture example and the anti-family are never seen in training."""
    return (sample_family_instances(50, seed=0)
            + uniform_random_instances(25, seed=100)
            + strongly_correlated_instances(25, seed=101))


def build_test_sets(instance_count=100, seed=1000):
    """All test sets, drawn with seeds never used in training (training uses seed 0)."""
    return [
        ("1. family, held out", sample_family_instances(instance_count, seed)),
        ("2. family, larger", larger_family_instances(instance_count, seed + 1)),
        ("3. lecture example", lecture_instances(instance_count, seed + 2)),
        ("4. uniform random", uniform_random_instances(instance_count, seed + 3)),
        ("5. strongly correlated", strongly_correlated_instances(instance_count, seed + 4)),
        ("6. anti-family", anti_family_instances(instance_count, seed + 5)),
        ("7. inverse correlated", inverse_strongly_correlated_instances(instance_count, seed + 6)),
        ("8. large uniform", large_uniform_instances(instance_count, seed + 7)),
    ]

# Measures

def ratios_of(instances, solve):
    """Ratio solve(values, weights, capacity) / optimal value on each instance."""
    ratios = []
    for values, weights, capacity, _, optimal_value in instances:
        _, value = solve(values, weights, capacity)
        ratios.append(value / optimal_value)
    return ratios


def learned_solver(theta, policy, state_function):
    """The learned heuristic with a fixed theta, as a function of the instance only."""
    def solve(values, weights, capacity):
        return learned_heuristic(values, weights, capacity, theta, policy, state_function)
    return solve


def values_of(instances, solve):
    """Objective value found by solve on each instance."""
    return [solve(values, weights, capacity)[1] for values, weights, capacity, _, _ in instances]


def compare_with_greedy(instances, thetas, policy, state_function):
    """Average over the trained thetas of: mean ratio, worst ratio, % of instances
    worse than greedy, the per-instance gain over greedy (difference of ratios) with its
    bootstrap CI, the mean objective value, and the relative improvement
    100 * (learned value - greedy value) / greedy value, averaged over the instances."""
    greedy_ratio_list = ratios_of(instances, greedy)
    greedy_value_list = values_of(instances, greedy)
    mean_values, relative_improvements = [], []
    mean_ratios, worst_ratios, worse_shares, gains = [], [], [], []
    for theta in thetas:
        solve = learned_solver(theta, policy, state_function)
        learned_value_list = values_of(instances, solve)
        mean_values.append(average(learned_value_list))
        relative_improvements.append(average(
            [100 * (learned - greedy_value) / greedy_value
             for learned, greedy_value in zip(learned_value_list, greedy_value_list)]))
        learned_ratio_list = ratios_of(instances, solve)
        mean_ratios.append(average(learned_ratio_list))
        worst_ratios.append(min(learned_ratio_list))
        worse = [learned < greedy_ratio - 1e-12
                 for learned, greedy_ratio in zip(learned_ratio_list, greedy_ratio_list)]
        worse_shares.append(100 * sum(worse) / len(worse))
        gains.extend(learned - greedy_ratio
                     for learned, greedy_ratio in zip(learned_ratio_list, greedy_ratio_list))
    lower, upper = bootstrap_confidence_interval(gains, resamples=2000)
    return {
        "greedy mean": average(greedy_ratio_list),
        "greedy worst": min(greedy_ratio_list),
        "learned mean": statistics.mean(mean_ratios),
        "learned worst": statistics.mean(worst_ratios),
        "worse than greedy %": statistics.mean(worse_shares),
        "gain": average(gains),
        "gain CI": (lower, upper),
        "greedy value": average(greedy_value_list),
        "learned value": statistics.mean(mean_values),
        "relative improvement %": statistics.mean(relative_improvements),
    }

# Printing (the experiments themselves are run by run_all.py)

def print_generalization_table(name, thetas, policy, state_function, test_sets):
    """One line per test set: greedy against the learned heuristic (averaged over thetas)."""
    print(f"\n{name} ({len(thetas)} trained thetas)")
    print(f"  {'test set':<24}{'greedy':>16}{'learned':>16}{'worse':>8}"
          f"{'gain over greedy':>32}{'mean objective':>24}{'relative':>10}")
    print(f"  {'':<24}{'mean / worst':>16}{'mean / worst':>16}{'%':>8}"
          f"{'mean [95% CI]':>32}{'greedy / learned':>24}{'impr. %':>10}")
    for set_name, instances in test_sets:
        result = compare_with_greedy(instances, thetas, policy, state_function)
        lower, upper = result["gain CI"]
        print(f"  {set_name:<24}"
              f"{result['greedy mean']:>9.3f} /{result['greedy worst']:.3f}"
              f"{result['learned mean']:>9.3f} /{result['learned worst']:.3f}"
              f"{result['worse than greedy %']:>8.1f}"
              f"{result['gain']:>+14.3f} [{lower:+.3f}, {upper:+.3f}]"
              f"{result['greedy value']:>12.1f} /{result['learned value']:>9.1f}"
              f"{result['relative improvement %']:>+10.1f}")


def largest_loss(instances, theta, policy, state_function):
    """Index of the instance where the learned heuristic loses the most against greedy."""
    learned = ratios_of(instances, learned_solver(theta, policy, state_function))
    greedy_list = ratios_of(instances, greedy)
    losses = [g - l for g, l in zip(greedy_list, learned)]
    return max(range(len(instances)), key=lambda index: losses[index])


def print_failure_case(instance, theta, policy, state_function):
    """Step by step: state, phi and decision of the learned heuristic, next to greedy."""
    values, weights, capacity, _, optimal_value = instance
    greedy_x, greedy_value = greedy(values, weights, capacity)
    learned_x, learned_value = learned_heuristic(values, weights, capacity, theta, policy,
                                                 state_function)
    print(f"  capacity = {capacity}, optimum = {optimal_value}, "
          f"greedy = {greedy_value} ({greedy_value / optimal_value:.3f}), "
          f"learned = {learned_value} ({learned_value / optimal_value:.3f})")
    print(f"  {'item':>4} {'value':>6} {'weight':>6} {'room b_i':>9} {'waste':>7} "
          f"{'phi':>6} {'learned x':>9} {'greedy x':>8}")
    remaining = capacity
    for index, (value, weight) in enumerate(zip(values, weights)):
        if remaining == 0:
            break
        state = state_function(value, weight, remaining, capacity, values[0], weights[0])
        phi = policy(theta, state)
        waste = (remaining % weight) / remaining
        print(f"  {index + 1:>4} {value:>6} {weight:>6} {remaining:>9} {waste:>7.3f} "
              f"{phi:>6.3f} {learned_x[index]:>9} {greedy_x[index]:>8}")
        remaining -= weight * learned_x[index]


def is_sorted_by_density(values, weights):
    """values[i] / weights[i] >= values[i+1] / weights[i+1], by cross-multiplication."""
    return all(values[i] * weights[i + 1] >= values[i + 1] * weights[i]
               for i in range(len(values) - 1))


def check_test_sets(test_sets):
    """Every test instance is sorted by density and its optimum is at least greedy's value."""
    for set_name, instances in test_sets:
        for values, weights, capacity, _, optimal_value in instances:
            assert is_sorted_by_density(values, weights), set_name
            assert greedy(values, weights, capacity)[1] <= optimal_value, set_name
    print("test sets: every instance sorted by density, optimum >= greedy")


def main():
    """Quick look at the test sets: greedy's ratio on each. Full experiments: run_all.py."""
    test_sets = build_test_sets()
    check_test_sets(test_sets)
    for set_name, instances in test_sets:
        greedy_list = ratios_of(instances, greedy)
        print(f"{set_name:<24} {len(instances)} instances   greedy mean ratio = "
              f"{average(greedy_list):.3f}   worst = {min(greedy_list):.3f}")


if __name__ == "__main__":
    main()
