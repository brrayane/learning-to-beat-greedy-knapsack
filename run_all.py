"""Reproduce every number of the report:  python run_all.py > results.txt

Part 1  closed form of the family, checked by dynamic programming
Prelim. the preliminary experiments of Section 2 of the report (path to the final state)
Part 2  tuning and comparison of the two derivative-free methods (same budget),
        lecture state against the final waste state, both phi, option B training
Part 4  generalization on 8 test sets, option A against option B, failure case
Part 3  operation counts and wall-clock times of greedy and the final heuristic
All seeds are fixed, so the output is the same at every run.
"""

import random
import time

import knapsack_problem
import learned_heuristic
from knapsack_problem import build_instance, minimal_scale
from learned_heuristic import (
    learned_heuristic as run_learned_heuristic, sigmoid_policy, clipped_relu_policy,
    compute_state, compute_state_with_waste, compute_unit_free_state,
    compute_fill_and_waste_state, compute_waste_state,
)
from training import (
    run_experiment, sample_family_instances, greedy_ratios, average, train,
    training_objective, simulated_annealing, genetic_algorithm, settings_grid, tune, evaluate,
)
from generalization import (
    mixed_training_instances, build_test_sets, print_generalization_table,
    largest_loss, print_failure_case, check_test_sets,
)
from operation_count import (
    print_operation_counts, print_wall_clock_times, random_weights, worst_case_weights,
)


def section(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def part_1():
    section("PART 1: family of hard instances")
    knapsack_problem.print_ratios(item_count=10, scales=[15, 20, 50, 100, 1000, 10000])
    knapsack_problem.verify_family()
    knapsack_problem.check_exact_solution()
    knapsack_problem.check_structural_proposition()


def preliminary_random_thetas(option_a):
    """Random theta in [-10, 10]^5 with the lecture state: how many take nothing,
    how many are worse than, equal to, or better than greedy (option A)."""
    section("PRELIMINARY: 1000 random theta, lecture state, option A")
    greedy_mean = average(greedy_ratios(option_a))
    for policy_name, policy in [("sigmoid", sigmoid_policy), ("clipped ReLU", clipped_relu_policy)]:
        rng = random.Random(2)
        take_nothing = worse = same = better = 0
        for _ in range(1000):
            theta = [rng.uniform(-10, 10) for _ in range(5)]
            score = training_objective(option_a, theta, policy, compute_state)
            if score == 0:
                take_nothing += 1
            elif score < greedy_mean - 1e-12:
                worse += 1
            elif score > greedy_mean + 1e-12:
                better += 1
            else:
                same += 1
        print(f"{policy_name:<13} take nothing {take_nothing / 10:.1f}%   worse {worse / 10:.1f}%   "
              f"same as greedy {same / 10:.1f}%   better {better / 10:.1f}%")


def preliminary_perfect_theta():
    """The hand-made theta (-1.5, 0, 0, 0, 2) with the clipped ReLU and the lecture state."""
    section("PRELIMINARY: hand-made perfect theta on the family")
    theta = [-1.5, 0.0, 0.0, 0.0, 2.0]
    tested = not_optimal = 0
    for item_count in range(4, 31):
        for scale in range(minimal_scale(item_count), 2001, 7):
            values, weights, capacity, _, optimal_value = build_instance(scale, item_count)
            _, value = run_learned_heuristic(values, weights, capacity, theta,
                                             clipped_relu_policy, compute_state)
            tested += 1
            not_optimal += value != optimal_value
    print(f"optimal on {tested - not_optimal} of {tested} members (4 <= n <= 30, M <= 2000)")


def preliminary_tuning_luck(option_a):
    """GA with the lecture state on option A: the setting chosen on seeds 0-2
    scores less on seeds 5-9."""
    section("PRELIMINARY: tuning seeds against evaluation seeds (lecture state, clipped ReLU, GA, option A)")
    grid = settings_grid("mutation_size", [0.5, 2.0, 10.0], "population_size", [10, 20, 50])
    settings = tune(genetic_algorithm, grid, clipped_relu_policy, compute_state, option_a,
                    2000, (0, 1, 2))
    print(f"  chosen {settings}, evaluated on seeds [5, 6, 7, 8, 9]:")
    evaluate(genetic_algorithm, settings, clipped_relu_policy, compute_state, option_a,
             2000, (5, 6, 7, 8, 9))


def preliminary_path_to_final_state(training_instances, test_sets):
    """Option B, simulated annealing with step 10 and temperature 0.01:
    the lecture state + waste fails on the anti-family, the unit-free state fixes it,
    and the ablation shows that (1, waste) is enough."""
    settings = {"step_size": 10.0, "start_temperature": 0.01}
    section("PRELIMINARY: unit of the values (sigmoid, option B)")
    for name, state_function in [("lecture state + waste", compute_state_with_waste),
                                 ("unit-free state", compute_unit_free_state)]:
        thetas = [train(simulated_annealing, settings, sigmoid_policy, state_function,
                        training_instances, 2000, seed)[0] for seed in (5, 6, 7, 8, 9)]
        print_generalization_table(name + ", sigmoid", thetas, sigmoid_policy,
                                   state_function, test_sets)

    section("PRELIMINARY: ablation of the state (clipped ReLU, option B, 3 seeds)")
    for name, state_function in [("unit-free state (6 components)", compute_unit_free_state),
                                 ("(1, b_i/b, waste)", compute_fill_and_waste_state),
                                 ("(1, waste)", compute_waste_state)]:
        thetas = [train(simulated_annealing, settings, clipped_relu_policy, state_function,
                        training_instances, 2000, seed)[0] for seed in (5, 6, 7)]
        print_generalization_table(name, thetas, clipped_relu_policy, state_function, test_sets)


def part_2(training_instances, evaluation_seeds):
    section("PART 2: training (option B: 50 family + 25 uniform + 25 strongly correlated)")
    greedy_list = greedy_ratios(training_instances)
    print(f"greedy on training: average ratio = {average(greedy_list):.4f}   "
          f"worst ratio = {min(greedy_list):.4f}")
    states = [("lecture state", compute_state), ("waste state", compute_waste_state)]
    return run_experiment(states, training_instances, evaluation_seeds=evaluation_seeds)


def write_convergence_csv(results, path="convergence.csv"):
    """Mean over seeds of the best training score after k evaluations, for the clipped
    ReLU configurations (one column per state and method), read by the report."""
    curves = [r for r in results if r["policy"] == "clipped ReLU"]
    columns = [f"{r['state'].split()[0]} {r['method']}".replace(" ", "_") for r in curves]
    budget = len(curves[0]["histories"][0])
    evaluations = list(range(1, min(100, budget) + 1)) + list(range(110, budget + 1, 10))
    with open(path, "w") as file:
        file.write("evaluations " + " ".join(columns) + "\n")
        for k in evaluations:
            means = [average([history[k - 1] for history in r["histories"]]) for r in curves]
            file.write(f"{k} " + " ".join(f"{mean:.5f}" for mean in means) + "\n")
    print(f"convergence curves written to {path}")


def final_configuration(results):
    """Waste state + clipped ReLU (sigmoid needs exp, not an elementary operation, and
    the cheap rewrite of part 3 exists for clipped ReLU only); among the two methods,
    the one with the best mean training score."""
    candidates = [r for r in results
                  if r["state"] == "waste state" and r["policy"] == "clipped ReLU"]
    return max(candidates, key=lambda r: r["mean_score"])


def final_theta_of(final):
    """The theta with the best training score among the seeds of the final configuration."""
    best_index = max(range(len(final["thetas"])), key=lambda k: final["best_scores"][k])
    return final["thetas"][best_index]


def part_4(results, final, test_sets, evaluation_seeds):
    section("PART 4: generalization (thetas trained on option B, tested on unseen instances)")
    for result in results:
        if result["method"] != final["method"]:
            continue
        name = f"{result['state']}, {result['policy']}, {result['method']}"
        print_generalization_table(name, result["thetas"], result["policy_function"],
                                   result["state_function"], test_sets)

    section("PART 4: same final configuration trained on option A (family only)")
    option_a = sample_family_instances(50, seed=0)
    thetas_a = []
    for seed in evaluation_seeds:
        theta, _, _ = train(final["method_function"], final["settings"], clipped_relu_policy,
                            compute_waste_state, option_a, 2000, seed)
        thetas_a.append(theta)
    print_generalization_table("waste state, clipped ReLU, option A", thetas_a,
                               clipped_relu_policy, compute_waste_state, test_sets)

    section("PART 4: failure case (largest loss against greedy, final theta)")
    final_theta = final_theta_of(final)
    print(f"final theta = {final_theta}")
    for set_name, instances in test_sets:
        index = largest_loss(instances, final_theta, clipped_relu_policy, compute_waste_state)
        print(f"\n{set_name}, instance {index}:")
        print_failure_case(instances[index], final_theta, clipped_relu_policy,
                           compute_waste_state)


def part_3(final_theta):
    section("PART 3: elementary operations and wall-clock time")
    sizes = [1, 2, 10, 100, 1000, 10000, 100000]
    print_operation_counts(final_theta, sizes, random.Random(0), random_weights)
    print()
    print_operation_counts(final_theta, [1, 2, 10, 100, 300], random.Random(0),
                           worst_case_weights)
    print()
    print_wall_clock_times(final_theta, [10, 100, 1000, 10000], random.Random(1))


def main():
    start = time.perf_counter()
    learned_heuristic.main()           
    part_1()

    option_a = sample_family_instances(50, seed=0)
    training_instances = mixed_training_instances()
    test_sets = build_test_sets()
    check_test_sets(test_sets)
    preliminary_random_thetas(option_a)
    preliminary_perfect_theta()
    preliminary_tuning_luck(option_a)
    preliminary_path_to_final_state(training_instances, test_sets)

    # 20 seeds for the final comparisons (tuning always uses seeds 0, 1, 2);
    # the preliminary experiments keep 5 seeds.
    evaluation_seeds = tuple(range(5, 25))
    results = part_2(training_instances, evaluation_seeds)
    write_convergence_csv(results)
    final = final_configuration(results)
    print(f"\nfinal heuristic: waste state, clipped ReLU, {final['method']}, "
          f"settings {final['settings']}, mean training score {final['mean_score']:.4f}")
    part_4(results, final, test_sets, evaluation_seeds)
    part_3(final_theta_of(final))
    print(f"\ntotal time: {(time.perf_counter() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
