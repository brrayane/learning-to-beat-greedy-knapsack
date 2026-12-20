"""Training problem for the learned heuristic, and two derivative-free methods.

Objective (trained):   average ratio   (1/m) sum_j  psi_j(theta) / f(x*_j)
Also reported:         worst ratio     min_j        psi_j(theta) / f(x*_j)
Ratios are used instead of raw values so that every instance counts the same,
whatever its size.

Both methods get the same budget: the number of calls to the objective.
"""

import math
import random
import statistics
import time

from knapsack_problem import build_instance, greedy, minimal_scale
from learned_heuristic import (
    learned_heuristic, sigmoid_policy, clipped_relu_policy,
    compute_state, compute_waste_state, state_dimension,
)

# Training instances and objective

def sample_family_instances(instance_count, seed, min_items=10, max_items=20, max_scale=1000):
    """Random members of the family of part 1.

    The scale is drawn uniformly on a log scale, so small instances
    (ratio of greedy around 0.6) appear as often as large ones (around 0.5).
    """
    rng = random.Random(seed)
    instances = []
    for _ in range(instance_count):
        item_count = rng.randint(min_items, max_items)
        log_scale = rng.uniform(math.log(minimal_scale(item_count)), math.log(max_scale))
        scale = round(math.exp(log_scale))
        instances.append(build_instance(scale, item_count))
    return instances


def heuristic_ratios(instances, theta, policy, state_function=compute_state):
    """Ratio heuristic value / optimal value on each instance."""
    ratios = []
    for values, weights, capacity, _, optimal_value in instances:
        _, heuristic_value = learned_heuristic(
            values, weights, capacity, theta, policy, state_function
        )
        ratios.append(heuristic_value / optimal_value)
    return ratios


def greedy_ratios(instances):
    """Ratio greedy value / optimal value on each instance."""
    ratios = []
    for values, weights, capacity, _, optimal_value in instances:
        _, greedy_value = greedy(values, weights, capacity)
        ratios.append(greedy_value / optimal_value)
    return ratios


def average(numbers):
    return sum(numbers) / len(numbers)


def training_objective(instances, theta, policy, state_function=compute_state):
    """The function the derivative-free methods maximise: the average ratio."""
    return average(heuristic_ratios(instances, theta, policy, state_function))


def greedy_theta(policy, dimension):
    """A theta of the given dimension for which phi = 1 everywhere, i.e. greedy."""
    theta = [0.0] * dimension      
    if policy is sigmoid_policy:
        theta[0] = 50.0           
    return theta


def bootstrap_confidence_interval(numbers, seed=0, resamples=10000, level=0.95):
    """Confidence interval of the mean of `numbers`, by bootstrap.

    Draw `resamples` samples of the same size with replacement, compute
    their means, and keep the central `level` part of those means.
    """
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        sample = [rng.choice(numbers) for _ in numbers]
        means.append(average(sample))
    means.sort()
    lower = means[int((1 - level) / 2 * resamples)]
    upper = means[int((1 + level) / 2 * resamples) - 1]
    return lower, upper


def clip_to_bounds(theta, theta_bound):
    """Keep every component of theta in [-theta_bound, theta_bound]."""
    return [min(max(component, -theta_bound), theta_bound) for component in theta]

# Derivative-free methods

def simulated_annealing(objective, start_theta, budget, rng,
                        step_size=2.0, start_temperature=0.05, theta_bound=100.0):
    """Maximise objective(theta) with exactly `budget` calls.

    At each step, every component of theta moves by a Gaussian step.
    A better candidate is always accepted; a worse one with probability
    exp(-loss / temperature). The temperature decreases linearly to 0.
    Returns (best_theta, best_score, history), where history[k] is the best
    score after k + 1 evaluations.
    """
    current_theta = list(start_theta)
    current_score = objective(current_theta)
    best_theta, best_score = current_theta, current_score
    history = [best_score]

    for evaluation in range(1, budget):
        temperature = start_temperature * (1 - evaluation / budget)
        candidate = [component + rng.gauss(0, step_size) for component in current_theta]
        candidate = clip_to_bounds(candidate, theta_bound)
        candidate_score = objective(candidate)

        loss = current_score - candidate_score
        if loss <= 0 or (temperature > 0 and rng.random() < math.exp(-loss / temperature)):
            current_theta, current_score = candidate, candidate_score
        if candidate_score > best_score:
            best_theta, best_score = candidate, candidate_score
        history.append(best_score)

    return best_theta, best_score, history


def tournament_selection(population, scores, rng, tournament_size=3):
    """Pick the best of a few random members of the population."""
    contestants = rng.sample(range(len(population)), tournament_size)
    winner = max(contestants, key=lambda index: scores[index])
    return population[winner]


def crossover(parent_a, parent_b, rng):
    """Uniform crossover: each component comes from one parent at random."""
    return [a if rng.random() < 0.5 else b for a, b in zip(parent_a, parent_b)]


def mutate(theta, rng, mutation_size):
    """Add a Gaussian step to every component."""
    return [component + rng.gauss(0, mutation_size) for component in theta]


def initial_population(start_theta, population_size, rng, mutation_size, theta_bound):
    """Mixed start: start_theta, half around it, the rest uniformly at random."""
    population = [list(start_theta)]
    while len(population) < population_size // 2:
        population.append(clip_to_bounds(mutate(start_theta, rng, mutation_size), theta_bound))
    while len(population) < population_size:
        population.append([rng.uniform(-theta_bound, theta_bound) for _ in start_theta])
    return population


def genetic_algorithm(objective, start_theta, budget, rng,
                      population_size=20, mutation_size=2.0, theta_bound=100.0):
    """Maximise objective(theta) with exactly `budget` calls (steady-state GA).

    After the initial population, each evaluation creates one child
    (tournament selection, uniform crossover, Gaussian mutation), which
    replaces the worst member of the population if it is better.
    Returns (best_theta, best_score, history) like simulated_annealing.
    """
    if population_size > budget:
        raise ValueError("population_size must not exceed the budget")
    population = initial_population(start_theta, population_size, rng, mutation_size, theta_bound)
    scores = []
    history = []
    for theta in population:
        scores.append(objective(theta))
        history.append(max(scores))

    while len(history) < budget:
        parent_a = tournament_selection(population, scores, rng)
        parent_b = tournament_selection(population, scores, rng)
        child = mutate(crossover(parent_a, parent_b, rng), rng, mutation_size)
        child = clip_to_bounds(child, theta_bound)
        child_score = objective(child)

        worst = min(range(population_size), key=lambda index: scores[index])
        if child_score > scores[worst]:
            population[worst], scores[worst] = child, child_score
        history.append(max(scores))

    best = max(range(population_size), key=lambda index: scores[index])
    return population[best], scores[best], history


# Experiment

def train(method, settings, policy, state_function, instances, budget, seed):
    """Run one method from the greedy theta, with its settings (a dict of keyword arguments).

    Returns (best_theta, best_score, history).
    """
    def objective(theta):
        return training_objective(instances, theta, policy, state_function)

    dimension = state_dimension(state_function)
    rng = random.Random(seed)
    best_theta, best_score, history = method(
        objective, greedy_theta(policy, dimension), budget, rng, **settings
    )
    assert len(history) == budget 
    return best_theta, best_score, history


def settings_grid(first_name, first_values, second_name, second_values):
    """Every combination of two settings, as a list of dicts."""
    grid = []
    for first_value in first_values:
        for second_value in second_values:
            grid.append({first_name: first_value, second_name: second_value})
    return grid


def tune(method, grid, policy, state_function, instances, budget, seeds):
    """Try every settings of the grid; return the one with the best mean score."""
    best_settings, best_mean = None, -1.0
    for settings in grid:
        scores = []
        for seed in seeds:
            _, best_score, _ = train(method, settings, policy, state_function, instances, budget, seed)
            scores.append(best_score)
        mean_score = statistics.mean(scores)
        print(f"    {settings}  mean average ratio = {mean_score:.4f}")
        if mean_score > best_mean:
            best_settings, best_mean = settings, mean_score
    return best_settings


def evaluate(method, settings, policy, state_function, instances, budget, seeds):
    """Run the method on several seeds and print the summary.

    Returns (thetas, best_scores, histories), one entry per seed.
    """
    thetas, best_scores, histories = [], [], []
    worst_ratios = []
    start = time.perf_counter()
    for seed in seeds:
        best_theta, best_score, history = train(
            method, settings, policy, state_function, instances, budget, seed
        )
        thetas.append(best_theta)
        best_scores.append(best_score)
        histories.append(history)
        worst_ratios.append(min(heuristic_ratios(instances, best_theta, policy, state_function)))
    seconds = (time.perf_counter() - start) / len(seeds)

    lower, upper = bootstrap_confidence_interval(best_scores)
    print(f"    average ratio = {statistics.mean(best_scores):.4f} "
          f"(std {statistics.pstdev(best_scores):.4f}, "
          f"95% bootstrap CI [{lower:.4f}, {upper:.4f}])   "
          f"worst ratio = {statistics.mean(worst_ratios):.4f}   {seconds:.1f} s/run")
    return thetas, best_scores, histories


def print_convergence(histories, checkpoints=(1, 50, 100, 200, 500, 1000, 1500, 2000)):
    """Mean over seeds of the best score after k evaluations, for a few k."""
    cells = []
    for k in checkpoints:
        if k <= len(histories[0]):
            cells.append(f"{k}: {statistics.mean(h[k - 1] for h in histories):.4f}")
    print("    convergence (evaluations: mean best score) " + "  ".join(cells))


def run_experiment(states, instances, budget=2000, tuning_seeds=(0, 1, 2),
                   evaluation_seeds=(5, 6, 7, 8, 9)):
    """Tune then evaluate every (state, policy, method). Seeds of evaluation
    differ from seeds of tuning, so the chosen settings are not just lucky.

    Returns a list of dicts, one per (state, policy, method), with the chosen
    settings and the trained thetas.
    """
    step_sizes = [0.5, 2.0, 10.0]
    # same tuning effort for both methods: 9 settings each
    methods = [
        ("simulated annealing", simulated_annealing,
         settings_grid("step_size", step_sizes, "start_temperature", [0.01, 0.05, 0.2])),
        ("genetic algorithm", genetic_algorithm,
         settings_grid("mutation_size", step_sizes, "population_size", [10, 20, 50])),
    ]
    policies = [("sigmoid", sigmoid_policy), ("clipped ReLU", clipped_relu_policy)]

    results = []
    for state_name, state_function in states:
        for policy_name, policy in policies:
            for method_name, method, grid in methods:
                print(f"{state_name}, {policy_name}, {method_name}: tuning on seeds {list(tuning_seeds)}")
                best_settings = tune(
                    method, grid, policy, state_function, instances, budget, tuning_seeds
                )
                print(f"  chosen {best_settings}, evaluated on seeds {list(evaluation_seeds)}:")
                thetas, best_scores, histories = evaluate(
                    method, best_settings, policy, state_function, instances, budget,
                    evaluation_seeds
                )
                print_convergence(histories)
                results.append({
                    "state": state_name, "state_function": state_function,
                    "policy": policy_name, "policy_function": policy,
                    "method": method_name, "method_function": method,
                    "settings": best_settings,
                    "thetas": thetas, "best_scores": best_scores, "histories": histories,
                    "mean_score": statistics.mean(best_scores),
                })
    return results


def main():
    """Quick demo: one simulated annealing run with the final state on the family.
    The full tuning and comparison are run by run_all.py."""
    training_instances = sample_family_instances(instance_count=50, seed=0)
    greedy_on_training = greedy_ratios(training_instances)
    print(f"greedy on training: average ratio = {average(greedy_on_training):.4f}   "
          f"worst ratio = {min(greedy_on_training):.4f}")
    theta, score, _ = train(simulated_annealing, {"step_size": 2.0, "start_temperature": 0.05},
                            clipped_relu_policy, compute_waste_state, training_instances,
                            budget=500, seed=0)
    print(f"one simulated annealing run (waste state, clipped ReLU, 500 evaluations): "
          f"average ratio = {score:.4f}, theta = {[round(t, 3) for t in theta]}")


if __name__ == "__main__":
    main()
