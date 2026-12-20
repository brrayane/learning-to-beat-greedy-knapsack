# Learning to Beat Greedy for the Knapsack Problem

Homework 1 of the course LINMA2450 (Combinatorial Optimization, UCLouvain, fall 2026).

**The problem.** Fill a knapsack of capacity $b$ with items of value $c_i$ and weight $a_i$, each available as many times as we want, to maximise the total value. Greedy takes the densest items first. It is fast, but on some instances it only reaches about half of the optimum.

**The approach.** Build a family of instances where greedy fails, then train a one-pass heuristic with derivative-free optimization so that it avoids the trap, for at most 3 times the operations of greedy.

**Main result.** On unseen instances of the hard family, the learned heuristic reaches **98.7%** of the optimum on average, against 52.2% for greedy.

📄 **[Read the full report (PDF)](report.pdf)**

![One instance packed by greedy, by the learned heuristic and by the optimum](figures/hard_instance.png)

*Greedy takes the trap, the densest item, and the space left is almost useless. The learned heuristic skips it.*

## 1. A family of hard instances

A trap item, slightly denser than the others, takes just over half of the bag. The optimum uses two other items that fill the bag exactly. Greedy gets $M + 4$ and the optimum is $2M$, so the ratio tends to $1/2$, the worst possible.

![Greedy's ratio against the scale M](figures/greedy_ratio.png)

## 2. The learned heuristic

Like greedy, it visits the items once, by decreasing density, but it takes only a fraction $\varphi \in [0, 1]$ of what fits:

$$x_i = \left\lfloor \frac{b_i}{a_i}\, \varphi_\theta(s_i) \right\rfloor$$

where $b_i$ is the remaining capacity. The state proposed in the lecture has 5 components. Mine is $s_i = (1, w_i)$, with a single feature, the **waste** $w_i = (b_i \bmod a_i) / b_i$: the share of the remaining capacity that is lost if the item is taken as much as possible.

![The learned policy against the waste](figures/learned_policy.png)

## 3. Training

Simulated annealing and a genetic algorithm get the same budget (2000 evaluations) and the same tuning effort (9 settings each). Both start from greedy.

![Convergence of the two methods with the two states](figures/convergence.png)

With the waste, both methods do better than either one does with the state of the lecture. The genetic algorithm is also the most reliable: its score barely varies over the 20 seeds (standard deviation 0.001, against 0.084 for simulated annealing).

## 4. Generalization

Mean ratio to the optimum on 8 test sets of 100 unseen instances:

![Greedy against the learned heuristic on the 8 test sets](figures/generalization.png)

- The gain holds for sizes never seen in training, and on the lecture example, whose construction was never used in training.
- Where greedy is already good, the heuristic loses about 1% or less on average, with bad individual cases: its worst ratio on uniform instances is 0.67, against 0.90 for greedy.
- The anti-family is built so that taking the trap is the right choice. The heuristic loses there on every instance (4% on average). The report proves that a one-pass heuristic with a local state cannot win on both families.
- Training on the hard family only breaks the heuristic elsewhere (0.768 on uniform instances), so the training set mixes three kinds of instances.

## 5. Cost

The heuristic needs at most $13n + 3$ elementary operations, against $5n$ for greedy. In pure Python, it is about 2.6 times slower.

## Reproduce

The experiments use Python 3.12 and no external library:

```
python run_all.py > results.txt
```

This takes about 40 minutes on an AMD Ryzen 9 8945HX (single thread) and also writes `convergence.csv`. All seeds are fixed: only the measured times change between runs.

The figures above need matplotlib and are drawn from the saved results, in a few seconds:

```
pip install matplotlib
python make_figures.py
```

## Files

| File | Content | Quick check |
|---|---|---|
| `knapsack_problem.py` | family of hard instances, greedy, exact dynamic program | `python knapsack_problem.py` (closed form checked by dynamic programming) |
| `learned_heuristic.py` | learned one-pass heuristic, states, policies, final cheap form | `python learned_heuristic.py` (correctness tests) |
| `training.py` | training objective, simulated annealing, genetic algorithm, tuning | `python training.py` (one short training run) |
| `generalization.py` | the 8 test sets, comparison with greedy, failure cases | `python generalization.py` (greedy on each test set) |
| `operation_count.py` | operation counts and timings | `python operation_count.py` |
| `run_all.py` | runs every experiment of the report in order | |
| `results.txt`, `convergence.csv` | output of `run_all.py` | |
| `make_figures.py`, `figures/` | figures of this page | `python make_figures.py` |
| `report.tex`, `report.pdf` | the report | |
| `AI_log.md` | use of AI tools | |
