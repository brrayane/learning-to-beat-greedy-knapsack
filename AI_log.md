# AI log

## (i) Tools used and for what

**Tool:** Claude Code (Anthropic, model Claude Opus), used inside VS Code. No other AI tool was used.

**What I used it for**

- **Part 1, guided reasoning.** After a first attempt where the AI gave me a complete solution that I could not defend, I deleted everything and restarted. The AI then asked questions and gave counter-examples instead of answers to challenge the assumptions i took and hypothesis i had taken for granted, i did drew the conclusions alone
  - $a_1 > b/2$;
  - the counter-example with a small item, which led to $a_j > b - a_1$;
  - the two points of view, Greedy and optimum;
  - the parameter $M$;
  - option 2 for the fillers.

**Proposing ideas from other fields to apply them** 
I asked for explanations of the trade-offs before each decision, I made sure to understand all the possibilities i have to do this i told it to propose ideas from other fields as the most creative and good solutions come usually from other domains, thanks to this i did choose two : 
    - a better feature (the waste)
    - statistics (bootstrap confidence intervals).
- **Writing.**
  - The AI drafted a LaTeX report from my notebook and the results, and compiled it.
- **Reviewing.** I asked the AI to act as a demanding professor and list the weaknesses.
- **Pipeline** : I asked the AI to generate the pipeline with a full description what needs to be done and how to structure everything (run_all)
- **Generating the readme file** 
- **Discussing and critisizing my ideas**
- **Helping me with references**

## (ii) Two cases where the AI gave a wrong or misleading answer, and how I caught them

**1. "Most random parameters take nothing at all."**
- After trying 5 random $\theta$, the AI concluded that "most" random parameters give a ratio of 0.
- **Lesson:** never accept a conclusion drawn from a handful of runs. The corrected numbers are in the report (now re-measured by `run_all.py`: 35% and 37% take nothing).

**Other errors caught along the way**
- **The first state was too expensive.** The first version of the learned heuristic (6-component state) cost about 42 operations per item, i.e. about 6 times Greedy, beyond the 3x limit. It was caught by counting the operations before writing Part 3, and fixed with the 2-component state and an algebraic rewrite.

## (iii) The test that validates each AI-generated code block


| Code block | Test that validates it |
|---|---|
| `build_instance`, `minimal_scale` (family, closed-form optimum) | `verify_family`: Greedy = $M+4$ and dynamic program = $2M$ for every $4 \le n \le 15$, $M \le 80$. Before that, an enumeration of **all** feasible solutions on small instances ($4 \le n \le 12$, $M \le 44$) confirmed the Greedy solution and the uniqueness of the optimum. The bound on $M$ is checked to be tight. |
| `greedy` | Compared with the hand computations of the lecture example and of the family (Theorem 2(i)); also with `counted_greedy`, which returns the same quantities. |
| `exact_optimum` (dynamic program) | Agrees with the closed form on the family, and with the exhaustive enumeration on small instances. |
| `exact_solution` | `check_exact_solution`: on 3000 random instances, its solution is feasible and its value equals `exact_optimum`. |
| `check_proposition_on` (Proposition 3) | Exact integer arithmetic. It was run on 1201 random instances with Greedy ratio < 2/3, with no failure. The proof in the report is independent. |
| `learned_heuristic` (equation (8)) | `check_full_policy_gives_greedy`: with $\varphi = 1$ it returns exactly Greedy, for the 4 states and both policies. `check_outputs_are_feasible`: on 3000 random instances and $\theta$, every output is feasible. |
| `compute_unit_free_state` | `check_unit_free_state_is_invariant`: multiplying every value by a random integer gives the same solution (2000 random instances and $\theta$). |
| `fast_waste_heuristic` (Lemma 6) | `check_fast_heuristic_is_equivalent`: the same quantities as equation (8) on 20 000 random instances with random $\theta \in [-100,100]^2$. |
| Hand-made perfect $\theta$ (Section 2) | `preliminary_perfect_theta`: optimal on 7618 of 7618 family members. |
| `simulated_annealing`, `genetic_algorithm` | They start from the Greedy $\theta$, and the first entry of every history equals Greedy's score (0.7556 in `convergence.csv`). An assertion in `train` checks that every history has exactly `budget` entries, so the budgets are equal. A guard raises an error if the GA population exceeds the budget. |
| `training_objective`, `tune`, `evaluate` | Determinism: re-running a configuration with the same seeds gives identical scores. This was checked several times, e.g. when `convergence.csv` was regenerated. |
| `bootstrap_confidence_interval` | Checked on the outputs: every reported interval contains its mean, and it collapses to a point when all scores are equal (e.g. [0.9905, 0.9905] in the 5-seed run). |
| Test-set generators (`generalization.py`) | `check_test_sets`: every instance of the 8 test sets is sorted by density (exact cross-multiplication), and its optimum (dynamic program) is at least Greedy's value. |
| `compare_with_greedy`, `largest_loss`, `print_failure_case` | The failure traces were checked by hand. Example: uniform instance, $b = 790$, item 1 with waste 48.6% is skipped, value 598 against 903. |
| `counted_greedy`, `counted_fast_heuristic` | They return the same $x$ as the plain versions (assertion in `print_operation_counts`). The counts match the theory: exactly $5n$, and $13n+3$ on the worst-case input. |
| `run_all.py` | A short test with small budgets before every full run. After the full runs, the results were compared with the numbers of the report. |

## (iv) One part of the project where the AI was unhelpful, and why

**What happened**
- At the very beginning, I asked the AI to guide me on Part 1. It quickly produced a complete solution: a randomized family with 5 conditions, proofs, a structural proposition, and about 400 lines of code with many checks.
- It was technically correct (i guess), but I did not understand where it came from and I could not have defended it.
- I deleted everything and restarted, asking the AI to be a tutor and to ask me questions instead of giving answers.

**What I learned**
- From then on, I found the key conditions of Part 1 myself, through its counter-examples (for instance the small item that fills the leftover).
- The AI is unhelpful when it optimizes for a finished product instead of for my understanding. It gives a correct answer to the wrong question: the question was "help me build and understand the solution", not "give me the solution".
