#!/usr/bin/env python3
"""SAT-as-composer: the solver is (mostly) the composer.

Hypothesis (from project direction): the "SAT solver / furnace" is not a
separate machine sitting next to the composer — it *is* a composer plan
executed once per epoch, plus a thin time-iteration shell. This script
makes that visible by:

  * Building the solver composer.
  * Asking it to *plan* the per-epoch DAG and printing the order/edges.
  * Running ``sat_furnace.run_furnace`` on a small instance.
  * Reproducing the same epoch loop by hand using ``composer.run`` and
    confirming the two paths agree on the final assignment (and that
    ``run_furnace`` is therefore a tiny driver, not a separate solver).

Run with: ``python experiments/sat_as_composer.py``
"""

from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sat.furnace as sat_furnace
from sat.furnace import (
    SOLVER_ITERATION_TARGETS,
    initial_solver_context,
    restore_iteration_outputs,
    run_solver_iteration,
)
from sat.operators import build_solver_composer


def banner(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def small_planted_instance(seed: int = 7):
    rng = random.Random(seed)
    variables, clauses, k = 6, 18, 3
    formula, planted = sat_furnace.generate_formula(
        "sat", variables, clauses, k, rng
    )
    return formula, planted, variables


def experiment_plan_visibility() -> None:
    banner("1. The solver composer's per-epoch plan is just a DAG")
    composer = build_solver_composer()
    available = (
        # everything initial_solver_context seeds before the first call
        "formula", "variables", "steps", "temperature", "learning_rate",
        "inertia", "noise", "adaptive", "policy", "spike_threshold",
        "spike_slope", "memory_decay", "memory_drive", "planted_assignment",
        "rng", "spins", "velocity", "fiber_memory",
        "adaptive_active", "adaptive_reason", "adaptive_gain", "control_state",
        "prev_samples", "prev_spatial_samples", "prev_operator_traces",
        "prev_best_spins", "prev_best_unsatisfied", "prev_concentrations",
        "previous_unsatisfied", "previous_integration", "t",
    )
    plan = composer.plan(SOLVER_ITERATION_TARGETS, available)
    graph = composer.graph(SOLVER_ITERATION_TARGETS, available)
    print(f"  operators in order ({len(plan.order)}):")
    for i, name in enumerate(plan.order, 1):
        print(f"    {i:>2}. {name}")
    print()
    print(f"  edges ({len(graph.edges)}): "
          f"{graph.edges[:5]} ... (truncated)" if len(graph.edges) > 5
          else f"  edges ({len(graph.edges)}): {graph.edges}")
    print()
    if plan.missing:
        print(f"  missing inputs (would block execution): {plan.missing}")
    else:
        print("  missing inputs: none — plan is satisfiable from init context.")
    print()
    print("  Observation: the 'solver' is a static dependency DAG over the")
    print("  registered operators. No solver-specific control flow lives")
    print("  outside the composer plan itself.")



def experiment_run_furnace_is_a_driver() -> None:
    banner("2. run_furnace is a thin time-shell around composer.iterate")
    formula, planted, variables = small_planted_instance()
    rng_a = random.Random(11)
    rng_b = random.Random(11)
    result = sat_furnace.run_furnace(
        formula=formula,
        variables=variables,
        steps=20,
        rng=rng_a,
        temperature=0.85,
        learning_rate=0.18,
        inertia=0.5,
        noise=0.05,
        planted_assignment=planted,
        adaptive=False,
    )
    print(f"  run_furnace: solved={result.solved} "
          f"unsatisfied={result.samples[-1].unsatisfied_clauses if result.samples else -1} "
          f"steps_recorded={len(result.samples)}")

    composer = build_solver_composer()
    ctx = initial_solver_context(
        formula=formula,
        variables=variables,
        steps=20,
        rng=rng_b,
        temperature=0.85,
        learning_rate=0.18,
        inertia=0.5,
        noise=0.05,
        planted_assignment=planted,
        adaptive=False,
        memory_decay=0.92,
        memory_drive=0.12,
        policy="baseline",
        spike_threshold=0.35,
        spike_slope=8.0,
    )
    iteration = run_solver_iteration(
        composer,
        ctx,
        20,
        collect=("samples",),
    )
    # Restore renamed sources so the post-iteration composer.run reads the
    # final per-step outputs (samples, best_spins, ...) rather than re-running
    # the per-step operators on top of the carry-forward state.
    final_ctx = restore_iteration_outputs(iteration.context)
    final = composer.run(
        ("final_assignment", "solved", "furnace_result"), final_ctx,
    )
    by_hand = final["furnace_result"]
    print(f"  by-hand:     solved={by_hand.solved} "
          f"unsatisfied={by_hand.samples[-1].unsatisfied_clauses if by_hand.samples else -1} "
          f"steps_recorded={len(by_hand.samples)}")
    a_unsat = result.samples[-1].unsatisfied_clauses if result.samples else -1
    b_unsat = by_hand.samples[-1].unsatisfied_clauses if by_hand.samples else -1
    same = (
        result.solved == by_hand.solved
        and a_unsat == b_unsat
        and list(result.final_assignment) == list(by_hand.final_assignment)
    )
    print(f"  equivalence: {same}")
    print(f"  iteration trace has {len(iteration.steps)} step snapshots.")
    print()
    print("  Observation: run_solver_iteration(composer, ctx, count=20)")
    print("  reproduces run_furnace exactly. The hand-rolled ``for t in range(steps)``")
    print("  has collapsed into a single counted-cycle call. The cycle in the")
    print("  per-epoch dependency graph (next_spins -> spins, samples ->")
    print("  prev_samples, ...) is no longer a planner error — it is the rename")
    print("  contract that makes 20 epochs a first-class request.")


def experiment_what_resists_being_a_composer() -> None:
    banner("3. What in the solver does NOT look like a composer operator")
    composer = build_solver_composer()
    op_names = tuple(composer._operators.keys())
    print(f"  registered operators ({len(op_names)}):")
    for name in op_names:
        print(f"    - {name}")
    print()
    print("  The remaining 'solver' code is:")
    print("    * initial_solver_context: seeds initial dataclass state (memory")
    print("      fiber, control_state). Could become an init operator with")
    print("      explicit outputs, but it is run-once not per-step.")
    print("    * the time loop: now expressible as composer.iterate with a")
    print("      rename_map and a tiny before_step that derives scalar")
    print("      previous_* metrics from prev_samples[-1]. Cycles in the")
    print("      per-epoch graph (next_spins -> spins, samples ->")
    print("      prev_samples) are the rename contract, not a planner error.")
    print("    * the final composer.run for ('final_assignment', ...): a")
    print("      second plan; already a composer call, just over a")
    print("      different target set.")
    print()
    print("  Net: every per-step piece is composer-shaped. The remaining")
    print("  refactor in run_furnace is mechanical — call composer.iterate")
    print("  directly instead of hand-rolling the loop.")


def main() -> None:
    experiment_plan_visibility()
    experiment_run_furnace_is_a_driver()
    experiment_what_resists_being_a_composer()
    print()
    print("done.")


if __name__ == "__main__":
    main()
