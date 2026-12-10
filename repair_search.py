
"""Search methods for the leakage repair benchmark."""
from itertools import product
from random import Random
from math import isfinite


def make_space(gene_count=2):
    if type(gene_count) is not int or gene_count < 1:
        raise ValueError('gene_count must be a positive integer')

    return tuple(product((False, True), repeat=gene_count))


SPACE = make_space(2)


def _validate(budget, gap_tolerance_pp, space):
    if type(budget) is not int or not 1 <= budget <= len(space):
        raise ValueError(
            f'budget must be an integer from 1 to {len(space)}'
        )

    if not isfinite(gap_tolerance_pp) or gap_tolerance_pp < 0:
        raise ValueError('gap tolerance must be finite and nonnegative')


def _best(results, tolerance):
    accepted = [r for r in results if r['accepted']]

    if not accepted:
        return None

    gap = max(r['mean_gap_reduction_pp'] for r in accepted)

    return min(
        (
            r for r in accepted
            if gap - r['mean_gap_reduction_pp'] <= tolerance + 1e-9
        ),
        key=lambda r: (
            r['edit_count'],
            -r['mean_gap_reduction_pp'],
            r['edits']
        )
    )


def exhaustive(score, *, seed=42, budget=None,
               gap_tolerance_pp=0.0, gene_count=2):

    space = make_space(gene_count)

    if budget is None:
        budget = len(space)

    _validate(budget, gap_tolerance_pp, space)

    if budget != len(space):
        raise ValueError(
            f'exhaustive search requires {len(space)} candidates'
        )

    return _best(
        [score(c) for c in space],
        gap_tolerance_pp
    )


def random_search(score, *, seed=42, budget=4,
                  gap_tolerance_pp=0.0, gene_count=2):

    space = make_space(gene_count)
    _validate(budget, gap_tolerance_pp, space)

    rng = Random(seed)

    return _best(
        [score(c) for c in rng.sample(space, budget)],
        gap_tolerance_pp
    )


def _fitness(result):
    # Feasible repairs first; partial repairs can still guide evolution.
    return (
        result['accepted'],
        result['trace_clean'],
        result['mean_holdout_change_pp'] >= -2.0 - 1e-9,
        result['mean_gap_reduction_pp'],
        -result['edit_count']
    )


def ga(score, *, seed=42, budget=4, gap_tolerance_pp=0.0,
       population_size=2, crossover_rate=0.8, mutation_rate=0.5,
       elite_count=1, tournament_size=2, gene_count=2):

    space = make_space(gene_count)
    _validate(budget, gap_tolerance_pp, space)

    if type(population_size) is not int or population_size < 2:
        raise ValueError('population_size must be an integer >= 2')

    if type(elite_count) is not int or not 1 <= elite_count < population_size:
        raise ValueError(
            'elite_count must be positive and smaller than population_size'
        )

    if type(tournament_size) is not int or tournament_size < 1:
        raise ValueError('tournament_size must be positive')

    if not all(0 <= p <= 1 for p in (crossover_rate, mutation_rate)):
        raise ValueError('rates must be between zero and one')

    rng = Random(seed)
    seen = {}

    population = rng.sample(
        space,
        min(population_size, budget, len(space))
    )

    for c in population:
        seen[c] = score(c)

    def parent():
        return max(
            rng.choices(population, k=tournament_size),
            key=lambda c: _fitness(seen[c])
        )

    while len(seen) < budget:

        ranked = sorted(
            population,
            key=lambda c: _fitness(seen[c]),
            reverse=True
        )

        next_population = ranked[:elite_count]

        while len(next_population) < population_size and len(seen) < budget:

            # Try evolutionary offspring; use an unseen immigrant if stalled.
            for _ in range(16):

                a, b = parent(), parent()

                if gene_count > 1 and rng.random() < crossover_rate:
                    point = rng.randint(1, gene_count - 1)
                    child = a[:point] + b[point:]
                else:
                    child = a

                child = tuple(
                    not bit if rng.random() < mutation_rate else bit
                    for bit in child
                )

                if child not in seen:
                    break

            else:
                child = rng.choice(
                    [c for c in space if c not in seen]
                )

            seen[child] = score(child)
            next_population.append(child)

        population = next_population

    return _best(seen.values(), gap_tolerance_pp)


SEARCH_METHODS = {
    'exhaustive': exhaustive,
    'random_search': random_search,
    'ga': ga
}
