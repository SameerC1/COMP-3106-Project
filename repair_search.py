"""Search methods for the two-flag leakage repair benchmark."""
from itertools import product
from random import Random
from math import isfinite

SPACE = tuple(product((False, True), repeat=2))


def _validate(budget, gap_tolerance_pp):
    if type(budget) is not int or not 1 <= budget <= len(SPACE):
        raise ValueError('budget must be an integer from 1 to 4')
    if not isfinite(gap_tolerance_pp) or gap_tolerance_pp < 0:
        raise ValueError('gap tolerance must be finite and nonnegative')


def _best(results, tolerance):
    accepted = [r for r in results if r['accepted']]
    if not accepted:
        return None
    gap = max(r['mean_gap_reduction_pp'] for r in accepted)
    return min((r for r in accepted if gap-r['mean_gap_reduction_pp'] <= tolerance+1e-9),
               key=lambda r: (r['edit_count'], -r['mean_gap_reduction_pp'], r['edits']))


def exhaustive(score, *, seed=42, budget=4, gap_tolerance_pp=0.0):
    _validate(budget, gap_tolerance_pp)
    if budget != len(SPACE):
        raise ValueError('exhaustive search requires four candidates')
    return _best([score(c) for c in SPACE], gap_tolerance_pp)


def random_search(score, *, seed=42, budget=4, gap_tolerance_pp=0.0):
    _validate(budget, gap_tolerance_pp)
    rng = Random(seed)
    return _best([score(c) for c in rng.sample(SPACE, budget)], gap_tolerance_pp)


def _fitness(result):
    # Feasible repairs first; partial repairs can still guide evolution.
    return (result['accepted'], result['trace_clean'],
            result['mean_holdout_change_pp'] >= -2.0-1e-9,
            result['mean_gap_reduction_pp'], -result['edit_count'])


def ga(score, *, seed=42, budget=4, gap_tolerance_pp=0.0,
       population_size=2, crossover_rate=0.8, mutation_rate=0.5,
       elite_count=1, tournament_size=2):
    _validate(budget, gap_tolerance_pp)
    if type(population_size) is not int or population_size < 2:
        raise ValueError('population_size must be an integer >= 2')
    if type(elite_count) is not int or not 1 <= elite_count < population_size:
        raise ValueError('elite_count must be positive and smaller than population_size')
    if type(tournament_size) is not int or tournament_size < 1:
        raise ValueError('tournament_size must be positive')
    if not all(0 <= p <= 1 for p in (crossover_rate, mutation_rate)):
        raise ValueError('rates must be between zero and one')
    rng = Random(seed)
    seen = {}
    population = rng.sample(SPACE, min(population_size, budget, len(SPACE)))
    for c in population:
        seen[c] = score(c)

    def parent():
        return max(rng.choices(population, k=tournament_size), key=lambda c: _fitness(seen[c]))

    while len(seen) < budget:
        ranked = sorted(population, key=lambda c: _fitness(seen[c]), reverse=True)
        next_population = ranked[:elite_count]
        while len(next_population) < population_size and len(seen) < budget:
            # Try evolutionary offspring; use an unseen immigrant if stalled.
            for _ in range(16):
                a, b = parent(), parent()
                child = (a[0], b[1]) if rng.random() < crossover_rate else a
                child = tuple(not bit if rng.random() < mutation_rate else bit for bit in child)
                if child not in seen:
                    break
            else:
                child = rng.choice([c for c in SPACE if c not in seen])
            seen[child] = score(child)
            next_population.append(child)
        population = next_population
    return _best(seen.values(), gap_tolerance_pp)


SEARCH_METHODS = {'exhaustive': exhaustive, 'random_search': random_search, 'ga': ga}
