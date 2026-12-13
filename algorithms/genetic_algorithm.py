import numpy as np
from algorithms.objective import objective_function

def genetic_algorithm(conditions, population_size=40, generations=100, mutation_rate=0.15, seed=42):
    rng = np.random.default_rng(seed)
    population = rng.uniform(0, 100, size=(population_size, 2))
    best_vector = population[0].copy()
    best_score = float("inf")
    history = []

    for _ in range(generations):
        scores = np.array([objective_function(ind, conditions) for ind in population])
        order = np.argsort(scores)
        population = population[order]
        scores = scores[order]

        if scores[0] < best_score:
            best_score = float(scores[0])
            best_vector = population[0].copy()
        history.append(best_score)

        elite_count = max(2, population_size // 5)
        next_population = [ind.copy() for ind in population[:elite_count]]

        while len(next_population) < population_size:
            p1, p2 = population[rng.integers(0, elite_count, size=2)]
            alpha = rng.random()
            child = alpha * p1 + (1 - alpha) * p2
            if rng.random() < mutation_rate:
                child += rng.normal(0, 12, size=2)
            next_population.append(np.clip(child, 0, 100))

        population = np.asarray(next_population)

    return best_vector, history
