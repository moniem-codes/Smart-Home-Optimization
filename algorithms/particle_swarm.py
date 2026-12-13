import numpy as np
from algorithms.objective import objective_function

def particle_swarm(conditions, n_particles=40, iterations=100, inertia=0.7, cognitive=1.5, social=1.5, seed=42):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0, 100, size=(n_particles, 2))
    velocities = rng.uniform(-10, 10, size=(n_particles, 2))

    personal_best_positions = positions.copy()
    personal_best_scores = np.array([objective_function(p, conditions) for p in positions])
    best_index = int(np.argmin(personal_best_scores))
    global_best_position = personal_best_positions[best_index].copy()
    global_best_score = float(personal_best_scores[best_index])
    history = []

    for _ in range(iterations):
        r1 = rng.random((n_particles, 2))
        r2 = rng.random((n_particles, 2))
        velocities = (
            inertia * velocities
            + cognitive * r1 * (personal_best_positions - positions)
            + social * r2 * (global_best_position - positions)
        )
        positions = np.clip(positions + velocities, 0, 100)

        scores = np.array([objective_function(p, conditions) for p in positions])
        improved = scores < personal_best_scores
        personal_best_positions[improved] = positions[improved]
        personal_best_scores[improved] = scores[improved]

        best_index = int(np.argmin(personal_best_scores))
        if personal_best_scores[best_index] < global_best_score:
            global_best_score = float(personal_best_scores[best_index])
            global_best_position = personal_best_positions[best_index].copy()
        history.append(global_best_score)

    return global_best_position, history
