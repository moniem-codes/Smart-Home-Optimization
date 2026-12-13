import numpy as np

def evaluate_solution(solution, conditions):
    """Evaluate [AC power %, lighting power %] for the supplied home conditions."""
    ac_power = float(np.clip(solution[0], 0, 100))
    lighting_power = float(np.clip(solution[1], 0, 100))
    occupancy = int(conditions["occupancy"])
    outdoor_temp = float(conditions["outdoor_temp"])
    natural_light = float(conditions["natural_light"])

    # Simplified educational model assumptions.
    target_temp = 27.0 if occupancy == 0 else 24.0
    estimated_indoor_temp = outdoor_temp - 0.12 * ac_power

    required_lighting = 0.0 if occupancy == 0 else np.clip(35 + 5 * occupancy - 0.65 * natural_light, 10, 100)

    # Energy is a normalized estimate: AC is more energy-intensive than lighting.
    energy = 0.75 * ac_power + 0.25 * lighting_power

    # Penalties discourage solutions that save energy by sacrificing comfort.
    temperature_penalty = 3.0 * max(0.0, abs(estimated_indoor_temp - target_temp) - 1.0) ** 2
    lighting_penalty = 0.08 * max(0.0, required_lighting - lighting_power) ** 2
    objective = energy + temperature_penalty + lighting_penalty

    return {
        "ac_power": ac_power,
        "lighting_power": lighting_power,
        "energy": float(energy),
        "indoor_temp": float(estimated_indoor_temp),
        "required_lighting": float(required_lighting),
        "temperature_penalty": float(temperature_penalty),
        "lighting_penalty": float(lighting_penalty),
        "objective": float(objective),
    }

def objective_function(solution, conditions):
    return evaluate_solution(solution, conditions)["objective"]

def explain_model():
    return (
        "Decision variables are AC Power (%) and Lighting Power (%). The estimated indoor "
        "temperature is outdoor temperature minus 0.12 × AC Power. The lighting requirement "
        "depends on occupancy and natural light. The objective combines estimated energy use "
        "with penalties when temperature or lighting comfort targets are missed. All coefficients "
        "are illustrative assumptions for a coursework simulation and should be calibrated with "
        "real sensor and appliance data before real-world use."
    )
