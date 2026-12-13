import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from algorithms.genetic_algorithm import genetic_algorithm
from algorithms.particle_swarm import particle_swarm
from algorithms.objective import evaluate_solution, explain_model

st.set_page_config(page_title="Smart Home Energy Optimization", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.stApp {background: #101827; color: #f2f5f9;}
[data-testid="stSidebar"] {background: #172337;}
.block-container {padding-top: 2rem;}
h1, h2, h3 {color: #eaf2ff;}
div[data-testid="stMetric"] {background: #1b2b42; padding: 14px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

st.title("⚡ Smart Home Energy Optimization")
st.caption("Optimizing air-conditioning and lighting power using Genetic Algorithm (GA) and Particle Swarm Optimization (PSO).")

with st.sidebar:
    st.header("Home Conditions")
    occupancy = st.slider("Occupancy (people)", 0, 10, 4)
    outdoor_temp = st.slider("Outdoor Temperature (°C)", 15, 35, 30)
    natural_light = st.slider("Natural Light (%)", 0, 100, 35)
    st.divider()
    st.subheader("Optimization Settings")
    generations = st.slider("GA Generations", 20, 250, 100, 10)
    population = st.slider("GA Population", 10, 100, 40, 5)
    iterations = st.slider("PSO Iterations", 20, 250, 100, 10)
    particles = st.slider("PSO Particles", 10, 100, 40, 5)
    run = st.button("Run Optimization", type="primary", use_container_width=True)

st.info("The optimizer searches for AC Power (%) and Lighting Power (%) that reduce estimated energy use while keeping temperature and lighting near comfort targets.")

if run:
    conditions = {"occupancy": occupancy, "outdoor_temp": outdoor_temp, "natural_light": natural_light}
    ga_best, ga_history = genetic_algorithm(conditions, population_size=population, generations=generations, seed=42)
    pso_best, pso_history = particle_swarm(conditions, n_particles=particles, iterations=iterations, seed=42)

    ga_result = evaluate_solution(ga_best, conditions)
    pso_result = evaluate_solution(pso_best, conditions)
    best_name, best_vector, best_result = ("GA", ga_best, ga_result) if ga_result["objective"] <= pso_result["objective"] else ("PSO", pso_best, pso_result)

    st.subheader("Optimization Results")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Algorithm", best_name)
    c2.metric("Estimated Energy", f'{best_result["energy"]:.1f} units')
    c3.metric("AC Power", f'{best_result["ac_power"]:.1f}%')
    c4.metric("Lighting Power", f'{best_result["lighting_power"]:.1f}%')

    comparison = pd.DataFrame([
        {"Algorithm": "Genetic Algorithm", "Objective Score": ga_result["objective"], "Energy (units)": ga_result["energy"], "AC Power (%)": ga_result["ac_power"], "Lighting Power (%)": ga_result["lighting_power"]},
        {"Algorithm": "Particle Swarm Optimization", "Objective Score": pso_result["objective"], "Energy (units)": pso_result["energy"], "AC Power (%)": pso_result["ac_power"], "Lighting Power (%)": pso_result["lighting_power"]},
    ])
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Convergence Comparison")
        fig, ax = plt.subplots()
        ax.plot(ga_history, label="GA")
        ax.plot(pso_history, label="PSO")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best objective score")
        ax.set_title("Optimization Convergence")
        ax.grid(True, alpha=0.3)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Power Allocation")
        fig, ax = plt.subplots()
        labels = ["AC Power", "Lighting Power"]
        x = np.arange(2)
        width = 0.35
        ax.bar(x - width/2, [ga_result["ac_power"], ga_result["lighting_power"]], width, label="GA")
        ax.bar(x + width/2, [pso_result["ac_power"], pso_result["lighting_power"]], width, label="PSO")
        ax.set_xticks(x, labels)
        ax.set_ylabel("Power (%)")
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Comfort and Energy Details")
    detail_cols = st.columns(2)
    for col, name, result in [(detail_cols[0], "GA", ga_result), (detail_cols[1], "PSO", pso_result)]:
        with col:
            st.markdown(f"**{name}**")
            st.write(f'Estimated indoor temperature: {result["indoor_temp"]:.1f} °C')
            st.write(f'Temperature comfort penalty: {result["temperature_penalty"]:.2f}')
            st.write(f'Lighting comfort penalty: {result["lighting_penalty"]:.2f}')
            st.write(f'Objective score: {result["objective"]:.2f}')

    st.download_button("Download comparison CSV", comparison.to_csv(index=False), "optimization_comparison.csv", "text/csv")
else:
    st.subheader("How it works")
    st.write("1. Enter the current home conditions in the sidebar.")
    st.write("2. Choose the number of GA generations and PSO iterations.")
    st.write("3. Click **Run Optimization** to compare the two algorithms.")
    st.write("4. Review the recommended power levels, estimated energy, and convergence charts.")
    with st.expander("Model assumptions"):
        st.write(explain_model())
    st.warning("This is an educational simulation using a simplified energy/comfort model, not a calibrated controller for real home equipment.")
