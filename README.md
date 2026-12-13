# Smart Home Energy Optimization

An educational Smart Home Energy Management optimization project comparing:

- Genetic Algorithm (GA)
- Particle Swarm Optimization (PSO)

## Project idea
The system searches for suitable AC Power (%) and Lighting Power (%) based on occupancy, outdoor temperature, and natural light. It minimizes a simplified energy objective while applying penalties when comfort targets are missed.

## Run locally
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
- Repository: your GitHub repository
- Branch: `main`
- Main file path: `app.py`

## Important model note
This project uses a simplified illustrative energy and comfort model. It is intended for academic demonstration, not direct control of real appliances. Model coefficients should be calibrated using real measurements before practical deployment.
