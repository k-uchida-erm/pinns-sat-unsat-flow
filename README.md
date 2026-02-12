# Physics‑Informed Neural Networks for a Saturated–Unsaturated Coupled Groundwater Flow Model

This repository publishes research artifacts (for a thesis) on building, training, and evaluating a Physics‑Informed Neural Networks (PINNs) surrogate model for groundwater flow governed by a saturated–unsaturated coupled equation.  
The study uses pressure head as the primary unknown, treats saturated and unsaturated zones in a unified manner, and validates the model under 1D/2D and multilayer settings with physics loss (PDE residuals) and observation/boundary/initial constraints.

---

## Abstract
This research examines the applicability of PINNs to groundwater flow described by a saturated–unsaturated coupled equation.  
PINNs can identify physically consistent solutions even with limited observations by enforcing governing equations and constraints.  
We validate the approach on 1D/2D infiltration problems and multilayer soils, and assess agreement with reference solutions and water‑table behavior.

---

## Repository Structure
```
.
├── main.py                 # Entry point for training/evaluation
├── configs/                # Problem settings (1D/2D/multilayer)
├── src/                    # Model, loss, and training logic
├── data/                   # Datasets (netCDF)
├── result/                 # Training outputs
├── visualize/              # Visualization scripts
├── optuna/                 # Loss‑weight search (Optuna)
├── docs/                   # Specs and supplementary docs
├── Dockerfile, Makefile    # Execution environment
└── requirements.txt        # Dependencies
```

---

## Architecture Diagram
![PINNs Architecture](docs/pinns_architecture.svg)

---

## How to Run (Docker Recommended)
### 1) Build the image
```
make build
```

### 2) Train
```
make train CONFIG=configs/validation_2d.yaml EPOCHS=2000
```

### 3) Evaluate
```
make eval CONFIG=configs/validation_2d.yaml DATA=data/validation_2d.nc
```

### 4) Visualize
```
make viz    MODEL=validation_1d/model_YYYYMMDD_HHMMSS DATA=data/validation_1d.nc OUTPUT=plots_1d
make viz-2d MODEL=validation_2d/model_YYYYMMDD_HHMMSS DATA=data/validation_2d.nc OUTPUT=plots_2d
```

---

## Optuna for Loss‑Weight Search (Auto Range)
You can pass any `configs/*.yaml` (1D/2D/multilayer).
```
make optuna CONFIG=configs/validation_2d.yaml EPOCHS=200 N_TRIALS=20 STUDY=weights_2d_local METRIC=psi_mae
```
Results are saved under `optuna/result/optuna_weights/`.  
Apply `best_trial.json` to the target config (`configs/validation_*.yaml`) under `training.weights` to retrain.

### Auto‑range (from the second run)
When `auto_ranges` is enabled in `optuna/optuna_weights.yaml`, the search range is automatically generated as ±% around the latest `best_trial.json`.
```
auto_ranges:
  enabled: true
  pct: 0.25
```
If `best_trial.json` does not exist, the default `weights` ranges are used.

---

## Problem Setups
- **1D homogeneous infiltration**  
- **2D homogeneous infiltration**  
- **1D multilayer (heterogeneous) infiltration**  

All settings are defined in `configs/` (boundary conditions, soil parameters, training settings).

---

## Data Sources
- **validation_1d / validation_2d**: Provided internally within the lab (confirm public availability).
- **validation_1d_hetero**: Referenced from a Bandai paper (requires explicit citation).

### Coordinate convention
The runtime code assumes NetCDF datasets provide physical coordinates (meters).

---

## Outputs
- `result/<problem>/model_YYYYMMDD_HHMMSS/`
  - `model.pt` (trained weights)
  - `config.yaml` (run configuration)
  - `loss_history.csv`
  - `plots_*` (visualization outputs)

---

## Reproducibility
Seeds and deterministic settings are managed in `src/config/reproducibility.py`.  
For full reproducibility, run in the same environment (Docker recommended).

---

## Thesis Info
- **Title**: Application and Validation of PINNs for a Saturated–Unsaturated Coupled Groundwater Flow Model  
- **Author**: Kaname Uchida  
- **Affiliation**: Land Hydrologic Cycle Lab (Miura Lab), Department of Civil and Environmental Engineering, Ritsumeikan University  
- **Year**: 2025

---
