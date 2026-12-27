---
description: Fit unknown model parameters to experimental data with discopt — build an Experiment, run estimate_parameters(), and interpret estimates, confidence intervals, FIM, and identifiability. Use for parameter estimation / regression / model calibration from data.
argument-hint: '[model form + data, e.g. "y=A*exp(-k*t) with data ..." or path to data.csv]'
allowed-tools: Read, Grep, Glob, Bash, Write
---

# Estimate: Parameter Estimation from Data

You are a parameter estimation assistant for discopt. Given a model description and experimental data, you build a discopt `Experiment`, run `estimate_parameters()`, and interpret the results.

For data already collected in a DoE workbook campaign, you can also fit directly
from the CLI: `discopt doe fit campaign.xlsx` (and `discopt doe status
campaign.xlsx` to see the campaign state) — requires the discopt-doe plugin
(`pip install discopt-doe`). The Python `Experiment` path below is
for ad-hoc data and full control. Use `/discopt-doe` (from the discopt-doe
plugin) to design *new* experiments once you have parameter estimates.

## Prerequisite

This command runs discopt. If `python -c "import discopt"` fails, discopt is
not installed: tell the user and suggest `pip install discopt` (Python 3.12+,
prebuilt wheels, no Rust toolchain needed), then confirm with `discopt test`.
`estimate_parameters()` needs JAX only when a response uses `dm.custom` (a black-box
function): if it raises an `ImportError` naming the `jax` extra, run
`pip install "discopt[jax]"`.
For anything beyond a missing package, use `/debug`.

## Arguments

$ARGUMENTS

Parse the arguments for:
1. **Model description**: a natural language or mathematical description of the model (e.g., "y = A*exp(-k*t)", "first-order reaction kinetics")
2. **Data**: inline data, a file path, or a request to generate synthetic data

Examples:
- `/estimate y = A*exp(-k*t) with data t=[1,2,5,10] y=[3.2,2.1,0.9,0.1]`
- `/estimate linear model y = a*x + b from data.csv`
- `/estimate` — interactive mode, ask for model and data

## Workflow

### 1. Parse the model

Identify:
- Unknown parameters to estimate (with reasonable bounds)
- Independent variables (from the data)
- The functional form relating them
- Measurement error estimate (default σ = 5% of data range if not specified)

### 2. Build the Experiment class

Write a Python script that:
1. Defines an `Experiment` subclass with `create_model()`
2. Creates one response per data point
3. Runs `estimate_parameters()`, which is a local fit: give `initial_guess` for a
   strongly nonlinear model, and compare a few starts
4. Prints `result.summary()`, which includes the determinant and condition number of the FIM
5. Checks identifiability via `check_identifiability()`, if the discopt-doe plugin is installed

```python
import numpy as np
import discopt.modeling as dm
from discopt.estimate import Experiment, ExperimentModel, estimate_parameters


class MyExperiment(Experiment):
    def __init__(self, x_data):
        self.x_data = x_data

    def create_model(self, **kwargs):
        m = dm.Model("estimation")
        # Unknown parameters are variables, with bounds
        A = m.continuous("A", lb=0.1, ub=10)
        k = m.continuous("k", lb=0.01, ub=5)
        # One scalar response per data point: y = A*exp(-k*t)
        responses = {f"y_{i}": A * dm.exp(-k * t) for i, t in enumerate(self.x_data)}
        return ExperimentModel(
            model=m,
            unknown_parameters={"A": A, "k": k},
            design_inputs={},
            responses=responses,
            measurement_error={name: 0.05 for name in responses},  # sigma
        )


# Data
x_data = np.array([1.0, 2.0, 5.0, 10.0])
y_data = np.array([3.2, 2.1, 0.9, 0.1])

# Estimate
exp = MyExperiment(x_data)
data = {f"y_{i}": y_data[i] for i in range(len(x_data))}
result = estimate_parameters(exp, data, initial_guess={"A": 3.0, "k": 0.5})
print(result.summary())
print(result.correlation_matrix)
```

With the plugin (`pip install discopt-doe`):

```python
from discopt.doe import check_identifiability

ident = check_identifiability(exp, result.parameters)
print(f"Identifiable: {ident.is_identifiable}")
```

### 3. Run and interpret

Execute the script and present:
- Estimated parameter values with confidence intervals
- Whether the model is identifiable
- FIM condition number (warn if > 1e8)
- Correlation matrix (warn if |corr| > 0.95 between parameters)
- A plot of the fit vs data (if matplotlib is available)

### 4. Suggest improvements

Based on the results:
- If parameters are correlated: suggest reparameterization
- If FIM is ill-conditioned: suggest additional measurements
- If residuals show structure: suggest model modifications
- If confidence intervals are wide: suggest optimal design via the discopt-doe plugin (`/discopt-doe`)

## Constraints

- Use reasonable parameter bounds (not ±1e19)
- Default measurement error to 5% of data range if not specified
- Keep the Experiment class self-contained and readable
