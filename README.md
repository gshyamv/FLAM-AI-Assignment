
# FLAM AI Assignment - Parametric Curve Optimization

## Overview
This repository contains a Python-based solution to estimate the unknown variables ($\theta$, $M$, $X$) of a given parametric curve based on a provided dataset of $x$ and $y$ coordinates (`xy_data.csv`). 

## Process and Methodology

### 1. Mathematical Formulation
The curve is defined by the following parametric equations:
$x=(t\cdot\cos(\theta)-e^{M|t|}\cdot \sin(0.3t)\sin(\theta)+X)$
$y=(42+t\cdot\sin(\theta)+e^{M|t|}\cdot \sin(0.3t)\cos(\theta))$

The bounds for the unknowns are:
*   $0^{\circ} < \theta < 50^{\circ}$
*   $-0.05 < M < 0.05$
*   $0 < X < 100$
*   $6 < t < 60$

### 2. Objective Function Design (Handling Unknown 't')
A direct point-to-point comparison is impossible because the specific parameter $t$ for each point in `xy_data.csv` is unknown. To solve this, the objective function calculates the **Geometric L1 Loss**:
*   A high-density reference curve is generated using uniformly sampled $t$ values between 6 and 60.
*   `scipy.spatial.distance.cdist` is used to compute the pairwise L1 (Cityblock) distances between the empirical data points and the theoretical curve points.
*   For each actual data point, the minimum L1 distance to the curve is found. The overall loss is the mean of these minimum distances.

### 3. Optimization Strategy
Because trigonometric functions and absolute values create a highly non-convex loss landscape with multiple local minima, standard gradient descent methods are prone to failure. 
*   **Algorithm:** Differential Evolution (`scipy.optimize.differential_evolution`), a robust stochastic global search algorithm, was chosen to thoroughly explore the bounded parameter space.

## Results

After running the optimization script, the algorithm successfully converged on the following parameters:
*   **Minimum Geometric L1 Distance:** 0.067813
*   **Estimated Theta ($\theta$):** 30.0000 degrees
*   **Estimated $M$:** 0.030001
*   **Estimated $X$:** 54.9968

### Terminal Output
![Numerical Results](/Images/numerical_results.png)

### Visualization
The plot below visualizes the predicted curve against the actual dataset, achieving a visual loss of 0.0678.
![Result Plot](/Images/result.png)

### Output String for Desmos
Using the optimal values (converting $\theta = 30^{\circ}$ to roughly $0.5236$ radians), here is the formatted string for Desmos:

`"\left(t*\cos(0.5236)-e^{0.0300\left|t\right|}\cdot\sin(0.3t)\sin(0.5236)+54.9968,42+t*\sin(0.5236)+e^{0.0300\left|t\right|}\cdot\sin(0.3t)\cos(0.5236)\right)"`

## How to Run
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Ensure `xy_data.csv` is in the root directory.
4. Execute the script: `python solution.py`