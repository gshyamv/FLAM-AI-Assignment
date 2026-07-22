import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
from scipy.spatial.distance import cdist

def calculate_geometric_l1_loss(params, target_points):
    """
    Calculates the mean L1 distance between the target data points 
    and a densely sampled theoretical curve.
    """
    theta_deg, M, X = params
    theta = np.deg2rad(theta_deg)
    
    # Reduced to 300 points for much faster calculation without losing accuracy
    t_dense = np.linspace(6, 60, 300)
    
    x_pred = t_dense * np.cos(theta) - np.exp(M * np.abs(t_dense)) * np.sin(0.3 * t_dense) * np.sin(theta) + X
    y_pred = 42 + t_dense * np.sin(theta) + np.exp(M * np.abs(t_dense)) * np.sin(0.3 * t_dense) * np.cos(theta)
    
    pred_points = np.column_stack((x_pred, y_pred))
    
    # Calculate pairwise cityblock (L1) distances
    distances = cdist(target_points, pred_points, metric='cityblock')
    l1_distance = np.mean(np.min(distances, axis=1))
    
    return l1_distance

def main():
    # 1. Load Data
    try:
        df = pd.read_csv('xy_data.csv')
    except FileNotFoundError:
        print("Error: 'xy_data.csv' not found. Please ensure it is in the same directory.")
        return

    x_target = df['x'].values
    y_target = df['y'].values
    target_points = np.column_stack((x_target, y_target))

    # 2. Define Parameter Bounds (Theta, M, X)
    bounds = [
        (0, 50),
        (-0.05, 0.05),
        (0, 100)
    ]

    # 3. Optimize Using Differential Evolution
    print("Starting optimization using Differential Evolution...")
    result = differential_evolution(
        calculate_geometric_l1_loss,
        bounds,
        args=(target_points,),
        strategy='best2bin',
        popsize=15, 
        mutation=(0.5, 1.5),
        tol=1e-6
    )

    # 4. Extract Results
    optimal_theta, optimal_M, optimal_X = result.x
    minimized_loss = result.fun

    print(f"\nOptimization Complete!")
    print(f"Minimum Geometric L1 Distance Achieved: {minimized_loss:.6f}")
    print(f"Estimated Theta : {optimal_theta:.4f} degrees")
    print(f"Estimated M     : {optimal_M:.6f}")
    print(f"Estimated X     : {optimal_X:.4f}")


    optimal_theta_rad = np.deg2rad(optimal_theta)

    # 5. Visualize the Fit
    t_final = np.linspace(6, 60, len(x_target))
    x_pred_final = t_final * np.cos(optimal_theta_rad) - np.exp(optimal_M * np.abs(t_final)) * np.sin(0.3 * t_final) * np.sin(optimal_theta_rad) + optimal_X
    y_pred_final = 42 + t_final * np.sin(optimal_theta_rad) + np.exp(optimal_M * np.abs(t_final)) * np.sin(0.3 * t_final) * np.cos(optimal_theta_rad)

    plt.figure(figsize=(10, 6))
    plt.plot(x_target, y_target, 'b.', label='Actual Data', alpha=0.6)
    plt.plot(x_pred_final, y_pred_final, 'r-', label=f'Predicted (Loss: {minimized_loss:.4f})', linewidth=2)
    plt.title('Parametric Curve Optimization')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()