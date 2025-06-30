import numpy as np

#Define the rescaling function to improve the inital guess for the Damped Newton Solver
def rescale_weights(box, Z, PeriodicX):
    """
    Calculates initial weights for a 2D Laguerre tessellation by rescaling and
    centering the generator points within the domain. This helps ensure a
    good initial guess for the optimal transport solver.

    This function handles edge cases, including single-particle systems or
    collinear particles, without errors.

    Parameters:
        box (list or tuple): Domain bounds in the format [xmin, ymin, xmax, ymax].
        Z (numpy.ndarray): Seed points (shape: n x 2).
        PeriodicX (bool): Flag indicating if the x-dimension is periodic.

    Returns:
        numpy.ndarray: A 1D array of calculated weights, one for each seed point.
    """
    # For this 2D function, we assume the Y-dimension is not periodic.
    PeriodicY = False
    
    # Check for the trivial case of no points
    if Z.shape[0] == 0:
        return np.array([])
        
    min_Z, max_Z = np.min(Z, axis=0), np.max(Z, axis=0)
    lambda_vals = []
    
    # An array indicating which dimensions (x, y) are non-periodic
    non_periodic_dims = ~np.array([PeriodicX, PeriodicY])

    # Calculate the scaling factor lambda, considering only non-periodic dimensions
    for i, periodic in enumerate([PeriodicX, PeriodicY]):
        if not periodic:
            box_width = box[i + 2] - box[i]
            point_spread = max_Z[i] - min_Z[i]

            # --- FIX: Check for zero spread to prevent division by zero ---
            if point_spread > 1e-9:  # Use a small tolerance for floating point safety
                lambda_dim = box_width / point_spread
                lambda_vals.append(lambda_dim)

    # --- FIX: Handle case where points have no spread in any non-periodic dimension ---
    if lambda_vals:
        # Choose the most constrained scaling factor and add a small buffer
        lambda_ = min(lambda_vals) * (1 - 1e-2)
    else:
        # This occurs with a single particle or collinear points.
        # No scaling is necessary or meaningful.
        lambda_ = 1.0

    # Calculate the translation vector t to center the rescaled points
    translation = np.zeros(2)
    for i, periodic in enumerate([PeriodicX, PeriodicY]):
        if not periodic:
            center_of_box = (box[i + 2] + box[i]) / 2
            center_of_points = (min_Z[i] + max_Z[i]) / 2
            center_of_rescaled_points = lambda_ * center_of_points
            translation[i] = center_of_box - center_of_rescaled_points

    # Filter the translation vector for only non-periodic dimensions
    t = translation[non_periodic_dims]

    # Select only the non-periodic coordinate data from Z
    Z_mod = Z[:, non_periodic_dims]
    
    # If Z_mod is empty (all dimensions are periodic), return zero weights
    if Z_mod.shape[1] == 0:
        return np.zeros(Z.shape[0])

    # Calculate the final weights
    w = (1 - lambda_**2) * np.sum(np.square(Z_mod), axis=1) - 2 * lambda_ * np.dot(Z_mod, t)

    return w