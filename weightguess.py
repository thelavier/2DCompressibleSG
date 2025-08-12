import numpy as np

#Define the rescaling function to improve the inital guess for the Damped Newton Solver
def rescale_weights(bx, Z, PeriodicX):
    """
    Rescales weights for 3D Laguerre tessellation, ensuring positive cell areas.

    Parameters:
        bx (list/tuple): Domain [xmin, ymin, zmin, xmax, ymax, zmax].
        Z (numpy.ndarray): Seed points (shape: n x 3).
        psi (float): Initial guess for weights.
        PeriodicX, PeriodicY (bool): Periodicity flags for each axis.

    Returns:
        tuple: Weights (numpy.ndarray), scaling factor (float), and translation vector (numpy.ndarray).
    """
    PeriodicY = False
    if PeriodicX and PeriodicY:
        return np.zeros(len(Z)), 0, 0

    min_Z, max_Z = np.min(Z, axis=0), np.max(Z, axis=0)
    lambda_vals = []

    # Calculate lambda_ for each non-periodic dimension
    for i, periodic in enumerate([PeriodicX, PeriodicY]):
        if not periodic:
            box_width = bx[i + 2] - bx[i]
            point_spread = max_Z[i] - min_Z[i]

            if point_spread > 1e-9:  # Use a small tolerance for floating point safety
                lambda_dim = box_width / point_spread
                lambda_vals.append(lambda_dim)

    if lambda_vals:
        # Choose the most constrained scaling factor and add a small buffer
        lambda_ = min(lambda_vals) * (1 - 1e-2)
    else:
        # This occurs with a single particle or collinear points.
        # No scaling is necessary or meaningful.
        lambda_ = 1.0

    # Calculate translation vector for non-periodic dimensions
    translation = []
    for i, periodic in enumerate([PeriodicX, PeriodicY]):
        if not periodic:
            center_dom = (bx[i + 2] + bx[i]) / 2
            center_rescaled = lambda_ * (min_Z[i] + max_Z[i]) / 2
            translation.append(center_dom - center_rescaled)
        else:
            translation.append(0)
    t = np.array(translation)[~np.array([PeriodicX, PeriodicY])]

    # Calculate weights
    Z_mod = Z[:, ~np.array([PeriodicX, PeriodicY])]
    w = (1 - lambda_) * np.square(np.linalg.norm(Z_mod, axis=1)) - 2 * np.dot(Z_mod, t)

    return w