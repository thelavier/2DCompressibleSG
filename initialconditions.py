import numpy as np
import auxfunctions as aux
from scipy.integrate import cumulative_trapezoid

def create_initial(g, f, p0, th0, Ls, Hs1, Hs2, Bu, N, a, Rd, gamma, cp, Pi0, numCols, numRows, periodicx, periodicy):
    """
    Initializes the compressible semi-geostrophic Eady slice equations with a small perturbation.
    
    Parameters:
        g: double; acceleration due to gravity
        f: double; coriolis parameter
        p0: double; reference pressure
        th0: double; reference potential temperature
        Ls: double; half-domain length scaling
        Hs1: double; domain height scaling
        Hs2: double; geostrophic domain height scaling
        Bu: double; Burger number
        N: double; buoyancy frequency
        a: double; amplitude of perturbation
        Rd: double; gas constant for dry air
        gamma: double; ratio of specific heats
        cp: double; specific heat at constant pressure (dry air)
        Pi0: double; reference Exner function
        numCols: int; number of columns of seeds
        numRows: int; number of rows of seeds
        periodicx: bool; periodic in x-direction
        periodicy: bool; periodic in y-direction
    
    Returns:
        Zgeo: n x 2 array; seed locations in geostrophic space
        theta: 2D array; temperature field
        v: 2D array; meridional velocity field
        sigma: 2D array; source density field
    """
    
    # Spatial grid
    L = 1e6
    H = 1e4
    x = np.linspace(-L, L, numCols)  # Grid in x-direction (from -L to L)
    z = np.linspace(0, H, numRows)   # Grid in z-direction (from 0 to H)
    
    # Meshgrid to cover the 2D space
    X, Z = np.meshgrid(x, z)

    # Compute the temperature field (vectorized)
    theta = temperature_field(X, Z, th0, a, N, g, Bu, L, H)

    # Compute the Exner function using hydrostatic balance (vectorized)
    Pi = exner_function(Z, theta, g, cp, Pi0)

    # Solve for source density sigma using the equation Pi = (Rd/p0)^(gamma-1) * sigma^(gamma-1)
    sigma = (Pi / ((Rd / p0) ** (gamma - 1))) ** (1 / (gamma - 1))

    # Compute the meridional velocity field
    v = compute_meridional_velocity(Pi, theta, x, cp, f)

    # Normalize sigma with integral over whole domain
    sigma_normalized = sigma / (2 * L * H)

    # Compute the cumulative distribution function (CDF) of sigma along z
    dz = z[1] - z[0]
    cdf = np.cumsum(sigma_normalized, axis=0) * dz
    cdf = cdf / cdf[-1, :]  # Normalize by the maximum value in each column

    # Invert the CDF to generate scrunched vertical points (z_seeds)
    z_seeds = np.zeros((numRows, numCols))  # Placeholder for vertical positions
    for j in range(numCols):
        target_cdf = (np.arange(numRows) + 0.5) / numRows  # Uniformly spaced CDF values
        z_seeds[:, j] = np.interp(target_cdf, cdf[:, j], z)  # Invert CDF for each column

    # Create a 2D x-grid that matches the dimensions of z_seeds.
    X_new = np.tile(x, (numRows, 1)).T  # Each column corresponds to one x-value
    Z_new = z_seeds.copy()              # Use the z_seeds directly

    # Compute the temperature field (vectorized)
    theta_new = temperature_field(X_new, Z_new, th0, a, N, g, Bu, L, H)

    # Compute the Exner function using hydrostatic balance (vectorized)
    Pi_new = exner_function(Z_new, theta, g, cp, Pi0)

    # Compute the meridional velocity field
    v_new = compute_meridional_velocity(Pi_new, theta_new, x, cp, f)

    # Flatten the fields to align with seed_x and seed_z
    v_at_seeds = v_new.flatten(order="F")
    theta_at_seeds = theta_new.flatten(order="F")

    # Apply the transport map
    Zgeo_x = (np.repeat(x, numRows) + v_at_seeds / f) / Ls
    Zgeo_z = (theta_at_seeds * g / (f * f * th0)) / Hs2

    # Combine the transformed coordinates
    Zgeo = np.column_stack((Zgeo_x, Zgeo_z))

    # Stack to get the final geostrophic space seed locations
    Zgeo = aux.get_remapped_seeds([-L / Ls, 0, L / Ls, H / Hs1], np.column_stack((Zgeo_x, Zgeo_z)), periodicx)

    # Return seed locations in geostrophic space
    return Zgeo, theta, v, sigma

# Supporting functions (reuse from previous implementations)
def temperature_perturbation(x, z, theta_0, a, N, g, Bu, L, H):
    Z = Bu * (z / H - 1 / 2)
    n = (1 / Bu) * np.sqrt((Bu / 2 - np.tanh(Bu / 2)) * (coth(Bu / 2) - Bu / 2))
    perturbation = (
        (theta_0 * a * N / g) *
        (- (1 - (Bu / 2) * coth(Bu / 2)) * np.sinh(Z) * np.cos(np.pi * x / L)
         - n * Bu * np.cosh(Z) * np.sin(np.pi * x / L))
    )
    return perturbation

def temperature_field(x, z, th0, a, N, g, Bu, L, H):
    theta_perturbation = temperature_perturbation(x, z, th0, a, N, g, Bu, L, H)
    return theta_perturbation + th0 * np.exp(N * N * (z - H / 2) / g)

def exner_function(Z, theta, g, cp, Pi0):
    # Initialize Pi with zeros, with the same shape as theta
    Pi = np.zeros_like(theta)

    # Loop over each column (x-direction) and integrate with respect to z
    for j in range(Pi.shape[1]):  # Loop over x (columns)
        integrand = -g / (cp * theta[:, j]) # The integrand for dPi/dz
        Pi[:, j] = cumulative_trapezoid(integrand, Z[:, j], initial=0) + Pi0  # Perform cumulative trapezoidal integration along z

    return Pi

def compute_meridional_velocity(Pi, theta, x, cp, f):
    """
    Computes the meridional velocity field v(x, z) as the x-derivative of the Exner function, 
    scaled by the temperature field and constants.
    
    Parameters:
    Pi: 2D array of Exner function values (same shape as theta)
    theta: 2D array of temperature values
    x: 1D array of x-coordinates
    cp: Specific heat capacity at constant pressure (for dry air)
    f: Coriolis parameter
    
    Returns:
    v: 2D array of meridional velocity values
    """
    # Compute the x-derivative of the Exner function (partial derivative w.r.t x)
    dPi_dx = np.gradient(Pi, x, axis=1)  # Take gradient along the x-axis

    # Compute the meridional velocity field
    v = (cp * theta / f) * dPi_dx  # Multiply by theta and constants

    return v

def coth(x):
    """
    Define hyperbolic cotangent function
    """
    return 1 / np.tanh(x)
