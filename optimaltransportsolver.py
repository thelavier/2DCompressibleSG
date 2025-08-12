import numpy as np
import auxfunctions as aux
from scipy.spatial import Delaunay
from pysdot import OptimalTransport
from pysdot.domain_types import ConvexPolyhedraAssembly
from pysdot.radial_funcs import CompressibleFunc
import weightguess as wg

#Constructs a domain to be passed to the laguerre functions
def make_domain(box, resolution, PeriodicX):
    """
    Constructs a domain for the optimal transport problem.

    Parameters:
        box (list/tuple): Domain boundaries [xmin, ymin, zmin, xmax, ymax, zmax].
        resolution: creates a square mesh with resolution^2/2 triangles
        PeriodicX, PeriodicY (bool): Periodicity flags for each axis.

    Returns:
        ConvexPolyhedraAssembly: Domain object for the optimal transport solver.
    """
    # First we create a triangulation of a square
    Nx = resolution
    Ny = resolution
    Lx = abs(box[2] - box[0])
    if PeriodicX:
        x = np.linspace(box[0] - Lx, box[2] + Lx, Nx)
        y = np.linspace(box[1], box[3], Ny)
    else:
        x = np.linspace(box[0], box[2], Nx)
        y = np.linspace(box[1], box[3], Ny)
    X, Y = np.meshgrid(x, y)
    points = np.array([X.flatten(), Y.flatten()]).T
    tri = Delaunay(points)
    distorted_points = aux.expmap_inverse_vec(points, np.array([0, 1]), 1, 1)

    domain = ConvexPolyhedraAssembly()
    numTri = np.shape(tri.simplices)[0] # number of triangles in the triangulation

    # Add each triangle to the domain one by one
    for k in range(numTri):

        T = tri.simplices[k] # indices of vertices in the triangle (ordered clockwise)
        p = distorted_points[T,:] # coordinates of vertices in the triangle
        domain.add_simplex(p) # add the triangle to the domain
    
    return domain

def create_periodic_dataset(Z, Lx):
    N = len(Z)
    Z_ext = list(Z)
    for i in range(N):
        # Loop through periodic images (-1 for left, +1 for right)
        for n in [-1, 1]: 
            T1 = Lx * n 
                
            # 1. Calculate the true Z-replica position
            z_rep = np.array([Z[i, 0] + T1, Z[i, 1]])
                
            # Append the new replica data to our lists
            Z_ext.append(z_rep)
    
    return np.array(Z_ext)

#Solve the Optimal transport problem and return the centroids and weights
def ot_solve(domain, Z0, masses, box, err_tol, PeriodicX, F, G, gamma, cp, Pi0, kappa, int_res, debug = True):
    """
    Solves the optimal transport problem and returns centroids, weights, and cell masses.

    Parameters:
        domain (ConvexPolyhedraAssembly): Source domain of the optimal transport problem.
        Y (numpy.ndarray): Seed positions.
        err_tol (float): Error tolerance for cell mass.
        PeriodicX (bool): Periodicity flags.
        box (list/tuple): Domain boundaries.
        solver (str): Linear solver to use ('Petsc' or 'Scipy').
        debug (bool): Flag to enable debugging information.

    Returns:
        tuple: Centroids, optimal weights, and cell masses after optimization.
    """
    N = len(Z0)
    K_offset = kappa * gamma * (1 / 0.02) ** (gamma - 1)
    if PeriodicX:
        Lx = abs(box[2] - box[0])
        Z_ext = create_periodic_dataset(Z0, Lx)
        Y = aux.seed_transform(Z_ext)
        psi0 = wg.rescale_weights([-0.3, 0.045, 0.3, 0.1], Y, False, kappa)
        # psi0 = wg.rescale_weights([-1, 0, 1, 1], Y, False, kappa) (Benchmark)
        num_total = len(Z_ext)
        num_replicas_per_particle = (num_total // N) - 1

        target_masses = np.hstack([masses, np.repeat(masses, num_replicas_per_particle)])
    else:
        Y = aux.seed_transform(Z0)
        psi0 = wg.rescale_weights([-0.3, 0.045, 0.3, 0.1], Y, False, kappa)
        target_masses = masses

    ot = OptimalTransport( positions = Y, weights = psi0, masses = target_masses, domain = domain, radial_func = CompressibleFunc( kappa = kappa, gamma = gamma, g = G, f_cor = F, pi_0 = Pi0, c_p = cp, w_offset = K_offset, Int = True, Int_res = int_res ), verbosity=0)
    ot.set_stopping_criterion(err_tol, 'max delta masses')

    targetmass = ot.get_masses()[:N]

    # if debug: 
    #     print("Initial transformed seeds:", Y)
    #     print("Initial transformed weights:", psi0)
    #     print("Initial cell masses:", ot.pd.integrals()) 
    # else: 
    #     None

    if PeriodicX:
        ot.adjust_weights_transform_aware(Z_ext, F)
    else:
        ot.adjust_weights()

    postmass = ot.pd.integrals()[:N]
    Error = np.linalg.norm(targetmass - postmass) / np.linalg.norm(targetmass)

    if debug:
        print('Difference in target and final mass', Error)

    if Error < 1e-5:
        Pass = True
    else:
        Pass = False

    return ot.pd.centroids()[:N], aux.weight_transform_inv(ot.get_weights()[:N] + K_offset - cp * Pi0, Z0, F), postmass[:N], ot.pd.internal_energy()[:N], Pass