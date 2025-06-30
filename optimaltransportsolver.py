import numpy as np
import auxfunctions as aux
from scipy.spatial import Delaunay
from pysdot import OptimalTransport
from pysdot.domain_types import ConvexPolyhedraAssembly
from pysdot.radial_funcs import CompressibleFunc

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
    x = np.linspace(box[0], box[2], Nx)
    y = np.linspace(box[1], box[3], Ny)
    X, Y = np.meshgrid(x, y)
    points = np.array([X.flatten(), Y.flatten()]).T
    tri = Delaunay(points)
    distorted_points = aux.expmap_inverse_vec(points, np.array([0, 1]), 1, 10)

    domain = ConvexPolyhedraAssembly()
    numTri = np.shape(tri.simplices)[0] # number of triangles in the triangulation

    # Add each triangle to the domain one by one
    for k in range(numTri):

        T = tri.simplices[k] # indices of vertices in the triangle (ordered clockwise)
        p = distorted_points[T,:] # coordinates of vertices in the triangle
        domain.add_simplex(p) # add the triangle to the domain

        if PeriodicX:
            # Add a periodic copy on the left
            translation = [[Lx,0.],[Lx,0.],[Lx,0.]]
            domain.add_simplex(p-translation)

            # Add a periodic copy on the right
            domain.add_simplex(p+translation)

    # Lx, Ly = [box[i+2] - box[i] for i in range(2)]

    # # Calculate the offset and size for each dimension based on periodicity
    # size = [2 * Lx if PeriodicX else box[2], 
    #         2 * Ly if False else box[3]]

    # offset = [-Lx if PeriodicX else box[0], 
    #           -Ly if False else box[1]]

    # domain.add_box(offset, size)
    
    return domain

#Solve the Optimal transport problem and return the centroids and weights
def ot_solve(domain, X, w0, masses, box, err_tol, PeriodicX, F, G, gamma, cp, Pi0, kappa, int_res, debug = False):
    """
    Solves the optimal transport problem and returns centroids, weights, and cell masses.

    Parameters:
        domain (ConvexPolyhedraAssembly): Source domain of the optimal transport problem.
        Y (numpy.ndarray): Seed positions.
        psi0 (numpy.ndarray): Initial weight guesses.
        err_tol (float): Error tolerance for cell mass.
        PeriodicX (bool): Periodicity flags.
        box (list/tuple): Domain boundaries.
        solver (str): Linear solver to use ('Petsc' or 'Scipy').
        debug (bool): Flag to enable debugging information.

    Returns:
        tuple: Centroids, optimal weights, and cell masses after optimization.
    """
    Lx = abs(box[2] - box[0])
    ot = OptimalTransport(positions=X, weights=w0, masses= masses, domain=domain, radial_func = CompressibleFunc( kappa = kappa, gamma = gamma, g = G, f_cor = F, pi_0 = Pi0, c_p = cp, Int = True, Int_res = int_res ) , verbosity=0)
    ot.set_stopping_criterion(err_tol, 'max delta masses')

    # Adding replications based on periodicity
    aux.setup_manual_replications(ot, X, w0, F, cp, Pi0, Lx, PeriodicX)

    targetmass = ot.get_masses() if debug else None
    # if debug: 
    #     print(ot.pd.integrals()) 
    # else: 
    #     None
    ot.adjust_weights()
    postmass = ot.pd.integrals()

    if debug:
        print('Difference in target and final mass', np.linalg.norm(targetmass - postmass) / np.linalg.norm(targetmass))

    return ot.pd.centroids(), ot.get_weights(), postmass, ot.pd.internal_energy()