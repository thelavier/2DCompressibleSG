import numpy as np
import matplotlib.pyplot as plt
import msgpack

def load_data(data):
    """
    Loads data from a MessagePack file and returns numpy arrays of seeds, centroids, weights, and mass.

    Parameters:
        data (str): Filename of the MessagePack file to load.

    Returns:
        tuple: Four numpy arrays containing seeds, centroids, weights, and mass data.
    """
    # Initialize lists for data
    seeds, centroids, weights, mass = [], [], [], []

    # Load data from file
    with open(data, mode='rb') as msgpackfile:
        unpacker = msgpack.Unpacker(msgpackfile, raw=False)
        for row in unpacker:
            seeds.append(np.array(row.get('Seeds', []), dtype=np.float64))
            centroids.append(np.array(row.get('Centroids', []), dtype=np.float64))
            weights.append(np.array(row.get('Weights', []), dtype=np.float64))
            mass.append(np.array(row.get('Mass', []), dtype=np.float64))

    # Convert lists to numpy arrays and exclude the first entry
    Z, C, W, M = map(lambda x: np.array(x[1:]), (seeds, centroids, weights, mass))

    return Z, C, W, M

def get_remapped_seeds(box, Z, PeriodicX):
    """
    Remaps seed positions to stay within a periodic domain.

    Parameters:
        box (list or tuple): Domain boundaries [xmin, ymin, xmax, ymax].
        Z (numpy.ndarray): Seed positions.
        PeriodicX (bool): Periodicity in the x-axis.

    Returns:
        numpy.ndarray: Remapped seed positions.
    """
    if PeriodicX:
        Z[:, 0] = (Z[:, 0] - box[0]) % (box[2] - box[0]) + box[0]

    return Z

def get_properties(Z, C, m, TC, th0, f, g, box):
    """
    Computes various physical properties based on seed and centroid positions.

    Parameters:
        Z (numpy.ndarray): Seed positions.
        C (numpy.ndarray): Centroid positions.
        m (numpy.ndarray): Mass array.
        TC (numpy.ndarray): Transport cost array.
        th0 (float): Background temperature in Kelvin.
        f (float): Coriolis parameter.
        g (float): Gravity.
        box (list or tuple): Domain boundaries.

    Returns:
        tuple: Calculated Meridional Velocities, Zonal Velocities, Temperature, Total Energy, and Conservation Error.
    """
    # Local parameters
    N = 5e-3 # Bouyancy frequency

    # Compute Meridonal Velocities
    MVel = f * (Z[:, :, 0] - C[:, :, 0])

    # Compute Temperature
    T = (th0 * f ** 2) / g * Z[:, :, 1]

    totalEnergy = (f ** 2 / 2) * np.sum(TC, axis = 1) - \
                    f ** 2 * box[2] * (2 * box[3]) ** 3 / 12 + \
                    N ** 2 * box[2] * (2 * box[3]) ** 3 / 6 - \
                    (f ** 2 / 2) * np.sum(m * Z[:,:,1] ** 2, axis = 1)

    meanEnergy = np.mean(totalEnergy)

    ConservationError = (meanEnergy - totalEnergy) / meanEnergy

    return MVel, T, totalEnergy, ConservationError

def physical_edge(x1, zi, zj, wi, wj, f, g):
    """
    Compute the physical edge between two cells.
    
    Parameters:
      x1 : scalar or numpy array of x-values (typically a linspace between two vertex x-coordinates)
      zi : 2D seed (numpy array or list) for cell i
      zj : 2D seed for cell j
      wi : weight (scalar) for cell i
      wj : weight for cell j
      f, g : additional parameters
      
    Returns:
      (edge, is_parabola)
      - If is_parabola is True, 'edge' is an array of y-values computed at x1.
      - If is_parabola is False, 'edge' is a scalar value (the x-value at which a vertical line is drawn).
    """
    # Vertical-line case: if the second coordinate (y) of the seeds are equal.
    if zi[1] == zj[1]:
        # For a vertical edge the computed value is not used to form a parabola.       
        numerator = zj[1] * (wi - wj)
        denominator = f**2 * (zj[0] - zi[0])
        term1 = numerator / denominator
        term2 = (zi[0] + zj[0]) / 2.0
        return term1 + term2, False

    # Otherwise, compute the edge values (which may be parabolic).
    numerator = (wi - wj +
                 (f**2 / (2 * zj[1])) * ((x1 - zj[0])**2) -
                 (f**2 / (2 * zi[1])) * ((x1 - zi[0])**2))
    denominator = g * (1/zi[1] - 1/zj[1])
    return numerator / denominator, True

def plot_tessellation(Z, w, cells, f, g, cell_values=None, num_points=100, lw=1):
    """
    Plot the edges of the tessellation and optionally color-fill each cell.
    
    Parameters:
      Z         : list or array of seed positions (2D vectors) for the cells.
      w         : list or array of weights for the cells.
      cells     : list of cell objects.
      f, g      : parameters for the physical_edge function.
      cell_values : optional vector of scalar values (one per cell) to color the cells.
                    If None (default), no cell filling is done.
      num_points: number of points in the linspace for computing parabolic edges.
      lw        : line width for the plotted edges.
    """
    # Set up colormap if scalar values are provided.
    if cell_values is not None:
        norm = plt.Normalize(vmin=min(cell_values), vmax=max(cell_values))
        cmap = plt.cm.viridis

    for cell in cells:
        # Extract vertices for the current cell. Assumes vertices are ordered.
        vertices = []
        for component in cell.components:
            vertices.extend(component.vertices)
        
        # If a scalar value is provided for coloring, fill the cell.
        if cell_values is not None:
            # Build the polygon for the cell.
            poly_x = [v.x for v in vertices]
            poly_y = [v.y for v in vertices]
            # Determine the fill color from the scalar value.
            fill_color = cmap(norm(cell_values[cell.index]))
            plt.fill(poly_x, poly_y, facecolor=fill_color, edgecolor='none', alpha=0.5)
        
        n = len(vertices)

        # Loop through each edge (assumes vertices are cyclically ordered)
        for i in range(n):
            v1 = vertices[i]
            v2 = vertices[(i + 1) % n]
            
            # Find the common neighbor between v1 and v2 that is not the cell itself.
            common = set(v1.neighbors).intersection(v2.neighbors)
            if cell.index in common:
                common.remove(cell.index)
            if not common:
                continue
            # Assume one neighbor remains.
            nb = common.pop()
            
            # Create a linspace for x-values between the two vertices.
            x_lin = np.linspace(v1.x, v2.x, num_points)
            
            # For boundary edges (special indices), plot a simple straight line.
            if nb in [-1, -2, -3, -4]:
                plt.plot([v1.x, v2.x], [v1.y, v2.y], 'k-', lw=lw)
            else:
                # Get seed and weight for the current cell and the neighbor cell.
                zi = Z[cell.index]  # seed for the current cell
                zj = Z[nb]          # seed for the neighboring cell
                wi_val = w[cell.index]
                wj_val = w[nb]
                
                edge_val, is_parabola = physical_edge(x_lin, zi, zj, wi_val, wj_val, f, g)
                if not is_parabola:
                    plt.plot([v1.x, v2.x], [v1.y, v2.y], 'k-', lw=lw)
                else:
                    plt.plot(x_lin, edge_val, 'k-', lw=lw)

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Laguerre Tessellation")
    plt.show()

def seed_transform(Z):
    """
    Given Z, an (N,2) array where each row is [z1, z2],
    compute and return an (N,2) array where the i-th row is
    y^i = (1/(2*z2)) * [z1, -1].
    """
    # Extract z1 and z2 from each row
    z1 = Z[:, 0]
    z2 = Z[:, 1]
    # Compute the two components for each row:
    y1 = z1 / (2 * z2)
    y2 = -1 / (2 * z2)
    return np.column_stack((y1, y2))

def weight_transform(w, Z, f=1.0, c_p=1.0, Pi_0=1.0):
    """
    Given w (an (N,) array) and Z (an (N,2) array, each row [z1, z2]),
    compute for each i:
    
        psi^i = w^i + (z1^i/(2*z2^i))^2 + (1/(2*z2^i))^2 - (f^2/(2*z2^i))*(z1^i)^2 + c_p * Pi_0
    
    Returns an array of the same shape as w.
    The parameters f, c_p, and Pi_0 can be adjusted or passed in.
    """
    # Extract z1 and z2 from Z
    z1 = Z[:, 0]
    z2 = Z[:, 1]
    
    term1 = (z1 / (2 * z2))**2
    term2 = (1 / (2 * z2))**2
    term3 = (f**2 / (2 * z2)) * (z1**2)
    
    psi = w + term1 + term2 - term3 + c_p * Pi_0
    return psi

def weight_transform_inv(psi, Z, f=1.0, c_p=1.0, Pi_0=1.0):
    """
    Given w (an (N,) array) and Z (an (N,2) array, each row [z1, z2]),
    compute for each i:
    
        w^i = psi^i - (z1^i/(2*z2^i))^2 - (1/(2*z2^i))^2 + (f^2/(2*z2^i))*(z1^i)^2 - c_p * Pi_0
    
    Returns an array of the same shape as w.
    The parameters f, c_p, and Pi_0 can be adjusted or passed in.
    """
    # Extract z1 and z2 from Z
    z1 = Z[:, 0]
    z2 = Z[:, 1]
    
    term1 = (z1 / (2 * z2))**2
    term2 = (1 / (2 * z2))**2
    term3 = (f**2 / (2 * z2)) * (z1**2)

    w = psi - term1 - term2 + term3 - c_p * Pi_0
    return w

def expmap_inverse_vec(points, y, f, g):
    """
    points: numpy array of shape (N, 2), where N is the number of boundary points.
    y: a 2-element array representing the mapping point [y1, y3].
    f, g: scalar parameters.
    Returns an array of mapped points of shape (N, 2).
    """
    # Extract columns from points array.
    p1 = points[:, 0]
    p3 = points[:, 1]
    
    # Unpack the mapping point.
    y1, y3 = y
    
    # Compute the mapped coordinates.
    x1 = (f ** 2 / y3) * (p1 - y1)
    x3 = (g / y3 ** 2) * p3 + (f ** 2 / (2 * y3 ** 2)) * (p1 - y1) ** 2 
    return np.stack((x1, x3), axis = 1)

# This function is now the core of our robust periodic setup.
def setup_manual_replications(ot, Z_initial, psi_initial, f, c_p, Pi_0, Lx, PeriodicX):
    """
    Calculates and sets the manual replications for the Optimal Transport problem.
    """
    if not PeriodicX:
        return

    # First, get the "base" weights (w) corresponding to the initial psi guess
    w_base = weight_transform_inv(psi_initial, Z_initial, f, c_p, Pi_0)
    
    replicas_per_seed = []
    num_original_seeds = Z_initial.shape[0]

    for i in range(num_original_seeds):
        reps_for_this_seed = []
        # Loop through periodic images (-1 for left, +1 for right)
        for n in [-1, 1]: 
            T1 = Lx * n
            
            # 1. Calculate the true Z-replica position
            z_rep = np.array([Z_initial[i, 0] + T1, Z_initial[i, 1]])
            
            # 2. Calculate the corresponding Y-replica position
            y_rep = seed_transform(z_rep.reshape(1, -1))[0]
            
            # 3. Calculate the corresponding Y-replica weight from the base weight
            psi_rep = weight_transform(w_base[i], z_rep.reshape(1, -1), f, c_p, Pi_0)[0]
            
            reps_for_this_seed.append((y_rep, psi_rep))
        
        replicas_per_seed.append(reps_for_this_seed)

    # Use our new C++ function
    ot.pd.set_manual_replications(replicas_per_seed)
