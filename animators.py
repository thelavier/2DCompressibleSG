import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from tqdm import tqdm
from matplotlib.path import Path
import msgpack

# Define the cost function
def cost_function(x1, x2, z1, z2, f, g, cp, Pi0):
    return (1 / z2) * ((f**2 / 2) * (x1 - z1)**2 + g * x2) - cp * Pi0

def f_star_derivative(t, gamma, kappa):
    """
    Compute the derivative of the f_star function.
    """
    gamma_prime = gamma / (gamma - 1)
    return np.where(t > 0, (kappa * gamma) ** (1 - gamma_prime) * t**(gamma_prime - 1), 0)

def plot_poly(P, col):
    P = np.array(P)
    PP = np.vstack((P, P[0, :]))
    plt.plot(PP[:, 0], PP[:, 1], col, linewidth=0.5)

# Function to check if a point is inside a polygon
def point_in_polygon(point, polygon):
    path = Path(polygon)
    return path.contains_point(point)

# Function to create grid points inside a polygon
def create_grid_inside_polygon(polygon, num_points=200):
    x_min, y_min = np.min(polygon, axis=0)
    x_max, y_max = np.max(polygon, axis=0)
    
    x = np.linspace(x_min, x_max, num_points)
    y = np.linspace(y_min, y_max, num_points)
    xx, yy = np.meshgrid(x, y)
    
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    inside_points = np.array([point for point in grid_points if point_in_polygon(point, polygon)])
    
    return inside_points, x, y

# Function to evaluate the density function on grid points
def evaluate_density_on_grid(grid_points, w_i, z_i, f, g, cp, Pi0, kappa, gamma):
    values = np.zeros(len(grid_points))
    for i, point in enumerate(grid_points):
        cost = cost_function(point[0], point[1], z_i[0], z_i[1], f, g, cp, Pi0)
        density = f_star_derivative(w_i - cost, gamma, kappa)
        values[i] = density
    return values

# Function to evaluate the density function on grid points
def evaluate_global_density(grid_points, z_i, wopt, f, g, cp, Pi0, kappa, gamma):
    """
    Computes the density on a grid of points using vectorization (no loops).
    """
    # 1. Extract coordinates and reshape for broadcasting
    # grid_points are shape (N, 2), seeds (z_i) are shape (M, 2)
    x1 = grid_points[:, 0:1] # Shape -> (N, 1)
    x2 = grid_points[:, 1:2] # Shape -> (N, 1)
    
    z1 = z_i[:, 0] # Shape -> (M,)
    z2 = z_i[:, 1] # Shape -> (M,)
    
    # 2. Calculate the cost for every grid point against every seed at once.
    # The result is a matrix of shape (N, M).
    cost_matrix = (1 / z2) * ((f**2 / 2) * (x1 - z1)**2 + g * x2) - cp * Pi0
    
    # 3. Find the minimum cost for each grid point (across all seeds)
    # The result is an array of shape (N,).
    min_costs = np.min(cost_matrix - wopt, axis=1)
    
    # 4. Calculate the density for all points at once
    values = f_star_derivative(-min_costs, gamma, kappa)
    
    return values

def load_data(data):
    """
    Loads data from a MessagePack file and returns numpy arrays of seeds, centroids, weights, and mass.

    Parameters:
        data (str): Filename of the MessagePack file to load.

    Returns:
        tuple: Four numpy arrays containing seeds, centroids, weights, and mass data.
    """
    # Initialize lists for data
    seeds, centroids, weights, energies = [], [], [], []

    # Load data from file
    with open(data, mode='rb') as msgpackfile:
        unpacker = msgpack.Unpacker(msgpackfile, raw=False)
        for row in unpacker:
            seeds.append(np.array(row.get('Seeds', []), dtype=np.float64))
            centroids.append(np.array(row.get('Centroids', []), dtype=np.float64))
            weights.append(np.array(row.get('Weights', []), dtype=np.float64))
            energies.append(np.array(row.get('Energies', []), dtype=np.float64))

    # Convert lists to numpy arrays and exclude the first entry
    Z, C, W, E = map(lambda x: np.array(x[1:]), (seeds, centroids, weights, energies))

    return Z, C, W, E

#Animate the solution to the ODE
def point_animator(data, ZorC, box, tf):
    """
    Animates the solution to the ODE using data from the optimal transport solver.

    Parameters:
        data (str): File name containing the data.
        ZorC (str): 'Z' to animate seeds, 'C' to animate weights.
        box (list or tuple): Domain definition [xmin, ymin, zmin, xmax, ymax, zmax].
        tf (int): Final time for the solver to determine frame rate.

    Returns:
        Matplotlib animation: An animation of the seeds or centroids.
    """
    # Set up the animation 
    plt.rcParams['animation.ffmpeg_path'] = 'ffmpeg'

    # Load the data from the file
    Z, C, _, _ = load_data(data)

    # Determine animation bounds
    Z_bounds = [-0.1, 0, 0.1, 1100] #get_animation_bounds(Z) #[-1, 0, 1, 6] (benchmark)
    C_bounds = box

    # Initialize plot
    fig, ax = initialize_plot()

    # Create and save the animation
    ani = create_animation(fig, ax, Z, C, ZorC, Z_bounds, C_bounds, tf)
    save_animation(ani, ZorC)

def cell_animator(data, box, f, g, cp, Pi0, kappa, gamma, tf, periodic_x, periodic_y):
    """
    Animates the solution to the ODE using data from the optimal transport solver.

    Parameters:
        data (str): File name containing the data.
        box (list or tuple): Domain definition [xmin, ymin, zmin, xmax, ymax, zmax].
        tf (int): Final time for the solver to determine frame rate.

    Returns:
        Matplotlib animation: An animation of the density function in each cell.
    """
    # Set up the animation
    plt.rcParams['animation.ffmpeg_path'] = 'ffmpeg'

    # Load the data from the file
    Z, _, W, _ = load_data(data)

    # Determine animation bounds
    bounds = box

    # Initialize plot
    fig, ax = initialize_plot()

    # Create and save the animation
    ani = create_cell_animation(fig, ax, Z, W, f, g, cp, Pi0, kappa, gamma, bounds, tf, periodic_x, periodic_y)
    save_animation(ani, 'Cells')

def get_animation_bounds(frames):
    """
    Calculate the bounds for the animation based on the data frames.
    """
    all_points = np.concatenate(frames)
    min_bounds = np.min(all_points, axis=0)
    max_bounds = np.max(all_points, axis=0)
    return [min_bounds[0], min_bounds[1], max_bounds[0], max_bounds[1]]

def initialize_plot():
    """
    Initialize the plot based on the specified dimension.
    """
    fig = plt.figure()
    fig.set_size_inches(10, 10, True)
    ax = fig.add_subplot()
    return fig, ax

def create_animation(fig, ax, Z, C, ZorC, Z_bounds, C_bounds, tf):
    """
    Create the animation object.
    """
    Ndt = len(Z)
    update_func = get_update_function(ax, Z, C, ZorC, Z_bounds, C_bounds)
    return animation.FuncAnimation(fig, update_func, frames=Ndt, interval=tf)

def create_cell_animation(fig, ax, seeds, W, f, g, cp, Pi0, kappa, gamma, bounds, tf, periodic_x, periodic_y):
    """
    Create the animation object.
    """
    Ndt = len(seeds)
    update_func = get_cell_update_function(ax, seeds, W, f, g, cp, Pi0, kappa, gamma, bounds, periodic_x, periodic_y)
    return animation.FuncAnimation(fig, update_func, frames=Ndt, interval=tf)

def get_update_function(ax, Z, C, ZorC, Z_bounds, C_bounds):
    """
    Returns the appropriate update function for the animation.
    """
    def update(i):
        ax.cla()
        if ZorC == 'Z':
            plot_data(ax, Z[i], Z_bounds, ZorC)
        elif ZorC == 'C':
            plot_data(ax, C[i], C_bounds, ZorC)
        else:
            raise ValueError('Invalid ZorC value. Choose "Z" for seeds or "C" for centroids.')

    return update

def get_cell_update_function(ax, seeds, W, f, g, cp, Pi0, kappa, gamma, bounds, periodic_x, periodic_y):
    """
    Returns the appropriate update function for the animation.
    """
    def update(i):
        ax.cla()
        plot_cell_data(ax, seeds[i], W[i], f, g, cp, Pi0, kappa, gamma, bounds, periodic_x, periodic_y)

    return update

def plot_cell_data(ax, seeds, weights, f, g, cp, Pi0, kappa, gamma, bounds, periodic_x, periodic_y):
    """
    Plot the data on the given axis using a 2D mesh plot.
    """
    # Create grid points inside the domain
    x = np.linspace(bounds[0], bounds[2], 500)
    y = np.linspace(bounds[1], bounds[3], 500)
    xx, yy = np.meshgrid(x, y)
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    # Handle periodicity
    if periodic_x:
        Lx = bounds[2] - bounds[0]
        X_left = seeds.copy(); X_left[:, 0] -= Lx
        X_right = seeds.copy(); X_right[:, 0] += Lx
        seeds = np.concatenate((seeds, X_left, X_right), axis=0)
        weights = np.tile(weights, 3)
    
    # Evaluate the density function (this part is numerically correct)
    values = evaluate_global_density(grid_points, seeds, weights, f, g, cp, Pi0, kappa, gamma)

    # 1. Reshape the 1D values array back into the 2D grid shape of xx and yy
    z_grid = values.reshape(xx.shape)
    
    # 2. Use pcolormesh for a more accurate and robust plot
    ax.pcolormesh(xx, yy, z_grid, cmap='viridis', shading='gouraud')
    
    # Add a colorbar if you want to see the scale
    # norm = plt.Normalize(vmin=z_grid.min(), vmax=z_grid.max())
    # sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    # plt.colorbar(sm, ax=ax, label='Source Measure')

    ax.set_xlim([bounds[0], bounds[2]])
    ax.set_ylim([bounds[1], bounds[3]])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')

def plot_data(ax, data, bounds, ZorC):
    """
    Plot the data on the given axis based on the dimension.
    """
    color = 'blue' if ZorC == 'Z' else 'red'  # Set color based on ZorC
    ax.scatter(data[:,0], data[:,1], color = color, s=8)
    ax.set_xlim([bounds[0], bounds[2]])
    ax.set_ylim([bounds[1], bounds[3]])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')

def save_animation(ani, ZorC):
    """
    Save the animation to a file with a frame-by-frame progress bar.
    """
    filename = f'./animations/SG_{ZorC}.gif'
    FFwriter = animation.FFMpegWriter(fps=30)
    
    # The total number of frames is stored in ani.save_count
    total_frames = ani.save_count
    
    # This context manager creates and closes the progress bar automatically
    with tqdm(total=total_frames, desc=f"Saving {ZorC} Animation") as pbar:
        # This function will be called once for each frame that is saved
        def progress_update(current_frame, total_frames):
            pbar.update(1)
            
        # Pass the function to the 'progress_callback' argument
        ani.save(filename, writer=FFwriter, dpi=100, progress_callback=progress_update)
