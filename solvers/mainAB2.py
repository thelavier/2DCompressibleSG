import numpy as np
from scipy import sparse
import optimaltransportsolver as ots
import weightguess as wg
import auxfunctions as aux
import os
import msgpack

def compute_dZdt(Z, C, m, IE, alpha, beta):
    dZdt = np.zeros_like(Z)

    # Equation for z1_dot: α/m * Integral(...)
    dZdt[:, 0] = (alpha / (m)) * IE

    # Equation for z2_dot: β * (C1 - z1)
    dZdt[:, 1] = beta * (C[:, 0] - Z[:, 0])
    
    return dZdt

def compute_dmdt(Z, C, m, beta):
    """
    Computes the time derivative of the particle masses m.
    """
    # Equation for m_dot: -m * β * (z1 - C1) / z2
    
    # Extract components
    z1 = Z[:, 0]
    z2 = Z[:, 1]
    C1 = C[:, 0]

    # Add a small epsilon to the denominator to prevent division by zero.
    denominator = z2
    numerator = z1 - C1
    
    dmdt = -m * beta * (numerator / denominator)
    
    return dmdt

def SG_solver(Z0, box, domain_res, PeriodicX, PercentTolerance, FinalTime, Ndt, timescale, alpha, beta, F, G, gamma, cp, Pi0, kappa, int_res = 9, debug = False):
    """
    Solves the Semi-Geostrophic equations using the geometric method.

    Parameters:
    - box (list or tuple): Domain bounds [xmin, ymin, zmin, xmax, ymax, zmax].
    - Z0 (array): Initial seed positions.
    - PercentTolerance (float): Percentage tolerance (e.g., 1 for 1% tolerance).
    - FinalTime (float): Endpoint of the simulation time.
    - Ndt (int): Number of steps from t=0 to FinalTime.
    - PeriodicX, PeriodicY (bool): Indicates if the boundaries are periodic in x, y, z respectively.
    - timescale (float): Scales the stepsize to adjust for dimesional objects
    - solver (str): Indicates the linear solver to use ('Petsc' or 'Scipy').
    - debug (bool): Enables debugging mode.

    Returns:
    - None: Saves the seed positions, centroid positions, and optimal weights at every timestep in a MessagePack file.
    """
    # Setup and initialization
    N = len(Z0)
    max_retries = 100
    dt = FinalTime / Ndt * timescale
    D = ots.make_domain(box, domain_res, PeriodicX)
    Lx, Ly = [box[i+2] - box[i] for i in range(2)]
    err_tol = (PercentTolerance / 100) * (Lx * Ly / N)
    
    # A small random perturbation can help break symmetries in the OT solve
    perturbation = np.random.uniform(0.99, 1, size=(N, 2))

    # Prepare for data storage
    output_file = './data/AB2_CSG_data.msgpack'
    if os.path.exists(output_file):
        os.remove(output_file)

    with open(output_file, 'wb') as msgpackfile:
        header_data = {
            'fieldnames': ['time_step', 'Seeds', 'Centroids', 'Weights', 'Mass', 'Internal_Energy'],
        }
        msgpackfile.write(msgpack.packb(header_data))

    # --- Initial Step (t=0) ---
    if debug: print("Time Step 0")

    # The total mass should be conserved throughout the simulation.
    total_mass = 1
    masses = np.ones(N) / N

    # Initial state and OT solve.
    Pass = False
    fails = 0
    while not Pass and fails < max_retries:
        perturbation = np.random.uniform(1 - 0.01 * fails, 1, size=(N, 2))
        sol = ots.ot_solve(D, Z0 * perturbation, masses, box, err_tol, PeriodicX, F, G, gamma, cp, Pi0, kappa, int_res, debug)
        C0, w0, m0, IE0 = sol[0], sol[1], sol[2], sol[3]
        Pass = sol[4]
        if not Pass:
            fails += 1
            if fails >= max_retries:
                raise RuntimeError(f"OT Solver failed to converge at timestep 0 after {max_retries} attempts.")

    # Create sliding window buffers for Z, C, w, m, and IE
    Z_window = [Z0.copy(), Z0.copy(), Z0.copy()]
    C_window = [C0.copy(), C0.copy(), C0.copy()]
    w_window = [w0.copy(), w0.copy(), w0.copy()]
    m_window = [m0.copy(), m0.copy(), m0.copy()]
    IE_window = [IE0.copy(), IE0.copy(), IE0.copy()]

    # Save initial state
    with open(output_file, 'ab') as msgpackfile:
        msgpackfile.write(msgpack.packb({
            'time_step': 0, 'Seeds': Z_window[0].tolist(), 'Centroids': C_window[0].tolist(),
            'Weights': w_window[0].tolist(), 'Mass': m_window[0].tolist(), 'Internal_Energy': IE_window[0].tolist(),
        }))

    # --- First Step (Forward Euler, t=1) ---
    if debug: print("Time Step 1")

    # Compute derivatives at t=0
    dZ_dt_0 = compute_dZdt(Z_window[0], C_window[0], m_window[0], IE_window[0], alpha, beta)
    dm_dt_0 = compute_dmdt(Z_window[0], C_window[0], m_window[0], beta)
    
    # Step forward
    Z_int = Z_window[0] + dt * dZ_dt_0
    m_int = m_window[0] + dt * dm_dt_0

    # Store and renormalize
    Z_window[1] = aux.get_remapped_seeds(box, Z_int, PeriodicX)
    m_window[1] = m_int * (total_mass / np.sum(m_int)) # Renormalize mass

    # Solve OT for the new state (Z1, m1)
    Pass = False
    fails = 0
    while not Pass and fails < max_retries:
        perturbation = np.random.uniform(1 - 0.01 * fails, 1, size=(N, 2))
        sol = ots.ot_solve(D, Z_window[1] * perturbation, m_window[1], box, err_tol, PeriodicX, F, G, gamma, cp, Pi0, kappa, int_res, debug)
        C_window[1], w_window[1], IE_window[1] = sol[0], sol[1], sol[3]
        Pass = sol[4]
        if not Pass:
            fails += 1
            if fails >= max_retries:
                raise RuntimeError(f"OT Solver failed to converge at timestep 1 after {max_retries} attempts.")

    # Save first step
    with open(output_file, 'ab') as msgpackfile:
        msgpackfile.write(msgpack.packb({
            'time_step': 1, 'Seeds': Z_window[1].tolist(), 'Centroids': C_window[1].tolist(),
            'Weights': w_window[1].tolist(), 'Mass': m_window[1].tolist(), 'Internal_Energy': IE_window[1].tolist(),
        }))

    # --- Main Loop (Adams-Bashforth 2) ---
    for i in range(2, Ndt):
        if debug: print(f"Time Step {i}")
            
        # Indices for windows
        idx_prev1 = (i - 1) % 3
        idx_prev2 = (i - 2) % 3
        idx_curr = i % 3

        # Compute derivatives at previous two time steps
        dZ_dt_1 = compute_dZdt(Z_window[idx_prev1], C_window[idx_prev1], m_window[idx_prev1], IE_window[idx_prev1], alpha, beta)
        dm_dt_1 = compute_dmdt(Z_window[idx_prev1], C_window[idx_prev1], m_window[idx_prev1], beta)
        
        dZ_dt_2 = compute_dZdt(Z_window[idx_prev2], C_window[idx_prev2], m_window[idx_prev2], IE_window[idx_prev2], alpha, beta)
        dm_dt_2 = compute_dmdt(Z_window[idx_prev2], C_window[idx_prev2], m_window[idx_prev2], beta)

        # Apply AB2 scheme
        Z_int = Z_window[idx_prev1] + (dt / 2.0) * (3.0 * dZ_dt_1 - dZ_dt_2)
        m_int = m_window[idx_prev1] + (dt / 2.0) * (3.0 * dm_dt_1 - dm_dt_2)
        
        # Store new Z, and store and renormalize new mass
        Z_window[idx_curr] = aux.get_remapped_seeds(box, Z_int, PeriodicX)
        m_window[idx_curr] = m_int * (total_mass / np.sum(m_int))

        # Solve OT for the new state (Zi, mi)
        Pass = False
        fails = 0
        while not Pass and fails < max_retries:
            perturbation = np.random.uniform(1 - 0.01 * fails, 1, size=(N, 2))
            sol = ots.ot_solve(D, Z_window[idx_curr] * perturbation, m_window[idx_curr], box, err_tol, PeriodicX, F, G, gamma, cp, Pi0, kappa, int_res, debug)
            C_window[idx_curr], w_window[idx_curr], IE_window[idx_curr] = sol[0], sol[1], sol[3]
            Pass = sol[4]
            if not Pass:
                fails += 1
                if fails >= max_retries:
                    raise RuntimeError(f"OT Solver failed to converge at timestep {i} after {max_retries} attempts.")

        # Save data for the current time step
        with open(output_file, 'ab') as msgpackfile:
            msgpackfile.write(msgpack.packb({
                'time_step': i, 'Seeds': Z_window[idx_curr].tolist(), 'Centroids': C_window[idx_curr].tolist(),
                'Weights': w_window[idx_curr].tolist(), 'Mass': m_window[idx_curr].tolist(), 'Internal_Energy': IE_window[idx_curr].tolist(),
            }))