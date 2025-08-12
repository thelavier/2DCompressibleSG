import numpy as np
from scipy import sparse
import optimaltransportsolver as ots
import weightguess as wg
import auxfunctions as aux
import os
import msgpack

def compute_dZdt(Z, C, m, IE, alpha, beta):
    """Computes the time derivative of the seed positions Z."""
    dZdt = np.zeros_like(Z)
    # Equation for z1_dot: α/m * Integral(...)
    dZdt[:, 0] = (alpha / m) * IE
    # Equation for z2_dot: β * (C1 - z1)
    dZdt[:, 1] = beta * (C[:, 0] - Z[:, 0])
    return dZdt

def compute_dmdt(Z, C, m, beta):
    """Computes the time derivative of the particle masses m."""
    z1, z2, C1 = Z[:, 0], Z[:, 1], C[:, 0]
    # Equation for m_dot: -m * β * (z1 - C1) / z2
    # A small epsilon is added to the denominator to prevent division by zero.
    denominator = z2 + 1e-9
    numerator = z1 - C1
    dmdt = -m * beta * (numerator / denominator)
    return dmdt

def SG_solver(Z0, box, domain_res, PeriodicX, PercentTolerance, FinalTime, Ndt, timescale, alpha, beta, F, G, gamma, cp, Pi0, kappa, int_res=9, debug=False):
    """
    Solves the Semi-Geostrophic equations using the geometric method with a 4th-order Runge-Kutta (RK4) scheme.
    Includes a robust retry-with-perturbation loop for every OT solve.
    """
    # Setup and initialization
    N = len(Z0)
    max_retries = 99
    dt = FinalTime / Ndt * timescale
    D = ots.make_domain(box, domain_res, PeriodicX)
    Lx, Ly = [box[i+2] - box[i] for i in range(2)]
    err_tol = (PercentTolerance / 100) * (Lx * Ly / N)
    
    # --- Helper function for robust OT solving ---
    def solve_ot_with_retries(Z_in, m_in, current_step_id):
        Pass = False
        fails = 0
        sol = None
        while not Pass and fails < max_retries:
            perturbation = np.random.uniform(0.99 - 0.01 * fails, 1, size=(N, 2))
            sol = ots.ot_solve(D, Z_in * perturbation, m_in, box, err_tol, PeriodicX, F, G, gamma, cp, Pi0, kappa, int_res, debug)
            Pass = sol[4]
            if not Pass:
                fails += 1
                if debug: print(f"    ... OT failed on try {fails} for step {current_step_id}. Retrying...")
                if fails >= max_retries:
                    raise RuntimeError(f"OT Solver failed to converge at step '{current_step_id}' after {max_retries} attempts.")
        return sol

    # Prepare for data storage
    output_file = './data/RK4_CSG_data.msgpack'
    if os.path.exists(output_file):
        os.remove(output_file)
    with open(output_file, 'wb') as msgpackfile:
        header_data = {'fieldnames': ['time_step', 'Seeds', 'Centroids', 'Weights', 'Mass', 'Internal_Energy']}
        msgpackfile.write(msgpack.packb(header_data))

    # --- Initial Step (t=0) ---
    if debug: print("Time Step 0")
    Z_curr = Z0.copy()
    total_mass = 1.0
    m_curr = np.ones(N) / N

    # Initial OT solve to get C0, w0, etc.
    sol = solve_ot_with_retries(Z_curr, m_curr, "t=0")
    C_curr, w_curr, m_curr, IE_curr = sol[0], sol[1], sol[2], sol[3]

    # Save initial state
    with open(output_file, 'ab') as msgpackfile:
        msgpackfile.write(msgpack.packb({
            'time_step': 0, 'Seeds': Z_curr.tolist(), 'Centroids': C_curr.tolist(),
            'Weights': w_curr.tolist(), 'Mass': m_curr.tolist(), 'Internal_Energy': IE_curr.tolist(),
        }))

    # --- Main Loop (RK4) ---
    for i in range(1, Ndt):
        if debug: print(f"Time Step {i}")

        # --- k1: Slope at the current point ---
        k1_Z = compute_dZdt(Z_curr, C_curr, m_curr, IE_curr, alpha, beta)
        k1_m = compute_dmdt(Z_curr, C_curr, m_curr, beta)

        # --- k2: Slope at the first intermediate point ---
        Z_int_2 = aux.get_remapped_seeds(box, Z_curr + (dt / 2.0) * k1_Z, PeriodicX)
        m_int_2 = m_curr + (dt / 2.0) * k1_m
        m_int_2 *= (total_mass / np.sum(m_int_2))
        sol_k2 = solve_ot_with_retries(Z_int_2, m_int_2, f"t={i} (k2)")
        C_k2, IE_k2 = sol_k2[0], sol_k2[3]
        k2_Z = compute_dZdt(Z_int_2, C_k2, m_int_2, IE_k2, alpha, beta)
        k2_m = compute_dmdt(Z_int_2, C_k2, m_int_2, beta)

        # --- k3: Slope at the second intermediate point ---
        Z_int_3 = aux.get_remapped_seeds(box, Z_curr + (dt / 2.0) * k2_Z, PeriodicX)
        m_int_3 = m_curr + (dt / 2.0) * k2_m
        m_int_3 *= (total_mass / np.sum(m_int_3))
        sol_k3 = solve_ot_with_retries(Z_int_3, m_int_3, f"t={i} (k3)")
        C_k3, IE_k3 = sol_k3[0], sol_k3[3]
        k3_Z = compute_dZdt(Z_int_3, C_k3, m_int_3, IE_k3, alpha, beta)
        k3_m = compute_dmdt(Z_int_3, C_k3, m_int_3, beta)

        # --- k4: Slope at the third intermediate point ---
        Z_int_4 = aux.get_remapped_seeds(box, Z_curr + dt * k3_Z, PeriodicX)
        m_int_4 = m_curr + dt * k3_m
        m_int_4 *= (total_mass / np.sum(m_int_4))
        sol_k4 = solve_ot_with_retries(Z_int_4, m_int_4, f"t={i} (k4)")
        C_k4, IE_k4 = sol_k4[0], sol_k4[3]
        k4_Z = compute_dZdt(Z_int_4, C_k4, m_int_4, IE_k4, alpha, beta)
        k4_m = compute_dmdt(Z_int_4, C_k4, m_int_4, beta)

        # --- Update state using weighted average of slopes ---
        Z_next = Z_curr + (dt / 6.0) * (k1_Z + 2.0 * k2_Z + 2.0 * k3_Z + k4_Z)
        m_next = m_curr + (dt / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m)

        # Apply boundary conditions and renormalization for the final state
        Z_curr = aux.get_remapped_seeds(box, Z_next, PeriodicX)
        m_curr = m_next * (total_mass / np.sum(m_next))

        # Final OT solve for the new state to get definitive C, w, IE for this step
        sol_final = solve_ot_with_retries(Z_curr, m_curr, f"t={i} (final)")
        C_curr, w_curr, IE_curr = sol_final[0], sol_final[1], sol_final[3]

        # Save data for the current time step
        with open(output_file, 'ab') as msgpackfile:
            msgpackfile.write(msgpack.packb({
                'time_step': i, 'Seeds': Z_curr.tolist(), 'Centroids': C_curr.tolist(),
                'Weights': w_curr.tolist(), 'Mass': m_curr.tolist(), 'Internal_Energy': IE_curr.tolist(),
            }))