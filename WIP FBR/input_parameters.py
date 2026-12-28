import numpy as np
from scipy.constants import gas_constant as R_gas

def init_params_PB(model):
    """
    Initialize the parameters for the packed bed model.

    Parameters:
    - model: An instance of the packed bed model to be initialized.
    """
    # Temperatures
    model.T_feed = 298            # Suggested temperature range (0 - 120 C) Optmized(32 (both), 38-41 (0.8-0.2), 20-24 (0.8, 2))
    model.T_initial = 298
    model.T_wall = 298
    model.desorption = False
    model.adiabatic = False

    # Pressures and humidity
    model.p_CO2_initial =  0
    model.p_CO2_feed = 1000e-6*101325 
    model.rh_initial = 0
    model.rh_feed = 0.3

    model.p_tot_initial = 101325
    model.p_tot_feed = 101325

    # Bed Column parameters
    model.L_D_ratio = 3 # Length to Radius ratio
    model.R_b = 0.25                        # column radius [m]
    model.L_b = model.L_D_ratio * model.R_b #1       # column lenght [m]
    model.eps_b = 0.4438                     # packed-bed porosity
    model.v_inlet = 0.5 #  0.5                    # axial velocity [m/s]

    # Particle parameters
    model.R_p = 2e-4 # 335e-6 /2 # 0.25e-3                      # particle radius [m]
    model.d_p = model.R_p * 2
    model.tau_p = 2.3
    model.rho_p = 744                       # bed density [kg/m3] 
    model.eps_p = 0.338                     # particle porosity (Ashlyn Low 2023)
    model.r_pore = 28.5e-9                  # pore radius [m]                            
    model.D_m = 1e-5

    # Solver options
    model.dt =  0.1  # np.inf #                    # Set time-step to infinity for steady-state solution
    model.t_end = 10 # 200 * 2 # 2400 #5000                  # Set total simulated time
    model.Nr = 10                         # Set number of gridpoints
    model.Nz = 100                          # Set number of gridpoints
    model.maxfev = 30                       # Maximum function evaluations in the solver
    model.const_phase_frac = True
    model.model_type = 'Two-Phase Model'
    model.mass_transf_corr = 'Medrano'



