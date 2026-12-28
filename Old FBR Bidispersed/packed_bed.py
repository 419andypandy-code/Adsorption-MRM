import numpy as np
from pymrm import newton, construct_div, construct_coefficient_matrix, construct_grad, NumJac, interp_cntr_to_stagg_tvd, minmod, upwind, construct_convflux_upwind, clip_approach 
from scipy.constants import gas_constant as R_gas
from Fluidization import Fluidization

import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Garamond', 'Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 12

class ColumnModel:
    """
    Class for simulating adsorption-diffusion-convection systems in a 2D cylindrical geometry with axial and radial components.
    
    This class supports both 1D and 2D simulations depending on the number of radial grid points (Nr).
    The governing equations include components for both gas and solid phases, with customizable boundary conditions,
    initial conditions, and kinetic models.

    Attributes:
    - shape_c (tuple): Dimensions of the concentration grid (z, r, species).
    - eps_b (float): Bed porosity.
    - D_ax (float): Axial diffusion coefficient.
    - v (float): Axial velocity.
    - L (float): Length of the reactor.
    - D_rad (float): Radial diffusion coefficient.
    - R (float): Radius of the reactor.
    - c_in (float): Inlet concentration.
    - dt (float): Time step (infinity for steady state).
    - maxfev (int): Maximum number of function evaluations in the solver.
    - kinetics (callable): Kinetics model function.
    - react (callable): Function to compute the reaction term and its Jacobian.
    - c (numpy.ndarray): Concentration field.
    - z_f (numpy.ndarray): Axial face grid points.
    - z_c (numpy.ndarray): Axial center grid points.
    - r_f (numpy.ndarray): Radial face grid points.
    - r_c (numpy.ndarray): Radial center grid points.
    - bc_ax (dict): Axial boundary conditions.
    - bc_rad (dict): Radial boundary conditions.
    - Jac_accum (scipy.sparse.csc_matrix): Accumulation matrix for the Jacobian.
    - Div_ax (scipy.sparse.csc_matrix): Divergence matrix for the axial direction.
    - Flux_ax (scipy.sparse.csc_matrix): Flux matrix for the axial direction.
    - flux_ax_bc (numpy.ndarray): Axial flux boundary conditions.
    - g_const (numpy.ndarray): Constant term in the residual.
    - Jac_const (scipy.sparse.csc_matrix): Constant part of the Jacobian matrix.
    - Flux_rad (scipy.sparse.csc_matrix): Flux matrix for the radial direction.
    - flux_rad_bc (numpy.ndarray): Radial flux boundary conditions.
    """

    def __init__(self, init_params=None, thermo=None, kin=None):
        """
        Initialize the ColumnModel class with specified parameters, thermodynamic models, and kinetic models.

        Parameters:
        - init_params (function, optional): Function to initialize model parameters.
        - thermo (tuple, optional): Thermodynamic models for CO₂ and H₂O (thermo_CO2).
        - kin (tuple, optional): Kinetic models for CO₂ and H₂O (kin_CO2).

        The constructor initializes the default physical properties such as molecular weights, diffusion coefficients, 
        heat capacities, and thermodynamic properties. It also sets up the concentration grid, initializes boundary conditions,
        diffusion coefficients, velocity fields, and Jacobian matrices for the system. Optionally, initial and feed conditions
        can be set via user-provided functions.
        """
        self.plot = None                                            # To store PlotClass instance

        # Set the thermodynamic and kinetic model
        if thermo is not None:
            self.thermo_CO2 = thermo[0]
            self.thermo_H2O = thermo[1]

        if kin is not None:
            self.kin_CO2 = kin[0]
            self.kin_H2O = kin[1]
            self.kinetics = self.set_ads_kin

        # Default parameters (constants)
        self.MW_CO2 = 44.01/1000            # [kg/mol]
        self.MW_H2O = 18.01528/1000         # [kg/mol]
        self.MW_N2 = 28.0134/1000           # [kg/mol]   

        self.sigma_CO2= 3.941             # [Å]
        self.sigma_H2O= 2.641             # [Å]
        self.sigma_N2=  3.798             # [Å]

        self.eps_k_CO2= 195.2             # [K] 
        self.eps_k_H2O= 809.1             # [K] 
        self.eps_k_N2= 71.4               # [K] 

        self.v_Fuller_CO2 = 26.9          # [cm3/mol]
        self.v_Fuller_H2O = 13.1          # [cm3/mol]
        self.v_Fuller_N2 = 18.5           # [cm3/mol]

        self.lambda_g_CO2= 0.0166         # [W/m/K] (298K, 1atm) The Engineering Toolbox
        self.lambda_g_H2O= 0.02457        # [W/m/K] (398K, 1atm) The Engineering Toolbox
        self.lambda_g_N2= 0.02583         # [W/m/K] (298K, 1atm) The Engineering Toolbox
        self.lambda_p =  0.43             # [W/m/K] (Bos 2019)

        self.cp_g_CO2= 0.84*1000          # [J/kg/K] (298K, 1atm) The Engineering Toolbox
        self.cp_g_H2O= 1.864*1000         # [J/kg/K] (298K, 1atm) The Engineering Toolbox
        self.cp_g_N2= 1.04*1000           # [J/kg/K] (298K, 1atm) The Engineering Toolbox  

        self.a_cp_p = -3.23e7             # [J/K/kg] (Low 2023)
        self.b_cp_p = 2.27                # [J/kg/K^2] (Low 2023)
        self.c_cp_p = -994                # [J/kg/K] (Low 2023)

        self.DH0_CO2 = - 70125            # [J/mol] (Low 2023)
        self.DH0_H2O =  - 46000            # [J/mol] (Low 2023)

        self.Nc_gas = 3 + 3 + 3  # B-CW-E 
        self.Nc_solid = 2 # 
        self.Nc_other = 1 # Temperature balances

        # Optional parameter initialization
        if init_params is not None:
            init_params(self)

        # Choose temperature kinetic model
        if self.Nr == 1:
            self.temp_kin = self.temp_kin_1D
        else:
            self.temp_kin = self.temp_kin_2D

        # Total number of species and shape
        self.Nc = self.Nc_gas + self.Nc_solid + self.Nc_other
        self.shape_c = (self.Nz, self.Nr, self.Nc)

        # Setup axial and radial grids
        self.z_f = np.linspace(0, self.L_b, self.shape_c[0] + 1)
        self.z_c = 0.5 * (self.z_f[:-1] + self.z_f[1:])
        self.r_f = np.linspace(0, self.R_b, self.shape_c[1] + 1)
        self.r_c = 0.5 * (self.r_f[:-1] + self.r_f[1:])

        # Other parameters
        self.rho_eps_p = self.rho_p / self.eps_p 
        self.inv_eps_p = 1/self.eps_p
        self.a_v_p = 3/self.R_p

        self.a_v_b = 4/(2*self.R_b)
        self.eps_fs = (1 - self.eps_b)/self.eps_b 
        self.eps_fs_rho_p = self.rho_p * (1 - self.eps_b)/self.eps_b 

        self.p_tot = self.p_tot_feed

        self.v_int = self.v_inlet / self.eps_b 
        self.v_sup = self.v_inlet
                
        # Default binary diffusion coefficient model    
        self.Fuller = True                                          
        
        # Set initial conditions
        self.set_ic()

        # Set the feed conditions
        self.set_feed()
        
        # Initialize gas mixture properties
        self.init_gas_mix()

        # Initialize solid heat capacity
        self.init_solid_thermo()

        self.fluidized_hydrodynamics()

        # Set the dispersion coefficients
        self.set_disp()

        # Set velocity fields
        self.set_vel()

        # Set the feed conditions
        self.set_feed()

        # Set the boundary conditions
        self.set_bc()

        # Initialize Jacobian matrices for the system
        self.init_Jac()
 
    def set_ads_kin(self, c):
        """Species-major state; conservative interphase exchange and adsorption."""
        r = np.zeros_like(c)
        gas = c[...,:9].reshape(self.Nz,self.Nr,3,3)
        rates = r[...,:9].reshape(self.Nz,self.Nr,3,3)
        f = np.maximum(self.gas_fractions,1e-12)
        def coeff(x):
            a=np.asarray(x)
            return a.reshape(1,1,3) if a.ndim==1 else a[:,None,:]
        # Equal/opposite transfer per bed volume, divided by gas hold-up.
        jbw = coeff(self.K_be)*(gas[...,1]-gas[...,0])
        jwe = coeff(self.K_we)*(gas[...,2]-gas[...,1])
        rates[...,0] += jbw/f[...,0,None]
        rates[...,1] += (-jbw+jwe)/f[...,1,None]
        rates[...,2] -= jwe/f[...,2,None]
        T = c[...,11]
        for species,kin in enumerate((self.kin_CO2,self.kin_H2O)):
            qdot=kin.ads_rate(np.maximum(gas[...,species,2],0),np.maximum(c[...,9+species],0),T)
            r[...,9+species] = qdot
            rates[...,species,2] -= self.rho_p*self.solid_fraction*qdot/f[...,2]
        if self.adiabatic:
            r[...,11] = self.temp_kin(r[...,9],r[...,10],T)
        return r

    def ext_mass_transf_rate(self, c_f, c_p):
        r_fs = self.a_v_p * (5/(5+self.Bi[0])) * (self.k_fs[0]) * (c_f - c_p)

        return  r_fs
    
    def temp_kin_1D(self, r_CO2, r_H2O, T):
        # Calculate the temperature change rate assuming constant DH, evaluated at zero loading
        r_Temp = self.rho_p * (1 - self.eps_b)/self.rho_cp_av * (r_CO2*(-self.DH0_CO2) + r_H2O*(-self.DH0_H2O)) + self.a_v_b*self.U_w*(self.T_wall - T)/self.rho_cp_av
        
        return r_Temp
    
    def temp_kin_2D(self, r_CO2, r_H2O, T=None):
        # Calculate the temperature change rate assuming constant DH, evaluated at zero loading
        r_Temp = self.rho_p * (1 - self.eps_b)/self.rho_cp_av * (r_CO2*(-self.DH0_CO2) + r_H2O*(-self.DH0_H2O))
        
        return r_Temp
        
    def init_Jac(self):
        """
        Initialize the Jacobian matrices for the system.

        This method sets up the accumulation, convection, and diffusion terms for the Jacobian matrix.
        The Jacobian is initialized using the current concentration field and boundary conditions.

        This method sets the following attributes:
        - Jac_accum: Accumulation matrix for the Jacobian.
        - Div_ax: Divergence matrix for the axial direction.
        - Flux_ax: Flux matrix for the axial direction.
        - flux_ax_bc: Axial flux boundary conditions.
        - g_const: Constant term in the residual.
        - Jac_const: Constant part of the Jacobian matrix.
        - Flux_rad: Flux matrix for the radial direction.
        - flux_rad_bc: Radial flux boundary conditions.
        """
        self.Jac_accum = construct_coefficient_matrix(1/self.dt, self.c.shape)

        # np.array([self.ub, self.ub, self.ub, self.ub, self.ub, self.ub,
                        #     self.u_ge, self.u_ge, self.u_ge,  self.u_se, self.u_se, self.u_se])
        # Axial gradient and flux matrices
        Grad, grad_bc = construct_grad(self.shape_c, self.z_f, self.z_c, self.bc_ax, axis=0)
        Conv, conv_bc = construct_convflux_upwind(self.c.shape, self.z_f, self.z_c, self.bc_ax, self.v_feed, axis=0) # self.v
        self.Div_ax = construct_div(self.c.shape, self.z_f, nu=0, axis=0)
        Diff_mat_ax = construct_coefficient_matrix(self.D_ax, shape=self.shape_c, axis=0)
        self.Flux_ax = Conv - Diff_mat_ax @ Grad
        self.flux_ax_bc = conv_bc  - Diff_mat_ax @ grad_bc
        self.g_const = self.Div_ax @ self.flux_ax_bc
        self.Jac_const = self.Jac_accum + self.Div_ax @ self.Flux_ax

        # Radial gradient and flux matrices
        Grad, grad_bc = construct_grad(self.c.shape, self.r_f, self.r_c, self.bc_rad, axis=1)
        Div_rad = construct_div(self.c.shape, self.r_f, nu=1, axis=1)
        Diff_mat_rad = construct_coefficient_matrix(self.D_rad, shape=self.shape_c, axis=1)
        self.Flux_rad = - Diff_mat_rad @ Grad
        self.flux_rad_bc = - Diff_mat_rad @ grad_bc
        self.g_const += Div_rad @ self.flux_rad_bc
        self.Jac_const += Div_rad @ self.Flux_rad

    def construct_g(self, c, c_old):
        """
        Construct the residual vector g and the Jacobian matrix for the system.

        Parameters:
        - c (numpy.ndarray): Current concentration field.
        - c_old (numpy.ndarray): Previous concentration field.

        Returns:
        - g (numpy.ndarray): Residual vector.
        - Jac (scipy.sparse.csc_matrix): Jacobian matrix.
        
        The method computes the residual vector by incorporating the convection, diffusion, and reaction 
        terms, and adjusts it based on the previous concentration field and boundary conditions.
        """ 
        self.v = self.v_feed
        # c_f, dc_f = interp_cntr_to_stagg_tvd(self.c, self.z_f, self.z_c, self.bc_ax, self.v, minmod, axis=0) # self.v
        dg_conv = 0 # self.Div_ax @ (self.v * dc_f).reshape((-1, 1))
        numjac_local = NumJac(self.c.shape)
        g_react, Jac_react = numjac_local(lambda c: self.kinetics(c), c)

        g = (self.g_const + self.Jac_const @ c.reshape((-1, 1)) +  dg_conv + 
            - self.Jac_accum @ c_old.reshape((-1, 1)) -  g_react.reshape((-1, 1)))
        
        Jac = self.Jac_const - Jac_react
        
        return g, Jac
    
    def outlet_concentration(self, c=None):
        """Mean of phase-weighted outlet concentrations; axial axis is 0.

        CO2 uses c[...,0], c[...,1], c[...,2]; H2O 3:6; N2 6:9.
        Phase-volume weighting follows the requested expression (no renormalization).
        """
        c=self.c if c is None else np.asarray(c)
        outlet=c[-1,:,:9].reshape(self.Nr,3,3)
        return np.mean(np.sum(outlet*self.phase_fractions[-1],axis=-1),axis=0)

    def solve_transient(self):
        nominal_dt=self.dt
        self.times=np.append(np.arange(0,self.t_end,self.dt),self.t_end)
        self.max_steps=len(self.times)
        self.c_out=np.empty((self.max_steps,3))
        self.c_history=np.empty((self.max_steps,)+self.shape_c)
        try:
            for i,t in enumerate(self.times):
                if i:
                    self.dt=float(t-self.times[i-1])
                    self.init_Jac()
                    old=self.c.copy()
                    import inspect
                    opts={'bounds':(0,None)} if 'bounds' in inspect.signature(newton).parameters else {'callback':lambda x,f:clip_approach(x,f)}
                    result=newton(lambda x:self.construct_g(x,old),old,maxfev=self.maxfev,**opts)
                    if not result.success or not np.isfinite(result.x).all():
                        raise RuntimeError(f'Newton failed at {t:g} s: {result.message}')
                    self.c=np.asarray(result.x).reshape(self.shape_c)
                self.c_history[i]=self.c
                self.c_out[i]=self.outlet_concentration()
                if getattr(self,'update_plot_toggle',False):
                    self.update_plot_CO2(self.c,t)
                    self.update_plot_H2O(self.c,t)
        finally:
            self.dt=nominal_dt
        return self.c

    def set_plotter(self, plot):
        plot.column_model = self            # Ensure PlotClass can access column instance
        self.update_plot_toggle = False
        self.plot_breakthrough = plot.plot_breakthrough

        if plot.update_plot_toggle:
            self.update_plot_toggle = True
            
            if plot.normalized_concentrations:
                plot.init_plot_normalized_CO2()              
                plot.init_plot_normalized_H2O()             
                self.update_plot_CO2 = plot.update_plot_normalized_CO2     
                self.update_plot_H2O = plot.update_plot_normalized_H2O     
            else:
                plot.init_plot_CO2()
                plot.init_plot_H2O()
                self.update_plot_CO2 = plot.update_plot_CO2
                self.update_plot_H2O = plot.update_plot_H2O
    

    """ REMAINS UNCHANGED """
    def Chapman_Enskog_binary_diff(self, MW, sigma, eps_k, T):
        '''
        Compute the binary molecular diffusion coeffients using the Chapman-Enskog model.

        Parameters:
        - MW (list): Molar masses of A and B species
        - sigma (list): Lennard-jones potential parameters for A and B species.
        - eps_k (list): Lennard-jones potential parameters for A and B species.
        - T (numpy.ndarray): Temperature field.

        Return:
        - D_AB: Binary molecular diffusion coefficient.
        '''
        
        # Molar masses
        MW_A = MW[0]*1000           # [g/mol]
        MW_B = MW[1]*1000           # [g/mol]
        MW = (1/MW_A + 1/MW_B)

        # Lennard-Jones Parameters 
        sigma = np.mean(sigma)                        # [A]

        eps_kb = np.sqrt(np.prod(eps_k))              # [K] 

        # Neufield collision integral correlation parameters (1972) [A, B, C, D, E, F, G, H]
        o ={"A": 1.06036,
            "B": 0.15610,
            "C": 0.19300,
            "D": 0.47635,
            "E": 1.03587,
            "F": 1.52996,
            "G": 1.76474,
            "H": 3.89411}

        # Calculate Tstar
        Tstar = T/eps_kb

        # Calculate the collision integral
        omega_AB =  o["A"]/(Tstar**o["B"]) + o["C"]/np.exp(o["D"]*Tstar) + o["E"]/np.exp(o["F"]*Tstar) + o["G"]/np.exp(o["H"]*Tstar)

        # Calculate diffusion coefficient
        D_AB =  0.0018583*np.sqrt(T**3 * MW)/(self.p_tot*1e-5 * sigma**2 * omega_AB)

        return D_AB
    
    def Fuller_binary_diff(self, MW, v, T):
        '''
        Compute the binary molecular diffusion coeffients using the Fuller model.

        Parameters:
        - MW (list): Molar masses of A and B species
        - T (numpy.ndarray): Temperature field.

        Return:
        - D_AB: Binary molecular diffusion coefficient.
        '''
        
        # Molar masses [g/mol]
        MW_A = MW[0]*1000        
        MW_B = MW[1]*1000          
        MW = (1/MW_A + 1/MW_B)

        # Diffusion volumes cm3 /mol
        v_A = v[0]
        v_B = v[1]

        # Calculate diffusion coefficient
        D_AB =  0.00143 * T**(1.75) * np.sqrt(MW) / (self.p_tot/1e5 * (v_A**(1/3) + v_B**(1/3))**2)

        return D_AB
    
    def fluidized_hydrodynamics(self):
        self.D_m = np.broadcast_to(np.asarray(self.D_m), (3,)).copy()
        self.fbr = Fluidization(self)
        f = self.fbr
        self.ub, self.u_ge, self.u_se = f.u_b_avg if hasattr(f,'u_b_avg') else f.u_b, f.u_ge, 0.0
        self.L_b = f.H_f
        self.z_f = np.linspace(0,self.L_b,self.Nz+1)
        self.z_c = (self.z_f[1:]+self.z_f[:-1])/2
        self.f_b, self.f_w, self.f_e = f.fb, f.fcw, f.femulsion
        self.gamma_bw_gas, self.gamma_e_gas = f.fb+f.fcw*f.eps_mf, f.femulsion*f.eps_mf
        self.gamma_w_solid, self.gamma_e_solid = f.fcw*(1-f.eps_mf), f.femulsion*(1-f.eps_mf)
        self.K_be, self.K_we = f.Kbe, f.Kwe
        def axial(x):
            return np.broadcast_to(np.asarray(x).reshape(-1), (self.Nz,))[:,None]
        self.phase_fractions = np.stack([axial(self.f_b),axial(self.f_w),axial(self.f_e)],axis=-1)
        self.gas_fractions = self.phase_fractions.copy()
        self.gas_fractions[...,1:] *= f.eps_mf
        self.solid_fraction = axial(self.gamma_w_solid)+axial(self.gamma_e_solid)

    def set_ic(self):
        self.c = np.zeros(self.shape_c)
        gas = np.array([self.p_CO2_initial,
            self.rh_initial*self.thermo_H2O.antoine_pressure(self.T_initial), 0.0])
        gas[2] = self.p_tot_initial-gas[:2].sum()
        self.c[..., :9] = np.repeat(gas/(R_gas*self.T_initial), 3)
        self.c[..., 9] = self.thermo_CO2.isotherm(gas[0], self.T_initial)[0]
        self.c[..., 10] = self.thermo_H2O.isotherm(gas[1], self.T_initial)[0]
        self.c[..., 11] = self.T_initial
        self.c_initial = self.c[0,0].copy()

    def set_feed(self):
        gas = np.array([self.p_CO2_feed,
            self.rh_feed*self.thermo_H2O.antoine_pressure(self.T_feed), 0.0])
        gas[2] = self.p_tot_feed-gas[:2].sum()
        self.c_feed = np.zeros((1,1,12))
        self.c_feed[..., :9] = np.repeat(gas/(R_gas*self.T_feed), 3)
        self.c_feed[..., 9] = self.thermo_CO2.isotherm(gas[0], self.T_feed)[0]
        self.c_feed[..., 10] = self.thermo_H2O.isotherm(gas[1], self.T_feed)[0]
        self.c_feed[..., 11] = self.T_feed
        # Physical gas composition, independent of the number of phases.
        self.y_feed = gas/gas.sum()

    def init_rho_mix(self):
        """
        Calculate and initialize the density of the gas mixture at feed conditions.
        This is based on the ideal gas law.
        """
        # Molecular weights [kg/mol]
        MW = np.array([self.MW_CO2, self.MW_H2O, self.MW_N2])
        
        # Calculate the density [kg/m³]
        self.rho_g_mix = self.p_tot_feed * np.dot(self.y_feed, MW) / (R_gas * self.T_feed)
        
        print(f"Mixture gas density at T={self.T_feed}K: {self.rho_g_mix.item():.6f} [kg/m³]")

    def init_cp_mix(self):
        """
        Calculate and initialize the specific heat capacity of the gas mixture at feed conditions.
        The specific heat capacity is calculated using mass fractions.
        """
        # Molecular weights [kg/mol]
        MW = np.array([self.MW_CO2, self.MW_H2O, self.MW_N2])
        
        # Specific heat capacities [J/kg/K]
        cp_g = np.array([self.cp_g_CO2,self.cp_g_H2O,self.cp_g_N2])
        
        # Calculate the average molecular weight of the mixture [kg/mol]
        MW_mix = np.dot(self.y_feed, MW)
        
        # Calculate mass fractions [-]
        w = (self.y_feed * MW) / MW_mix
        
        # Calculate the average specific heat capacity [J/kg/K] using mass fractions
        self.cp_g_mix = np.dot(w, cp_g)
        
        print(f"Mixture gas heat capacity at T={self.T_feed}K: {self.cp_g_mix.item():.6f} [J/kg/K]")

    def init_lambda_mix(self):
        """
        Calculate and initialize the thermal conductivity of the gas mixture at feed conditions.
        The thermal conductivity is calculated using mole fractions.
        """
        # Thermal conductivity [W/m/K]
        lambda_g = np.array([self.lambda_g_CO2,self.lambda_g_H2O,self.lambda_g_N2])
        
        # Calculate the average thermal conductivity [W/m/K] using mole fractions
        self.lambda_g_mix = np.dot(self.y_feed, lambda_g)
        
        print(f"Mixture gas thermal conductivity at T={self.T_feed}K: {self.lambda_g_mix.item():.6f} [W/m/K]")

    def init_visc_mix(self):
        """
        Calculate and initialize the viscosity of the gas mixture at feed conditions.
        This is done using the Wilke mixture rule based on Chapman-Enskog theory.
        """
        # Molecular weights [kg/mol], Lennard-Jones parameters
        MW = np.array([self.MW_CO2, self.MW_H2O, self.MW_N2])
        
        eps_k = np.array([self.eps_k_CO2,self.eps_k_H2O,self.eps_k_N2])
        
        sigma = np.array([self.sigma_CO2,self.sigma_H2O,self.sigma_N2])
        
        # Calculate pure component viscosities [Pa·s]
        K_mu = 16.64 * np.sqrt(MW * 1000) / (np.sqrt(eps_k) * sigma**2) * 1e-7
        self.mu_i = self.T_feed * K_mu
        
        # Wilke's method for mixture viscosity
        Mi_Mj = MW.reshape(-1, 1) / MW
        mui_muj = self.mu_i.reshape(-1, 1) / self.mu_i
        phi_ij = (8)**(-0.5) * (1 + Mi_Mj)**(-0.5) * (1 + mui_muj**0.5 * Mi_Mj**(-0.25))**2
        
        # Calculate mixture viscosity [Pa·s]
        self.mu_g_mix = 1e-5 # np.sum((self.y_feed * self.mu_i)/([np.sum(yi * phi_ij, axis=1) for yi in self.y_feed]), axis=1).reshape(-1,1).item()        

        print(f"Viscosities at T={self.T_feed}K: CO₂ = {self.mu_i[0]:.2E} Pa·s, H₂O = {self.mu_i[1]:.2E} Pa·s, N₂ = {self.mu_i[2]:.2E} Pa·s")
        print(f"Mixture viscosity at T={self.T_feed}K: {self.mu_g_mix:.2E} Pa·s")

    def init_solid_thermo(self):
        self.cp_p = self.a_cp_p * self.T_feed**(-2) + self.b_cp_p * self.T_feed - self.c_cp_p
        self.rho_cp_av = (self.eps_b * self.rho_g_mix * self.cp_g_mix  + (1 - self.eps_b) * self.rho_p * self.cp_p)
        self.lambda_coeff = self.eps_b/self.rho_cp_av

        print(f'Specific heat capacity of the Lewatit particle: {self.cp_p} [J/kg/K]')

    def init_gas_mix(self):
        """
        Initialize all gas mixture properties including density, specific heat capacity, 
        thermal conductivity, and viscosity.
        """
        print("\nInitializing gas mixture properties...")

        self.init_rho_mix()
        self.init_cp_mix()
        self.init_lambda_mix()
        self.init_visc_mix()

    def calc_Dp_eff(self):
        print("\nInitializing diffusion coefficients...")

        # Knudsen diffusion
        D_kn = 2/3 * self.r_pore * np.sqrt(8 * R_gas * self.T_feed/ np.array([self.MW_CO2, self.MW_H2O]) / np.pi)
        print(f'Knudsen diffusion coefficients m2/s: CO2 {D_kn[0]:0.2E}')   
        print(f'Knudsen diffusion coefficients m2/s: H2O {D_kn[1]:0.2E}')   

        # Molecular diffusion in nitrogen (excess)
        if not self.Fuller:
            binary_par_1n = [[self.MW_CO2, self.MW_N2], [self.sigma_CO2, self.sigma_N2], [self.eps_k_CO2, self.eps_k_N2],]
            binary_par_2n = [[self.MW_H2O, self.MW_N2], [self.sigma_H2O, self.sigma_N2], [self.eps_k_H2O, self.eps_k_N2],]
            binary_par_12 = [[self.MW_CO2, self.MW_H2O], [self.sigma_CO2, self.sigma_H2O], [self.eps_k_CO2, self.eps_k_H2O],]
            self.D_1n0 = self.Chapman_Enskog_binary_diff(*binary_par_1n, self.T_feed)/1e4  
            self.D_2n0 = self.Chapman_Enskog_binary_diff(*binary_par_2n, self.T_feed)/1e4  
            self.D_120 = self.Chapman_Enskog_binary_diff(*binary_par_12, self.T_feed)/1e4  
        else:
            binary_par_1n = [[self.MW_CO2, self.MW_N2], [self.v_Fuller_CO2, self.v_Fuller_N2]]
            binary_par_2n = [[self.MW_H2O, self.MW_N2], [self.v_Fuller_H2O, self.v_Fuller_N2]]
            binary_par_12 = [[self.MW_CO2, self.MW_H2O], [self.v_Fuller_CO2, self.v_Fuller_H2O]]
            self.D_1n0 = self.Fuller_binary_diff(*binary_par_1n, self.T_feed)/1e4  
            self.D_2n0 = self.Fuller_binary_diff(*binary_par_2n, self.T_feed)/1e4  
            self.D_120 = self.Fuller_binary_diff(*binary_par_12, self.T_feed)/1e4

        print(f'Molecular diffusion coefficients (Patm) m²/s: CO2-N2 {self.D_1n0:.2E}, H2O-N2 {self.D_2n0:.2E}, CO2-H2O {self.D_120:.2E}')    

        # Mixture Dilute conditions approximation
        self.D_m = np.array([self.D_1n0, self.D_2n0])

        # Mixture Wilke approximation (n-1 stagnant gas)
        Dm_CO2 = (1 - self.y_feed[..., 0]) / (self.y_feed[..., 1]/self.D_120  + self.y_feed[..., 2]/self.D_1n0)
        Dm_H2O = (1 - self.y_feed[..., 1]) / (self.y_feed[..., 0]/self.D_120 + self.y_feed[..., 2] /self.D_2n0)
        Dm_N2 = (1 - self.y_feed[..., 2]) / (self.y_feed[..., 0]/self.D_1n0 + self.y_feed[..., 1] /self.D_2n0)
        
        self.D_m = np.array([Dm_CO2, Dm_H2O, Dm_N2])

        print(f'Mixture diffusion coefficients (Patm) m²/s: CO2 {Dm_CO2.item():.2E}, H2O {Dm_H2O.item():.2E}, N2 {Dm_N2.item():.2E}')    

        # Effective particle diffusion coefficient of CO2 in Nitrogen excess (Bosanquet)
        self.D_eff = 1/self.tau_p * (1/D_kn[0] + 1/self.D_1n0)**(-1)

        print(f'Effective diluted particle diffusion coefficients m2/s: CO2 {self.D_eff.item():0.2E}')

    def calc_adim_numbs(self):
        """
        Calculate adimensional numbers (Schmidt, Reynolds, and Sherwood numbers).

        These numbers are used to quantify transport phenomena in the system. The Schmidt number 
        depends on gas diffusivity, the Reynolds number on the gas flow, and the Sherwood number 
        is a function of the Reynolds and Schmidt numbers.
        """
        print("\nInitializing adimentional numbers...")
        
        self.Sc = self.mu_g_mix / self.D_m / self.rho_g_mix
        self.Pr = self.mu_g_mix * self.cp_g_mix / self.lambda_g_mix
        self.Re = self.rho_g_mix * self.v_int * (2*self.R_p) / self.mu_g_mix  
        
        self.Sh = 2 + 1.1 * self.Re**(0.6) * self.Sc**(1/3)                                     # Shi et al 2024
        
        self.Nu_overall = 0.813*self.Re*(0.9)*np.exp(-6*(self.R_p/self.R_b))                    # Shi et al 2024

        print(f'Reynolds number: {self.Re.item():.2f}')
        print(f'Schmidt number for CO2: {self.Sc[0].item():.2f}, H2O: {self.Sc[1].item():.2f}')
        print(f'Prandtl number: {self.Pr.item():.2f}')
        print(f'Sherwood number for CO2: {self.Sh[0].item():.2f}, H2O: {self.Sh[1].item():.2f}')
        print(f'Nusselt number: {self.Nu_overall.item():.2f}')

    def calc_kfs(self):
        """
        Calculate the boundary layer mass transfer coefficient and Biot number.

        The boundary layer mass transfer coefficient is calculated for the fluid-solid interface, 
        and the Biot number is calculated to quantify the ratio of boundary layer to internal diffusion.
        """
        self.k_fs = self.Sh * self.D_m / (2*self.R_p)
        self.Bi = self.k_fs * self.R_p / (self.D_eff * self.eps_p)
        
        print(f'Boundary layer mass transfer coefficient for CO2: {self.k_fs[0].item():.2E}, H2O: {self.k_fs[1].item():.2E} m/s')
        print(f'Biot number for CO2: {self.Bi[0].item():.2f}, H2O: {self.Bi[1].item():.2f}')

    def calc_htc(self):
        """
        Calculate the boundary layer mass transfer coefficient and Biot number.

        The boundary layer mass transfer coefficient is calculated for the fluid-solid interface, 
        and the Biot number is calculated to quantify the ratio of boundary layer to internal diffusion.
        """
        if self.adiabatic:
            self.U_w = np.array([0])
            self.h_w = np.array([0])
        else:
            self.U_w = self.Nu_overall * self.lambda_g_mix / (2*self.R_b)
            
            h_conv = 0.0835 * self.Re**0.91*self.Pr**(0.33) * self.lambda_g_mix/(self.R_p*2)
            h_cond = (2*self.eps_b + (1-self.eps_b)/(1/3*(self.lambda_g_mix/self.lambda_p) + 0.0024 * (self.R_b/self.R_p)))
            self.h_w = h_conv + h_cond

        print(f'2D Wall heat transfer coefficient: {self.h_w.item():.2E} W/m²/K (Adiabatic = {self.adiabatic})')
        print(f'1D Overall heat transfer coefficient: {self.U_w.item():.2E} W/m²/K (Adiabatic = {self.adiabatic})')

    def calc_ax_disp(self):
        """
        Calculate the axial dispersion coefficient for a given species.

        Axial dispersion is a function of molecular diffusivity, void fraction, and 
        dimensionless numbers like the Reynolds and Schmidt numbers.

        Parameters:
        D_m (float): Molecular diffusivity of the species.
        
        Returns:
        float: Axial dispersion coefficient for the species.
        """
        print("\nInitializing axial dispersion and conduction...")
        # Mass dispersion
        Pe_mz = (0.73*self.eps_b/self.Re/self.Sc + 0.5/(1+9.7*self.eps_b/self.Re/self.Pr))**(-1)
        self.Disp_ax = self.L_b*self.v_sup/Pe_mz
        # self.Disp_ax = self.D_m/self.eps_b*(20 + 0.5*self.Re*self.Sc)  # TO BE CHECKED
        
        # Heat conduction
        lambda_stagn = self.eps_b * self.lambda_g_mix + (1 - self.eps_b) * self.lambda_p               # TO BE CHECKED
        self.lambda_ax = lambda_stagn + (0.5 * self.lambda_g_mix * self.Re * self.Pr)

        print(f'Axial dispersion coefficient for CO2: {self.Disp_ax[0].item():.2E} m²/s')
        print(f'Axial dispersion coefficient for H2O: {self.Disp_ax[1].item():.2E} m²/s')
        print(f'Axial dispersion coefficient for N2: {self.Disp_ax[2].item():.2E} m²/s')
        print(f'Axial effective conductivity: {self.lambda_ax.item():.2E}  W/m/K')

    def calc_rad_disp(self):
        print("\nInitializing radial dispersion and conduction...")
        
        K = 8.65*(1+19.4*(self.R_p/self.R_b)**2)
        phi = 0.22*self.eps_b**2
        lambda_conv_f = self.Re*self.Pr/K
        lambda_cond_f = self.eps_b + (1-self.eps_b)/(phi + 2/3*(self.lambda_g_mix/self.lambda_p))
        self.lambda_rad = self.lambda_g_mix*(lambda_conv_f + lambda_cond_f)
        
        self.Disp_rad = np.array(0.001)   # TO BE CALCULATED
        print(f'Radial dispersion coefficient (temporary): {self.Disp_rad.item()} m²/s')
        print(f'Radial effective conductivity: {self.lambda_rad.item():.2E}  W/m/K')
 
    def set_disp(self):
        """
        Set the dispersion coefficients for axial, boundary layer, and radial directions.

        This method initializes the axial (`D_ax`) and radial (`D_rad`) diffusion coefficients 
        for both CO2 and N2 species in the system. The coefficients are stored in 3D arrays 
        with dimensions corresponding to (axial grid points, radial grid points, species).
        Axial and radial diffusion values are set using predefined values, and further 
        diffusion coefficients are calculated using methods for effective particle diffusion, 
        adimensional numbers, and boundary layer mass transfer.
        """
        # Calculate effective diffusion in the particle
        self.calc_Dp_eff()

        # Calculate adimensional numbers
        self.calc_adim_numbs()

        # Calculate boundary layer diffusion
        self.calc_kfs()

        # Calculate wall heat transfer coefficient
        self.calc_htc()

        # Calculate axial dispersion for both species
        self.calc_ax_disp()
        
        # Calculate axial dispersion for both species
        self.calc_rad_disp()

        # Store the results in self.D_ax and self.D_rad
        self.D_ax = np.zeros((1,1,12))
        self.D_ax[..., :9] = np.repeat(np.asarray(self.Disp_ax).reshape(-1)[:3],3)
        self.D_rad = np.zeros((1,1,12))
        self.D_rad[..., :9] = float(np.asarray(self.Disp_rad).squeeze())
        self.D_ax_bc=self.D_ax.copy()

    def set_vel(self):
        def axial(x):
            return np.broadcast_to(np.asarray(x).reshape(-1),(self.Nz,))
        phase_v=np.stack([axial(self.ub),axial(self.ub),axial(self.u_ge)],axis=-1)
        self.v=np.zeros(self.shape_c)
        self.v[...,:9]=np.tile(phase_v[:,None,:],(1,self.Nr,3))
        self.v_feed=self.v.copy()

    def set_bc(self):
        self.bc_ax=({'a':0,'b':1,'d':self.c_feed}, {'a':1,'b':0,'d':0})
        self.bc_rad=({'a':1,'b':0,'d':0}, {'a':1,'b':0,'d':0})
