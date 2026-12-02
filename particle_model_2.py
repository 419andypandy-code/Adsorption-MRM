"""
Merged particle reaction-diffusion model using pymrm.


The NumJac / construct_grad / construct_div / newton workflow from the
standalone reaction-diffusion example is integrated into the particle model.
The particle model's original reaction kinetics, Maxwell-Stefan diffusion,
transient solve, effectiveness-factor calculation, and grid study are retained.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sps
# Changed from here and import MRM functions
import pymrm as mrm
from pymrm import NumJac, construct_div, construct_grad, newton

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Garamond', 'Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 12

"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
###############################################################
###############################################################
####                                                       ####
####     ############  ####    ####      ###               ####
####     ############  ####    ####     ###  ######        ####
####         ####      ####    ####    ###  ###  ###       ####
####         ####      ####    ####   ###  ##########      ####
####         ####      ############  ###    ###            ####
####         ####       ##########  ###      ######        ####
####                                                       ####
###############################################################
###############################################################
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""


class particle_model:
   
    def __init__(self,Nodes,d_p,dt,c_surface,T_surface,P_surface,Q_Joule,c_dependent_diffusion=False):
       
        self.c_dependent_diffusion = c_dependent_diffusion
       
        # Simulation and field parameters
        self.Nr = Nodes # Number of grid cells in the radial direction [-]
        self.dt = dt # Lengt of a time step [-]
        self.t_end = 1.0 # End time of the simulation [s]
       
        if dt == np.inf:
            self.Nt = 1
        else:
            self.Nt = int(self.t_end/self.dt) # Number of time steps
           
        self.Nspecies = 4
        self.Nc = self.Nspecies + 1 # Four gas species and temperature
       
        self.d_p = d_p # Diameter of the particle [m]
        self.R_p = d_p/2 # Radius of the particle
       
        self.dr = self.R_p/self.Nr # Width of a grid cell [m]
       
        self.dr_large = 0.1 * self.R_p # Parameter needed for non uniform grid
        self.refinement_factor = 0.75 # Parameter needed for non uniform grid
       
        self.r_f = mrm.non_uniform_grid(0, self.R_p, self.Nr + 1, self.dr_large, self.refinement_factor) # Creates non uniform grid
        self.r_c = 0.5 * (self.r_f[1:] + self.r_f[:-1]) # Radial coordinates of the centers of the grid cells
       
        self.V_c = 4/3*np.pi*(self.r_f[1:]**3-self.r_f[:-1]**3) # Volume of a grid cell (shell of a sphere)
        self.V_c_validation = np.sum(self.V_c) # Sum of the shells of each grid cell (sum = total volume)
        self.V_p = 4/3*np.pi*self.R_p**3 # Volume of the sphere


        # Gas constants
        self.rho_g = 1.225 # Density of air [kg/m3]
        self.eta_g = 4e-5 # Viscosity of air [Pas s]
        self.Cp_g = 5e3 # Molar heat capacity of air [J/kg/K]
        self.lam_g = 0.03 # Thermal conductivity of air [W/m/K]
        self.R_gas = 8.314 # Gas constant [J/mol/K]
        self.D_Thermal = self.lam_g/self.rho_g/self.Cp_g # Thermal diffusivity of air [m2/s]
        self.P_surface = P_surface # Pressure in the reactor [Pa]
       
        # Catalyst parameters
        self.Cp_s = 451 # Molar heat capacity of iron [J/kg/K]
        self.Drad_s = 0.0 # Radial dispersion coefficient in the particle [m2/s]
        self.lam_s = 73 # Thermal conductivity of iron [W/m/K]
        self.rho_s = 4580 # Density of iron [kg/m3]
        self.eps_s = 0.5 # Catalyst porosity [-]
        self.tau = np.sqrt(2) # Catalyst tortuosity [-]
       
        # Reaction related parameters
        self.H_r = -42e3 # Heat of the reaction in [J/mol]
        self.T_surface = T_surface # Surface temperature [K]
       
        # Maxwell-Stefan related parameters
        self.M_CO2 = 44 # Molecular weight of CO2 [g/mol]
        self.M_H2 = 2 # Molecular weight of H2 [g/mol]
        self.M_CO = 28 # Molecular weight of CO [g/mol]
        self.M_H2O = 48 # Molecular weight of H2O [g/mol]


        self.V_CO2 = 26.7 # Diffusion volume of CO2 [m3]
        self.V_H2 = 6.12 # Diffusion volume of H2 [m3]
        self.V_CO = 18.0 # Diffusion volume of CO [m3]
        self.V_H2O = 13.1 # Diffusion volume of H2O [m3]


        self.D_CO2, self.D_H2, self.D_CO, self.D_H2O = self.calculate_average_diffusion_coefficients() # Diffusion coefficients [m2/s]
       
        self.D12, self.D13, self.D14, self.D23, self.D24, self.D34 = self.calculate_binary_diffusion_coefficients()
        self.D_eff_p_ms = np.array(self.calculate_binary_diffusion_coefficients())
       
        # Joule heating related parameters
        # self.I_current = I_current # Current density [A/m2]
        # self.R_ohm = 1e-7 # Ohmic resistance of iron [Ohm/m]
        # self.Q_joule = self.R_ohm*self.I_current**2 # Joule heating term [W]
        self.Q_joule = Q_Joule # Direct joule heating term [W]
       
        # Surface conditions
        self.C_CO2_surface = c_surface[0] # Surface concentration of CO2 [mol/m3]
        self.C_H2_surface = c_surface[1] # Surface concentration of H2 [mol/m3]
        self.C_CO_surface = c_surface[2] # Surface concentration of CO [mol/m3]
        self.C_H2O_surface = c_surface[3] # Surface concentration of H2O [mol/m3]
       
        self.T_surface = T_surface # Surface temperature [K]
        self.P_surface = P_surface # Surface pressure [Pa]
       
        # Initial conditions
        self.c_0 = np.array([1e-2, 1e-2, 1e-2, 1e-2, self.T_surface], dtype='float') # Initial conditions field
       
        # Boundary conditions
        self.c_in = np.array([
            self.C_CO2_surface, self.C_H2_surface, self.C_CO_surface,
            self.C_H2O_surface, self.T_surface,
        ], dtype=float)

        self.bc = (
        {"a": 1.0, "b": 0.0, "d": 0.0},  # x = 0 : dc/dx = 0
        {"a": 0.0, "b": 1.0, "d": [self.c_in]}   # x = 1 : c = 1
        )

        # Functions
        self.init_field() # Calls the function in the initial call
        self.init_Jac() # Calls the function in the initial call
   
   
    def Fuller_correlation(self,M_i, M_j, V_i, V_j):
        C = 1.013e-2
        D_ij = C*self.T_surface**1.75/self.P_surface * np.sqrt(1/M_i + 1/M_j) / (V_i**(1/3) + V_j**(1/3))**2
        return D_ij
   
   
    def calculate_average_diffusion_coefficients(self):
        diffusion_coeff = np.zeros((self.Nspecies,self.Nspecies))


        M = np.array([self.M_CO2,self.M_H2,self.M_CO,self.M_H2O])
        V = np.array([self.V_CO2,self.V_H2,self.V_CO,self.V_H2O])
       
        for i in range(self.Nspecies): # Takes component i
            for j in range(self.Nspecies): # Calculates binary diffusion of i with each other component j
                if i != j:
                    diffusion_coeff[i,j] = self.Fuller_correlation(M[i], M[j], V[i], V[j])*self.eps_s/self.tau # Calculates Dij


        avg_diffusion_coeff = np.zeros(self.Nspecies)


        for i in range (self.Nspecies):
            avg_diffusion_coeff[i] = np.sum(diffusion_coeff[i,:])/(self.Nspecies - 1)
       
        return avg_diffusion_coeff[0], avg_diffusion_coeff[1], avg_diffusion_coeff[2], avg_diffusion_coeff[3]
       
   
    def calculate_binary_diffusion_coefficients(self):
        diffusion_coeff = np.zeros((self.Nspecies,self.Nspecies))
        M = np.array([self.M_CO2,self.M_H2,self.M_CO,self.M_H2O])
        V = np.array([self.V_CO2,self.V_H2,self.V_CO,self.V_H2O])
       
        diffusion_coeffs = []
       
        for i in range(self.Nspecies): # Takes component i
            for j in range(self.Nspecies): # Calculates binary diffusion of i with each other component j
                if i < j:
                    diffusion_coeff = self.Fuller_correlation(M[i], M[j], V[i], V[j])*self.eps_s/self.tau # Calculates Dij
                    diffusion_coeffs.append(diffusion_coeff)


        return diffusion_coeffs
   
   
    def init_field(self):        
        self.c = np.full([self.Nr, self.Nc], self.c_0, dtype='float')
   
   
    def reaction(self,c):
        f = np.zeros_like(c)
        T_p = c[:,4]

        # Partial pressures [bar]  (c in mol/m3, R_gas in J/mol/K)
        P_CO2 = c[:,0]*self.R_gas*T_p/1e5
        P_H2  = c[:,1]*self.R_gas*T_p/1e5
        P_CO  = c[:,2]*self.R_gas*T_p/1e5
        P_H2O = c[:,3]*self.R_gas*T_p/1e5

        # WGS: CO + H2O <-> CO2 + H2   (Numaguchi & Kikuchi 1988, Ni catalyst)
        k2   = 1.955e6*np.exp(-67130/(self.R_gas*T_p))   # kmol/(m3 h bar)  ⚠ verify
        K_eq = np.exp(4577.8/T_p - 4.33)                  # WGS equilibrium constant

        # Preserve the original zero-water convention without dividing by zero.
        driving_force = P_CO*P_H2O - P_CO2*P_H2/K_eq
        r_kmol = np.divide(
            k2 * driving_force, P_H2O, out=np.zeros_like(P_H2O), where=P_H2O != 0
        )
        r_WGS = r_kmol * 1000/3600  # mol/m3/s

        f[:,0] = + r_WGS  # CO2
        f[:,1] = + r_WGS    # H2
        f[:,2] = - r_WGS    # CO
        f[:,3] = - r_WGS    # H2O

        f[:,4] = (r_WGS * (-self.H_r) + self.Q_joule) / (self.rho_s*self.Cp_s)

        return f


    def diffusion(self, c):
       
        x_1 = c[:,0]/(c[:,0]+c[:,1]+c[:,2]+c[:,3])
        x_2 = c[:,1]/(c[:,0]+c[:,1]+c[:,2]+c[:,3])
        x_3 = c[:,2]/(c[:,0]+c[:,1]+c[:,2]+c[:,3])
        x_4 = c[:,3]/(c[:,0]+c[:,1]+c[:,2]+c[:,3])


        D_field = np.empty_like(c)


        D_field[:,0] = (1-x_1)/(x_2/self.D12+x_3/self.D13+x_4/self.D14)
        D_field[:,1] = (1-x_2)/(x_1/self.D12+x_3/self.D23+x_4/self.D24)
        D_field[:,2] = (1-x_3)/(x_1/self.D13+x_2/self.D23+x_4/self.D34)
        D_field[:,3] = (1-x_4)/(x_1/self.D14+x_2/self.D24+x_3/self.D34)
        D_field[:,4] = self.D_Thermal


        self.D_field_ax = mrm.interp_cntr_to_stagg(D_field, self.r_f, self.r_c, axis=0)


        D_m = mrm.construct_coefficient_matrix(self.D_field_ax)
   
        return D_m    
   
    def init_Jac(self):
        # Numerical Jacobian for the local reaction source term.
        # This follows the NumJac pattern used in the standalone example.
        self.numjac = NumJac(self.c.shape)

        if self.c_dependent_diffusion == True:
            self.Jac_accum= 1/self.dt*sps.eye_array(self.Nr*self.Nc)
            self.Grad, self.grad_bc = construct_grad(self.c.shape, self.r_f, self.r_c, self.bc, axis=0)
            self.Div = construct_div(self.c.shape, self.r_f, nu=2, axis =0)
        else:
            self.Jac_acc = sps.eye_array(self.Nr*self.Nc)/self.dt
            self.Div_rad = construct_div(self.c.shape, self.r_f, nu=2, axis=0)
            self.Grad_rad, self.Grad_rad_bc = construct_grad(self.c.shape, self.r_f, self.r_c, self.bc, axis=0)
       
            self.D_rad_M = mrm.construct_coefficient_matrix([[self.D_CO2, self.D_H2, self.D_CO, self.D_H2O, self.D_Thermal]], self.c.shape, axis=0)


            self.Diff_rad, self.Diff_rad_bc = - self.D_rad_M @ self.Grad_rad, - self.D_rad_M @ self.Grad_rad_bc
            self.Flux_rad, self.Flux_rad_bc = self.Diff_rad, self.Diff_rad_bc
            self.Jac_Flux_rad, self.g_Flux_rad = - self.Div_rad @ self.Flux_rad, - self.Div_rad @ self.Flux_rad_bc
           
            self.Jac_const = self.Jac_acc - self.Jac_Flux_rad
            self.g_const = - self.g_Flux_rad
       
        return

    def linearized_pde(self, c, c_old):
        if self.c_dependent_diffusion == True:
            f_react, Jac_react = self.numjac(self.reaction, c)
            Dax_m = self.diffusion(c)
            
            self.Flux = -Dax_m@self.Grad
            self.flux_bc = -Dax_m@self.grad_bc
            self.g_const = self.Div@self.flux_bc
            self.Jac_const = self.Jac_accum + self.Div@self.Flux

            g = self.g_const + self.Jac_const@c.reshape(-1,1)  - self.Jac_accum@c_old.reshape(-1,1) -f_react.reshape(-1,1)
            Jac = self.Jac_const-Jac_react 
        else:
            rea, Jac_rea = self.numjac(lambda u: self.reaction(u), c)

            Jac = self.Jac_const - Jac_rea
            g = - c_old.reshape(-1,1)/self.dt + self.Jac_const @ c.reshape(-1,1) + self.g_const - rea.reshape(-1,1) 
        return g, Jac
    
    def solve(self):
        if __name__ == "__main__":
            if self.dt != np.inf: # Transient plot
                plt.figure(figsize=(12,7.5))
        
        t = 0
        
        for _ in range(self.Nt):
            c_old = self.c.copy()
            self.c = newton(lambda c: self.linearized_pde(c, c_old), c_old).x
            t += self.dt
            if __name__ == "__main__":
                if self.dt != np.inf: # Transient plot
                    plt.clf()
                    plt.suptitle(f'Time: {t:.2f} s',fontsize=20)
                    
                    plt.subplot(121)
                    labels = [r'CO$_2$', r'H$_2$', 'CO', r'H$_2$O']
                    for i in range(self.Nspecies):
                        plt.plot(self.r_c,self.c[:,i],label=labels[i])

                    plt.xlim(0,self.R_p)
                    plt.ylim(0,None)
                    plt.legend()
                    plt.grid(True)
                    
                    plt.subplot(122)
                    plt.plot(self.r_c,self.c[:,4],label='Temperature')
                    plt.xlim(0,self.R_p)
                    plt.ylim(None,self.T_surface)
                    plt.legend()
                    plt.grid(True)

                    plt.legend()
                    plt.pause(0.01)
                
        # Evaluate the same outward surface flux used in the discrete balance.
        if self.c_dependent_diffusion:
            gradient = self.Grad @ self.c.ravel() + self.grad_bc.toarray().ravel()
            surface_flux = -(self.diffusion(self.c) @ gradient)
        else:
            surface_flux = self.Flux_rad @ self.c.ravel() + self.Flux_rad_bc.toarray().ravel()
        N_CO2 = surface_flux.reshape(-1, self.Nc)[-1, 0]
        self.r_app_CO2 = 6 * N_CO2 / self.d_p

        f = self.reaction(self.c)
        self.r_CO2_surface = abs(f[-1, 0])
        self.efficiency = (
            self.r_app_CO2 / self.r_CO2_surface if self.r_CO2_surface > 0 else np.nan
        )
        denominator = self.D_CO2 * self.c[-1, 0]
        self.thiele_modulus = (
            self.R_p * np.sqrt(self.r_CO2_surface / denominator)
            if denominator > 0 else np.nan
        )

        return self.efficiency, self.thiele_modulus, self.r_app_CO2
    

if __name__ == "__main__":
    # Concentration and temperature profile
    Nodes = 40
    dp = 4e-3
    
    T_surface = 1000
    P_surface = 5*101325
    
    # Equimolar CO/H2O feed for the forward WGS example.
    c_total = P_surface / (T_surface * 8.314)
    c_surface = np.array([0, 0, 0.5*c_total, 0.5*c_total])
    Q_Joule = 0

    # Grid dependency study
    Node_vector = []
    rapp_vector = []
    
    for Nodes in range(2,101):
        part = particle_model(Nodes,dp,np.inf,c_surface,T_surface,P_surface,Q_Joule,c_dependent_diffusion=True)
        eta, phi, rapp = part.solve()
        
        Node_vector.append(Nodes)
        rapp_vector.append(rapp)
    
    plt.figure(figsize=(12,7.5))
    plt.title('Grid dependency study')
    plt.plot(Node_vector,rapp_vector)
    plt.xlim(2,100)
    plt.ylim(0,None)
    plt.xlabel('Nodes [-]')
    plt.ylabel('Apparent reaction rate [mol/m3part/s]')
    plt.grid(True)
    plt.legend(['Apparent reaction rate'])
    plt.tight_layout()
    plt.show()

    
    part = particle_model(Nodes,dp, 0.01 ,c_surface,T_surface,P_surface,Q_Joule,c_dependent_diffusion=True)
    eta, phi, rapp = part.solve()
