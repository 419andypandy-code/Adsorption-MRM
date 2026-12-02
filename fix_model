import numpy as np
import pymrm as mrm
import scipy.sparse as sps

# A to B reactor axially dispersed in 2 Dimensions
class axially_dispersed_2D_reactor:
    def __init__(self, dt):
        # Reactor Properties
        self.L_b = 1 
        self.R_b = 0.5
        self.v_sup = 0.1 # Gas Velocity
        self.L_section = 0.19 # Check Units
        self.d_p = 400e-6 # Particle Diameter - Check Units
        self.rho_p = 750 # Particle Density [kg/m^3]
        self.p_tot = 1 * 101325
        
        # Residence and solver time
        self.tau = self.L_b / self.v_sup
        self.time = 5 * self.tau
        self.dt = dt
        
        # Solver Properties
        self.Nx = 100
        self.Ny = 30
        self.dx = self.L_b / self.Nx
        self.dy = self.R_b / self.Ny
        self.Nt = self.time / self.dt
        self.Ncomponents = 2
        self.Nphases = 2 
        self.Nsections = 3 
        self.Ntot = self.Nsections * (self.Nphases * self.Ncomponents) 
        
        # Setup axial and radial grids after fluidization
        self.x_f = np.linspace(0, self.L_b, self.shape_c[0] + 1)
        self.x_c = 0.5 * (self.x_f[:-1] + self.x_f[1:])

        self.x_f = np.linspace(0, self.R_b, self.shape_c[1] + 1)
        self.x_c = 0.5 * (self.r_f[:-1] + self.r_f[1:])

        # Parameters Needed for Boundary Conditions
        self.D_m = np.array([1e-5, 1e-5]) # Length of Ncomponents
        self.D_ax = np.array([1e3, 1e3, 1e3, 1e3,
                                1e-5, 1e-5, 1e-5, 1e-5, 
                                1e3, 1e3, 1e3, 1e3])
        
        self.D_rad = np.array([1e3, 1e3, 1e3, 1e3,
                                1e-5, 1e-5, 1e-5, 1e-5, 
                                1e3, 1e3, 1e3, 1e3])
        # Boundary Conditions
        self.bc_ax = ({'a': 1, 'b': 0, 'c': 0, 'd': 0} 
                    , {'a': 1, 'b': 0, 'c': 0, 'd': 0})
        self.bc_rad = ({'a': 1, 'b': 0, 'c': 0, 'd': 0} 
                    , {'a': 1, 'b': 0, 'c': 0, 'd': 0})
    
    def concentration_field(self):
        self.c = np.zeros(self.Nx, self.Ny, self.Ntot) # Concentration Array
    
    def construct_residual(self):
        Jac_accum = sps.diags(1/self.dt, self.c.shape)
        self.D_ax = mrm.construct_coeficient_matrix(self.D_ax, self.c.shape())
        self.D_rad = mrm.construct_coefficient_matrix(self.D_rad, self.c_shape())
        
        # Axial Flux: Dispersion - Convection
        conv_ax_bc, Conv_ax_mat = mrm.construct_convflux_upwind(self.c, self.x_f, self.x_c, self.bc_ax, axis=0)
        grad_ax_bc, Grad_ax_mat = mrm.construct_gradient(self.c, self.x_f, self.x_c, self.bc_ax, axis=0)
        div_ax  = mrm.construct_div(self.c.shape(), self.x_f, nu=0, axis = 0)
        Flux_ax = div_ax @ (Conv_ax_mat + self.D_ax @ Grad_ax_mat)
        flux_ax_bc = div_ax @ (conv_ax_bc + self.D_ax @ grad_ax_bc)
        
        # Radial Flux: Dispersion - Convection
        conv_rad_bc, Conv_rad_mat = mrm.construct_convflux_upwind(self.c, self.r_f, self.r_c, self.bc_rad, axis=1)
        grad_rad_bc, Grad_rad_mat = mrm.construct_gradient(self.c, self.r_f, self.r_c, self.bc_rad, axis=1)
        div_rad = mrm.construct_div(self.c.shape(), self.r_f, nu=1, axis = 1)
        Flux_rad = div_ax @ (Conv_rad_mat + self.D_ax @ Grad_rad_mat)
        flux_rad_bc = div_ax @ (conv_rad_bc + self.D_ax @ grad_rad_bc)
        
        
    def reaction(self, c):
        f = np.zeros_like(self.c.shape())
        
        # CSTR Inlet Phases:
        # # Gas Phase
        f[..., 0]= 1
        f[..., 1]= 1
        
        # # Liquid Phase
        f[..., 2] = 1
        f[..., 3] = 1
            
        # PFR Gas Phases:
        f[..., 4] = 1
        f[..., 5] = 1
            
        # PFR Liquid Phases:
        f[..., 6] = 1
        f[..., 7] = 1
        
        # CSTR Inlet Phases:
        # # Gas Phase
        f[..., 8] = 1
        f[..., 9] = 1
        
        # # Liquid Phase
        f[..., 10] = 1
        f[..., 11] = 1
        
    def lin_pde(self, c):
        numjac_local = mrm.NumJac(self.c.shape)
        g_react, Jac_react = numjac_local(lambda c: self.reaction(c))
        
    def solve(self):
        iter = 0 
        c_old = self.c.copy()
        for i in self.Nt:
            result = mrm.newton(lambda c: self.lin_pde(c), self.g_react)
            c = result.x
            c_old = c
            
            iter = iter + 1
            
