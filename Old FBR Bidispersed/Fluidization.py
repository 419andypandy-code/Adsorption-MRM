"""
Unified fluidization-hydrodynamics model.

The public interface and method organization follow the second uploaded file:
    model = Fluidization(column_model)

Both constant and axially varying phase fractions and mass-transfer
coefficients are supported. Axially varying quantities are stored as arrays
whose first dimension corresponds to self.z (the column axis).
"""

import numpy as np
from scipy.optimize import fsolve


class Fluidization:
    """Two-/three-phase fluidized-bed hydrodynamics using a ColumnModel."""

    def __init__(self, column_model=None):
        if column_model is None:
            raise ValueError("A valid column_model must be provided.")

        self.cm = column_model
        self.g = 9.81

        # Map the ColumnModel interface to the names used internally.
        self.rho_g = float(np.asarray(self.cm.rho_g_mix).squeeze())
        self.mu_g = float(np.asarray(self.cm.mu_g_mix).squeeze())
        self.rho_s = float(np.asarray(self.cm.rho_p).squeeze())
        self.d_p = float(np.asarray(self.cm.d_p).squeeze())
        self.u0 = float(np.asarray(self.cm.v_sup).squeeze())
        self.Dr = 2.0 * float(np.asarray(self.cm.R_b).squeeze())
        self.Lr = float(np.asarray(self.cm.L_b).squeeze())
        self.nz = int(getattr(self.cm, "Nz", getattr(self.cm, "nz", 100)))
        self.nr = int(getattr(self.cm, "Nr", getattr(self.cm, "nr", 1)))
        self.z = np.linspace(0.0, self.Lr, self.nz)
        self.r = np.linspace(0.0, self.Dr / 2.0, self.nr)
        self.correlation = getattr(
            self.cm, "mass_transf_corr",
            getattr(self.cm, "correlation", "K&L")
        )
        self.model_type = getattr(self.cm, "model_type", "Three-Phase Model")
        self.constant_phase_fraction = bool(
            getattr(self.cm, "const_phase_frac", True)
        )

        self.Darray = np.asarray(self.cm.D_m, dtype=float).reshape(-1)
        if self.Darray.size == 0 or np.any(self.Darray <= 0):
            raise ValueError("ColumnModel.D_m must contain positive diffusivities.")

        self.geldart_limit()

        if self.constant_phase_fraction:
            self.constant_phase_fractions()
            self.calc_mass_tranf_coeffs_constant()
        else:
            self.varying_phase_fractions()
            self.calc_mass_tranf_coeffs_varying()

    # ------------------------------------------------------------------
    # Particle classification and minimum-fluidization properties
    # ------------------------------------------------------------------
    def geldart_limit(self):
        rho_g, rho_s, mu_g, dp = self.rho_g, self.rho_s, self.mu_g, self.d_p
        if rho_s <= rho_g or min(mu_g, dp) <= 0:
            raise ValueError("Check gas/particle densities, viscosity and particle size.")

        self.Ar = (
            self.g * rho_g * (rho_s - rho_g) * dp**3 / mu_g**2
        )
        self.Ar_AB = 1.03e6 * (rho_g / (rho_s - rho_g))**1.275
        self.Ar_BD = 1.25e5

        if self.Ar <= self.Ar_AB:
            self.particletype = "Geldart A"
        elif self.Ar <= self.Ar_BD:
            self.particletype = "Geldart B"
        else:
            raise ValueError(
                "Particle is Geldart D (or outside the supported range). "
                "Check particle properties."
            )

        self.Re = rho_g * self.u0 * dp / mu_g
        self.phi_sph = 1.0
        self.u_t_star = 1.0 / (
            18.0 / self.Ar**(2.0 / 3.0)
            + (2.335 - 1.744 * self.phi_sph) / self.Ar**(1.0 / 6.0)
        )
        self.u_t_KL = self.u_t_star * (
            self.g * mu_g * (rho_s - rho_g) / rho_g**2
        )**(1.0 / 3.0)
        self.Re_terminal = self.Ar**(1.0 / 3.0) / (
            18.0 / self.Ar**(2.0 / 3.0)
            + (2.335 - 1.744 * self.phi_sph) / self.Ar**(1.0 / 6.0)
        )
        self.u_t = self.Re_terminal * mu_g / (dp * rho_g)

        self.eps_mf = 0.586 * self.Ar**(-0.029) * (rho_g / rho_s)**0.021
        self.epsilon_mf = self.eps_mf
        self.Re_mf = 33.7 * (np.sqrt(1.0 + 3.6e-5 * self.Ar) - 1.0)
        self.u_mf = self.Re_mf * mu_g / (rho_g * dp)

        if self.u0 <= self.u_mf:
            raise ValueError(
                "Superficial velocity must exceed minimum fluidization velocity."
            )

        self.d_hyd = self.Dr
        self.d_h = self.Dr
        print(f"Particle classification: {self.particletype}")
        print(f"Archimedes number: {self.Ar:.4g}")
        print(f"Minimum fluidization velocity: {self.u_mf:.5g} m/s")
        print(f"Minimum-fluidization voidage: {self.eps_mf:.4f}")

    # ------------------------------------------------------------------
    # Bed height and constant phase fractions
    # ------------------------------------------------------------------
    def solve_H_final(self):
        area = np.pi * self.Dr**2 / 4.0
        excess_velocity = self.u0 - self.u_mf
        self.H_mf = self.Lr * (1.0 - 0.4) / (1.0 - self.eps_mf)
        self.d_b_max = min(0.65 * (area * excess_velocity)**0.4, self.Dr)
        self.d_b0 = 0.376 * excess_velocity**2
        self.u_b_0 = excess_velocity + 0.711 * np.sqrt(self.g * self.d_b0)

        def residual(height):
            height = float(np.atleast_1d(height)[0])
            db = self.d_b_max - (self.d_b_max - self.d_b0) * np.exp(
                -0.15 * max(height, 1e-9) / self.Dr
            )
            ub = excess_velocity + 0.711 * np.sqrt(self.g * max(db, 1e-12))
            c1 = 1.0 - (self.u_b_0 / ub) * np.exp(-0.275 / self.Dr)
            c2 = (excess_velocity / ub) * (1.0 - np.exp(-0.275 / self.Dr))
            denominator = c1 - c2
            if abs(denominator) < 1e-12:
                return height - self.H_mf
            return height - self.H_mf * c1 / denominator

        guess = max(self.H_mf, 1e-3)
        solution, info, ier, message = fsolve(
            residual, guess, full_output=True
        )
        self.H_f = float(solution[0]) if ier == 1 else float(self.H_mf)
        if not np.isfinite(self.H_f) or self.H_f <= 0:
            self.H_f = float(self.H_mf)
        self.H_final = self.H_f
        return self.H_f

    def constant_phase_fractions(self):
        """Calculate representative, column-uniform phase fractions."""
        print("Calculating constant phase fractions.")
        self.solve_H_final()

        self.d_b_avg = self.d_b_max - (
            self.d_b_max - self.d_b0
        ) * np.exp(-0.15 * self.H_f / self.Dr)
        self.d_b_avg = max(float(self.d_b_avg), 1e-8)
        self.u_br = 0.711 * np.sqrt(self.g * self.d_b_avg)
        self.u_b_avg = self.u0 - self.u_mf + self.u_br
        self.d_b = self.d_b_avg
        self.u_b = self.u_b_avg

        self.alpha_w = 1.0 - np.exp(-4.92 * self.d_b_avg)
        self.fb = (self.u0 - self.u_mf) / self.u_b_avg
        self.fw = self.alpha_w * self.fb
        self.fc = 0.0
        self.fcw = self.fw
        self.femulsion = 1.0 - self.fb - self.fw

        self._validate_fractions(self.fb, self.fw, self.femulsion)
        self.eps_b = self.fb
        self.eps_cw = self.fw
        self.eps_e = self.femulsion
        self.epsilon_bubble = self.fb
        self.epsilon_cloud_wake = self.fcw
        self.epsilon_emulsion = self.femulsion

        self.gamma_b = 0.001
        self.gamma_cw = (1.0 - self.eps_mf) * self.fw
        self.gamma_e = (1.0 - self.eps_mf) * self.femulsion
        self.epsilon_solids = self.gamma_b * self.fb + self.gamma_cw + self.gamma_e

        self.u_emulsion = (
            self.u0 - (self.fb + self.fw * self.eps_mf) * self.u_b_avg
        ) / max(self.femulsion * self.eps_mf, 1e-12)
        self.u_ge = self.u_emulsion
        self.us_wake = self.u_b_avg
        self.us_down = self.u_emulsion

        # Preserve the two-phase gas/solid bookkeeping names used in file 2.
        self.gamma_bw_gas = self.fb + self.fw * self.eps_mf
        self.gamma_e_gas = self.femulsion * self.eps_mf
        self.gamma_w_solid = self.fw * (1.0 - self.eps_mf)
        self.gamma_e_solid = self.femulsion * (1.0 - self.eps_mf)

    @staticmethod
    def _validate_fractions(*fractions):
        values = np.asarray(fractions, dtype=float)
        if np.any(~np.isfinite(values)) or np.any(values < -1e-8):
            raise ValueError("Calculated phase fractions are nonphysical.")
        if np.any(values > 1.0 + 1e-8):
            raise ValueError("A calculated phase fraction exceeds one.")

    # ------------------------------------------------------------------
    # Axially varying bubble properties, phase fractions and velocities
    # ------------------------------------------------------------------
    def varying_phase_fractions(self):
        """
        Calculate hydrodynamic properties at every axial grid point.

        Axial arrays include d_b, u_br, u_b, fb, fw, fcw, femulsion,
        gamma_b, gamma_cw, gamma_e, u_emulsion, Dsv and Dsh.
        """
        print("Calculating axially varying phase fractions.")
        excess = self.u0 - self.u_mf
        self.solve_H_final()

        # Cai/Mori-Wen-type axial bubble growth correlation used in file 1.
        self.db0_porous = 3.67e-3 * excess**2
        Ac, nd = 55e-6, 10.0
        self.db0_perforated = 0.347 * (Ac * excess / nd)**0.4
        db_growth = (
            0.138 * self.z**0.8 * excess**0.42
            * np.exp(-0.25 * excess**2 / 1e5 - excess / 1e3)
        )
        self.d_b_func_1 = db_growth
        self.d_b = np.maximum(db_growth, max(self.db0_porous, 0.005))
        self.d_b = np.minimum(self.d_b, self.Dr)

        ratio = self.d_b / self.Dr
        self.u_br = np.select(
            [ratio <= 0.125, (ratio > 0.125) & (ratio <= 0.6), ratio > 0.6],
            [
                0.711 * np.sqrt(self.g * self.d_b),
                0.8532 * np.sqrt(self.g * self.d_b) * np.exp(-1.49 * ratio),
                0.35 * np.sqrt(self.g * self.d_b),
            ],
        )

        self.u_b_1 = np.where(
            self.particletype == "Geldart A",
            1.55 * self.Dr**0.32 * (excess + 14.1 * (self.d_b + 0.005)) + self.u_br,
            1.6 * self.Dr**1.35 * (excess + 1.13 * np.sqrt(self.d_b)) + self.u_br,
        )
        # General bubble-velocity expression retained as the default.
        self.u_b = excess + self.u_br
        self.u_f = self.u_mf / self.eps_mf

        ratio_velocity = self.u_b / max(self.u_f, 1e-12)
        self.psi = np.select(
            [ratio_velocity < 1.0, ratio_velocity < 5.0],
            [2.0, 0.0],
            default=-1.0,
        )
        denominator = self.u_b + self.psi * self.u_mf
        denominator = np.where(np.abs(denominator) < 1e-12, 1e-12, denominator)
        self.fb = np.clip(excess / denominator, 0.0, 1.0)

        self.alpha_w = 1.0 - np.exp(-4.92 * self.d_b)
        self.fw = self.alpha_w * self.fb

        if self.particletype == "Geldart A":
            cloud_denominator = self.u_br * self.eps_mf / self.u_mf - 1.0
            self.fc = np.divide(
                3.0, cloud_denominator,
                out=np.zeros_like(self.z),
                where=np.abs(cloud_denominator) > 1e-10,
            )
            self.fc = np.clip(self.fc, 0.0, 1.0)
            self.fcw = self.fc * self.fb + self.fw
        else:
            self.fc = np.zeros_like(self.z)
            self.fcw = self.fw.copy()

        self.femulsion = 1.0 - self.fb - self.fcw
        # Numerical clipping followed by normalization keeps the fractions
        # bounded and summing to one at every axial location.
        phase_matrix = np.vstack((self.fb, self.fcw, self.femulsion))
        phase_matrix = np.clip(phase_matrix, 0.0, 1.0)
        phase_sum = np.maximum(phase_matrix.sum(axis=0), 1e-12)
        phase_matrix /= phase_sum
        self.fb, self.fcw, self.femulsion = phase_matrix
        self.fw = np.minimum(self.fw, self.fcw)

        self.eps_b = self.epsilon_bubble = self.fb
        self.eps_cw = self.epsilon_cloud_wake = self.fcw
        self.eps_e = self.epsilon_emulsion = self.femulsion

        self.gamma_b = np.full(self.nz, 0.001)
        self.gamma_cw = (1.0 - self.eps_mf) * self.fcw
        self.gamma_e = (1.0 - self.eps_mf) * self.femulsion
        self.epsilon_solids = (
            self.gamma_b * self.fb + self.gamma_cw + self.gamma_e
        )

        self.us_wake = self.u_b.copy()
        self.us_down = np.divide(
            self.fw * self.fb * self.u_b,
            np.maximum(1.0 - self.fb - self.fb * self.fw, 1e-12),
        )
        self.u_emulsion = self.u_mf / self.eps_mf - self.us_down
        self.u_ge = self.u_emulsion

        # Solid dispersion correlations from the source implementation.
        if self.particletype == "Geldart A":
            self.Dsv = (
                self.fc**2 * self.eps_mf * self.fb * self.d_b * self.u_b**2
                / max(3.0 * self.u_mf, 1e-12)
            )
        else:
            self.Dsv = (
                self.fw**2 * self.eps_mf * self.fb * self.d_b * self.u_b**2
                / max(3.0 * self.u_mf, 1e-12)
            )
        self.alpha = 0.77
        self.Dsh = (
            3.0 * self.fb * self.u_mf * self.d_b * self.alpha
            / np.maximum(16.0 * (1.0 - self.fb) * self.eps_mf, 1e-12)
        )

        # Backwards-compatible aliases.
        self.epsilon_b = self.fb
        self.epsilon_cw = self.fcw
        self.epsilon_e = self.femulsion

    # ------------------------------------------------------------------
    # Mass-transfer coefficients
    # ------------------------------------------------------------------
    def _mass_transfer_at_position(self, db, ubr, ub, diffusivity, fw):
        """Return Kbc, Kce, Kbe and overall coefficient for one component."""
        db = np.maximum(np.asarray(db, dtype=float), 1e-12)
        corr = self.correlation

        # Kunii-Levenspiel bubble-cloud and cloud-emulsion correlations.
        kbc_kl = (
            4.5 * self.u_mf / db
            + 5.85 * np.sqrt(diffusivity) * self.g**0.25 / db**1.25
        )
        kce_kl = 6.77 * np.sqrt(
            diffusivity * self.eps_mf * np.maximum(ubr, 1e-12) / db**3
        )

        if self.particletype == "Geldart A":
            kbc = kbc_kl
            kce = 13.56 * np.sqrt(
                diffusivity * self.eps_mf * np.maximum(ubr, 1e-12) / db**3
            )
            kbe = np.zeros_like(db)
        else:
            if corr == "Medrano":
                kbe = 4.0 * 2.6 * self.u0 / (np.pi * db)
            elif corr == "Grace":
                kbe = (
                    1.5 * self.u_mf / db
                    + 12.0 * np.sqrt(diffusivity * self.eps_mf * ub / db**3)
                )
            elif corr == "Xie":
                kbe = 0.492 * np.sqrt(ub * db**1.7) * self.eps_mf
            elif corr == "Chiba":
                kbe = 6.78 / np.maximum(1.0 - fw, 1e-12) * np.sqrt(
                    diffusivity * self.eps_mf**2 * ub / db**3
                )
            elif corr == "Hernandez-Jimenez":
                kbe = 9.0 * self.u0 / (4.0 * db)
            elif corr == "K&L":
                kbe = 1.0 / (
                    1.0 / np.maximum(kbc_kl, 1e-12)
                    + 1.0 / np.maximum(kce_kl, 1e-12)
                )
            else:
                raise ValueError(
                    "Unknown mass-transfer correlation. Choose Medrano, Grace, "
                    "Xie, Chiba, Hernandez-Jimenez or K&L."
                )
            kbc, kce = kbc_kl, kce_kl

        kov = 1.0 / (
            1.0 / np.maximum(kbc, 1e-12)
            + 1.0 / np.maximum(kce, 1e-12)
        )
        return kbc, kce, kbe, kov

    def calc_mass_tranf_coeffs_constant(self):
        """Calculate column-uniform transfer coefficients (component arrays)."""
        print("Calculating constant mass-transfer coefficients.")
        ncomp = self.Darray.size
        self.Kbc = np.zeros(ncomp)
        self.Kce = np.zeros(ncomp)
        self.Kbe = np.zeros(ncomp)
        self.Kov = np.zeros(ncomp)
        self.Kwe = np.zeros(ncomp)

        for i, diffusivity in enumerate(self.Darray):
            values = self._mass_transfer_at_position(
                self.d_b_avg, self.u_br, self.u_b_avg, diffusivity, self.fw
            )
            self.Kbc[i], self.Kce[i], self.Kbe[i], self.Kov[i] = values

        if self.u0 / self.u_mf <= 3.0:
            kwe = 0.075 * (self.u0 - self.u_mf) / (
                self.d_b_avg * self.u_mf
            )
        else:
            kwe = 0.15 / self.d_b_avg
        self.Kwe[:] = kwe

        self.kgas = np.zeros((4, ncomp))
        self.kgas[0] = self.Kbc
        self.kgas[1] = self.Kce
        self.kgas[2] = self.Kbe
        self.kgas[3] = self.Kov
        self.k_gas = self.kgas
        self.k_solid = self.Kwe

    def calc_mass_tranf_coeffs_varying(self):
        """
        Calculate component-specific K values at each axial position.

        Shapes:
            Kbc/Kce/Kbe/Kov: (nz, n_components)
            kgas:            (4, nz, nr, n_components)
        """
        print("Calculating axially varying mass-transfer coefficients.")
        ncomp = self.Darray.size
        shape = (self.nz, ncomp)
        self.Kbc = np.zeros(shape)
        self.Kce = np.zeros(shape)
        self.Kbe = np.zeros(shape)
        self.Kov = np.zeros(shape)
        self.Kwe = np.zeros(shape)

        for i, diffusivity in enumerate(self.Darray):
            kbc, kce, kbe, kov = self._mass_transfer_at_position(
                self.d_b, self.u_br, self.u_b, diffusivity, self.fw
            )
            self.Kbc[:, i] = kbc
            self.Kce[:, i] = kce
            self.Kbe[:, i] = kbe
            self.Kov[:, i] = kov

            if self.u0 / self.u_mf <= 3.0:
                self.Kwe[:, i] = (
                    0.075 * (self.u0 - self.u_mf)
                    / np.maximum(self.d_b * self.u_mf, 1e-12)
                )
            else:
                self.Kwe[:, i] = 0.15 / np.maximum(self.d_b, 1e-12)

        self.kgas = np.zeros((4, self.nz, self.nr, ncomp))
        self.kgas[0, :, 0, :] = self.Kbc
        self.kgas[1, :, 0, :] = self.Kce
        self.kgas[2, :, 0, :] = self.Kbe
        self.kgas[3, :, 0, :] = self.Kov
        self.k_gas = self.kgas
        self.k_solid = self.Kwe

    # Compatibility spelling from the original implementation.
    def calc_mass_transfer_coeffs_constant(self):
        return self.calc_mass_tranf_coeffs_constant()

    def calc_mass_transfer_coeffs_varying(self):
        return self.calc_mass_tranf_coeffs_varying()
