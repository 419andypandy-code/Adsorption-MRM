"""Transient axisymmetric reactor with two concentration animations."""
import argparse

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
import pymrm as mrm


class Reactor:
    labels = ("A", "B", "C", "D", "E")

    def __init__(self, Dax=1.0, Drad=2.0):
        self.k1 = self.k2 = self.k3 = 1.0
        self.L_b, self.R_b = 1.0, 0.25
        self.Nz, self.Nr, self.Nc = 100, 30, len(self.labels)
        self.shape = (self.Nz, self.Nr, self.Nc)
        self.dt = 0.1

        self.z_f = np.linspace(0, self.L_b, self.Nz + 1)
        self.z_c = 0.5 * (self.z_f[:-1] + self.z_f[1:])
        self.r_f = np.linspace(0, self.R_b, self.Nr + 1)
        self.r_c = 0.5 * (self.r_f[:-1] + self.r_f[1:])

        self.cA_in, self.cB_in = 10.0, 5.0
        inlet = np.array([self.cA_in, self.cB_in, 0, 0, 0]).reshape(1, 1, -1)
        no_flux = {"a": 1.0, "b": 0.0, "d": 0.0}
        bc_ax = ({"a": Dax, "b": 1.0, "d": inlet}, no_flux)
        bc_rad = (no_flux, no_flux)

        self.accum_mat = mrm.construct_coefficient_matrix(1 / self.dt, shape=self.shape)
        grad_z, grad_z_bc = mrm.construct_grad(
            self.shape, self.z_f, self.z_c, bc=bc_ax, axis=0
        )
        grad_r, grad_r_bc = mrm.construct_grad(
            self.shape, self.r_f, self.r_c, bc=bc_rad, axis=1
        )
        div_z = mrm.construct_div(self.shape, self.z_f, nu=0, axis=0)
        div_r = mrm.construct_div(self.shape, self.r_f, nu=1, axis=1)
        D_z = mrm.construct_coefficient_matrix(Dax, shape=self.shape, axis=0)
        D_r = mrm.construct_coefficient_matrix(Drad, shape=self.shape, axis=1)

        self.jac_diff = div_z @ (-D_z @ grad_z) + div_r @ (-D_r @ grad_r)
        self.jac_diff_bc = (
            div_z @ (-D_z @ grad_z_bc) + div_r @ (-D_r @ grad_r_bc)
        ).toarray()
        self.numjac = mrm.NumJac(self.shape)

    def reaction(self, c):
        r1 = self.k1 * c[..., 0] * c[..., 1]
        r2 = self.k2 * c[..., 2]
        r3 = self.k3 * c[..., 0] ** 2
        f = np.empty_like(c)
        f[..., 0] = -r1 - 2 * r3
        f[..., 1] = -r1
        f[..., 2] = r1 - r2
        f[..., 3] = r3
        f[..., 4] = 2 * r2  # Assume the second reaction is C -> E.
        return f

    def residual(self, c, c_old):
        c_vec = c.reshape(-1, 1)
        c_old_vec = c_old.reshape(-1, 1)
        g_react, jac_react = self.numjac(self.reaction, c.reshape(self.shape))
        g = (
            self.accum_mat @ (c_vec - c_old_vec)
            + self.jac_diff @ c_vec
            + self.jac_diff_bc
            - g_react.reshape(-1, 1)
        )
        jac = self.accum_mat + self.jac_diff - jac_react
        return g, jac

    def solve(self, time):
        if not np.isfinite(time) or time <= 0:
            raise ValueError("time must be finite and positive")
        steps = round(time / self.dt)
        if steps < 1 or not np.isclose(steps * self.dt, time, rtol=0, atol=1e-12):
            raise ValueError("time must be a positive multiple of dt = 0.1 s")
        times = self.dt * np.arange(steps + 1)
        history = np.empty((steps + 1, *self.shape))
        c_old = np.zeros(self.shape)
        history[0] = c_old
        for step in range(1, steps + 1):
            result = mrm.newton(
                lambda c: self.residual(c, c_old), c_old, tol=1e-6, maxfev=10
            )
            if not result.success or not np.all(np.isfinite(result.x)):
                raise RuntimeError(f"Newton solve failed at t = {times[step]:g} s")
            c_old = result.x.reshape(self.shape)
            history[step] = c_old
        return times, history

    def animate(self, times, history, interval=100):
        # Zero radial derivative at either face gives an even quadratic in
        # distance from that face. The first two centers are h/2 and 3h/2 away.
        center = (9 * history[:, :, 0, :] - history[:, :, 1, :]) / 8
        wall = (9 * history[:, :, -1, :] - history[:, :, -2, :]) / 8

        fig_maps, axes = plt.subplots(
            1, self.Nc, figsize=(14, 3.2), sharey=True, layout="constrained"
        )
        meshes = []
        for species, (ax, label) in enumerate(zip(axes, self.labels)):
            concentrations = history[..., species]
            # Freeze each species' scale across frames.
            lo = min(0.0, float(concentrations.min()))
            hi = max(float(concentrations.max()), lo + 1e-12)
            mesh = ax.pcolormesh(
                self.z_f, self.r_f, concentrations[0].T,
                shading="flat", cmap="viridis", vmin=lo, vmax=hi,
            )
            meshes.append(mesh)
            ax.set(title=label, xlabel="z [m]", aspect="equal")
            fig_maps.colorbar(mesh, ax=ax, orientation="horizontal", label="mol/m³")
        axes[0].set_ylabel("r [m]")
        map_title = fig_maps.suptitle("Concentration fields")

        def update_maps(frame):
            map_title.set_text(f"Concentration fields   t = {times[frame]:.2f} s")
            for species, mesh in enumerate(meshes):
                mesh.set_array(history[frame, :, :, species].T.ravel())

        fig_profiles, axes = plt.subplots(
            1, 2, figsize=(11, 4), sharey=True, layout="constrained"
        )
        profile_lo = min(0.0, float(center.min()), float(wall.min()))
        profile_hi = max(float(center.max()), float(wall.max()), profile_lo + 1e-12)
        lines = []
        for ax, profiles, title in zip(axes, (center, wall), ("r = 0", "r = R")):
            lines.append([
                ax.plot(self.z_c, profiles[0, :, i], label=label)[0]
                for i, label in enumerate(self.labels)
            ])
            ax.set(title=title, xlabel="z [m]", xlim=(0, self.L_b),
                   ylim=(profile_lo, profile_hi * 1.05))
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Concentration [mol/m³]")
        axes[1].legend(ncol=2)
        profile_title = fig_profiles.suptitle("Axial concentration profiles")

        def update_profiles(frame):
            profile_title.set_text(f"Axial concentration profiles   t = {times[frame]:.2f} s")
            for panel_lines, profiles in zip(lines, (center, wall)):
                for i, line in enumerate(panel_lines):
                    line.set_ydata(profiles[frame, :, i])

        return (
            FuncAnimation(fig_maps, update_maps, frames=len(times), interval=interval),
            FuncAnimation(fig_profiles, update_profiles, frames=len(times), interval=interval),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, default=5.0, help="End time in seconds")
    parser.add_argument("--dax", type=float, default=1.0, help="Axial diffusivity")
    parser.add_argument("--drad", type=float, default=1.0, help="Radial diffusivity")
    parser.add_argument("--save", action="store_true", help="Save both animations as GIFs")
    args = parser.parse_args()

    reactor = Reactor(Dax=args.dax, Drad=args.drad)
    times, history = reactor.solve(args.time)
    fields, profiles = reactor.animate(times, history)
    if args.save:
        fields.save("reactor_fields.gif", writer="pillow", fps=10)
        profiles.save("reactor_profiles.gif", writer="pillow", fps=10)
    else:
        plt.show()


if __name__ == "__main__":
    main()
