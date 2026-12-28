# Compatible adsorption simulation scripts

## Run
Use Python 3.12 (tested). From this folder:

```console
python -m pip install -r requirements.txt
python main.py
# Optional particle profiles as well:
python main.py --particle
python verify.py
```

`main.py` runs the column and displays all nine column figures by default. No `--show` flag is required. All figures are created before one blocking `plt.show(block=True)` call, so all windows are available together and remain open until you close them. Use `--no-show` for a run that only saves results. `--particle` also runs and displays the independent spherical Fick particle profiles. Results are saved beside the scripts in `results/`. The standalone particle command is `python Fick_adsorption.py --no-show` and saves to the same results directory.

Optional column arguments: `--t-end 10 --dt 0.1 --nz 100 --nr 10 --varying-phases`. The delivered results use the original duration 0.5 s, dt 0.1 s, Nz 100 and Nr 10, not a run to full saturation. The initial state at t=0 is stored before any integration step. A short final timestep is supported.

## State layout and corrected outlet
The column state is `c[axial, radial, variable]`, shape `(Nz,Nr,12)`:

| Index | Variable |
|---|---|
| 0,1,2 | CO2 in bubble, cloud/wake, emulsion |
| 3,4,5 | H2O in bubble, cloud/wake, emulsion |
| 6,7,8 | N2 in bubble, cloud/wake, emulsion |
| 9,10 | Adsorbed CO2, H2O [mol/kg] |
| 11 | Temperature [K] |

Gas concentrations have units mol/m3 gas. This replaces the inconsistent mixed 7/12-variable layouts of the supplied column. All initialization, feed, velocity, dispersion, reaction and plotting code now uses this layout.

For CO2 the requested expression is implemented as:

```python
f_b, f_w, f_e = self.phase_fractions[-1, 0, :]
CO2_out = np.mean(
    self.c[-1, :, 0] * f_b
    + self.c[-1, :, 1] * f_w
    + self.c[-1, :, 2] * f_e
)
```

Use indexes 3,4,5 for H2O and 6,7,8 for N2. `self.c[-1, :, ...]` is the axial outlet; `self.c[:, -1, ...]` selects the outer radial cell along the whole column. The latter is not the outlet for this array layout. The implementation vectorizes the expression for all three species in `ColumnModel.outlet_concentration`.

This is the requested arithmetic radial mean of a phase-volume-weighted concentration, using the outlet phase fractions. Fractions sum to one. It is not a gas-holdup-normalized or velocity-weighted mixing-cup concentration. Internal interphase source terms use gas holdups and equal/opposite transfer per bed volume. No solid-loading index enters breakthrough. Breakthrough plots use simulation time on x and outlet/reference concentration on y. A zero reference produces NaN rather than division by zero. N2 starts slightly above C/C_feed=1 because the initial dry pure-N2 gas contains more N2 than the humid feed.

## Compatibility and model changes
- The hydrodynamics names now map to the actual `Fluidization` attributes; scalar/component/axial arrays are broadcast explicitly.
- The expanded bed height updates the axial grid before spatial operators are constructed.
- Gas mixture properties use the three physical gas mole fractions, rather than duplicated phase entries.
- Phase/species indexing is consistent; temperature is always index 11. The supplied code accidentally initialized temperature at index 6 and read H2O concentration as temperature.
- Reaction residuals use the current Newton iterate, rather than the stored previous solution. Conservative interphase exchange replaces the inconsistent original signs and component references.
- Selected Toth/LDF kinetics are active, replacing hardcoded zero adsorption rates and an unrelated hardcoded Chimani isotherm. Shared adsorbed loadings exchange with emulsion gas; the solid loading rate is converted to a gas sink using solid density, solid fraction and emulsion gas holdup. This is an explicit closure choice, not a calibrated validation of a fluidized-bed model.
- CO2 LDF selection now works in the factory. Unsupported coupled co-adsorption fails explicitly. The driver uses independent Toth/GAB adsorption (`co_adsorption=False`). The column preserves its Shi data choice and the independent particle example preserves its Young data choice.
- The default column run holds temperature at 298 K. With `adiabatic=True` the existing adsorption-heat source is available, but a fully coupled thermal transport/wall model has not been validated. The radial mass dispersion remains the supplied placeholder 0.001 m2/s. Original hydrodynamic correlations, viscosity approximation and dispersion correlations have not been experimentally validated here.
- The particle is an independent example, not a nested particle solve coupled into each column cell. Its radial coordinate is the particle radius; column radial coordinates refer to the bed radius. The two state arrays deliberately have different physical meanings.
- Particle plots use actual particle cell centers, the correct pore-gas columns 0/1 and adsorbed-loading columns 2/3, and actual saved times. No artificial particle boundary loading is appended.

## Files and validation
All nine supplied Python modules are present. `verify.py` contains five regression tests for outlet axes/components, phase weighting, transfer conservation/current-iterate dependence, single radial cell, actual time coordinates, final short timestep, and axially varying phase arrays. The fifth test invokes the main entry point with display enabled by default, checks that nine complete plot figures exist before the blocking display call, checks saved plot files, and independently reconstructs outlet concentrations from the state history. The display call is mocked in this automated test so it does not wait for manual window closure. Both simulations completed successfully; these are software regression checks, not scientific or experimental validation.

`results/` contains breakthrough CSV/PNG, final column profiles, complete column time histories in compressed NPZ, particle uptake CSV, radial concentration CSV/PNG, run log and verification log. In `column_fields.npz`, `c` is indexed `[time, axial, radial, variable]`. Particle radial CSV contains one row per saved time and particle cell.


## Plot display update
Run `python main.py` to display the complete column figure set:

1. Phase-weighted outlet breakthrough versus time for CO2, H2O and N2.
2. CO2 axial concentration in all three gas phases and CO2 adsorbed loading (first/last radial cells).
3. H2O axial concentration in all three gas phases and H2O adsorbed loading (first/last radial cells).
4. N2 axial concentration in all three gas phases (first/last radial cells).
5. Gas axial profiles over time: every species/phase combination, using the arithmetic radial mean.
6. CO2/H2O adsorbed loading along the column over time.
7. Final 2D bed concentration maps for every species/phase combination.
8. Final 2D adsorbed loading and temperature maps.
9. Bubble, cloud/wake and emulsion volume fractions along the column.

Raw concentrations and loadings are plotted for the column profiles; breakthrough is normalized by feed/initial concentration. PNGs are saved for every figure. `column_axial_profiles.csv` adds final radial-mean profiles and phase fractions. With constant phase fractions, the phase-fraction curves are horizontal as expected. In the isothermal default, the temperature map is uniform. Up to six time snapshots are shown in the history figures; all time steps remain available in `column_fields.npz`.

The outlet formula and model equations in the uploaded project are retained in this display update. CO2 uses state indexes 0/1/2, H2O 3/4/5 and N2 6/7/8, weighted by outlet phase fractions before radial averaging. Array axes are `[axial, radial, variable]`, so the axial outlet is `c[-1, :, ...]`.

### Transient column animation

Open `results/column_transient.html` in a current browser. Choose a profile or
map view, press Play, or scrub through the saved solver states. The time readout
is simulation time. Duration sets the wall-clock time for one complete pass.

`python main.py --no-show` saves the viewer with the static plots. To rebuild
the viewer from existing results without rerunning the solver, use
`python animate.py` or pass a path to another `column_fields.npz` archive.
