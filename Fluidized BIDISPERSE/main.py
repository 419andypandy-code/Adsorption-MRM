"""Run the column and, optionally, the independent spherical particle model."""
import argparse
from pathlib import Path
from Packed_Bed_config import PackedBedFactory
import matplotlib.pyplot as plt
from animate import export_animation

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Garamond', 'Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 12

def main():
    import sys
    if hasattr(sys.stdout,"reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    parser=argparse.ArgumentParser(description=__doc__)
    display=parser.add_mutually_exclusive_group()
    display.add_argument('--show',dest='show',action='store_true',help='Display all plots (default)')
    display.add_argument('--no-show',dest='show',action='store_false',help='Save all plots without opening windows')
    parser.set_defaults(show=True)
    parser.add_argument('--particle',action='store_true',help='Also run the independent Fick particle example')
    parser.add_argument('--t-end',type=float)
    parser.add_argument('--dt',type=float)
    parser.add_argument('--nz',type=int)
    parser.add_argument('--nr',type=int)
    parser.add_argument('--varying-phases',action='store_true')
    args=parser.parse_args()
    if not args.show:
        import matplotlib
        matplotlib.use('Agg')
    from plot import PlotClass
    config=PackedBedFactory(dict(co_adsorption=False,isotherm_CO2='Toth',Toth_data='Shi',kinetic_CO2='TothRate',isotherm_H2O='GAB',kinetic_H2O='LDF_rate'))
    from input_parameters import init_params_PB
    def parameters(m):
        init_params_PB(m)
        for name in ('t_end','dt','nz','nr'):
            value=getattr(args,name)
            if value is not None: setattr(m,{'nz':'Nz','nr':'Nr'}.get(name,name),value)
        if min(m.dt,m.t_end,m.Nz,m.Nr)<=0: raise ValueError('Grid sizes and times must be positive')
        m.const_phase_frac=not args.varying_phases
    thermos=[config.get_isotherm_model(x) for x in ('CO2','H2O')]
    kinetics=[config.get_kinetic_model(x,t) for x,t in zip(('CO2','H2O'),thermos)]
    from packed_bed import ColumnModel
    model=ColumnModel(init_params=parameters,thermo=thermos,kin=kinetics)
    plotter=PlotClass(dict(update_plot_toggle=False,normalized_concentrations=False,time_unit='s',show=False))
    model.set_plotter(plotter)
    model.solve_transient()
    model.plot_breakthrough()
    plotter.plot_all_column()
    export_animation(plotter.output_dir / 'column_transient.html',
                     model.times, model.c_history, model.z_f, model.r_f)
    if args.particle:
        from Fick_adsorption import ParticleModelFick
        from isotherm_models import TothIsotherm,GABIsotherm
        from kinetic_models import TothRate,LDFRate
        import pandas as pd
        ts=[TothIsotherm('Young'),GABIsotherm()]
        ks=[TothRate(ts[0]),LDFRate(ts[1])]
        particle=ParticleModelFick(init_params=init_params_PB,thermo=ts,kinetics=ks,co_adsorption=False)
        final,means,rates=particle.solve_transient()
        uptake=particle.plot_uptake(means,plot=False)
        out=Path(__file__).parent/'results'
        pd.DataFrame(dict(time_s=particle.times,p_CO2_Pa=means[0],p_H2O_Pa=means[1],q_CO2_mol_kg=means[2],q_H2O_mol_kg=means[3],total_CO2_mol_kg=uptake[0],total_H2O_mol_kg=uptake[1],outward_CO2_rate_mol_kg_s=rates[0],outward_H2O_rate_mol_kg_s=rates[1])).to_csv(out/'adsorption_results.csv',index=False)
        particle.plot_radial_concentration(out,show=False)
    if args.show:
        import matplotlib.pyplot as plt
        plt.show(block=True)
    return model

if __name__=='__main__': main()
