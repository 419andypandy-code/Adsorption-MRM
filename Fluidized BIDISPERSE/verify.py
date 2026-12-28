"""Regression checks for state indexes, conservation, time labels and saved results."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from packed_bed import ColumnModel
from Packed_Bed_config import PackedBedFactory
from input_parameters import init_params_PB
from plot import PlotClass

class RegressionTests(unittest.TestCase):
    def model(self,nr=2,varying=False):
        config=PackedBedFactory(dict(co_adsorption=False,isotherm_CO2='Toth',Toth_data='Shi',kinetic_CO2='LDF_rate',isotherm_H2O='GAB',kinetic_H2O='LDF_rate'))
        ts=[config.get_isotherm_model(x) for x in ('CO2','H2O')]
        ks=[config.get_kinetic_model(x,t) for x,t in zip(('CO2','H2O'),ts)]
        def parameters(m):
            init_params_PB(m)
            m.Nz=4; m.Nr=nr; m.dt=.1; m.t_end=.25
            m.const_phase_frac=not varying
        return ColumnModel(init_params=parameters,thermo=ts,kin=ks)

    def test_outlet_axes_and_species(self):
        m=self.model()
        # Sentinel upstream values expose the wrong axial outlet and wrong species.
        c=np.full(m.shape_c,999.)
        c[-1,:,:9]=np.arange(1,10)
        m.phase_fractions[:]=[.2,.3,.5]
        expected=[2.3,5.3,8.3]
        np.testing.assert_allclose(m.outlet_concentration(c),expected)
        c[-1,1,:9]*=2
        np.testing.assert_allclose(m.outlet_concentration(c),np.array(expected)*1.5)

    def test_exchange_conservation_and_current_iterate(self):
        m=self.model()
        c=m.c.copy()
        c[...,:9]=np.tile([.2,.3,.4],3)
        for k in (m.kin_CO2,m.kin_H2O): k.k_LDF=0
        r=m.set_ads_kin(c)[...,:9].reshape(m.Nz,m.Nr,3,3)
        np.testing.assert_allclose((r*m.gas_fractions[...,None,:]).sum(axis=-1),0,atol=1e-12)
        self.assertGreater(np.max(abs(r)),0)

    def test_single_radial_cell_and_short_final_step(self):
        m=self.model(nr=1)
        m.solve_transient()
        np.testing.assert_allclose(m.times,[0,.1,.2,.25])
        np.testing.assert_array_equal(m.c_history[0],m.c_initial[None,None,:]+np.zeros(m.shape_c))
        self.assertTrue(np.isfinite(m.c_history).all())
        np.testing.assert_allclose(m.c_history[...,11],298,atol=1e-10)
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        m.set_plotter(PlotClass(dict(time_unit='min',output_dir=temp.name)))
        fig=m.plot_breakthrough()
        np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(),m.times/60)

    def test_varying_phase_shapes(self):
        m=self.model(varying=True)
        m.solve_transient()
        self.assertEqual(m.phase_fractions.shape,(4,1,3))
        np.testing.assert_allclose(m.phase_fractions.sum(axis=-1),1)
        self.assertTrue(np.isfinite(m.c_out).all())

class MainDisplayTests(unittest.TestCase):
    def test_default_main_creates_all_plots_before_blocking_show(self):
        from unittest.mock import patch
        import sys
        import matplotlib.pyplot as plt
        import plot
        import main
        plt.close('all')
        with tempfile.TemporaryDirectory() as temp:
            original=plot.PlotClass
            def redirected(config):
                config=dict(config,output_dir=temp)
                return original(config)
            with patch.object(sys,'argv',['main.py','--nz','4','--nr','1','--t-end','0.2']), patch.object(plot,'PlotClass',side_effect=redirected), patch.object(plt,'show') as show:
                model=main.main()
                show.assert_called_once_with(block=True)
                self.assertEqual(len(plt.get_fignums()),9)
                for name in ['breakthrough.png','column_CO2_profiles.png','column_H2O_profiles.png','column_N2_profiles.png','column_gas_axial_history.png','column_loading_axial_history.png','column_gas_phase_maps.png','column_loading_temperature_maps.png','column_phase_fractions.png']:
                    self.assertGreater((Path(temp)/name).stat().st_size,1000)
                import pandas as pd
                data=pd.read_csv(Path(temp)/'breakthrough.csv')
                expected=(model.c_history[:,-1,:,:9].reshape(len(model.times),model.Nr,3,3)*model.phase_fractions[-1]).sum(axis=-1).mean(axis=1)
                np.testing.assert_allclose(data[['CO2_out_mol_m3','H2O_out_mol_m3','N2_out_mol_m3']],expected,atol=1e-12)
                fig=next(plt.figure(n) for n in plt.get_fignums() if plt.figure(n).get_label()=='Phase-weighted outlet breakthrough')
                np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(),model.times)
        plt.close('all')

if __name__=='__main__': unittest.main()
