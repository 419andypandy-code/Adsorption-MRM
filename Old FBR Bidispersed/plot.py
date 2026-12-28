"""Plots for species-major column state (z, r, variable)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Garamond', 'Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 12

class PlotClass:
    def __init__(self, plot_config=None):
        self.config=plot_config or {}
        self.update_plot_toggle=self.config.get('update_plot_toggle',False)
        self.normalized_concentrations=self.config.get('normalized_concentrations',False)
        self.time_unit=self.config.get('time_unit','s')
        if self.time_unit not in ('s','min','hr'):
            raise ValueError('time_unit must be s, min, or hr')
        self.output_dir=Path(self.config.get('output_dir',Path(__file__).parent/'results'))
        self.output_dir.mkdir(parents=True,exist_ok=True)
        self.figures={}

    def _profiles(self,species,c=None,t=0):
        m=self.column_model
        c=m.c if c is None else c
        key=species
        if key not in self.figures:
            self.figures[key]=plt.subplots(1,3 if species=='N2' else 4,figsize=(16,4),layout='constrained')
        fig,axs=self.figures[key]
        offset={'CO2':0,'H2O':3,'N2':6}[species]
        solid={'CO2':9,'H2O':10}.get(species)
        indices=[offset,offset+1,offset+2]+([solid] if solid is not None else [])
        reference=m.c_initial if m.desorption else m.c_feed.reshape(-1)
        for ax,idx,label in zip(axs,indices,['Bubble','Cloud/wake','Emulsion','Adsorbed']):
            ax.clear()
            values=c[...,idx]
            if self.normalized_concentrations:
                denom=reference[idx]
                values=np.divide(values,denom,out=np.full_like(values,np.nan),where=abs(denom)>1e-25)
            ax.plot(m.z_c,values[:,0],label='First radial cell')
            if m.Nr>1: ax.plot(m.z_c,values[:,-1],'--',label='Last radial cell')
            ax.set(xlabel='Axial position [m]',ylabel='C / C_ref [-]' if self.normalized_concentrations else ('Loading [mol/kg]' if idx>=9 else 'Concentration [mol/mÂ³]'),title=label)
            ax.grid(alpha=.3)
        fig.set_label(f'{species}: concentrations along column by phase')
        fig.suptitle(f'{species} profiles at t = {t:g} s')
        axs[0].legend()
        fig.savefig(self.output_dir/f'column_{species}_profiles.png',dpi=160)
        return fig

    def init_plot_CO2(self): return self._profiles('CO2')
    def init_plot_H2O(self): return self._profiles('H2O')
    init_plot_normalized_CO2=init_plot_CO2
    init_plot_normalized_H2O=init_plot_H2O
    def update_plot_CO2(self,c,t): return self._profiles('CO2',c,t)
    def update_plot_H2O(self,c,t): return self._profiles('H2O',c,t)
    update_plot_normalized_CO2=update_plot_CO2
    update_plot_normalized_H2O=update_plot_H2O

    def plot_breakthrough(self,plot_exp_data=False):
        if plot_exp_data: raise NotImplementedError('No experimental breakthrough dataset was supplied.')
        m=self.column_model
        reference=(m.c_initial if m.desorption else m.c_feed.reshape(-1))[[0,3,6]]
        normalized=np.divide(m.c_out,reference,out=np.full_like(m.c_out,np.nan),where=abs(reference)>1e-25)
        scale={'s':1,'min':60,'hr':3600}[self.time_unit]
        fig,axs=plt.subplots(1,3,figsize=(15,4),layout='constrained')
        data={'time_s':m.times}
        for j,(ax,name) in enumerate(zip(axs,['CO2','H2O','N2'])):
            data[f'{name}_out_mol_m3']=m.c_out[:,j]
            data[f'{name}_out_over_reference']=normalized[:,j]
            ax.plot(m.times/scale,normalized[:,j])
            ax.set(xlabel=f'Time [{self.time_unit}]',ylabel='C_out / C_ref [-]',title=name)
            ax.grid(alpha=.3)
        pd.DataFrame(data).to_csv(self.output_dir/'breakthrough.csv',index=False)
        fig.savefig(self.output_dir/'breakthrough.png',dpi=180)
        np.savez_compressed(self.output_dir/'column_fields.npz',time_s=m.times,c=m.c_history,z_m=m.z_c,r_m=m.r_c,phase_fractions=m.phase_fractions)
        fig.set_label('Phase-weighted outlet breakthrough')
        return fig

    def plot_all_column(self):
        """Build/save every column figure without blocking before the set is complete."""
        m=self.column_model
        phases=['Bubble','Cloud/wake','Emulsion']
        species=['CO2','H2O','N2']
        for name in species:
            self._profiles(name,t=m.times[-1])
        def save(fig,name,title):
            fig.set_label(title)
            fig.suptitle(title)
            fig.savefig(self.output_dir/name,dpi=160)
        snapshots=np.unique(np.linspace(0,len(m.times)-1,min(6,len(m.times)),dtype=int))
        colors=plt.get_cmap('viridis')(np.linspace(0,.9,len(snapshots)))
        mean=m.c_history.mean(axis=2)  # time, axial, variable; requested arithmetic radial mean
        fig,axs=plt.subplots(3,3,figsize=(15,10),layout='constrained')
        for j,name in enumerate(species):
            for k,phase in enumerate(phases):
                ax=axs[j,k]
                for i,color in zip(snapshots,colors):
                    ax.plot(m.z_c,mean[i,:,3*j+k],color=color,label=f'{m.times[i]:g} s')
                ax.set(title=f'{name}: {phase}',xlabel='Axial position [m]',ylabel='Concentration [mol/m³ gas]')
                ax.grid(alpha=.3)
        axs[0,0].legend(title='Time',fontsize=8)
        save(fig,'column_gas_axial_history.png','Gas concentration along column at saved times (radial mean)')
        fig,axs=plt.subplots(1,2,figsize=(12,4),layout='constrained')
        for j,ax in enumerate(axs):
            for i,color in zip(snapshots,colors):
                ax.plot(m.z_c,mean[i,:,9+j],color=color,label=f'{m.times[i]:g} s')
            ax.set(title=species[j],xlabel='Axial position [m]',ylabel='Adsorbed loading [mol/kg solid]')
            ax.grid(alpha=.3)
        axs[0].legend(title='Time')
        save(fig,'column_loading_axial_history.png','Adsorbed loading along column at saved times')
        fig,axs=plt.subplots(3,3,figsize=(15,11),layout='constrained')
        for j,name in enumerate(species):
            for k,phase in enumerate(phases):
                ax=axs[j,k]
                mesh=ax.pcolormesh(m.r_f,m.z_f,m.c[...,3*j+k],shading='flat')
                fig.colorbar(mesh,ax=ax,label='mol/m³ gas')
                ax.set(title=f'{name}: {phase}',xlabel='Bed radius [m]',ylabel='Axial position [m]')
        save(fig,'column_gas_phase_maps.png',f'Concentration in every gas phase at t = {m.times[-1]:g} s')
        fig,axs=plt.subplots(1,3,figsize=(15,5),layout='constrained')
        for ax,idx,title,unit in zip(axs,[9,10,11],['CO2 loading','H2O loading','Temperature'],['mol/kg solid','mol/kg solid','K']):
            mesh=ax.pcolormesh(m.r_f,m.z_f,m.c[...,idx],shading='flat')
            fig.colorbar(mesh,ax=ax,label=unit)
            ax.set(title=title,xlabel='Bed radius [m]',ylabel='Axial position [m]')
        save(fig,'column_loading_temperature_maps.png',f'Loading and temperature at t = {m.times[-1]:g} s')
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
        for k,phase in enumerate(phases):
            ax.plot(m.z_c,m.phase_fractions[:,0,k],label=phase)
        ax.set(xlabel='Axial position [m]',ylabel='Phase volume fraction [-]',ylim=(0,1))
        ax.legend(); ax.grid(alpha=.3)
        save(fig,'column_phase_fractions.png','Phase fractions along column')
        data={'z_m':m.z_c}
        for j,name in enumerate(species):
            for k,phase in enumerate(['bubble','cloud_wake','emulsion']):
                data[f'{name}_{phase}_mol_m3']=mean[-1,:,j*3+k]
        data.update(q_CO2_mol_kg=mean[-1,:,9],q_H2O_mol_kg=mean[-1,:,10],temperature_K=mean[-1,:,11])
        for k,phase in enumerate(['bubble','cloud_wake','emulsion']):
            data[f'fraction_{phase}']=m.phase_fractions[:,0,k]
        pd.DataFrame(data).to_csv(self.output_dir/'column_axial_profiles.csv',index=False)
        return [plt.figure(number) for number in plt.get_fignums()]
