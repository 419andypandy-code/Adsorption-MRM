import numpy as np
from isotherm_models import TothIsotherm, SBIsotherm, GABIsotherm
from kinetic_models import TothRate, LDFRate
from packed_bed import ColumnModel
from input_parameters import init_params_PB

class PackedBedFactory:
    def __init__(self, config):
        self.config = config
        if config.get("co_adsorption",False):
            raise NotImplementedError("Coupled co-adsorption kinetics are not implemented; use co_adsorption=False.")

    def get_isotherm_model(self, gas_type):
        # CO2
        if gas_type == 'CO2':
            if self.config['isotherm_CO2'] == 'SB':
                if not self.config['co_adsorption']:
                    raise ValueError("SB isotherm is only valid when co-adsorption is True.")
                return SBIsotherm(data=self.config['Toth_data'])
            elif self.config['isotherm_CO2'] == 'Toth':
                return TothIsotherm(data=self.config['Toth_data'])
            else:
                raise ValueError("Invalid isotherm for CO2. Choose 'SB' or 'Toth'.")
        # H2O
        elif gas_type == 'H2O':
            if self.config['isotherm_H2O'] == 'GAB':
                return GABIsotherm()
            else:
                raise ValueError("Invalid isotherm for H2O. Only 'GAB' is available.")
        raise ValueError(f"Unknown isotherm model for {gas_type}")
    
    def get_kinetic_model(self, gas_type, thermo_model):
        # CO2
        if gas_type == 'CO2':
            if isinstance(thermo_model, TothIsotherm):
                if self.config['kinetic_CO2'] == 'LDF_rate':
                    return LDFRate(thermo=thermo_model)
                elif self.config['kinetic_CO2'] == 'TothRate':
                    return TothRate(thermo=thermo_model)
                else:
                    raise ValueError("Invalid CO2 kinetics for Toth isotherm. Choose 'Toth_rate' or 'LDF_rate'.")
            elif isinstance(thermo_model, SBIsotherm):
                raise ValueError("Not Ready Yet, talk to Mattia")
            else:
                raise ValueError("Invalid CO2 isotherm. Choose 'Toth' or 'SB'.")
            
        # H2O
        elif gas_type == 'H2O':
            if isinstance(thermo_model, GABIsotherm):
                return LDFRate(thermo=thermo_model)
            else:
                raise ValueError("Invalid H2O kinetics. Only GAB_isotherm with LDF_rate is allowed.")
        raise ValueError(f"Unknown kinetic model for {gas_type}")

    def get_packed_bed_model(self, kinetics, thermos):
        return ColumnModel(init_params=init_params_PB, thermo=thermos, kin=kinetics)

