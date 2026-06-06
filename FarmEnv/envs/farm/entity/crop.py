import numpy as np

CROP_STAGES = ["sow", "sprout", "grow", "blossom", "ripe", "harvested"]

class Crop():
    """
    Time-Driven + Resource-Driven
    """
    def __init__(self, config_dict):
        self.STAGE = CROP_STAGES
        self.config = config_dict["stages"]
        self.critical_stages = config_dict.get("critical_stages", {})

        #Cardinal Temperatures
        self.T_BASE = config_dict["T_BASE"]
        self.T_OPT_L = config_dict["T_OPT_L"]
        self.T_OPT_H = config_dict["T_OPT_H"]
        self.T_MAX = config_dict["T_MAX"]

        self.max_possible_yield = self._calculate_max_yield()
        
        self.current_stage_idx = 0
        self.day_in_stage = 0
        #self.drought_days = 0
        self.accumulated_growth = 1.0 # initial seed energy
        self.is_dead = False
        self.yield_potential = 1.0


    def reset(self):
        self.current_stage_idx = 0
        self.day_in_stage = 0
        #self.drought_days = 0
        self.accumulated_growth = 1.0
        self.is_dead = False
        self.yield_potential = 1.0

        return self.get_observation()

    def step(self,temperature, soil_info):
        """
        Args:
            temperature(np.float32): current temp from weather
            soil_info(dict): including soil condition and actual supplied water.
        """
        actual_w = soil_info.get("actual_supplied_water", 0.0)

        if self.is_dead or self.get_current_stage() == "harvested":
            final_reason = "harvested" if self.get_current_stage() == "harvested" else "dead"
            return self.get_observation(), 0.0, True, {
                "yield": self.accumulated_growth,
                "reason": final_reason,
                "yield_potential": self.yield_potential,
                "is_critical_stage": 0.0,
                "critical_water_stress": 0.0,
            }

        stage = self.get_current_stage()
        params = self.config[stage] 

        target_w = params["water_demand"]
        #stage_drought_tolerance = params.get("max_drought_days", 5)

        w_satisfaction = 1.0 if target_w == 0 else min(1.0, actual_w / target_w)
        critical = self.critical_stages.get(stage)
        is_critical_stage = critical is not None
        critical_water_stress = 0.0
        if is_critical_stage:
            threshold = float(critical.get("satisfaction_threshold", 0.75))
            decay = float(critical.get("yield_potential_decay", 0.96))
            if w_satisfaction < threshold:
                critical_water_stress = threshold - w_satisfaction
                self.yield_potential *= decay
            

        # if target_w > 0 and w_satisfaction < 0.2:
        #     self.drought_days += 1
        # else:
        #     self.drought_days = 0

        # if self.drought_days >= stage_drought_tolerance:
        #     self.is_dead = True
        #     return self.get_observation(), 0.0, True, {
        #         "reason": "drought",
        #         "yield": self.accumulated_growth
        #     }

        temp_stress = self._calculate_temperature_stress(temperature)

        gross_production = params["potential_production"] * w_satisfaction * temp_stress * self.yield_potential
        maintenance_cost = params["maintenance_cost"] * max(0.1, temp_stress)

        daily_change = gross_production - maintenance_cost
        self.accumulated_growth += daily_change

        if self.accumulated_growth <= 0:
            self.accumulated_growth = 0
            self.is_dead = True
            return self.get_observation(), 0.0, True, {
                "reason": "starvation",
                "yield": 0.0,
                "yield_potential": self.yield_potential,
                "is_critical_stage": float(is_critical_stage),
                "critical_water_stress": critical_water_stress,
            }

        self.day_in_stage += 1
        done = False
        info = {
            "stage": stage,
            "growth": daily_change,
            "stress": w_satisfaction,
            "temp_eff": temp_stress,
            "yield": self.accumulated_growth,
            "yield_potential": self.yield_potential,
            "is_critical_stage": float(is_critical_stage),
            "critical_water_stress": critical_water_stress,
        }

        if self.day_in_stage >= params["duration"]:
            self.day_in_stage = 0

            if self.current_stage_idx < len(self.STAGE) - 1:
                self.current_stage_idx += 1
                
            if self.get_current_stage() == "harvested":
                done = True
                info["reason"] = "harvested"

        return self.get_observation(), daily_change, done, info

    def get_resource_demand(self):
        if self.is_dead or self.get_current_stage() == "harvested":
            return 0.0
    
        stage = self.get_current_stage()
        params = self.config[stage]

        return params["water_demand"]     
        
    def _calculate_temperature_stress(self, temp):
        if temp < self.T_BASE or temp > self.T_MAX:
            return 0.0
        elif self.T_OPT_L <= temp <= self.T_OPT_H:
            return 1.0
        elif temp < self.T_OPT_L:
            return (temp - self.T_BASE) / (self.T_OPT_L - self.T_BASE)
        else:
            return (self.T_MAX - temp) / (self.T_MAX - self.T_OPT_H)

    def _calculate_max_yield(self):
        total_yield = 1.0
        for stage in self.STAGE:
            if stage in self.config:
                params = self.config[stage]
                daily_net = params["potential_production"] - params["maintenance_cost"]
                total_yield += params["duration"] * daily_net
        
        return total_yield

    def get_current_stage(self):
        
        return self.STAGE[min(self.current_stage_idx, len(self.STAGE)-1)]

    def _make_obs_array(self):
        """
        build observation array
        Return:
            [stage_norm, yield_norm]
        """
        total_stages = len(self.STAGE) - 1
        curr = min(self.current_stage_idx, total_stages)
        stage_norm = curr / max(1, total_stages)

        yield_norm = min(1.0, self.accumulated_growth / (self.max_possible_yield + 1e-6))
        return np.array([stage_norm, yield_norm], dtype=np.float32)

    def get_observation(self):
        """
        Return the normalized crop observation
        """
        return self._make_obs_array()

    """ def _get_default_config(self):
        
        return{
            "sow": {
                "duration": 5, 
                "water_demand": 1.0, "n_demand": 0.0, 
                "potential_production": 0.1, "maintenance_cost": 0.01
            },
            "sprout": {
                "duration": 15, 
                "water_demand": 2.0, "n_demand": 0.5, 
                "potential_production": 0.4, "maintenance_cost": 0.05
            },
            "grow": {
                "duration": 40, 
                "water_demand": 5.0, "n_demand": 2.5, 
                "potential_production": 1.5, "maintenance_cost": 0.2
            },
            "blossom":{
                "duration": 30, 
                "water_demand": 6.0, "n_demand": 1.5, 
                "potential_production": 1.2, "maintenance_cost": 0.3
            },
            "ripe": {
                "duration": 40, 
                "water_demand": 2.5, "n_demand": 0.0, 
                "potential_production": 0.5, "maintenance_cost": 0.15
            },
            "harvested": {
                "duration": 0, 
                "water_demand": 0.0, "n_demand": 0.0, 
                "potential_production": 0.0, "maintenance_cost": 0.0
            }
        } """





