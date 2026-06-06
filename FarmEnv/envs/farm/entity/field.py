import numpy as np
from .crop import Crop
from .soil import Soil

class Field:
    def __init__(self, id, crop_config, soil_config, seed_manager):
        self.id = id

        self.crop_name = crop_config.get("name", f"crop_{id}")
        self.crop = Crop(config_dict=crop_config)
        self.soil = Soil(config_dict=soil_config, seed_manager=seed_manager)
        
        self.has_harvested = False
        self.has_died = False

        #economic parameters
        self.LABOR_COST_IRRIGATION = 0.01
        self.PRICE_WATER = 0.05


    def reset(self):
        """
        Reset both soil and crop to initial states.
        Returns combined observation.
        """
        self.soil.reset()
        self.crop.reset()

        self.has_harvested = False
        self.has_died = False

        return self._get_observation()
    
    def step(self, weather_data, action):
        """
        Execute one simulation step for field.
        Args:
            weather_data(dict): Global weather info (is_wet, rainfall, temperature, observation_val).
            action(np.array): The actual water received from Coordinator.
        """
        if self.has_died or self.has_harvested:
            info = {"field_term": True,
                    "done_reason": "harvested" if self.has_harvested else "dead",
                    "yield_accumulated": self.crop.accumulated_growth if self.has_harvested else 0.0}
            return self._get_observation(), 0.0, True, info
            
        allocated_water = float(action)

        step_cost = 0.0

        if allocated_water > 1e-3:
            step_cost += self.LABOR_COST_IRRIGATION
            step_cost += allocated_water * self.PRICE_WATER
        
        #crop demand
        demand_water = self.crop.get_resource_demand()

        #soil physics
        soil_info = self.soil.step(
            weather_data=weather_data,
            action_irrig=allocated_water,
            crop_demand_w=demand_water
        )

        irrigation_deficit = max(0.0, demand_water - soil_info["actual_supplied_water"])

        temperature = weather_data["temperature"]
        crop_obs, growth, done, crop_info = self.crop.step(
            temperature=temperature,
            soil_info=soil_info
        )
        stage = crop_info.get("stage", self.crop.get_current_stage())
        stage_config = self.crop.config.get(stage, {})

        #reward = growth - step_cost + 1.0
        reward = growth * 1.0

        runoff = max(0.0, soil_info["runoff"]) 
        percolation = max(0.0, soil_info["deep_percolation"])
        waste_penalty = (0.1 * runoff)

        reward -= (step_cost + waste_penalty)
        reward += 0.01


        if done and crop_info.get("reason") != "harvested" and not self.has_died:
            reward -= 5.0
            self.has_died = True
        
        if done and crop_info.get("reason") == "harvested" and not self.has_harvested:
            final_yield = crop_info.get("yield", 0.0)
            reward += 10.0 + (final_yield) * 2.0
            self.has_harvested = True

        info = {
            "field_id": self.id,
            "crop_name": self.crop_name,

            #core indicators
            "allocated_w": allocated_water,
            "cost": step_cost,
            "demand_water": float(demand_water),
            "irrigation_deficit": float(irrigation_deficit),

            #reward breakdown
            "growth_reward": growth * 1.0,
            "waste_penalty": waste_penalty,
            "net_reward": reward,

            #crop state
            "growth_daily": growth,
            "yield_accumulated": crop_info.get("yield", 0.0),
            "resource_stress": crop_info.get("stress", 0.0),
            "temp_eff": crop_info.get("temp_eff", 0.0),
            "stage": stage,
            "stage_potential_production": float(stage_config.get("potential_production", 0.0)),
            "yield_potential": float(crop_info.get("yield_potential", 1.0)),
            "is_critical_stage": float(crop_info.get("is_critical_stage", 0.0)),
            "critical_water_stress": float(crop_info.get("critical_water_stress", 0.0)),
            "done_reason": crop_info.get("reason", "alive"),

            #soil state
            "soil_water_level": soil_info["soil_water_level"],
            "soil_field_capacity": float(self.soil.field_capacity),
            "soil_wilting_point": float(self.soil.wilting_point),
            "percolation_threshold": soil_info["percolation_threshold"],
            "deep_percolation": soil_info["deep_percolation"],
            "runoff": soil_info["runoff"]
        }

        return self._get_observation(), reward, done, info


    def _get_observation(self):
        """
        Combined soil obs and crop obs into a single vector.
        Structure: [soil_water_norm, crop_stage_norm, crop_yield_norm]
        """
        soil_obs = self.soil._get_observation()
        crop_obs = self.crop.get_observation()

        return np.concatenate([soil_obs, crop_obs], dtype=np.float32)
