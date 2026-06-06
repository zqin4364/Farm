import numpy as np

class Soil:
    """
    Simplified Soil Model(Bucket Model)
    Simulates water retention, evaporation and fert dynamics.
    """
    def __init__(self, config_dict, seed_manager=None):

        if seed_manager is None:
            raise ValueError("Soil must input SeedManager.")
        self.rng = seed_manager.get_rng()

        self.field_capacity = config_dict["field_capacity"]
        self.wilting_point = config_dict["wilting_point"]
        self.base_evp_rate = config_dict["base_evp_rate"]
        self.deep_percolation_start_ratio = config_dict.get("deep_percolation_start_ratio", 0.65)
        self.deep_percolation_rate = config_dict.get("deep_percolation_rate", 0.08)

        self.init_w_low = config_dict["init_water_low"]
        self.init_w_high = config_dict["init_water_high"]

        self.water_level = 0.0

    def reset(self):
        """
        Initialize soil with random safe level suitable for planting.
        """
        self.water_level = self.rng.uniform(self.init_w_low, self.init_w_high)
        return self._get_observation()

    def step(self, weather_data, action_irrig, crop_demand_w):
        """
        Update soil state based on Weather, Agent action and Crop Consumption.

        Args:
            weather_data(dict): From Weather update().
            action_irrig(np.float32): Amount of irrigation(mm).

            crop_demand_w(np.float32): Water consumed by crop in current.
        """
        rain = weather_data["rainfall"]
        temp = weather_data["temperature"]

        self.water_level += (rain + action_irrig)

        #Runoff
        runoff = 0.0

        if self.water_level > self.field_capacity:
            runoff = self.water_level - self.field_capacity
            self.water_level = self.field_capacity #clip maximal water capacity
        
        #evaporation
        evap = min(self.water_level, max(0.0, self.base_evp_rate + 0.1 * (temp - 15.0)))
        self.water_level -= evap

        # Deep percolation drains excess water below the root zone.
        storage_range = max(1e-6, self.field_capacity - self.wilting_point)
        percolation_threshold = self.wilting_point + self.deep_percolation_start_ratio * storage_range
        excess_water = max(0.0, self.water_level - percolation_threshold)
        deep_percolation = min(self.water_level, excess_water * self.deep_percolation_rate)
        self.water_level -= deep_percolation

        #Crop Supply Calculation
        available_water_for_crop = max(0.0, self.water_level - self.wilting_point)     
        actual_supplied_water = min(crop_demand_w, available_water_for_crop)
        self.water_level = max(0.0, self.water_level - actual_supplied_water)

        return {
            #Soil States
            "soil_water_level": np.float32(self.water_level),
            #Losses 
            "runoff": np.float32(runoff),
            "deep_percolation": np.float32(deep_percolation),
            "percolation_threshold": np.float32(percolation_threshold),
            #Transactions
            "actual_supplied_water": np.float32(actual_supplied_water),
            #Observation
            "observation": self._get_observation()
        }

    def _get_observation(self):
        """
        Return normalized obs for RL Agent.
        """
        return np.array([
            self.water_level / self.field_capacity
        ], dtype=np.float32)
