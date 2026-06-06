import numpy as np

class Weather:
    """
    Based on WGEN(Weather Generator Model)
        1.Rain Occurence: once markov chain(Wet/Dry)
        2.Rainfall Amount: Gamma Distribution
    """
    def __init__(self, config_dict, seed_manager=None, max_steps = 365):
        
        if seed_manager is None:
            raise ValueError("Weather must input SeedManager.")
        self.rng = seed_manager.get_rng()

        #WGEN Params
        self.start_day = config_dict["start_day"]
        self.p_ww = config_dict["p_ww"]
        self.p_wd = config_dict["p_wd"]
        self.alpha = config_dict["alpha"]
        self.beta = config_dict["beta"]
        self.wet_temp_offset = config_dict["wet_temp_offset"]
        self.avg_temp = config_dict["avg_temp"]
        self.temp_std = config_dict["temp_std"]
        self.temp_amp = config_dict["temp_amp"]
        self.max_steps = max_steps

        #Init state
        self.step_count = 0
        self.is_wet = False
        self.current_rain = 0.0
        self.current_temp = self.avg_temp - self.temp_amp

        self.current_weather_data = None

    def reset(self):
        """
        Reset weather states.
        """
        self.step_count = self.start_day
        steady_state_prob = self.p_wd / (1.0 + self.p_wd - self.p_ww)
        self.is_wet = self.rng.random() < steady_state_prob
        
        self.current_weather_data = self._generate_conditions()
        return self.current_weather_data

    def update(self):
        self.step_count += 1

        threshold = self.p_ww if self.is_wet else self.p_wd

        if self.rng.random() < threshold:
            self.is_wet = True
        else:
            self.is_wet = False
        
        self.current_weather_data = self._generate_conditions()
        return self.current_weather_data

    def get_current_weather(self):
        if self.current_weather_data is not None:
            return self.current_weather_data
        else:
            self.current_weather_data = self._generate_conditions()
            return self.current_weather_data

    def _generate_conditions(self):
        """
        Generate specific temp and rainfall amounts based on the current states(Wet/Dry).
        """

        cycle = 2 * np.pi * (self.step_count / self.max_steps)
        base_temp = self.avg_temp - self.temp_amp * np.cos(cycle)
        if self.is_wet:
            #gamma distribution
            #gamma params: shape=alpha,  scale=beta
            #f(x) = x^(alpha-1) * exp(-x/beta) / (beta^alpha * Gamma(alpha))
            rain_amount = self.rng.gamma(shape=self.alpha, scale=self.beta)
            rain_amount = max(0.1, rain_amount)

            mu = base_temp - self.wet_temp_offset
            temp = self.rng.normal(mu, self.temp_std)
        else:
            rain_amount = 0.0

            mu = base_temp + self.wet_temp_offset
            temp = self.rng.normal(mu, self.temp_std)

        self.current_rain = rain_amount
        temp = np.clip(temp, -20.0, 50.0)
        self.current_temp = temp

        return {
            "is_wet": int(self.is_wet),
            "rainfall": np.float32(rain_amount),
            "temperature": np.float32(temp) 
        }

    def _get_normalized_rain(self, rain):
        """
        Normalized rain of network for training.
        """
        max_estimated_rain = self.alpha * self.beta * 5

        return np.clip(rain / max_estimated_rain, 0, 1.0)

    def get_observation(self):

        norm_wet = 1.0 if self.is_wet else 0.0
        norm_rain = self._get_normalized_rain(self.current_rain)

        norm_temp = np.clip(((self.current_temp + 20.0) / 70.0), 0.0, 1.0)

        return np.array([norm_wet, norm_rain, norm_temp], dtype=np.float32)


    def get_forecast(self):
        """
        Predict the probability of rain tomorrow
        """
        if self.is_wet:
            prob_wet = self.p_ww
        else:
            prob_wet = self.p_wd
        
        return np.array([1.0 - prob_wet, prob_wet], dtype=np.float32)

    