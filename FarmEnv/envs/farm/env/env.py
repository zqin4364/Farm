import numpy as np

from gymnasium import spaces
from pettingzoo import ParallelEnv

from ..entity.coordinator import Coordinator
from ..entity.weather_generator import Weather
from ..entity.field import Field
from ....envs.region_config import REGION_CONFIGS
from FarmEnv.utils.seedmanager import SeedManager


class Farm(ParallelEnv):
    def __init__(self, region_name="JILIN", num_agents=2, max_steps=365, seed=42, args=None):

        if region_name not in REGION_CONFIGS:
            raise ValueError(f"Unknown region: {region_name}")

        self.region_cfg = REGION_CONFIGS[region_name]
        self.agent_count = num_agents
        self.max_steps = max_steps
        self.args = args

        self.possible_agents = [f"agent_{i}" for i in range(num_agents)]
        self.agents = self.possible_agents[:]

        self.seed_manager =SeedManager(seed)

        self.weather = Weather(
            config_dict=self.region_cfg["weather"],
            seed_manager=self.seed_manager
        )

        self.coord_config = {
            "total_water_pool": self.region_cfg["farm"]["water_pool"],
            "max_daily_water": self.region_cfg["farm"]["max_daily_water"],
            "use_water_budget_schedule": bool(getattr(args, "use_water_budget_schedule", False)),
            "water_budget_schedule": self.region_cfg["farm"].get("water_budget_schedule", []),
        } 

        self.coordinator = Coordinator(self.coord_config)
        self.max_daily_water = self.coord_config["max_daily_water"]
        self.water_budget_schedule = self._resolve_water_budget_schedule()
        self.next_water_budget_idx = 0

        use_agent_soils = bool(getattr(self.args, "use_agent_soil_heterogeneity", False))
        agent_soils = self.region_cfg.get("agent_soils", None) if use_agent_soils else None
        use_agent_crops = bool(getattr(self.args, "use_agent_crop_heterogeneity", False))
        agent_crops = self.region_cfg.get("agent_crops", None) if use_agent_crops else None
        self.fields = []
        for i in range(num_agents):
            soil_config = self.region_cfg["soil"]
            if agent_soils:
                soil_config = agent_soils[i % len(agent_soils)]
            crop_config = self.region_cfg["crop"]
            if agent_crops:
                crop_config = agent_crops[i % len(agent_crops)]
            self.fields.append(
                Field(
                    id=i,
                    crop_config=crop_config,
                    soil_config=soil_config,
                    seed_manager=self.seed_manager
                )
            )

        max_w = self.coord_config["max_daily_water"]
        #Action: Water
        self.action_space = [
            spaces.Box(low=np.array([0.0]), high=np.array([max_w]), shape=(1,), dtype=np.float32) 
            for _ in range(num_agents)
        ]

        # Local Obs(Actor): Weather(3) + Field(3) + agent_id_one_hot(num_agents) +
        # actor_ctx = [last_req_norm, last_alloc_norm, remaining_water_ratio, day_progress]
        local_obs = 3 + 3 + self.agent_count + 4
        self.observation_space =[
            spaces.Box(low=-np.inf, high=np.inf, shape=(local_obs,), dtype=np.float32) 
            for _ in range(num_agents)
        ]
        
        #Global Obs(Critic): Weather(3) + Pools(3) + Field Info(3) * N
        shared_obs_dim = 6 + 3 * self.agent_count
        self.share_observation_space = [
            spaces.Box(low=-np.inf, high=np.inf, shape=(shared_obs_dim,), dtype=np.float32) 
            for _ in range(num_agents)
        ]

        self.current_step = 0
        self.episode_rewards = np.zeros(self.agent_count, dtype=np.float32)

        self.last_requests = np.zeros(self.agent_count, dtype=np.float32)
        self.last_allocations = np.zeros(self.agent_count, dtype=np.float32)
        self.last_remaining_water = float(self.coord_config["total_water_pool"])

    def _resolve_water_budget_schedule(self):
        if not self.coord_config.get("use_water_budget_schedule", False):
            return []

        total_water = float(self.coord_config["total_water_pool"])
        raw_schedule = self.coord_config.get("water_budget_schedule", [])
        if not raw_schedule:
            return [{"day": 0, "amount": total_water}]

        schedule = []
        total_amount = 0.0
        for item in raw_schedule:
            day = int(item["day"])
            if "amount" in item:
                amount = float(item["amount"])
            else:
                amount = total_water * float(item.get("fraction", 0.0))
            if day < 0:
                raise ValueError(f"water_budget_schedule day must be >= 0: {item}")
            if amount < 0.0:
                raise ValueError(f"water_budget_schedule amount must be >= 0: {item}")
            schedule.append({"day": day, "amount": amount})
            total_amount += amount

        if not np.isclose(total_amount, total_water, rtol=1e-6, atol=1e-6):
            raise ValueError(
                f"water_budget_schedule total {total_amount} must equal water_pool {total_water}"
            )
        return sorted(schedule, key=lambda x: x["day"])

    def _apply_water_budget_schedule(self, day, coord_info=None):
        if not self.water_budget_schedule:
            return coord_info or {
                "water_stock": self.coordinator.current_water_stock,
                "remaining_water": self.coordinator.current_water_stock,
                "water_factor": self.coordinator.last_water_factor,
                "water_budget_added": 0.0,
                "released_water_total": self.coordinator.released_water_total,
            }

        added = 0.0
        while self.next_water_budget_idx < len(self.water_budget_schedule):
            item = self.water_budget_schedule[self.next_water_budget_idx]
            if int(item["day"]) != int(day):
                break
            added += self.coordinator.add_water_budget(item["amount"])
            self.next_water_budget_idx += 1

        info = dict(coord_info or {})
        info.update({
            "water_stock": self.coordinator.current_water_stock,
            "remaining_water": self.coordinator.current_water_stock,
            "water_factor": self.coordinator.last_water_factor,
            "water_budget_added": added,
            "released_water_total": self.coordinator.released_water_total,
        })
        return info
    
    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents[:]
        self.current_step = 0
        self.episode_rewards = np.zeros(self.agent_count, dtype=np.float32)

        self.last_requests.fill(0.0)
        self.last_allocations.fill(0.0)
        self.last_remaining_water = float(self.coord_config["total_water_pool"])
        self.next_water_budget_idx = 0

        _ = self.weather.reset()
        w_obs = self.weather.get_observation()
        coord_info = self.coordinator.reset()
        coord_info = self._apply_water_budget_schedule(day=0, coord_info=coord_info)
        self.last_remaining_water = float(coord_info.get("remaining_water", 0.0))

        local_obs_list = []
        field_infos_list = []

        for i in range(self.agent_count):
            field_obs = self.fields[i].reset()
            field_infos_list.append(field_obs)

            obs = self._get_observation(i, w_obs, field_obs)
            local_obs_list.append(obs)
        
        local_obs = np.array(local_obs_list, dtype=np.float32)

        pools_feat = self._get_pools_obs(coord_info)
        all_fields_data = np.concatenate(field_infos_list)
        global_state = np.concatenate([w_obs, pools_feat, all_fields_data]).astype(np.float32)

        share_obs = np.tile(global_state, (self.agent_count, 1))
        available_actions = None

        return local_obs, share_obs, available_actions

    def step(self, actions):

        weather_data = self.weather.get_current_weather()
        w_obs = self.weather.get_observation()
        pre_alloc_coord_info = self._apply_water_budget_schedule(day=self.current_step)

        requested_water = np.zeros(self.agent_count, dtype=np.float32)
        allocated_water = np.zeros(self.agent_count, dtype=np.float32)

        actions_dict = {}
        for i in range(self.agent_count):
            if self.fields[i].has_died or self.fields[i].has_harvested:
                req = 0.0
            else:
                raw_req = float(np.asarray(actions[i]).reshape(-1)[0])
                req = np.clip(raw_req, 0.0, self.max_daily_water)

            requested_water[i] = req
            actions_dict[f"agent_{i}"] = np.array([req], dtype=np.float32)
        allocated_resource, coord_info = self.coordinator.allocate(actions_dict)
        coord_info["water_budget_added"] = pre_alloc_coord_info.get("water_budget_added", 0.0)
        coord_info["released_water_total"] = pre_alloc_coord_info.get(
            "released_water_total",
            self.coordinator.released_water_total,
        )

        field_data_list = []
        rewards_list = []
        dones_list = []
        infos_list = []

        env_truncation = (self.current_step + 1) >= self.max_steps

        for i in range(self.agent_count):
            agent_id = f"agent_{i}"
            allocation = allocated_resource[agent_id]
            allocated_water[i] = allocation
            
            field_obs, field_reward, field_term, field_info = self.fields[i].step(
                weather_data=weather_data,
                action=allocation
            )
            self.episode_rewards[i] += field_reward
            field_data_list.append(field_obs)
            rewards_list.append([field_reward])
            
            done = env_truncation 
            dones_list.append(done)

            bad_transition = env_truncation and not field_term
            
            is_active = 0.0 if field_term else 1.0

            field_info.update({
                "req_water": float(requested_water[i]),
                "alloc_water": float(allocation),
                "global_remain_water": coord_info.get("remaining_water", 0.0),
                "water_budget_added": coord_info.get("water_budget_added", 0.0),
                "released_water_total": coord_info.get("released_water_total", 0.0),

                "individual_reward": field_reward,
                "bad_transition": bad_transition,

                "weather_is_wet": float(w_obs[0]),
                "weather_rainfall": float(w_obs[1]),
                "weather_temp": float(w_obs[2]),

                "is_active": is_active
            })

            if done:
                field_info["episode_reward"] = self.episode_rewards[i]
                self.episode_rewards[i] = 0.0
            infos_list.append(field_info)

        self.weather.update()
        self.current_step += 1

        self.last_requests = requested_water
        self.last_allocations = allocated_water
        self.last_remaining_water = float(coord_info.get("remaining_water", 0.0))
        
        w_obs_next = self.weather.get_observation()  

        local_obs = np.array([self._get_observation(i, w_obs_next, f) for i, f in enumerate(field_data_list)])

        pools_feat = self._get_pools_obs(coord_info)
        all_fields_data = np.concatenate(field_data_list)
        global_state = np.concatenate([w_obs_next, pools_feat, all_fields_data]).astype(np.float32)
        share_obs = np.tile(global_state, (self.agent_count, 1))

        rewards = np.array(rewards_list, dtype=np.float32)
        dones = np.array(dones_list)
        available_actions = None 
        
        return local_obs, share_obs, rewards, dones, infos_list, available_actions

    def _get_observation(self, agent_idx, weather_data, field_obs):
        """
        Building vector: 
            1.weather(3): [is_wet_norm, rainfall_norm, temp_norm]
            2.field(3): [soil_water_norm, crop_stage_norm, crop_yield_norm]
            3.actor_ctx(num_agents + 4): [id_one_hot(num_agents), last_req_norm, last_alloc_norm, remaining_water_ratio, day_progress]
        """
        actor_ctx = self._get_actor_context(agent_idx)
        return np.concatenate([weather_data, field_obs, actor_ctx], dtype=np.float32)
    
    def _get_actor_context(self, agent_idx):
        max_w = max(1e-6, float(self.max_daily_water))
        total_w = max(1e-6, float(self.coord_config["total_water_pool"]))

        last_req = float(self.last_requests[agent_idx])
        last_alloc = float(self.last_allocations[agent_idx])
        
        req_norm = np.clip(last_req / max_w, 0.0, 1.0)
        alloc_norm = np.clip(last_alloc / max_w, 0.0, 1.0)
        remaining_water_ratio = np.clip(self.last_remaining_water / total_w, 0.0, 1.0)
        day_progress = np.clip(self.current_step / max(1.0, float(self.max_steps)), 0.0, 1.0)

        agent_id_one_hot = np.zeros(self.agent_count, dtype=np.float32)
        agent_id_one_hot[agent_idx] = 1.0

        return np.concatenate(
            [
                agent_id_one_hot, 
                np.array([req_norm, alloc_norm, remaining_water_ratio, day_progress],
                dtype=np.float32),
            ]
        ).astype(np.float32)

    def _get_pools_obs(self, coord_info):
        """
        Water pools info for critic.
        R_abs(log) + Ratio + R_total(log)
        """
        eps = 1e-8

        r_abs_w = max(0.0, coord_info.get("remaining_water", 0.0))
        r_tot_w = max(1.0, self.coord_config["total_water_pool"])
        feat_w = [np.log1p(r_abs_w), r_abs_w / (r_tot_w + eps), np.log1p(r_tot_w)]
        
        return np.array(feat_w, dtype=np.float32)
            
    def close(self):
        pass
