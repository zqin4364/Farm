#Farm/FarmEnv/env/region_config.py

REGION_CONFIGS = {
    "JILIN":{
        "farm":{
            "water_pool": 600.0,
            "fert_pool": 5000.0,
            "max_daily_water": 20.0,
            "max_daily_fert": 20.0
        },
        "weather": {
            "start_day": 120.0,
            "avg_temp": 5.0,
            "temp_amp": 20.0,
            "p_ww": 0.55,
            "p_wd": 0.20,
            "alpha": 0.8,
            "beta": 10.0,
            "wet_temp_offset": 2.0,
            "temp_std": 2.0
        },
        "soil": {
            "field_capacity": 380.0, # 黑土储水量极大
            "wilting_point": 120.0,  # 枯萎点高
            "max_nitrogen": 800.0,
            "base_evp_rate": 1.5,    # 基础蒸发低
            "deep_percolation_start_ratio": 0.65,
            "deep_percolation_rate": 0.08,
            "init_water_low": 240.0, # 丰富的春雪融水 (底墒)
            "init_water_high": 260.0,
            "init_n_low": 500.0,
            "init_n_high": 600.0
        },
        "agent_soils": [
            {
                "field_capacity": 400.0,
                "wilting_point": 115.0,
                "max_nitrogen": 800.0,
                "base_evp_rate": 1.2,
                "deep_percolation_start_ratio": 0.70,
                "deep_percolation_rate": 0.06,
                "init_water_low": 255.0,
                "init_water_high": 275.0,
                "init_n_low": 500.0,
                "init_n_high": 600.0
            },
            {
                "field_capacity": 330.0,
                "wilting_point": 130.0,
                "max_nitrogen": 800.0,
                "base_evp_rate": 2.0,
                "deep_percolation_start_ratio": 0.60,
                "deep_percolation_rate": 0.10,
                "init_water_low": 205.0,
                "init_water_high": 225.0,
                "init_n_low": 500.0,
                "init_n_high": 600.0
            }
        ],
        "crop": {
            "name": "corn",
            "T_BASE": 8.0,           # 稍耐春寒
            "T_OPT_L": 20.0,
            "T_OPT_H": 26.0,
            "T_MAX": 33.0,
            "stages": {
                "sow": {"duration": 10, "water_demand": 1.0, "n_demand": 0.0, "potential_production": 0.1, "maintenance_cost": 0.01, "max_drought_days": 10},
                "sprout": {"duration": 20, "water_demand": 1.5, "n_demand": 1.0, "potential_production": 0.4, "maintenance_cost": 0.05, "max_drought_days": 3},
                "grow": {"duration": 35, "water_demand": 5.0, "n_demand": 3.0, "potential_production": 1.5, "maintenance_cost": 0.2, "max_drought_days": 5},
                "blossom": {"duration": 30, "water_demand": 6.5, "n_demand": 2.0, "potential_production": 1.5, "maintenance_cost": 0.3, "max_drought_days": 5},
                "ripe": {"duration": 40, "water_demand": 2.5, "n_demand": 0.0, "potential_production": 0.6, "maintenance_cost": 0.15, "max_drought_days": 15},
                "harvested": {"duration": 0, "water_demand": 0.0, "n_demand": 0.0, "potential_production": 0.0, "maintenance_cost": 0.0, "max_drought_days": 99}
            },
            "critical_stages": {
                "blossom": {"satisfaction_threshold": 0.75, "yield_potential_decay": 0.96}
            }
        },
        "agent_crops": [
            {
                "name": "corn",
                "T_BASE": 8.0,
                "T_OPT_L": 20.0,
                "T_OPT_H": 26.0,
                "T_MAX": 33.0,
                "stages": {
                    "sow": {"duration": 10, "water_demand": 1.0, "n_demand": 0.0, "potential_production": 0.1, "maintenance_cost": 0.01, "max_drought_days": 10},
                    "sprout": {"duration": 20, "water_demand": 1.5, "n_demand": 1.0, "potential_production": 0.4, "maintenance_cost": 0.05, "max_drought_days": 3},
                    "grow": {"duration": 35, "water_demand": 5.6, "n_demand": 3.0, "potential_production": 1.55, "maintenance_cost": 0.2, "max_drought_days": 5},
                    "blossom": {"duration": 30, "water_demand": 7.2, "n_demand": 2.0, "potential_production": 1.75, "maintenance_cost": 0.32, "max_drought_days": 4},
                    "ripe": {"duration": 40, "water_demand": 1.8, "n_demand": 0.0, "potential_production": 0.35, "maintenance_cost": 0.12, "max_drought_days": 18},
                    "harvested": {"duration": 0, "water_demand": 0.0, "n_demand": 0.0, "potential_production": 0.0, "maintenance_cost": 0.0, "max_drought_days": 99}
                },
                "critical_stages": {
                    "blossom": {"satisfaction_threshold": 0.78, "yield_potential_decay": 0.95}
                }
            },
            {
                "name": "soybean",
                "T_BASE": 6.0,
                "T_OPT_L": 18.0,
                "T_OPT_H": 27.0,
                "T_MAX": 34.0,
                "stages": {
                    "sow": {"duration": 10, "water_demand": 0.7, "n_demand": 0.0, "potential_production": 0.07, "maintenance_cost": 0.01, "max_drought_days": 14},
                    "sprout": {"duration": 20, "water_demand": 1.1, "n_demand": 0.4, "potential_production": 0.28, "maintenance_cost": 0.04, "max_drought_days": 7},
                    "grow": {"duration": 35, "water_demand": 2.6, "n_demand": 1.2, "potential_production": 0.95, "maintenance_cost": 0.13, "max_drought_days": 8},
                    "blossom": {"duration": 30, "water_demand": 4.6, "n_demand": 0.8, "potential_production": 1.25, "maintenance_cost": 0.2, "max_drought_days": 5},
                    "ripe": {"duration": 40, "water_demand": 5.2, "n_demand": 0.0, "potential_production": 1.65, "maintenance_cost": 0.18, "max_drought_days": 7},
                    "harvested": {"duration": 0, "water_demand": 0.0, "n_demand": 0.0, "potential_production": 0.0, "maintenance_cost": 0.0, "max_drought_days": 99}
                },
                "critical_stages": {
                    "ripe": {"satisfaction_threshold": 0.78, "yield_potential_decay": 0.95}
                }
            }
        ]
    }
}
