import numpy as np

class Coordinator:
    """
    Centralized Resource Coordinator.
    """
    def __init__(self, config=None):

        self.config = config if config else self._default_config()

        self.current_water_stock = 0.0
        self.last_water_factor = 1.0
        self.released_water_total = 0.0

    def reset(self):
        self.current_water_stock = 0.0 if self.config.get("use_water_budget_schedule", False) else self.config["total_water_pool"]
        self.last_water_factor = 1.0
        self.released_water_total = self.current_water_stock

        return {
            "water_stock": self.current_water_stock,
            "remaining_water": self.current_water_stock,
            "water_factor": self.last_water_factor,
            "water_budget_added": 0.0,
            "released_water_total": self.released_water_total,
        }

    def add_water_budget(self, amount):
        amount = max(0.0, float(amount))
        total_pool = float(self.config["total_water_pool"])
        remaining_release = max(0.0, total_pool - self.released_water_total)
        actual_added = min(amount, remaining_release)
        self.current_water_stock += actual_added
        self.released_water_total += actual_added
        return actual_added

    def allocate(self, requests):
        """
        allocation algorithm 
        Args:
            requests: dict {agent_id: [req_water]}: for all agents
        Returns:
            allocations: dict {agent_id: [alloc_water]}: allocation for all agents by compute
            info: dict: including satisfaction and remaining resource for environment to statistics and judge
        """

        processed_request = {}
        total_req_water = 0.0

        for agent_id, req in requests.items():
            req_w = np.clip(float(req[0]), 0.0, self.config["max_daily_water"])
            processed_request[agent_id] = req_w
            total_req_water += req_w

        #compute resource factor
        available_water = self.current_water_stock

        if total_req_water > 0 and total_req_water > available_water:
            self.last_water_factor = available_water / total_req_water
        else:
            self.last_water_factor = 1.0

        #allocation
        allocations = {}
        total_allocated_w = 0.0

        for agent_id, req_w in processed_request.items():
            alloc_w = req_w * self.last_water_factor
            allocations[agent_id] = np.float32(alloc_w)
            total_allocated_w += alloc_w

        self.current_water_stock = max(0.0, self.current_water_stock - total_allocated_w)

        coord_info = {
            "water_factor": self.last_water_factor,
            "remaining_water": self.current_water_stock,
            "water_budget_added": 0.0,
            "released_water_total": self.released_water_total,
        }

        return allocations, coord_info

    def _default_config(self):
        return {
            "total_water_pool": 1200.0,
            "max_daily_water": 40.0,
        }
