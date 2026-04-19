import numpy as np

class EVChargingEnv:
    """
    Custom MDP Environment for EV Charging.
    Based on the formulation in Section 5.1[cite: 109].
    """
    def __init__(self, battery_capacity=50, max_power=10, departure_time=20):
        self.battery_capacity = battery_capacity  # kWh
        self.max_power = max_power                # kW
        self.departure_time = departure_time      # Hour of day (0-23)
        
        # State: [SoC (0-100%), Time (0-23h)]
        self.state = None
        
        # Load TOU prices
        from src.utils import generate_tou_prices
        self.prices = generate_tou_prices()

    # def reset(self):
    #     """Resets the environment for a new episode (new day)."""
    #     initial_soc = np.random.randint(10, 30) # Start with 10-30% charge
    #     self.state = [initial_soc, 0] # Start at hour 0
    #     return self.state

    def reset(self, start_hour=None):
        """
        Resets environment. 
        If start_hour is None, it picks a random time to force the agent 
        to learn how to handle different arrival times (Simulation Robustness).
        """
        initial_soc = np.random.randint(10, 30) # Start with 10-30% charge
        
        if start_hour is None:
            # Randomize start time (0-23)
            # This is CRITICAL. It forces the agent to experience both 
            # "Long Nights" (Start 22:00, End 08:00) and 
            # "Short Rushes" (Start 18:00, End 20:00).
            self.state = [initial_soc, np.random.randint(0, 24)]
        else:
            self.state = [initial_soc, start_hour]
            
        return self.state
    
    def step(self, action_idx):
        """
        Executes one time step.
        Action Space: Discrete levels of charging power (0%, 50%, 100% of max).
        Ref: Section 5.1 Action Space[cite: 114].
        """
        current_soc, current_time = self.state
        
        # Map discrete action index to actual power (kW)
        # 0: Idle, 1: Half Power, 2: Full Power
        action_map = {0: 0, 1: self.max_power * 0.5, 2: self.max_power}
        power_kw = action_map[action_idx]
        
        # Calculate energy added (assuming 1 hour time steps)
        energy_added = power_kw * 1.0 
        
        # Update SoC
        new_soc_kwh = (current_soc / 100.0) * self.battery_capacity + energy_added
        new_soc_pct = (new_soc_kwh / self.battery_capacity) * 100.0
        new_soc_pct = min(100, max(0, new_soc_pct)) # Clamp between 0-100
        
        # Calculate Reward
        # 1. Cost Penalty: Minimize cost [cite: 117]
        price = self.prices[current_time]
        cost = power_kw * price
        reward = -cost 
        
        # 2. Safety Constraints (Departure)
        # If we are at departure time, heavy penalty if not fully charged.
        # Ref: Eliminating 'range anxiety'[cite: 47].
        done = False
        if current_time == self.departure_time:
            done = True
            if new_soc_pct < 95: # Target 95% charge
                reward -= 500 # Heavy penalty for failing constraint
            else:
                reward += 100 # Bonus for success
        elif current_time >= 23:
            done = True
            
        # Update State
        next_time = (current_time + 1) % 24
        self.state = [int(new_soc_pct), next_time]
        
        return self.state, reward, done, {}