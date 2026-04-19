import numpy as np
import gymnasium as gym
from gymnasium import spaces

class ContinuousEVEnv(gym.Env):
    """
    Continuous Action Environment for EV Charging.
    Implements Safe/Constrained MDP logic.
    Action Space: [-1, 1] mapped to [-Pmax, Pmax] (V2G capable)
    State Space: [SOC (%), Time of Day (h), Price (normalized)]
    """
    def __init__(self, battery_cap=50, max_power=10, arrival_hr=18, departure_hr=8, target_soc=95):
        super(ContinuousEVEnv, self).__init__()
        self.battery_cap = battery_cap     # kWh
        self.max_power = max_power         # kW
        self.arrival_hr = arrival_hr
        self.departure_hr = departure_hr
        self.target_soc = target_soc       # %
        
        # Action space: continuous from -1 to 1 (V2G discharging to charging)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        # State space: [SoC (0-100), Time (0-23), Price (arbitrary scaling)]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0]),
            high=np.array([100.0, 23.0, 100.0]), 
            dtype=np.float32
        )
        
        # Dummy TOU Prices (similar to original app)
        self.base_prices = self._generate_prices()
        
        # Calculate simulation duration
        if self.departure_hr <= self.arrival_hr:
            self.sim_hours = (24 - self.arrival_hr) + self.departure_hr
        else:
            self.sim_hours = self.departure_hr - self.arrival_hr
        
        self.current_step = 0
        self.state = None

    def _generate_prices(self):
        prices = np.ones(24) * 0.15 # 15 cents baseline
        prices[17:22] = 0.40 # 40 cents peak 5pm-9pm
        prices[22:24] = 0.20
        prices[0:6] = 0.08 # Super off-peak
        return prices
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        initial_soc = float(np.random.randint(10, 30))
        current_time = float(self.arrival_hr)
        price = self.base_prices[int(current_time)]
        
        self.state = np.array([initial_soc, current_time, price], dtype=np.float32)
        return self.state, {}
        
    def step(self, action):
        # Action is [-1, 1]. Map to actual power [-max_power, max_power]
        power_ratio = float(np.clip(action[0], -1.0, 1.0))
        actual_power = power_ratio * self.max_power
        
        soc, current_time, _ = self.state
        price = self.base_prices[int(current_time)]
        
        # --- COMMAND MDP (CMDP) SAFE ACTION PROJECTION ---
        # Calculate the absolute minimum power required to reach the target SoC by departure.
        remaining_hours = self.sim_hours - self.current_step
        required_soc = self.target_soc - soc
        
        if remaining_hours > 0 and required_soc > 0:
            # How much kW power we need per hour to hit the target exactly
            min_required_power = (required_soc / 100.0) * self.battery_cap / (remaining_hours * 1.0)
            
            # If the RL agent's action is dangerously low, the Safety Shield overrides it.
            if actual_power < min_required_power:
                actual_power = min_required_power
                
        # Cap the actual power back to physical limits
        actual_power = float(np.clip(actual_power, -self.max_power, self.max_power))
        
        # Prevent charging if SOC is 100%, or discharging if SOC < 10%
        if soc >= 100 and actual_power > 0:
            actual_power = 0
        elif soc <= 10 and actual_power < 0:
            actual_power = 0
            
        # Update SOC (Assuming 1-hour time step)
        energy_exchange = actual_power * 1.0 # 1 hour dt
        soc += (energy_exchange / self.battery_cap) * 100.0
        soc = np.clip(soc, 0.0, 100.0)
        
        # Next time step
        self.current_step += 1
        current_time = (self.arrival_hr + self.current_step) % 24
        next_price = self.base_prices[int(current_time)]
        
        self.state = np.array([soc, current_time, next_price], dtype=np.float32)
        
        # Calculate Reward
        # Cost minimization (price * power)
        cost = actual_power * price
        
        # Dense Shaping Reward: Organically guide the RL agent to charge.
        # Without this, the Soft Actor-Critic gets trapped in local optima of 0 power.
        shaping_reward = actual_power * 0.5 if soc < self.target_soc else 0.0
        
        reward = -cost + shaping_reward
        
        # CMDP Safety Constraint: The agent MUST meet the departure target
        done = False
        constraint_violation = 0

        if self.current_step >= self.sim_hours:
            done = True
            if soc < self.target_soc:
                # Calculate constraint violation amount (CMDP)
                constraint_violation = (self.target_soc - soc)
                # Severe penalty for RL learning (we can also track violation for safe RL updates)
                reward -= (constraint_violation * 10) 
            else:
                reward += 50 # Bonus for meeting target
                
        info = {
            "soc": soc,
            "power": actual_power,
            "cost": cost,
            "constraint_violation": constraint_violation
        }
        
        # Gym 0.26+ returns (obs, reward, terminated, truncated, info)
        return self.state, reward, done, False, info

