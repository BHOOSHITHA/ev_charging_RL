import numpy as np
import torch
from .agent import SACAgent
from .environment import ContinuousEVEnv
from .replay_buffer import ReplayBuffer

def simulate_federated_learning(num_agents=5, episodes=10, custom_arrival_hr=None, custom_departure_hr=None):
    """
    Simulates the AW-FRL (Attention-Weighted Federated Reinforcement Learning) process.
    Ref: Section 5.4 - A Multiagent Federated Reinforcement Learning Approach.
    """
    state_dim = 3
    action_dim = 1
    
    # 1. Initialize Global Model (Aggregator)
    global_agent = SACAgent(state_dim, action_dim)
    
    # 2. Initialize Local Agents and Environments
    local_agents = [SACAgent(state_dim, action_dim) for _ in range(num_agents)]
    local_envs = []
    local_buffers = [ReplayBuffer(state_dim, action_dim) for _ in range(num_agents)]
    
    # Assign schedules
    for i in range(num_agents):
        arr = custom_arrival_hr if custom_arrival_hr is not None else np.random.randint(16, 20)
        dep = custom_departure_hr if custom_departure_hr is not None else np.random.randint(6, 10)
        local_envs.append(ContinuousEVEnv(arrival_hr=arr, departure_hr=dep))
        # Sync local weights with global initially
        local_agents[i].actor.load_state_dict(global_agent.actor.state_dict())
        local_agents[i].critic.load_state_dict(global_agent.critic.state_dict())
        
        # --- Offline RL Bootstrapping ---
        # Inject Expert Demonstrations into Replay Buffer
        state, _ = local_envs[i].reset()
        for _ in range(100):
            soc, current_time, price = state
            
            # Expert rule: Charge realistically to hit target
            action_val = 0.0
            if soc < local_envs[i].target_soc:
                if price <= 0.15: # Charge heavily during off-peak
                    action_val = 1.0
                elif (local_envs[i].sim_hours - local_envs[i].current_step) < 6:
                    action_val = 1.0 # Must charge to hit deadline
            elif price >= 0.35 and soc > 40.0:
                action_val = -0.5 # Safely discharge during peak for V2G profit
                
            action = np.clip(np.array([action_val]) + np.random.normal(0, 0.1, size=(1,)), -1.0, 1.0).astype(np.float32)
            next_state, reward, done, _, info = local_envs[i].step(action)
            local_buffers[i].add(state, action, reward, next_state, done)
            if done:
                state, _ = local_envs[i].reset()
            else:
                state = next_state

    federated_rewards_history = []
    power_profiles = [] # Store power trajectories of the final episode
    baseline_profiles = [] # Store dummy charging logic for comparison

    # Training Loop
    print(f"Starting AW-FRL Simulation with {num_agents} agents for {episodes} episodes.")
    
    for ep in range(episodes):
        ep_rewards = np.zeros(num_agents)
        ep_losses = np.zeros(num_agents)
        
        # A. Local Training
        for i in range(num_agents):
            state, _ = local_envs[i].reset()
            done = False
            
            while not done:
                action = local_agents[i].select_action(state, evaluate=False)
                next_state, reward, done, _, info = local_envs[i].step([action])
                local_buffers[i].add(state, action, reward, next_state, done)
                
                # Update
                q_loss, pi_loss = 0, 0
                if local_buffers[i].size > 64:
                    q_loss, pi_loss = local_agents[i].train_step(local_buffers[i])
                    
                ep_rewards[i] += reward
                ep_losses[i] += (q_loss + pi_loss)
                state = next_state
                
        federated_rewards_history.append(np.mean(ep_rewards))
        
        # B. Attention-Weighted Aggregation (AW-FRL)
        norm_losses = (ep_losses - np.mean(ep_losses)) / (np.std(ep_losses) + 1e-8)
        attention_weights = np.exp(norm_losses) / np.sum(np.exp(norm_losses))
        
        # Aggregate Actor
        global_actor_dict = global_agent.actor.state_dict()
        for key in global_actor_dict.keys():
            global_actor_dict[key] = sum([
                attention_weights[i] * local_agents[i].actor.state_dict()[key] 
                for i in range(num_agents)
            ])
        global_agent.actor.load_state_dict(global_actor_dict)
        
        # Aggregate Critic
        global_critic_dict = global_agent.critic.state_dict()
        for key in global_critic_dict.keys():
            global_critic_dict[key] = sum([
                attention_weights[i] * local_agents[i].critic.state_dict()[key] 
                for i in range(num_agents)
            ])
        global_agent.critic.load_state_dict(global_critic_dict)
        
        # Broadcast back to local agents
        for i in range(num_agents):
            local_agents[i].actor.load_state_dict(global_agent.actor.state_dict())
            local_agents[i].critic.load_state_dict(global_agent.critic.state_dict())

        # If it's the last episode, generate the power profiles for UI
        if ep == episodes - 1:
            for i in range(num_agents):
                # 1. GENERATE DRL OPTIMIZED PROFILE
                agent_profile = []
                state, _ = local_envs[i].reset()
                done = False
                drl_cost = 0.0
                while not done:
                    action = local_agents[i].select_action(state, evaluate=True)
                    next_state, _, done, _, info = local_envs[i].step([action])
                    agent_profile.append({
                        "hour": int(state[1]), 
                        "time": int(state[1]),
                        "power": float(info.get("power", 0.0)),
                        "soc": float(info.get("soc", 0.0)),
                        "price": float(state[2])
                    })
                    drl_cost += float(info.get("cost", 0.0))
                    state = next_state
                power_profiles.append({"profile": agent_profile, "total_cost": drl_cost})
                
                # 2. GENERATE BASELINE "DUMB" PROFILE (Without AI)
                # Dumb logic: Charge at absolute max power blindly until full.
                baseline_profile = []
                dummy_state, _ = local_envs[i].reset()
                dummy_done = False
                baseline_cost = 0.0
                while not dummy_done:
                    # Action is 1.0 (max charge) if soc < target else 0.0
                    soc = float(dummy_state[0])
                    dumb_action = [1.0] if soc < local_envs[i].target_soc else [0.0]
                    next_dummy_state, _, dummy_done, _, dummy_info = local_envs[i].step(dumb_action)
                    baseline_profile.append({
                        "hour": int(dummy_state[1]),
                        "time": int(dummy_state[1]),
                        "baseline_power": float(dummy_info.get("power", 0.0)),
                        "baseline_soc": float(dummy_info.get("soc", 0.0)),
                        "price": float(dummy_state[2])
                    })
                    baseline_cost += float(dummy_info.get("cost", 0.0))
                    dummy_state = next_dummy_state
                baseline_profiles.append({"profile": baseline_profile, "total_cost": baseline_cost})

    return {
        "convergence": federated_rewards_history,
        "drl_agents": power_profiles,
        "baseline_agents": baseline_profiles
    }

