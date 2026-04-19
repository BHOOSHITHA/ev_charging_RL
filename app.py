import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import time
from src.environment import EVChargingEnv
from src.agent import QLearningAgent
from src.utils import generate_tou_prices, plot_training_results

# --- Page Configuration ---
st.set_page_config(page_title="EV Charging Optimization", layout="wide")

st.title("⚡ Smart EV Charging Optimization using RL")
st.markdown("""
This application implements the Reinforcement Learning framework described in the case study.
It optimizes charging schedules to **minimize cost** while ensuring **grid stability** and **user requirements**.
*Ref: Section 1.1 Applications - Residential Energy Management.*
""")

# --- Sidebar: User Inputs ---
st.sidebar.header("🚗 Configuration")
battery_cap = st.sidebar.slider("Battery Capacity (kWh)", 30, 100, 50)
max_power = st.sidebar.slider("Max Charger Power (kW)", 3, 22, 10)

st.sidebar.subheader("📅 Schedule")
arrival_hr = st.sidebar.slider("Arrival Time (Hour)", 0, 23, 18, help="When the car plugs in.")
departure_hr = st.sidebar.slider("Departure Time (Hour)", 0, 23, 8, help="When the car needs to be full.")

episodes = st.sidebar.number_input("Training Episodes", 500, 5000, 1000)

# --- Main Layout ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Time-of-Use (TOU) Prices")
    prices = generate_tou_prices()
    df_prices = pd.DataFrame({"Hour": range(24), "Price ($/kWh)": prices})
    fig_price = px.line(df_prices, x="Hour", y="Price ($/kWh)", markers=True, 
                        title="Electricity Price Profile")
    fig_price.add_vrect(x0=17, x1=21, fillcolor="red", opacity=0.1, annotation_text="Peak")
    st.plotly_chart(fig_price, use_container_width=True)

# --- Training Process ---
if st.sidebar.button("🚀 Start Optimization Training"):
    
    # Initialize Objects
    # The environment needs to know the schedule constraints
    env = EVChargingEnv(battery_capacity=battery_cap, max_power=max_power, departure_time=departure_hr)
    agent = QLearningAgent()
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    rewards_history = []
    
    # Training Loop
    # for ep in range(episodes):
    #     state = env.reset()
        
    #     # Randomize start time slightly during training for robustness, 
    #     # or stick to specific schedule. Here we randomize to help agent learn all hours.
    #     # But for the simulation consistency, we focus on learning the value of states.
        
    #     total_reward = 0
    #     done = False
        
    #     while not done:
    #         action = agent.choose_action(state)
    #         next_state, reward, done, _ = env.step(action)
    #         agent.update(state, action, reward, next_state)
    #         state = next_state
    #         total_reward += reward
            
    #     agent.decay_epsilon()
    #     rewards_history.append(total_reward)
        
    #     if ep % (episodes // 100) == 0:
    #         progress_bar.progress(ep / episodes)
    #         status_text.text(f"Training Episode: {ep}/{episodes}")

    # progress_bar.progress(100)
    # status_text.text("Training Complete!")
    # Training Loop
    for ep in range(episodes):
        # RESET with None to allow random start times during training
        # This fixes the "Overfitting to Midnight" bug
        state = env.reset(start_hour=None) 
        
        total_reward = 0
        done = False
        
        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state)
            state = next_state
            total_reward += reward
            
        agent.decay_epsilon()
        rewards_history.append(total_reward)
    
    # --- Results Visualization ---
    with col2:
        st.subheader("2. Learning Convergence")
        smooth_rewards = plot_training_results(rewards_history)
        fig_train = px.line(y=smooth_rewards, title="Average Reward per Episode")
        fig_train.update_layout(xaxis_title="Episode", yaxis_title="Total Reward")
        st.plotly_chart(fig_train, use_container_width=True)

    # --- Final Optimal Schedule Test ---
    st.divider()
    st.subheader("3. Optimization Results & Cost Analysis")
    
    # Define Simulation Parameters based on User Input
    start_soc = 20  # Start with 20% battery
    start_hour = arrival_hr 
    
    # Determine simulation duration
    # If Departure < Arrival (e.g. Arrive 18, Leave 8), we cross midnight.
    if departure_hr <= start_hour:
        sim_hours = (24 - start_hour) + departure_hr
    else:
        # Arrive 8, Leave 18 = 10 hours
        sim_hours = departure_hr - start_hour

    # Ensure minimum simulation window to see graphs clearly (at least show a bit past departure)
    sim_hours += 2 
    
    # Create timeline
    timeline_hours = [(start_hour + h) % 24 for h in range(sim_hours)]
    timeline_indices = range(sim_hours)
    
    # -----------------------------------------
    # SCENARIO A: Unoptimized (Dumb) Charging
    # -----------------------------------------
    dumb_env = EVChargingEnv(battery_capacity=battery_cap, max_power=max_power, departure_time=departure_hr)
    state = dumb_env.reset()
    dumb_env.state = [start_soc, start_hour]
    
    dumb_powers = []
    dumb_cost = 0
    
    # Run loop
    temp_state = [start_soc, start_hour]
    for _ in timeline_indices:
        # Dumb Logic: Charge Full if not 100%
        curr_soc = temp_state[0]
        if curr_soc < 100:
            action = 2 # Full Power
        else:
            action = 0 # Idle
            
        # Calculate impacts
        power = max_power if action == 2 else 0
        price = prices[temp_state[1]]
        dumb_cost += power * price
        dumb_powers.append(power)
        
        # Step environment manually
        energy = power * 1.0
        new_soc = min(100, curr_soc + (energy / battery_cap * 100))
        next_time = (temp_state[1] + 1) % 24
        temp_state = [new_soc, next_time]

    # -----------------------------------------
    # SCENARIO B: Optimized (RL) Charging
    # -----------------------------------------
    smart_env = EVChargingEnv(battery_capacity=battery_cap, max_power=max_power, departure_time=departure_hr)
    # Important: Reset with correct Start State
    smart_env.reset()
    smart_env.state = [start_soc, start_hour]
    
    smart_powers = []
    smart_socs = []
    smart_cost = 0
    
    curr_state_smart = [start_soc, start_hour]
    
    for i in timeline_indices:
        # Get Action from Agent
        action = np.argmax(agent.get_q_value(curr_state_smart))
        
        # Stop charging if departure time passed (Agent naturally learns this, but for visualization)
        # Note: In a real loop, the agent learns to stop.
        
        # Decode Action
        power = 0
        if action == 1: power = max_power * 0.5
        if action == 2: power = max_power
        
        # Calculate Cost
        time_idx = curr_state_smart[1]
        price = prices[time_idx]
        smart_cost += power * price
        
        smart_powers.append(power)
        
        # Execute Step
        next_state, _, _, _ = smart_env.step(action)
        smart_socs.append(next_state[0]) 
        curr_state_smart = next_state

    # -----------------------------------------
    # Visualization
    # -----------------------------------------
    df_compare = pd.DataFrame({
        "Hour Index": range(sim_hours), 
        "Time of Day": timeline_hours, 
        "Smart Power (kW)": smart_powers,
        "Dumb Power (kW)": dumb_powers,
        "Smart SoC (%)": smart_socs,
        "Price ($)": [prices[h] for h in timeline_hours]
    })
    
    # Metrics
    savings = dumb_cost - smart_cost
    savings_pct = (savings / dumb_cost) * 100 if dumb_cost > 0 else 0
    
    # Check if target met
    final_soc = smart_socs[-1] if len(smart_socs) > 0 else 0
    target_status = "Target Met" if final_soc >= 95 else "Target Missed"
    target_color = "normal" if final_soc >= 95 else "inverse"

    c1, c2, c3 = st.columns(3)
    c1.metric("Unoptimized Cost", f"${dumb_cost:.2f}", "Standard Charging")
    c2.metric("Optimized Cost (RL)", f"${smart_cost:.2f}", f"{savings_pct:.1f}% Savings")
    c3.metric("Final Battery SoC", f"{int(final_soc)}%", target_status, delta_color=target_color)

    # Plot
    fig_compare = go.Figure()
    
    # 1. Price Background
    fig_compare.add_trace(go.Scatter(
        x=df_compare["Hour Index"], y=df_compare["Price ($)"],
        fill='tozeroy', name='Elec. Price', mode='none',
        fillcolor='rgba(255, 0, 0, 0.1)', hoverinfo='y'
    ))
    
    # 2. Dumb Charging (Grey Dashed)
    fig_compare.add_trace(go.Scatter(
        x=df_compare["Hour Index"], y=df_compare["Dumb Power (kW)"],
        mode='lines', name="Unoptimized (Dumb)",
        line=dict(color='grey', width=2, dash='dash')
    ))
    
    # 3. Smart Charging (Green Bars)
    fig_compare.add_trace(go.Bar(
        x=df_compare["Hour Index"], y=df_compare["Smart Power (kW)"],
        name="Smart Charging (RL)", marker_color='green', opacity=0.7
    ))
    
    # 4. SoC Curve (Blue Line)
    fig_compare.add_trace(go.Scatter(
        x=df_compare["Hour Index"], y=df_compare["Smart SoC (%)"],
        name="Battery SoC", yaxis="y2",
        line=dict(color='blue', width=3)
    ))
    
    # Custom X-Axis Labels
    fig_compare.update_layout(
        title=f"Charging Schedule: Arrive {start_hour}:00 -> Depart {departure_hr}:00",
        xaxis=dict(
            title="Time of Day",
            tickmode='array',
            tickvals=list(range(sim_hours)),
            ticktext=[f"{t}:00" for t in timeline_hours]
        ),
        yaxis=dict(title="Charging Power (kW)"),
        yaxis2=dict(title="SoC (%)", overlaying="y", side="right", range=[0, 100]),
        legend=dict(x=0, y=1.1, orientation="h")
    )
    
    st.plotly_chart(fig_compare, use_container_width=True)
    
    st.info("""
    **How to read this result:**
    * **Arrival Time:** You plugged in at **{}:00**.
    * **Departure Time:** You need the car ready by **{}:00**.
    * If the gap is short (e.g., 1 hour), the agent cannot optimize and might fail to reach 100%.
    * If the gap is long (e.g., overnight), you will see the agent avoid the red 'Peak Price' zones.
    """.format(start_hour, departure_hr))