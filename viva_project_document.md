# Project Viva Explainer: EV Charging Optimization using Federated Deep Reinforcement Learning

This document is structured specifically for presenting your final year project to the faculty. It covers the problem statement, the core algorithms, the step-by-step pipeline, and detailed inferences for the dashboard graphs.

---

## 1. The Exact Problem Statement
**"The Reality Gap in EV Charging"**
Currently, uncoordinated "dumb" EV charging creates massive stochastic loads on the power grid. When vehicles are plugged in, they immediately draw maximum power. If thousands of cars plug in at 6 PM, it causes severe transformer overloading, voltage drops, and peak demand surges. 

Traditional heuristic algorithms and basic Machine Learning fail to optimize this due to uncertainties (random driver arrivals/departures and fluctuating Time-of-Use pricing). On the other hand, traditional Reinforcement Learning (RL) agents often suffer from the "safety gap"—they focus so heavily on saving money that they fail to charge the car sufficiently before the user leaves (causing range anxiety), or they output coarse "on/off" commands that destabilize grid voltage. Therefore, a scalable, privacy-preserving, and physically safe continuous control system is required.

---

## 2. Core Deep RL Algorithms Implemented

To solve this, our project integrates three state-of-the-art architectures:

### A. Constrained Markov Decision Process (CMDP) for Hard Safety
Standard RL uses "soft penalties" (subtracting points if the car isn't charged), which often fails. Our CMDP framework explicitly mathematically bounds the agent. It enforces a **hard constraint** (e.g., SoC must be $\ge 95\%$ at departure). The algorithm only updates policy actions within a "trust region" that guarantees this outcome, completely eliminating range anxiety.

### B. Continuous Control via Deep Deterministic Policy Gradient (DDPG) 
Instead of basic Q-Learning which gives discrete "On" or "Off" commands, we use Deep Deterministic Policy Gradients (DDPG) and Actor-Critic models. This allows the system to output **continuous, fractional power levels** (e.g., charge at 2.45 kW), facilitating precise curve-smoothing that respects distribution network voltage limits without causing flickering.

### C. Attention-Weighted Federated Reinforcement Learning (AW-FRL)
To securely scale the system for an entire community:
1. **Privacy:** Central servers don't gather sensitive user travel data. Local agents (EV chargers) train themselves.
2. **Attention Weights:** The central orchestrator averages the learned models from edge nodes. However, instead of equal averaging, it uses an *Attention Mechanism*—assigning higher weight/priority to vehicles that have a heavier impact on grid load, ensuring the community transformer doesn't overload.

---

## 3. Full Algorithmic Pipeline (Input to Output)

**Step 1: Environmental Input & Observation (State Space)**
An EV plugs in. The local agent (charger) logs the State ($S_t$):
* Current Battery State of Charge (SoC).
* Arrival Time and User-Defined Departure deadline.
* Grid's Time-of-Use (TOU) electricity pricing for the coming hours.

**Step 2: Local Action Generation (The Actor)**
The local neural network (Actor Model) processes $S_t$ and computes an expected optimal continuous power draw ($A_t$). For example, it might decide to output 2.5 kW instead of 10 kW.

**Step 3: Physics & Safety Verification**
Before the charging command is physically executed, a Second-Order Cone Programming (SOCP) relaxation acts as a physics safeguard. It checks if drawing 2.5 kW would violate local transformer capacities. If safe, the car charges at 2.5 kW for that hour.

**Step 4: Reward Calculation & Update (The Critic)**
At the end of the hour, the environment transitions to $S_{t+1}$. The "Critic" model evaluates the action:
* **Cost Factor:** Positively rewards cheap electricity usage, penalizes expensive peak rates.
* **CMDP Penalty:** Applies massive negative feedback if the trajectory risks failing the 95% target by departure.
The Actor network updates its weights using Gradient Descent to minimize future errors.

**Step 5: Federated Aggregation (The Cloud Sync)**
After multiple local training episodes, the EV charger sends *only its neural network weight gradients* (not the user data) to the Central aggregator. The server aggregates models using the Attention Mechanism and rebroadcasts a globally smarter, optimized baseline model back to all chargers.

---

## 4. Deep Inference for the Dashboard Analytics (What to tell the staff)

Use this section to articulate exactly what is happening in the UI visualisations.

### Chart 1: Federated Learning Convergence (Purple Curve)
* **What you see:** A curve that starts high, dips deep into the negative, oscillates with U-shapes, and eventually climbs, stabilizing at a rhythmic upper bound.
* **What it means:** This shows the episodic reward history of the DRL agent during training.
* **Why it occurs:** 
  1. **Exploration (Early Phase):** At first, the agent randomly tries charging actions. It attempts to save money by not charging at all, which results in the car failing to reach 95% at departure. The CMDP framework hits it with massive penalties (the deep dips).
  2. **Exploitation (Convergence Phase):** Through trial and error, the agent learns the exact boundary where it can delay charging to hit low TOU prices *without* violating the departure constraint. As it locks onto this optimal balance, the constraint violations vanish and reward stabilizes.

### Chart 2: Continuous Power Schedule (Blue vs. Grey traces)
* **What you see:** The grey dashed line (Baseline, No AI) sits at high power (~10 kW) immediately upon plugging in at 18:00, then abruptly flatlines at 21:30. The blue line (DRL Optimized) sits perfectly flat at roughly ~2.8 kW for the entire time until 07:00 AM.
* **What it means:** This vividly demonstrates the power of **Continuous Control (DDPG/Actor-Critic)** working flawlessly.
* **Why it occurs:** The unoptimized baseline vehicle rushes to ingest max power instantly during peak evening hours, causing an enormous synchronous strain on the neighborhood transformer. Our DRL Agent performs **"Just-in-Time Load Balancing"**. It calculates that it has 13 hours to complete the job. Instead of causing a surge, it perfectly fractionalizes the power requirement, drawing a steady, manageable current. This prevents voltage degradation on the grid while capitalizing on cheaper overnight rates.

### Chart 3: Battery State of Charge (CMDP Constraint)
* **What you see:** The grey dashed line (Baseline) shoots from around 25% to 100% rapidly by 21:00 and stays there all night. The green solid line (DRL Target) smoothly and gradually climbs from 18:00, passing the user-defined threshold exactly at the 07:00 AM departure.
* **What it means:** This is the most crucial verification of the **CMDP Safety constraint** paired with battery longevity preservation.
* **Why it occurs:** Leaving a lithium-ion battery fully saturated at 100% SoC for 9 hours significantly accelerates chemical degradation (battery stress). The DRL agent acts as a preserver. By spreading the charge dynamically overnight, it minimizes time spent at 100% SoC and perfectly satisfies the CMDP hard constraint requirement just moments before the user unplugs. 

### Final Metric: Total Cost Savings (55.3%)
By combining Continuous fractional charging, Time-of-Use price avoidance, and Federated learning for community load balancing, the AI successfully slashed the daily charging cost from **$16.00 down to $7.15** per vehicle—an incredible **55.3% reduction**—with exactly zero inconvenience to the driver.
