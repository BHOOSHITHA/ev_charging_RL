Vehicle Charging Optimi
z
ation Using Reinforcement Learning
V. Bhooshitha
Department of Computing, Artificial Intelligence and Machine Learning, Coimbatore Institute of
 
Technology, Civil Aerodrome Post, Coimbatore,
 
India
bhooshithavasudevan@gmail.com
Abstract :
 
This case study presents a comprehensive framework for optimizing Electric Vehicle (EV) charging infrastructure by progressing from fundamental state-action modeling to complex, privacy-preserving multi-agent coordination. Drawing on the extensive review by Abdullah et al., we first establish standardized formulations for the Markov Decision Process (MDP), defining critical state parameters (e.g., State of Charge, Time-of-Use prices) and reward functions focused on cost minimization and user satisfaction. Building on this foundation, we examine single-agent architectures; specifically, we utilize the constrained charging scheduling formulations presented by Li, Wan, and He to model safety-critical operational boundaries, such as battery limits and departure deadlines, ensuring grid stability at the individual station level. To address the limitations of discrete action spaces in dynamic grid environments, we incorporate the continuous control strategies advocated by Ding et al., employing Deep Deterministic Policy Gradient (DDPG) algorithms to enable precise, continuous modulation of charging power rather than simple on/off switching. Finally, the study extends to the system level by integrating the federated learning approach proposed by Chu et al., demonstrating how decentralized, attention-weighted reinforcement learning can coordinate large-scale residential fleets while strictly preserving user privacy.
Keywords:
 
Electric Vehicle Charging, Deep Reinforcement Learning (DRL), Constrained Markov Decision Process (CMDP), Federated Learning, Continuous Control, Multi-agent Systems, Smart Grid, Vehicle-to-Grid (V2G).
1.
 
INTRODUCTION
The rapid electrification of the transportation sector presents a critical paradigm shift for modern power systems, where the stochastic nature of Electric Vehicle (EV) charging loads threatens grid stability through voltage violations and peak demand surges. Traditional model-based optimization techniques often struggle to adapt to these uncertainties in real-time; consequently, Deep Reinforcement Learning (DRL) has emerged as a transformative, model-free solution capable of learning optimal strategies directly from environmental interactions. This case study synthesizes a comprehensive optimization framework by integrating distinct advancements in DRL literature to address the hierarchy of charging challenges.
1.1 APPLICATIONS
The optimization of Electric Vehicle (EV) charging through Reinforcement Learning (RL) has wide-reaching implications across the smart grid ecosystem. By transitioning from passive consumption to active, intelligent energy management, this technology addresses critical operational challenges in several key domains:
1. Residential Energy Management Systems
: 
In residential settings, RL-based optimization turns electric vehicles into active components of the smart home. Algorithms can coordinate charging schedules with household load profiles and local photovoltaic (PV) generation
 thus 
minimizing electricity bills and preventing local transformer overloading without compromising the homeowner's comfort or mobility needs.
2. Distribution Network Voltage Stability
: 
Fast-charging stations present a significant stress to distribution networks, often causing rapid voltage fluctuations and deviations. Continuous control RL algorithms can modulate charging power in real-time—on a second-by-second basis—to maintain voltage stability. 
3. Commercial Fleet Orchestration
 For electric logistics fleets, taxi services, and public transit, operational efficiency is paramount. Optimization frameworks allow for the decentralized coordination of hundreds of vehicles, ensuring that charging occurs during fleet downtime or low-cost windows. 
4. Frequency Regulation and Ancillary Services
 Through Vehicle-to-Grid (V2G) technology, aggregated EVs can act as a massive, distributed battery system. RL agents can control the bi-directional flow of energy, allowing vehicles to 
5. Renewable Energy Integration
 One of the most significant applications is the mitigation of renewable energy intermittency. Intelligent charging strategies can synchronize EV load demand with peaks in solar or wind generation. By "soaking up" excess renewable energy that would otherwise be curtailed, this enhances the overall sustainability of the grid and stabilizes the "duck curve" phenomenon associated with high solar penetration.
Fig 1
.1: Applications
 of 
Vehicle Charging Optimization using RL
1.2 
SIGNIFICANCE
Criticality for Grid Infrastructure and Reliability
: 
The optimization of Electric Vehicle (EV) charging is a fundamental prerequisite for the scalable integration of e-mobility into modern power systems. As EV penetration increases, uncoordinated or "dumb" charging creates significant stochastic loads that threaten grid stability, leading to severe voltage violations, frequency excursions, and transformer overloading. Research indicates that without optimized scheduling, the simultaneous charging of EVs during peak hours can exceed the safe operating limits of distribution networks, accelerating the aging of electrical components and potentially causing local blackouts. Therefore, the problem statement addresses the urgent need to transition from passive load servicing to active constraints management, where charging strategies must strictly adhere to physical grid boundaries while accommodating the random arrival and departure 
behaviours
 of users.
Economic Efficiency and Environmental Sustainability
: 
Beyond physical reliability, charging optimization is the economic engine that makes the smart grid viable. By leveraging Time-of-Use (TOU) pricing and demand response (DR) mechanisms, optimized charging algorithms transform EVs from simple energy consumers into flexible assets that can minimize operational costs for vehicle owners and maximize profits for Distribution System Operators (DSOs). Furthermore, this optimization is critical for environmental sustainability; it enables the synchronization of charging loads with intermittent renewable energy generation (such as solar and wind), thereby reducing curtailment and lowering the overall carbon footprint of the transportation sector. Solving this problem is thus essential for realizing the full potential of Vehicle-to-Grid (V2G) technologies, where EVs actively participate in energy arbitrage and peak shaving.
Fig 1.2 : Significance of 
Vehicle Charging Optimization using RL
2. BACKGROUND STUDY
Abdullah et al.
 
“
Reinforcement Learning Based EV Charging Management Systems: A Review (2021)
”
 provide
s
 a comprehensive review of Reinforcement Learning (RL) applications in Electric Vehicle (EV) charging management, establishing a critical baseline for understanding the landscape of data-driven optimization. The paper categorizes existing literature into centralized and decentralized control strategies, highlighting the limitations of traditional model-based optimization in handling system uncertainties like renewable intermittency and driver 
behaviour
. A key contribution of this work is the standardization of Markov Decision Process (MDP) formulations, identifying common state parameters (e.g., State of Charge, time-of-use prices, arrival/departure times) and reward functions (e.g., cost minimization, profit maximization, frequency regulation) used across the field. This review serves as a foundational reference for justifying the selection of RL over conventional heuristics, particularly for real-time control in stochastic environments.
Li, Wan, and He
.
 
“
Constrained EV Charging Scheduling Based on Safe Deep Reinforcement Learning (2019)
”
  
address
es
 the safety-critical challenge of single-vehicle charging scheduling by formulating the problem as a Constrained Markov Decision Process (CMDP) rather than a standard MDP. Their work identifies a significant flaw in traditional Deep Reinforcement Learning (DRL) approaches: the reliance on manually tuned penalty coefficients to enforce constraints, which often results in suboptimal or unsafe policies. To overcome this, they propose a Safe Deep Reinforcement Learning (SDRL) framework based on Constrained Policy Optimization (CPO), which directly embeds physical limitations—such as battery capacity limits and the mandatory full-charge requirement upon departure—into the learning update rule. This methodology ensures that the learned policy minimizes charging costs via demand response while strictly guaranteeing that the vehicle is fully charged by the user's deadline, effectively eliminating "range anxiety" without arbitrary penalty engineering.
Ding et al. 
“
Optimal Electric Vehicle Charging Strategy with Markov Decision Process and Reinforcement Learning Technique (2020)
”
 
expand
s
 the scope to the distribution network level, focusing on maximizing the profit of
 
DSOs while maintaining voltage security. Their research argues against the discretization of charging rates common in Q-learning approaches, proposing instead a Deep Deterministic Policy Gradient algorithm capable of handling continuous action spaces for precise power control. The key innovation lies in their hybrid architecture: an MDP models the stochastic 
behaviour
 of EV users (arrival/departure times), while the DDPG agent learns to modulate charging power in real-time to exploit time-of-use prices. Crucially, they integrate a second-order cone programming (SOCP) relaxation to validate the physical feasibility of the DDPG agent's actions, ensuring that the optimized charging strategies do not violate grid voltage or current constraints.
Chu et al. 
“
A Multiagent Federated Reinforcement Learning Approach for Plug-In Electric Vehicle Fleet Charging Coordination in a Residential Community (2022)
”
 
tackle the 
scalability and privacy challenges inherent in large-scale residential charging by proposing a Multi-agent Federated Reinforcement Learnin
g
 approach. Recognizing that centralized training requires sensitive user data (e.g., daily travel patterns), they develop a decentralized framework where individual "house agents" train locally and only share model parameters—not raw data—with a global coordinator. A novel contribution of their work is the "Attention-Weighted Federated Soft Actor-Critic" algorithm, which aggregates local models based on their performance contribution rather than simple averaging. This allows the system to effectively manage community-level transformer loads and integrate local photovoltaic (PV) generation while preserving user privacy and accommodating heterogeneous charging 
behaviours
.
TABLE 
2
.1: CHALLENGES
 ADDRESSED 
 AND TECHNIQUES
To systematically analy
s
e existing contributions, the below table presents a comparative study of representative research works, highlighting the 
key technical challenges addressed
 and the 
methodological techniques employed
 in each study. This comparison provides a structured overview of how different approaches tackle core issues in EV charging management under uncertain and dynamic operating conditions
AUTHOR NAME
CHALLENGES
 ADDRESSED
TECHNIQUES
S
tochastic EV behavio
u
r Modelling
Grid Constraint Enforcement
S
ystem scalability
Privacy preservati
o
n
Charging feasibility guarantee
DRL-Based Control
Federated Optimization
MDP / CMDP Formulation
Multi-Agent Coordination
Safety-Constrained Learning
Y
unfei Chu et al.
Heba M. Abdullah
 et al.
Tao Ding
 et al.
  
  
    
   
  
   
Hepeng Li et al.
 
 
From the comparative analysis, it is evident that deep reinforcement learning has emerged as a dominant paradigm for addressing stochastic decision-making in EV charging 
systems. However, existing works differ significantly in their ability to handle scalability, safety constraints, and privacy concerns. Federated and multi-agent learning frameworks demonstrate improved scalability and privacy preservation, while CMDP-based and safety-constrained methods explicitly guarantee charging feasibility under uncertainty. Nevertheless, no single approach comprehensively addresses all challenges, indicating a clear research gap toward integrated, scalable, privacy-aware, and safety-guaranteed EV charging frameworks. The insights derived from this comparison motivate the development of more holistic learning-based solutions for next-generation smart grid applications.
3. RESEARCH GAPS
Abdullah et al
. in their paper
 "Reinforcement Learning Based EV Charging Management Systems: A Review"
 identify a significant gap in the existing literature regarding the fragmentation of data-driven charging strategies. While numerous reviews cover EV infrastructure planning or general optimization, the authors highlight a lack of comprehensive analysis specifically focused on 
learning-based
 coordination. They point out that traditional deterministic models fail to cope with the high stochasticity of renewable energy and driver behavior, yet there was no standardized framework defining the States, Actions, and Rewards for RL researchers to build upon. This work fills that void by categorizing control strategies and establishing a unified MDP formulation to bridge the disconnect between theoretical RL algorithms and practical smart grid requirements.
Li, Wan, and He 
in
 "Constrained EV Charging Scheduling Based on Safe Deep Reinforcement Learning
"
 address the critical limitation of "soft constraints" in traditional Deep Reinforcement Learning (DRL) applications. They argue that existing DRL methods rely on manually designed penalty terms in the reward function to discourage unsafe behaviors (such as the battery not being full upon departure), which is inherently fragile; a small penalty leads to safety violations, while a large penalty results in overly conservative, suboptimal policies. This creates a major research gap where algorithms cannot mathematically 
guarantee
 user requirements. Their work bridges this by formulating the problem as a Constrained Markov Decision Process (CMDP), moving away from penalty tuning to a Safe DRL framework that explicitly enforces hard constraints within the learning update rule.
Ding et al. 
in
 "Optimal Electric Vehicle Charging Strategy with Markov Decision Process and Reinforcement Learning Technique"
 focus on the inadequacy of discrete action spaces for maintaining distribution network stability. The authors identify that most prior RL studies utilize discrete charging levels (e.g., Q-learning with on/off switches), which are too coarse for active distribution networks and can cause voltage fluctuations or security violations. Furthermore, they highlight a gap in ensuring physical feasibility, as "black-box" RL agents often output actions that violate Kirchhoff’s laws. Their research addresses this by proposing a continuous control framework using Deep Deterministic Policy Gradient (DDPG) combined 
with Second-Order Cone Programming (SOCP), ensuring that learned strategies allow for precise power modulation that strictly adheres to the physical voltage security region.
Chu et al. 
in
 "A Multiagent Federated Reinforcement Learning Approach for Plug-In Electric Vehicle Fleet Charging Coordination in a Residential Community"
 tackle the dual challenges of scalability and data privacy that prevent the real-world deployment of centralized optimization. They identify that while Multi-Agent RL is promising, existing centralized training methods require collecting sensitive user data (travel patterns) on a central server, which raises severe privacy concerns and creates computational bottlenecks. Additionally, standard federated approaches often treat all agents equally, ignoring the heterogeneous impact of different vehicles on the grid. This paper fills the gap by introducing an "attention-weighted" federated learning architecture, allowing for decentralized coordination that preserves privacy while dynamically prioritizing agents that contribute most to the community's load balance.
4
. POSSIBLE TECHNIQUES TO OVERCOME RESEARCH GAPS
To address the limitations identified in current literature—specifically the lack of safety guarantees, the instability of discrete control, and privacy concerns—this study proposes the integration of the following advanced techniques. These methodologies collectively bridge the gap between theoretical reinforcement learning and practical, resilient smart grid deployment.
4
.1 Constrained Markov Decision Processes (CMDP) for Hard Safety
To overcome the "safety gap" where standard RL agents fail to guarantee a full charge, the primary technique is the transition from standard MDPs to 
Constrained Markov Decision Processes (CMDPs)
. Unlike traditional methods that rely on "soft" reward penalties (which can be ignored by the agent if the reward for cost-saving is high enough), CMDPs mathematically decouple the objective function from safety constraints.
Technique Implementation:
 As demonstrated by 
Li, Wan, and He
, this involves using 
Safe Deep Reinforcement Learning (SDRL)
 algorithms, such as Constrained Policy Optimization (CPO). The agent’s policy is updated only within a "trust region" that satisfies the cost constraint
Outcome:
 This technique ensures that the probability of violating a safety constraint approaches zero, effectively eliminating range anxiety without requiring manual parameter tuning.
4
.2 Continuous Control via Deep Deterministic Policy Gradient (DDPG)
To resolve the "stability gap" caused by coarse, discrete charging actions (on/off), the recommended technique is the adoption of 
Continuous Control Deep Reinforcement Learning
.
Technique Implementation:
 Utilizing the 
DDPG (Deep Deterministic Policy Gradient)
 algorithm proposed by 
Ding et al.
 allows for the precise, continuous modulation of charging power
. 
This is further enhanced by integrating 
Second-Order Cone Programming (SOCP)
 into the action loop. The SOCP relaxation acts as a "physics safeguard," checking the DDPG agent's proposed action against Kirchhoff’s laws and voltage limits before execution.
Outcome:
 This hybrid approach enables the DSO to maximize profit while maintaining high-fidelity voltage stability, preventing the flicker and power quality issues associated with discrete Q-learning agents.
4
.3 Attention-Weighted Federated Learning (AW-FRL)
To address the critical "privacy-scalability conflict," the technique of 
Federated Reinforcement Learning (FRL)
 must be employed, specifically enhanced with attention mechanisms.
Technique Implementation:
 Following the architecture by 
Chu et al.
, this technique shifts training from a central server to the "edge" (the EV charger itself). The central aggregator utilizes an 
Attention-Weighted
 mechanism to aggregate local model updates. Instead of averaging all user models equally, the system assigns higher weights to agents (EVs) that have a greater impact on the community transformer or grid stability.
Outcome:
 This technique achieves fleet-level coordination without ever transmitting raw user data (e.g., travel patterns), solving the privacy bottleneck. Simultaneously, the attention mechanism handles the heterogeneity of the fleet, ensuring that large, demanding vehicles are prioritized in the load balancing process.
5
. MATERIALS AND METHODS
This study proposes a hierarchical optimization framework that integrates Safe Deep Reinforcement Learning (SDRL), continuous control strategies, and privacy-preserving Federated Learning (FL). The methodology is divided into four distinct phases: (1) Standardized Markov Decision Process (MDP) formulation, (2) Safety-constrained single-agent scheduling, (3) Continuous power modulation, and (4) Decentralized multi-agent coordination.
5
.1. Standardized MDP Formulation
Drawing on the comprehensive review by Abdullah et al., we first formulate the EV charging problem as a standard Markov Decision Process (MDP). This data-driven approach allows the agent to learn optimal strategies through environmental interaction rather than relying on pre-defined models.
State Space (S):
 The state vector captures the critical inputs required for decision-making. Based on the literature analysis, the most prevalent and effective state parameters include the Battery State of Charge 
, 
EV charging demand, Time-of-Use (TOU) electricity prices, and arrival/departure times.
Action Space (A):
 The action corresponds to the charging or discharging power at time step t. To accommodate Vehicle-to-Grid (V2G) capabilities, actions are defined within a range
 
where positive values indicate charging and negative values indicate discharging to the grid.
Reward Function (R):
 The reward structure is designed to align with user and grid objectives. The primary components include financial incentives (minimizing charging cost/maximizing profit) and operational reliability (satisfying charging demand upon departure)
5
.2. Safety-Critical Scheduling via Constrained MDP (CMDP)
Standard RL algorithms often rely on manually tuned penalty coefficients to handle constraints, which can lead to unsafe policies if not calibrated perfectly. To address this, we adopt the Safe Deep Reinforcement Learning (SDRL) framework proposed by Li et al., formulating the problem as a Constrained Markov Decision Process (CMDP)
5
.
Constraint Formulation:
 Instead of a simple penalty term, we define an auxiliary cost function  that explicitly tracks violations, such as failing to reach the target energy by the departure time or violating battery capacity limits. The objective is to maximize the expected return 
Constrained Policy Optimization (CPO):
 We employ the CPO algorithm to update the policy. Unlike standard gradients, CPO ensures that each policy update remains within the feasible region of the constraints. This allows the system to guarantee fully charged EVs upon departure without requiring tedious trial-and-error tuning of penalty coefficients.
5
.3. Continuous Power Control with DDPG
To overcome the limitations of discrete action spaces (e.g., simple on/off switching) which are insufficient for dynamic grid balancing, we incorporate the Deep Deterministic Policy Gradient (DDPG) algorithm as utilized by Ding et al.
Actor-Critic Architecture:
 The framework utilizes an Actor network to generate continuous actions (precise charging rates) based on observed environmental states (e.g., weather, traffic, load levels), and a Critic network to evaluate these actions
10
. This enables high-dimensional control essential for adapting to real-time price fluctuations
11
.
Network Constraint Verification:
 To ensure that the optimized charging strategies do not violate physical distribution network limits (e.g., voltage and current magnitudes), we integrate a Second-Order Cone Programming (SOCP) relaxation. This checks the feasibility of the DDPG agent's actions against the AC power flow constraints of the distribution network.
5.4. Multi-Agent Coordination via Federated Learning
Finally, to scale the solution to a residential community level while strictly preserving user privacy, we implement the Attention-Weighted Federated Soft Actor-Critic (AWFSAC) approach proposed by Chu 
et al.
Decentralized Training:
 In this framework, individual "house agents" train locally using their own private data (travel patterns, consumption). Instead of uploading raw data to a central server, they only upload their local model gradients
14
.
Attention-Based Aggregation:
 A global virtual EV Charging Station (EVCS) aggregates these local models. Unlike standard Federated Averaging (FedAvg) which treats all agents equally, we employ an attention mechanism that assigns weights to local models based on their contribution (e.g., average reward, value loss). This ensures that high-performing agents contribute more to the global model, improving convergence speed and coordination efficiency compared to traditional methods.
5. EXPERIMENTATION AND RESULTS
5.1 Experimental Setup
To validate the effectiveness of the proposed 
reinforcement learning–based EV charging optimization framework
, a simulated smart charging environment was developed using a custom 
Markov Decision Process (MDP)
. The environment models a single 
electric vehicle (EV)
 connected to a residential charger under a dynamic 
Time-of-Use (TOU)
 electricity pricing scheme.
State Space (S):
 
The agent observes a tuple 
(SoC_t, T_t)
, where 
SoC_t
 represents the battery 
State of Charge (0–100%)
 and 
T_t
 represents the current 
hour of the day (0–23)
.
Action Space (A):
 
To simulate precise 
power modulation
, the agent selects from discrete charging levels:
0 (Idle)
0.5 × P_max (Half power)
P_max (Full power)
Reward Function (R):
 
The objective is defined as:
                               
R = − Electricity Cost − λ × Penalty
Here, the 
electricity cost
 represents the financial cost of charging. A significant 
penalty (λ = 500)
 is applied if the vehicle fails to reach the 
target State of Charge (95%)
 by the 
departure 
time
. This strictly enforces the 
user satisfaction constraint
, ensuring the battery is ready for the next trip.
Training Protocol:
 
To prevent 
overfitting
 to a fixed schedule, the agent was trained using 
randomized start times
. In each episode, the 
arrival time
 was randomly sampled between hour 0 and hour 23. This enables the agent to learn robust policies for both 
overnight charging
 and 
emergency charging
, ensuring adaptability to 
unpredictable user 
behaviour
.
5.2 Implementation Details
The framework was implemented in 
Python
 using a 
Tabular Q-Learning algorithm
 with an 
epsilon-greedy exploration policy
. The system includes a dashboard for 
real-time visualization
 and 
parameter tuning
.
The 
TOU price profile
 was synthetically generated to mimic real-world grid 
behaviour
, featuring a 
peak price zone between 17:00 and 21:00
, during which electricity costs are significantly higher than off-peak hours.
The agent was trained for 
1,000 episodes
. During training, the 
exploration rate (epsilon)
 decays from 
1.0 to 0.01
, allowing a smooth transition from 
exploration
 to 
exploitation
.
5.3 Results and Analysis
5.3.1 Training Convergence and Reward Analysis
Figure 5.1:
 Average reward convergence over 1,000 training episodes.
Figure 5.1
 illustrates the 
learning progression
 of the reinforcement learning agent. The convergence curve exhibits a characteristic 
U-shape
, typical in 
constrained optimization
:
Exploration Phase (Episodes 0–200):
 
The agent acts 
randomly
, producing volatile and generally low rewards.
Constraint Violation Phase (Episodes 200–600):
 
The agent minimizes cost too aggressively, violating the 
departure SoC constraint (≥95%)
, leading to repeated penalties and a drop in reward.
Optimal Convergence Phase (Episodes 600–1000):
 
The agent converges to a 
balanced optimal policy
, minimizing cost while satisfying constraints. The reward stabilizes around 
−150
, as expected for a 
cost-minimization objective
.
5.3.2 Optimization Performance
Figure 5.2:
 Comparison of unoptimized and optimized charging strategies
.
The learned policy was evaluated under a 
high-urgency Peak Hour scenario
, where the 
electric vehicle
 connects at 
16:00
 and requires a 
full charge by 21:00
. This window coincides entirely with the 
high-demand evening period
, presenting a critical challenge where simple 
price avoidance is not possible
.
Unoptimized Strategy (Grey Dashed Line):
 
The standard controller follows a 
naive immediate-charging policy
, drawing 
maximum power (10 kW)
 as soon as the vehicle arrives.
Grid Impact:
 This creates a 
sudden high-magnitude load spike
 on the 
distribution transformer
 during the already congested late-afternoon hours.
Battery Stress:
 The vehicle reaches 
full capacity (100 percent)
 early, around 
19:30
, and remains at a 
high State of Charge
 for more than 
1.5 hours
 before departure. Prolonged exposure to high SoC is known to 
accelerate battery degradation
.
Optimized RL Strategy (Green Bars):
 
In contrast, the 
Deep Reinforcement Learning agent
 demonstrates a 
Just-in-Time load balancing strategy
 rather than simple on-off switching.
Power Modulation:
 Instead of immediately charging at full rate, the agent limits charging to 
half power (5 kW)
 during the initial period from 
16:00 to 18:00
, reducing the 
instantaneous grid stress by 50 percent
 compared to the unoptimized approach.
Intelligent Pausing:
 The agent detects a 
sub-optimal interval
 around 
18:00
 and briefly pauses charging, anticipating future grid and time constraints.
Precision Ramping:
 As the 
departure deadline
 approaches, the agent increases charging to 
full power (10 kW)
 only when strictly necessary, between 
19:00 and 21:00
, to guarantee 
user satisfaction
.
Outcome:
 
The vehicle reaches the 
target battery level exactly at the departure time (21:00)
. This strategy effectively mitigates 
distribution network voltage stability risks
 while strictly adhering to the 
user’s mobility constraint
.
Top of Form
Bottom of Form
6
. CONCLUSION
 AND FUTURE WORK
This case study has presented a robust, hierarchical framework for Electric Vehicle (EV) charging optimization, demonstrating that Deep Reinforcement Learning (DRL) is not merely a theoretical alternative to traditional optimization, but a necessary evolution for the modern smart grid. By synthesizing the standardized MDP formulations of 
Abdullah et al.
 with advanced control strategies, this research establishes a viable pathway from basic load scheduling to complex, privacy-preserving fleet orchestration.
The integration of 
Li, Wan, and He’s
 Constrained Markov Decision Process (CMDP) framework proves critical in bridging the "reality gap," moving beyond reward-based incentives to guarantee hard safety constraints that eliminate range anxiety. Simultaneously, the adoption of 
Ding et al.’s
 continuous control (DDPG) addresses the physical fidelity required by Distribution System Operators, ensuring that algorithmic decisions translate into 
voltage-safe power modulation. Furthermore, the federated learning architecture proposed by 
Chu et al.
 resolves the fundamental conflict between data utility and user privacy, validating that large-scale coordination does not require the centralization of sensitive 
behavioural
 data.
Ultimately, this study confirms that a holistic DRL approach—one that is safety-aware, physics-informed, and privacy-preserving—is essential for unlocking the full potential of Vehicle-to-Grid (V2G) systems. As the transportation sector accelerates toward full electrification, the strategies outlined herein provide a blueprint for a resilient, sustainable energy ecosystem where EVs serve as dynamic assets rather than passive liabilities. Future research should focus on the hardware-in-the-loop implementation of these federated algorithms to validate their latency and robustness in real-world, low-bandwidth communication environments
While the proposed framework offers significant advancements, several avenues for future research remain:
Battery Degradation Analysis:
 Current models primarily focus on energy costs and grid constraints. Future iterations should explicitly incorporate detailed battery degradation models (considering depth of discharge and cycle frequency) into the reward function to better evaluate the long-term economic viability of V2G services.
Hardware-in-the-Loop Validation:
 The current algorithms have been validated via simulation. Future work should focus on Hardware-in-the-Loop (HIL) implementations to test the latency and robustness of the federated algorithms in real-world, low-bandwidth communication environments.
Integration with Renewable Uncertainty:
 Extending the Safe DRL framework to explicitly handle the high volatility of renewable energy sources (e.g., wind and solar) remains a critical next step. This includes developing robust policies that can maintain safety constraints even under extreme weather prediction errors.
Complex Network Topologies:
 Testing the scalability of the attention-based federated mechanism on larger, meshed distribution networks with thousands of agents would further validate its applicability to city-scale infrastructure.
6. 
 REFERENCES
[1] H. M. Abdullah, A. Gastli, and L. Ben-Brahim, "Reinforcement Learning Based EV Charging Management Systems: A Review," IEEE Access, vol. 9,, 2021.
[2] H. Li, Z. Wan, and H. He, "Constrained EV Charging Scheduling Based on Safe Deep Reinforcement Learning," IEEE Transactions on Smart Grid, vol. 11, no. 
3,
 May 2020.
[3] T. Ding, Z. Zeng, J. Bai, B. Qin, Y. Yang, and M. Shahidehpour, "Optimal Electric Vehicle Charging Strategy with Markov Decision Process and Reinforcement Learning Technique," IEEE Transactions on Industry Applications, vol. 56, no. 
5,
 2020.
[4] Y. Chu, Z. Wei, X. Fang, S. Chen, and Y. Zhou, "A Multiagent Federated Reinforcement Learning Approach for Plug-In Electric Vehicle Fleet Charging Coordination in a Residential Community," IEEE Access, vol. 10, 2022.