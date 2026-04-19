import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal

class Actor(nn.Module):
    """
    Continuous control Actor for DDPG/SAC logic.
    Inputs: State (SoC, Time, Price)
    Outputs: Precise action power (-1 to 1) represented via Normal Dist for SAC.
    """
    def __init__(self, state_dim=3, action_dim=1, max_action=1.0):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.mu = nn.Linear(128, action_dim)
        self.log_std = nn.Linear(128, action_dim)
        self.max_action = max_action

    def forward(self, state):
        # State normalization: SoC [0-100]->[0-1], Time [0-23]->[0-1], Price [0-0.5]->[0-1]
        norm_state = state.clone()
        norm_state[:, 0] = norm_state[:, 0] / 100.0
        norm_state[:, 1] = norm_state[:, 1] / 24.0
        norm_state[:, 2] = norm_state[:, 2] / 0.5
        
        x = self.net(norm_state)
        mu = self.mu(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, min=-20, max=2)
        return mu, log_std

    def sample(self, state):
        mu, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(mu, std)
        x_t = normal.rsample()  # for reparameterization trick (mean + std * N(0,1))
        y_t = torch.tanh(x_t)
        action = y_t * self.max_action
        log_prob = normal.log_prob(x_t)
        # Enforcing Action Bound
        log_prob -= torch.log(self.max_action * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob, torch.tanh(mu) * self.max_action

class Critic(nn.Module):
    """
    Critic Network (Twin Q-Networks) to evaluate State-Action Pairs.
    """
    def __init__(self, state_dim=3, action_dim=1):
        super(Critic, self).__init__()
        # Q1 architecture
        self.q1_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        # Q2 architecture
        self.q2_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state, action):
        norm_state = state.clone()
        norm_state[:, 0] = norm_state[:, 0] / 100.0
        norm_state[:, 1] = norm_state[:, 1] / 24.0
        norm_state[:, 2] = norm_state[:, 2] / 0.5
        
        xu = torch.cat([norm_state, action], 1)
        return self.q1_net(xu), self.q2_net(xu)
