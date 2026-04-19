import numpy as np

class QLearningAgent:
    """
    Q-Learning Agent.
    Learns to map States (SoC, Time) to optimal Actions (Charge Level).
    Ref: Section 5.2 Implementation Details.
    """
    def __init__(self, action_size=3, learning_rate=0.1, discount_factor=0.95, epsilon=1.0):
        self.q_table = {} # Dictionary to store Q-values
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.01
        self.action_size = action_size

    def get_q_value(self, state):
        """Returns Q-values for a state. Initializes if unknown."""
        state_key = tuple(state)
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_size)
        return self.q_table[state_key]

    def choose_action(self, state):
        """Epsilon-greedy action selection."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.action_size)
        return np.argmax(self.get_q_value(state))

    def update(self, state, action, reward, next_state):
        """Standard Q-Learning Update Rule."""
        current_q = self.get_q_value(state)[action]
        max_next_q = np.max(self.get_q_value(next_state))
        
        # Q(s,a) = Q(s,a) + lr * [R + gamma * max Q(s',a') - Q(s,a)]
        new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)
        self.q_table[tuple(state)][action] = new_q

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)