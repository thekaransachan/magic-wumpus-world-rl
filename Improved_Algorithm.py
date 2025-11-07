#!/usr/bin/env python3
from MajicWumpusWorld import MagicWumpusWorld
import time
import math
import random

ACTIONS = ("Up", "Down", "Left", "Right")

class ImprovedQLearning:
    def __init__(self, alpha = 0.10, gamma = 0.99, c = 2):
        self.alpha = alpha  # Learning rate from optimal configuration
        self.gamma = gamma  # Discount factor from optimal configuration
        self.c = c          # UCB exploration parameter (c=2 performed better)
        
        # Data structures
        self.Q = {}          # Q-values: (state, action) -> value
        self.N = {}          # Visit counts: (state, action) -> count
        self.state_visits = {} # Total visits per state
        self.total_steps = 0
        self.best_reward_seen = -float('inf')
        
    def get_ucb_action(self, state):
        """Select action using Upper Confidence Bound strategy"""
        if state not in self.state_visits:
            # First visit to this state - initialize all actions
            for action in ACTIONS:
                self.Q[(state, action)] = 0  # Optimistic initialization
                self.N[(state, action)] = 0
            self.state_visits[state] = 0
            
        self.state_visits[state] += 1
        t = self.state_visits[state]
        
        best_action = None
        best_value = -float('inf')
        
        for action in ACTIONS:
            if self.N[(state, action)] == 0:
                # Never tried this action - high exploration bonus
                ucb_value = float('inf')
            else:
                # UCB formula: Q(s,a) + c * sqrt(ln(t) / N(s,a))
                exploration_bonus = self.c * math.sqrt(math.log(t) / self.N[(state, action)])
                ucb_value = self.Q[(state, action)] + exploration_bonus
            
            if ucb_value > best_value:
                best_value = ucb_value
                best_action = action
                
        return best_action
    
    def update_q_value(self, state, action, reward, next_state):
        """Update Q-value using Q-learning with the improved parameters"""
        # Initialize if needed
        if (state, action) not in self.Q:
            self.Q[(state, action)] = 0
            self.N[(state, action)] = 0
            
        self.N[(state, action)] += 1
        self.total_steps += 1
        
        # Q-learning update
        if next_state is None:  # Terminal state
            target = reward
        else:
            # Get max Q-value for next state
            max_next_q = -float('inf')
            for next_action in ACTIONS:
                q_val = self.Q.get((next_state, next_action), 0)
                if q_val > max_next_q:
                    max_next_q = q_val
            target = reward + self.gamma * max_next_q
            
        # Q-value update
        self.Q[(state, action)] += self.alpha * (target - self.Q[(state, action)])
        
        return abs(target - self.Q[(state, action)])  # Return TD error magnitude
    
    def has_converged(self, recent_rewards, episode):
        """Check if algorithm has converged based on recent performance"""
        if episode < 50:  # Minimum episodes for convergence check
            return False
            
        if len(recent_rewards) < 10:
            return False
            
        # Since rewards are integers, we can detect when we've found the optimal path
        current_reward = recent_rewards[-1]
        
        # Update best reward seen
        if current_reward > self.best_reward_seen:
            self.best_reward_seen = current_reward
        
        # Check if we've achieved consistent optimal performance
        # All recent rewards are the same integer value (indicating stable policy)
        all_same = all(r == recent_rewards[0] for r in recent_rewards)
        
        # Check if we've found what appears to be the optimal path
        # The optimal path reward is an integer, and if we consistently get the same
        # good reward, we've likely found the optimal path
        if all_same:
            # If we consistently get the same reward and it's reasonably good
            # (better than random exploration), we've likely converged
            consistent_reward = recent_rewards[0]
            
            # Convergence criteria:
            # 1. Consistent performance (all recent rewards identical)
            # 2. Good performance (better than -20 indicates finding some reasonable path)
            # 3. Sufficient training (at least 100 episodes)
            if consistent_reward > -20 and episode >= 100:
                return True
        
        # Alternative: if we've been training for a long time with no improvement
        no_improvement_episodes = 50
        if len(recent_rewards) >= no_improvement_episodes:
            recent_best = max(recent_rewards[-no_improvement_episodes:])
            if recent_best <= self.best_reward_seen and episode > 200:
                return True
        
        # Safety: don't run forever
        return episode > 10000

def main():
    mw = MagicWumpusWorld()
    agent = ImprovedQLearning()
    
    start_time = time.time()
    episode_rewards = []
    recent_rewards = []  # Store last 10 episodes' rewards
    
    for episode in range(1, 10000):  # Maximum episodes as safety
        state = mw.reset()
        episode_reward = 0
        episode_td_errors = []
        
        while state is not None:
            # Select action using UCB
            action = agent.get_ucb_action(state)
            
            # Take action
            reward, next_state = mw.TakeAction(action)
            episode_reward += reward
            
            # Update Q-value and track TD error
            td_error = agent.update_q_value(state, action, reward, next_state)
            episode_td_errors.append(td_error)
            
            state = next_state
        
        # Episode ended
        cumulative_reward, steps = mw.CumulativeRewardAndSteps()
        episode_rewards.append(cumulative_reward)
        
        # Maintain sliding window of recent rewards
        recent_rewards.append(cumulative_reward)
        if len(recent_rewards) > 10:
            recent_rewards.pop(0)
        
        # Check convergence
        if agent.has_converged(recent_rewards, episode):
            break
            
        # Time limit safety
        if time.time() - start_time > 40:  # Stop at 40 seconds to be safe
            break
    
    # Calculate final results
    time_taken = time.time() - start_time
    
    if len(recent_rewards) >= 10:
        mean_cumulative_reward = sum(recent_rewards) / len(recent_rewards)
    else:
        mean_cumulative_reward = sum(episode_rewards[-10:]) / min(10, len(episode_rewards))
    
    # Format output as specified
    print(f"Mean cumulative reward in the last 10 episodes : {mean_cumulative_reward:.4f}")
    print(f"Time taken by the algorithm : {time_taken:.4f} Seconds")

if __name__ == '__main__':
    main()