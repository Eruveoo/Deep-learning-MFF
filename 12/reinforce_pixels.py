# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1

#!/usr/bin/env python3
import argparse
import os

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import cart_pole_pixels_environment
import rl_utils
cart_pole_pixels_environment.register()

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.


# Define the policy network
class PolicyNetwork(nn.Module):
    def __init__(self, num_actions):
        super(PolicyNetwork, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=2)
        self.fc1 = nn.Linear(32 * 9 * 9, 256)
        self.fc2 = nn.Linear(256, num_actions)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = torch.tanh(self.fc1(x))
        return torch.softmax(self.fc2(x), dim=1)


def main(env: rl_utils.EvaluationEnv, args: argparse.Namespace) -> None:
    # Set random seeds and the number of threads
    np.random.seed(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_actions = env.action_space.n
    policy_net = PolicyNetwork(num_actions).to(device)
    optimizer = optim.Adam(policy_net.parameters(), lr=1e-4)

    # Assuming you have pre-trained your agent locally, perform only evaluation in ReCodEx
    if args.recodex:
        # TODO: Load the agent
        # Load the agent
        policy_net.load_state_dict(torch.load("reinforce_pixels_agent.pth", map_location=device))
        policy_net.eval()

        # Final evaluation
        while True:
            state, done = env.reset(start_evaluation=True)[0], False
            while not done:
                # TODO: Choose an action
                state = np.transpose(state, (2, 0, 1))
                state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    action_probabilities = policy_net(state)
                action = torch.argmax(action_probabilities).item()
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated


    # TODO: Perform training
    else:
        def select_action(state):
            state = np.transpose(state, (2, 0, 1))
            state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                action_probabilities = policy_net(state)

            # Debugging output
            #print(f"Action probabilities: {action_probabilities}")
            if torch.any(action_probabilities != action_probabilities):
                raise ValueError("Action probabilities contain NaNs")

            action = torch.multinomial(action_probabilities, num_samples=1).item()
            return action

        def train_step(episode_states, episode_actions, episode_rewards):
            R = 0
            returns = []
            for r in reversed(episode_rewards):
                R = r + 0.99 * R
                returns.insert(0, R)
            returns = torch.tensor(returns, dtype=torch.float32, device=device)
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

            episode_states = torch.tensor(episode_states, dtype=torch.float32, device=device)
            episode_actions = torch.tensor(episode_actions, dtype=torch.int64, device=device)

            optimizer.zero_grad()
            log_probs = torch.log(policy_net(episode_states))
            selected_log_probs = log_probs[range(len(episode_actions)), episode_actions]
            loss = -torch.sum(selected_log_probs * returns)
            loss.backward()
            optimizer.step()

        for episode in range(1000):
            state, done = env.reset()[0], False
            episode_states, episode_actions, episode_rewards = [], [], []

            while not done:
                action = select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                state = np.transpose(state, (2, 0, 1))
                episode_states.append(state)
                episode_actions.append(action)
                episode_rewards.append(reward)

                state = next_state

            train_step(episode_states, episode_actions, episode_rewards)

            if episode % 10 == 0:
                print(f"Episode {episode} completed")

        torch.save(policy_net.state_dict(), "reinforce_pixels_agent.pth")


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    env = rl_utils.EvaluationEnv(gym.make("CartPolePixels-v1"), args.seed, args.render_each)

    main(globals().pop("env"), globals().pop("args"))
