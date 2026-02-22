# teammates
# b63da12e-023e-11eb-9574-ea7484399335
# 30e9216c-30fd-4043-94d0-fd08f799e1d1

#!/usr/bin/env python3
import argparse

import gymnasium as gym
import numpy as np
import torch

import rl_utils

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--recodex", default=False, action="store_true", help="Running in ReCodEx")
parser.add_argument("--render_each", default=0, type=int, help="Render some episodes.")
parser.add_argument("--seed", default=None, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# For these and any other arguments you add, ReCodEx will keep your default value.
parser.add_argument("--batch_size", default=10, type=int, help="Batch size.")
parser.add_argument("--episodes", default=1000, type=int, help="Training episodes.")
parser.add_argument("--hidden_layer_size", default=64, type=int, help="Size of hidden layer.")
parser.add_argument("--learning_rate", default=0.03, type=float, help="Learning rate.")


class PolicyNetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_layer_size, output_size):
        super(PolicyNetwork, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_layer_size)
        self.fc2 = torch.nn.Linear(hidden_layer_size, output_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class BaselineNetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_layer_size):
        super(BaselineNetwork, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_layer_size)
        self.fc2 = torch.nn.Linear(hidden_layer_size, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class Agent:
    # Use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, env: rl_utils.EvaluationEnv, args: argparse.Namespace) -> None:
        # TODO: Create a suitable policy model. The predict method assumes
        # it is stored as `self._model` and that it returns logits.
        #
        # Apart from the policy network defined in `reinforce` assignment, you
        # also need a value network for computing the baseline, returning
        # a single output with no activation.
        #
        # Using Adam optimizer with the given `args.learning_rate` for both models
        # is a good default.
        self.env = env
        self.args = args
        self._model = PolicyNetwork(env.observation_space.shape[0], args.hidden_layer_size, env.action_space.n).to(self.device)
        self._baseline_model = BaselineNetwork(env.observation_space.shape[0], args.hidden_layer_size).to(self.device)
        self._optimizer = torch.optim.Adam(self._model.parameters(), lr=args.learning_rate)
        self._baseline_optimizer = torch.optim.Adam(self._baseline_model.parameters(), lr=args.learning_rate)


    # The `rl_utils.typed_torch_function` automatically converts input arguments
    # to PyTorch tensors of given type, and converts the result to a NumPy array.
    @rl_utils.typed_torch_function(device, torch.float32, torch.int64, torch.float32)
    def train(self, states: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor) -> None:
        # TODO: Perform training.
        # You should:
        # - compute the predicted baseline using the baseline model,
        # - train the policy model, using `returns` - `predicted_baseline` as
        #   advantage estimate,
        # - train the baseline model to predict `returns`.
        #
        # Note that predicting returns in 0-500 range is challenging for the network, given
        # that the default initialization tries to keep variance -- it is helpful for the
        # network if you predict returns in a smaller range.
        predicted_baseline = self._baseline_model(states).squeeze()

        # Calculate advantages
        advantages = returns - predicted_baseline

        # Compute policy loss
        logits = self._model(states)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        selected_log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze()

        policy_loss = -(selected_log_probs * advantages.detach()).mean()

        # Compute baseline loss
        baseline_loss = torch.nn.functional.mse_loss(predicted_baseline, returns)

        # Perform the optimization step
        self._optimizer.zero_grad()
        policy_loss.backward()
        self._optimizer.step()

        self._baseline_optimizer.zero_grad()
        baseline_loss.backward()
        self._baseline_optimizer.step()

    @rl_utils.typed_torch_function(device, torch.float32)
    def predict(self, states: torch.Tensor) -> np.ndarray:
        self._model.eval()
        with torch.no_grad():
            logits = self._model(states)
            policy = torch.nn.functional.softmax(logits, dim=-1)
            return policy


def main(env: rl_utils.EvaluationEnv, args: argparse.Namespace) -> None:
    # Set random seeds and the number of threads
    np.random.seed(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)

    # Construct the agent
    agent = Agent(env, args)

    # Training
    for _ in range(args.episodes // args.batch_size):
        batch_states, batch_actions, batch_returns = [], [], []
        for _ in range(args.batch_size):
            # Perform episode
            states, actions, rewards = [], [], []
            state, done = env.reset()[0], False
            while not done:
                # TODO(reinforce): Choose `action` according to probabilities
                # distribution (see `np.random.choice`), which you
                # can compute using `agent.predict` and current `state`.
                action_probs = agent.predict(np.array([state], dtype=np.float32))[0]
                action = np.random.choice(len(action_probs), p=action_probs)

                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                states.append(state)
                actions.append(action)
                rewards.append(reward)

                state = next_state

                # Compute returns by summing rewards
            returns = []
            G = 0
            for reward in reversed(rewards):
                G = reward + 0.99 * G
                returns.insert(0, G)

            returns = (np.array(returns) - np.mean(returns)) / (np.std(returns) + 1e-8)

            # Add states, actions and returns to the training batch
            batch_states.extend(states)
            batch_actions.extend(actions)
            batch_returns.extend(returns)

        # Train using the generated batch
        agent.train(np.array(batch_states, dtype=np.float32),
                    np.array(batch_actions, dtype=np.int64),
                    np.array(batch_returns, dtype=np.float32))
            # TODO(reinforce): Compute returns by summing rewards.

            # TODO(reinforce): Add states, actions and returns to the training batch

        # TODO(reinforce): Train using the generated batch.

    # Final evaluation
    while True:
        state, done = env.reset(start_evaluation=True)[0], False
        while not done:
            # TODO(reinforce): Choose a greedy action
            action_probs = agent.predict(np.array([state], dtype=np.float32))[0]
            action = np.argmax(action_probs)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)

    # Create the environment
    env = rl_utils.EvaluationEnv(gym.make("CartPole-v1"), args.seed, args.render_each)

    main(globals().pop("env"), globals().pop("args"))
