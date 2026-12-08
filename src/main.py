import numpy as np

from environment import InventoryEnv
from transition_model import estimate_transition_model
from dynamic_programming import policy_iteration, value_iteration, evaluate_policy


def main():
    np.random.seed(42)

    env = InventoryEnv()
    P_hat = estimate_transition_model(
        env,
        n_states=env.n_states,
        n_actions=env.n_actions,
        n_samples=300,
        seed=0,
    )

    _, policy_pi, history_pi = policy_iteration(
        P_hat,
        env.n_states,
        env.n_actions,
        gamma=0.95,
        env=env,
        n_test_episodes=30,
    )

    _, policy_vi, history_vi = value_iteration(
        P_hat,
        env.n_states,
        env.n_actions,
        gamma=0.95,
        theta=1e-4,
        max_iterations=500,
        env=env,
        n_test_episodes=30,
        print_every=20,
    )

    pi_mean, pi_std = evaluate_policy(env, policy_pi, n_episodes=30)
    vi_mean, vi_std = evaluate_policy(env, policy_vi, n_episodes=30)

    agreement = np.mean(policy_pi == policy_vi) * 100
    print(f"Policy Iteration: average reward {pi_mean:.2f}, std {pi_std:.2f}")
    print(f"Value Iteration:  average reward {vi_mean:.2f}, std {vi_std:.2f}")
    print(f"Policy agreement: {agreement:.1f}%")


if __name__ == "__main__":
    main()
