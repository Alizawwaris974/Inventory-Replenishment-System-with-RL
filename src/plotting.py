import matplotlib.pyplot as plt
import numpy as np


def policy_slice(policy, env, P1_val=0, P2_val=0):
    iP1 = env.order_levels.index(P1_val)
    iP2 = env.order_levels.index(P2_val)
    grid = np.zeros((env.n_I, env.n_D), dtype=int)
    for iI in range(env.n_I):
        for iD in range(env.n_D):
            state = env.encode_state(iI, iD, iP1, iP2)
            grid[iI, iD] = env.order_levels[policy[state]]
    return grid


def plot_comparison(history_pi, history_vi, env):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history_pi["iteration"], history_pi["avg_test_reward"], marker="o", label="Policy Iteration")
    axes[0].fill_between(
        history_pi["iteration"],
        np.array(history_pi["avg_test_reward"]) - np.array(history_pi["std_test_reward"]),
        np.array(history_pi["avg_test_reward"]) + np.array(history_pi["std_test_reward"]),
        alpha=0.15,
    )
    axes[0].plot(history_vi["iteration"], history_vi["avg_test_reward"], marker="s", label="Value Iteration")
    axes[0].fill_between(
        history_vi["iteration"],
        np.array(history_vi["avg_test_reward"]) - np.array(history_vi["std_test_reward"]),
        np.array(history_vi["avg_test_reward"]) + np.array(history_vi["std_test_reward"]),
        alpha=0.15,
    )
    axes[0].set(xlabel="Iteration", ylabel="Average test-episode reward", title="Rewards per Iteration")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    pi_cumulative = np.cumsum(history_pi["runtime_sec"])
    vi_cumulative = np.cumsum(history_vi["runtime_sec"])
    axes[1].plot(history_pi["iteration"], pi_cumulative, marker="o", label="Policy Iteration")
    axes[1].plot(history_vi["iteration"], vi_cumulative, marker="s", label="Value Iteration")
    axes[1].set(xlabel="Iteration", ylabel="Cumulative running time (s)", title="Running Time")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    return fig


def plot_policy_slices(policy_pi, policy_vi, env):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, policy, title in zip(axes, [policy_pi, policy_vi], ["Policy Iteration", "Value Iteration"]):
        grid = policy_slice(policy, env)
        ax.imshow(grid, origin="upper", cmap="Blues", vmin=0, vmax=max(env.order_levels))
        ax.set_xticks(range(env.n_D), env.demand_levels)
        ax.set_yticks(range(env.n_I), env.inventory_levels)
        ax.set_xlabel("Most recent demand D_t")
        ax.set_ylabel("Current inventory I_t")
        ax.set_title(f"{title}\nOptimal order qty (pipeline empty)")
        for iI in range(env.n_I):
            for iD in range(env.n_D):
                ax.text(iD, iI, str(grid[iI, iD]), ha="center", va="center", color="black")
    plt.tight_layout()
    return fig
