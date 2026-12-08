import numpy as np
import time


def greedy_policy_from_V(V, P, n_states, n_actions, gamma):
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        action_values = np.zeros(n_actions)
        for action in range(n_actions):
            for prob, next_s, reward, done in P[s][action]:
                continuation = 0.0 if done else gamma * V[next_s]
                action_values[action] += prob * (reward + continuation)
        policy[s] = int(np.argmax(action_values))
    return policy


def evaluate_policy(env, policy, n_episodes=30, max_days=None):
    if max_days is None:
        max_days = env.max_days

    totals = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0.0
        for _ in range(max_days):
            state, reward, terminated, truncated, _ = env.step(policy[state])
            episode_reward += reward
            if terminated or truncated:
                break
        totals.append(episode_reward)
    return float(np.mean(totals)), float(np.std(totals))


def policy_iteration(P, n_states, n_actions, gamma=0.95, eval_theta=1e-6,
                     eval_max_sweeps=1000, max_iterations=50,
                     env=None, n_test_episodes=30):
    V = np.zeros(n_states)
    policy = np.zeros(n_states, dtype=int)
    history = {"iteration": [], "runtime_sec": [],
               "avg_test_reward": [], "std_test_reward": []}

    for iteration in range(1, max_iterations + 1):
        start = time.perf_counter()

        for _ in range(eval_max_sweeps):
            delta = 0.0
            V_new = V.copy()
            for s in range(n_states):
                action = policy[s]
                value = 0.0
                for prob, next_s, reward, done in P[s][action]:
                    continuation = 0.0 if done else gamma * V[next_s]
                    value += prob * (reward + continuation)
                V_new[s] = value
                delta = max(delta, abs(V_new[s] - V[s]))
            V = V_new
            if delta < eval_theta:
                break

        policy_stable = True
        new_policy = policy.copy()
        for s in range(n_states):
            action_values = np.zeros(n_actions)
            for action in range(n_actions):
                for prob, next_s, reward, done in P[s][action]:
                    continuation = 0.0 if done else gamma * V[next_s]
                    action_values[action] += prob * (reward + continuation)
            best_action = int(np.argmax(action_values))
            if best_action != policy[s]:
                policy_stable = False
            new_policy[s] = best_action
        policy = new_policy

        elapsed = time.perf_counter() - start
        avg_r, std_r = evaluate_policy(env, policy, n_test_episodes) if env else (np.nan, np.nan)
        history["iteration"].append(iteration)
        history["runtime_sec"].append(elapsed)
        history["avg_test_reward"].append(avg_r)
        history["std_test_reward"].append(std_r)
        if policy_stable:
            break

    return V, policy, history


def value_iteration(P, n_states, n_actions, gamma=0.95, theta=1e-4,
                    max_iterations=500, env=None, n_test_episodes=30,
                    print_every=20):
    V = np.zeros(n_states)
    history = {"iteration": [], "runtime_sec": [],
               "avg_test_reward": [], "std_test_reward": []}

    converged = False
    for iteration in range(1, max_iterations + 1):
        start = time.perf_counter()
        V_new = np.zeros_like(V)

        for s in range(n_states):
            action_values = np.zeros(n_actions)
            for action in range(n_actions):
                for prob, next_s, reward, done in P[s][action]:
                    continuation = 0.0 if done else gamma * V[next_s]
                    action_values[action] += prob * (reward + continuation)
            V_new[s] = np.max(action_values)

        delta = float(np.max(np.abs(V_new - V)))
        V = V_new
        elapsed = time.perf_counter() - start

        policy = greedy_policy_from_V(V, P, n_states, n_actions, gamma)
        avg_r, std_r = evaluate_policy(env, policy, n_test_episodes) if env else (np.nan, np.nan)
        history["iteration"].append(iteration)
        history["runtime_sec"].append(elapsed)
        history["avg_test_reward"].append(avg_r)
        history["std_test_reward"].append(std_r)

        if iteration % print_every == 0 or delta < theta:
            print(f"[VI] iter {iteration:3d} | delta {delta:.6f} | avg test reward {avg_r:.2f}")
        if delta < theta:
            converged = True
            break

    if not converged:
        print(f"Value Iteration did not converge within {max_iterations} sweeps.")

    policy_vi = greedy_policy_from_V(V, P, n_states, n_actions, gamma)
    return V, policy_vi, history
