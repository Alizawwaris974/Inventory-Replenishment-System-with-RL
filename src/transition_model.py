import numpy as np
from collections import defaultdict


def estimate_transition_model(env, n_states, n_actions, n_samples=300, seed=0):
    """Monte Carlo estimate of P[s][a] = [(prob, next_state, reward, done)]."""
    rng = np.random.default_rng(seed)
    P = defaultdict(lambda: defaultdict(list))

    for s in range(n_states):
        for action in range(n_actions):
            outcomes = defaultdict(lambda: [0, 0.0])
            for _ in range(n_samples):
                env.set_state(s)
                env.np_random = np.random.default_rng(int(rng.integers(1e9)))
                next_s, reward, terminated, truncated, _ = env.step(action)
                key = next_s
                outcomes[key][0] += 1
                outcomes[key][1] += reward

            total = sum(count for count, _ in outcomes.values())
            P[s][action] = [
                (count / total, next_s, reward_sum / count, False)
                for next_s, (count, reward_sum) in outcomes.items()
            ]
    return P
