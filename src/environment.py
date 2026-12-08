import gymnasium as gym
from gymnasium import spaces
import numpy as np


class InventoryEnv(gym.Env):
    """Single-product inventory replenishment environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        inventory_levels=(0, 5, 10, 15, 20),
        demand_levels=(0, 5, 10),
        demand_probs=(0.3, 0.5, 0.2),
        order_levels=(0, 5, 10),
        c_h=1.0,
        c_o=2.0,
        c_s=10.0,
        I0=10,
        max_days=30,
    ):
        super().__init__()
        self.inventory_levels = list(inventory_levels)
        self.demand_levels = list(demand_levels)
        self.demand_probs = np.array(demand_probs, dtype=float)
        if not np.isclose(self.demand_probs.sum(), 1.0):
            raise ValueError("demand_probs must sum to 1")
        self.order_levels = list(order_levels)
        self.c_h = c_h
        self.c_o = c_o
        self.c_s = c_s
        self.I0 = I0
        self.max_days = max_days

        self.n_I = len(self.inventory_levels)
        self.n_D = len(self.demand_levels)
        self.n_P = len(self.order_levels)
        self.n_states = self.n_I * self.n_D * self.n_P * self.n_P
        self.n_actions = len(self.order_levels)

        self.observation_space = spaces.Discrete(self.n_states)
        self.action_space = spaces.Discrete(self.n_actions)

        self._iI = self._iD = self._iP1 = self._iP2 = 0
        self._day = 0
        self.np_random = None

    def encode_state(self, iI, iD, iP1, iP2):
        return ((iI * self.n_D + iD) * self.n_P + iP1) * self.n_P + iP2

    def decode_state(self, state):
        state, iP2 = divmod(state, self.n_P)
        state, iP1 = divmod(state, self.n_P)
        iI, iD = divmod(state, self.n_D)
        return iI, iD, iP1, iP2

    def decode_state_values(self, state):
        iI, iD, iP1, iP2 = self.decode_state(state)
        return (
            self.inventory_levels[iI],
            self.demand_levels[iD],
            self.order_levels[iP1],
            self.order_levels[iP2],
        )

    def _current_state_index(self):
        return self.encode_state(self._iI, self._iD, self._iP1, self._iP2)

    def set_state(self, state, day=0):
        """Force a state (used by model-estimation helpers)."""
        self._iI, self._iD, self._iP1, self._iP2 = self.decode_state(state)
        self._day = day
        return self._current_state_index()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.np_random = self.np_random
        iI0 = self.inventory_levels.index(self.I0)
        self._iI, self._iD, self._iP1, self._iP2 = iI0, 0, 0, 0
        self._day = 0
        return self._current_state_index(), {}

    def step(self, action):
        order_amt = self.order_levels[int(action)]
        I = self.inventory_levels[self._iI]
        P1 = self.order_levels[self._iP1]

        available = I + P1
        rng = self.np_random
        if rng is not None:
            demand = int(rng.choice(self.demand_levels, p=self.demand_probs))
        else:
            demand = int(np.random.choice(self.demand_levels, p=self.demand_probs))

        shortage = max(0, demand - available)
        next_I = int(np.clip(available - demand, 0, self.I_max))
        next_P1 = self._iP2
        next_P2 = self.order_levels.index(order_amt)
        next_D = demand

        reward = -(self.c_h * next_I + self.c_o * order_amt + self.c_s * shortage)

        self._iI = self.inventory_levels.index(next_I)
        self._iD = self.demand_levels.index(next_D)
        self._iP1 = next_P1
        self._iP2 = next_P2
        self._day += 1

        terminated = False
        truncated = self._day >= self.max_days
        info = {"shortage": shortage, "available": available, "demand": demand}
        return self._current_state_index(), reward, terminated, truncated, info

    @property
    def I_max(self):
        return max(self.inventory_levels)


def make_env(**kwargs):
    import gymnasium
    gymnasium.register(
        id="InventoryEnv-v0",
        entry_point="environment:InventoryEnv",
        kwargs=kwargs,
        max_episode_steps=kwargs.get("max_days", 30),
    )
    return gymnasium.make("InventoryEnv-v0", **kwargs).unwrapped
