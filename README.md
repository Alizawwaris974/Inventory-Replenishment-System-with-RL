# Inventory Replenishment System with Reinforcement Learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

A reinforcement-learning and dynamic-programming project for optimizing inventory replenishment decisions under stochastic demand and supplier lead time.

The project compares **Policy Iteration** and **Value Iteration** on a custom Gymnasium environment and includes a Jupyter Notebook containing the original assignment implementation.

## Overview

The environment models a single inventory item over a 30-day episode. At each step, the agent chooses an order quantity while accounting for:

- Stochastic daily demand: `0`, `5`, or `10` units
- A two-day replenishment pipeline
- Holding cost for remaining inventory
- Ordering cost for replenishment
- Stockout cost for unmet demand
- A maximum inventory level

The agent's objective is to select actions that minimize cumulative costs (equivalently, maximize negative-cost rewards).

## Environment

The state is represented by:

- Current inventory
- Most recent demand
- The next replenishment order in the pipeline
- The order placed two periods earlier

With the default settings:

| Parameter | Default | Description |
|---|---:|---|
| Inventory levels | `0, 5, 10, 15, 20` | Discrete inventory states |
| Demand levels | `0, 5, 10` | Possible daily demand values |
| Demand probabilities | `0.3, 0.5, 0.2` | Probability of each demand level |
| Order levels | `0, 5, 10` | Available order quantities |
| Holding cost | `1.0` | Cost per remaining unit |
| Ordering cost | `2.0` | Cost per unit ordered |
| Stockout cost | `10.0` | Cost per unit of unmet demand |
| Initial inventory | `10` | Inventory at episode start |
| Episode length | `30` days | Maximum episode duration |

The reward is calculated as:

```text
reward = -(holding_cost × ending_inventory
           + ordering_cost × order_quantity
           + stockout_cost × shortage)
```

## Algorithms

### Monte Carlo Transition Estimation

`src/transition_model.py` estimates the environment transition probabilities from sampled outcomes. This produces a transition model suitable for planning algorithms:

```text
(state, action) -> [(probability, next_state, average_reward, done)]
```

### Policy Iteration

`src/dynamic_programming.py` implements policy evaluation and policy improvement until the policy becomes stable.

### Value Iteration

The same module implements value iteration, updating state values iteratively until the maximum change falls below a configured threshold.

Both algorithms use a discount factor of `0.95` and are evaluated on 30 simulated episodes.

## Project Structure

```text
.
├── rl-assignment-1.ipynb       # Original notebook implementation
├── src/
│   ├── main.py                 # Runs the transition model and both algorithms
│   ├── environment.py          # Gymnasium inventory environment
│   ├── transition_model.py     # Monte Carlo transition estimation
│   ├── dynamic_programming.py  # Policy and value iteration implementations
│   └── plotting.py             # Reward, runtime, and policy visualizations
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md
```

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/Alizawwaris974/Inventory-Replenishment-System-with-RL.git
cd Inventory-Replenishment-System-with-RL
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Run the dynamic-programming comparison:

```bash
python src/main.py
```

The script prints the mean reward and standard deviation for each learned policy, along with the percentage of states where both algorithms agree.

Open the notebook for the original interactive implementation:

```bash
jupyter notebook rl-assignment-1.ipynb
```

## Visualization

`src/plotting.py` provides plotting utilities for:

- Average test reward by iteration
- Cumulative runtime for both algorithms
- Optimal order-quantity policy slices for the two methods

## Dependencies

- [Gymnasium](https://gymnasium.farama.org/) — reinforcement-learning environment API
- [NumPy](https://numpy.org/) — numerical computations
- [Matplotlib](https://matplotlib.org/) — visualization

## License

This project is licensed under the [MIT License](LICENSE).
