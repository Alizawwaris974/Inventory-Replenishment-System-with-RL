# Inventory Replenishment with Reinforcement Learning

This project converts the notebook into individual Python modules.

## Modules

- `src/environment.py`: Gymnasium inventory environment.
- `src/transition_model.py`: Monte Carlo transition-model estimation.
- `src/dynamic_programming.py`: Policy iteration and value iteration.
- `src/plotting.py`: Reward, runtime, and policy visualizations.
- `src/main.py`: Runs both algorithms and compares them.

## Run

```bash
pip install -r requirements.txt
python src/main.py
```

The environment models a 2-day lead time, stochastic demand, holding cost, ordering cost, and stockout cost.
