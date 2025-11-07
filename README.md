# Magic Wumpus World - Reinforcement Learning Project

## Overview

This project implements and evaluates various Temporal Difference (TD) control algorithms in a stochastic grid-world environment called the **Magic Wumpus World**. The environment is a 4×4 grid where an agent must navigate from the start cell (1,1) to the goal cell (4,4) while avoiding the Wumpus hazard that appears with probability `p` in non-safe cells.

## Project Structure

```
├── generate_mww.py          # Generates random MWW configuration
├── MWW.json                 # World configuration (p value and safe path)
├── MajicWumpusWorld.py      # Main environment implementation
├── Improved_Algorithm.py    # Enhanced Q-learning with UCB exploration
├── Project_Report.pdf       # Comprehensive analysis and results
└── requirements.txt         # Python dependencies
```

## Key Features

### Environment Specifications
- **Grid Size**: 4×4 cells
- **Start Position**: (1,1) - labeled 'A'
- **Goal Position**: (4,4) - labeled 'G'
- **Reward Structure**:
  - Step cost: -1 per move
  - Wumpus encounter: -100
  - Goal reward: -1
- **Safe Path**: Predefined hazard-free route from start to goal

### Implemented Algorithms
- **SARSA** (on-policy TD control)
- **Q-learning** (off-policy TD control)
- **Expected SARSA** (on-policy expectation)
- **Improved Q-learning** with UCB exploration (final implementation)

### Action Selection Strategies
- ε-greedy (constant and decaying)
- Optimistic initialization
- Upper Confidence Bound (UCB) with different exploration parameters

## Installation & Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate World Configuration**:
   ```bash
   python generate_mww.py
   ```
   This creates `MWW.json` with random `p` value and safe path.

## Usage

### Running the Improved Algorithm
```bash
python Improved_Algorithm.py
```

### Interactive Mode
```bash
python MajicWumpusWorld.py --interactive
```

### Custom World Configuration
Modify `MWW.json` to change:
- `p`: Wumpus appearance probability (0.10-0.50)
- `safe_path`: Hazard-free path from start to goal

## Algorithm Performance

### Optimal Configuration
- **Learning Rate (α)**: 0.10
- **Discount Factor (γ)**: 0.99
- **Exploration Strategy**: UCB with c=2

### Key Results
- The improved algorithm achieves near-optimal performance in ~150 episodes
- Significant runtime improvement (2.3× faster than baseline algorithms)
- Robust convergence detection using integer reward patterns

## Project Insights

### Key Findings
1. **Q-learning outperforms** on-policy methods in this environment
2. **UCB exploration** provides superior exploration-exploitation balance
3. **Hyperparameter tuning** is crucial, particularly learning rate (α)
4. **Integer-aware convergence detection** enables efficient training termination

### Unsuccessful Approaches
- High learning rates (α > 0.5) cause instability
- Low UCB exploration (c=1) leads to insufficient exploration
- Constant ε-greedy strategies result in suboptimal performance

## Report Contents

The `Project_Report.pdf` includes:
- Comprehensive algorithm comparisons
- Hyperparameter analysis (α and γ effects)
- Action selection strategy evaluations
- Regret and TD error analysis
- Improved algorithm design and justification
- Performance comparisons and conclusions

## Dependencies

- Python 3.6+
- NumPy
- Pandas
- Matplotlib
- Seaborn

## Authors

**Karan Sachan** (2022B1A70896G)  
CS F407 - Artificial Intelligence Course Project

## License

This project was developed as part of the CS F407 Artificial Intelligence course assignment.
