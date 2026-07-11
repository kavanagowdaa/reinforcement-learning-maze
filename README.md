# Reinforcement Learning Maze

## Overview

Reinforcement Learning Maze is a Python-based project that demonstrates how a Q-Learning agent learns to navigate a procedurally generated maze through trial-and-error interactions. The project combines Reinforcement Learning, real-time visualization, and procedural maze generation to provide an interactive understanding of agent learning.

The maze is generated using the Depth-First Search (DFS) algorithm, while the agent learns an optimal navigation policy using the Q-Learning algorithm. The learning process is visualized in real time using Pygame, allowing users to observe exploration, convergence, and optimal path discovery.

---

## Features

- Q-Learning based Reinforcement Learning agent
- Procedural maze generation using Depth-First Search (DFS)
- Real-time Pygame visualization
- Animated agent movement
- Epsilon-greedy exploration strategy
- Reward-based learning
- Training statistics and convergence analysis
- Optimal path visualization
- Modular object-oriented implementation

---

## Technologies Used

### Programming Language

- Python

### Libraries

- NumPy
- Pygame
- Matplotlib

### Algorithms

- Q-Learning
- Depth-First Search (DFS)

---

## Reinforcement Learning Configuration

| Parameter | Value |
|-----------|------:|
| Learning Rate (α) | 0.1 |
| Discount Factor (γ) | 0.99 |
| Initial Epsilon | 1.0 |
| Epsilon Decay | 0.995 |
| Minimum Epsilon | 0.01 |
| Maximum Episodes | 100 |

---

## Reward System

| Action | Reward |
|---------|-------:|
| Reach Goal | +100 |
| Normal Step | -1 |
| Hit Wall | -50 |
| Idle | -0.1 |

---

## Project Architecture

```
reinforcement-learning-maze/
│
├── maze_rl.py
├── README.md
├── requirements.txt
├── LICENSE
├── screenshots/
├── results/
└── presentation.pdf
```

---

## Working Pipeline

1. Generate a random maze using DFS.
2. Initialize the Q-Learning agent.
3. Train the agent through multiple episodes.
4. Update Q-values using the Bellman Equation.
5. Reduce exploration rate using epsilon decay.
6. Learn the optimal navigation policy.
7. Visualize the learned path in real time.

---

## Results

The trained agent successfully learns the optimal path through repeated interaction with the environment.

### Performance

- Average Reward: **+72.4**
- Average Steps: **8.2**
- Success Rate: **98%**
- Convergence achieved after approximately **30–40 episodes**

---

## Installation

Clone the repository:

```bash
git clone https://github.com/kavanagowdaa/reinforcement-learning-maze.git
```

Move into the project directory:

```bash
cd reinforcement-learning-maze
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python maze_rl.py
```

---

## Future Enhancements

- Deep Q-Network (DQN) implementation
- Multiple reinforcement learning algorithms
- Dynamic obstacle generation
- Variable reward strategies
- Larger and more complex maze environments
- Performance comparison between RL algorithms
- Interactive GUI for parameter tuning

---

## Learning Outcomes

This project demonstrates practical understanding of:

- Reinforcement Learning fundamentals
- Q-Learning algorithm
- Exploration vs Exploitation
- Reward engineering
- Procedural maze generation
- Object-Oriented Programming
- Real-time visualization using Pygame
- Performance evaluation of RL agents

---

## Author

**Kavana B A**

B.Tech – Computer Science & Engineering (Artificial Intelligence & Machine Learning)

Presidency University

---

## License

This project is licensed under the MIT License.
