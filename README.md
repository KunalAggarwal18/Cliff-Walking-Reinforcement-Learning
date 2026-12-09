# Cliff Walking: SARSA vs Q-Learning

## 1. Problem Statement

Reinforcement Learning (RL) is a machine learning approach in which an agent learns to make decisions by interacting with an environment and receiving rewards or penalties.

In this project, the **Cliff Walking problem** is used to understand and compare two Temporal Difference (TD) Reinforcement Learning algorithms:

- SARSA (State-Action-Reward-State-Action)
- Q-Learning

The environment consists of a grid in which an agent must navigate from a starting position to a destination while avoiding a cliff.

The agent receives negative rewards for each step and a large penalty if it falls off the cliff.

**Objective:** Train an agent to reach the destination while maximizing its cumulative reward and avoiding the cliff.

## 2. Solution Approach

To solve the Cliff Walking problem, I implemented two Reinforcement Learning algorithms using Python and Gymnasium.

### A. SARSA (On-Policy Learning)

SARSA is an On-Policy Temporal Difference learning algorithm.

It updates its Q-values using the action actually selected by the current policy.

The update equation is:

\[
Q(s,a) \leftarrow Q(s,a)+\alpha[r+\gamma Q(s',a')-Q(s,a)]
\]

### B. Q-Learning (Off-Policy Learning)

Q-Learning is an Off-Policy Temporal Difference learning algorithm.

It updates its Q-values using the maximum estimated Q-value of the next state.

The update equation is:

\[
Q(s,a) \leftarrow Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
\]

Both algorithms use an epsilon-greedy strategy to balance exploration and exploitation.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Gymnasium
- Jupyter Notebook

## 4. Project Structure

```text
Cliff-Walking-Reinforcement-Learning/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── 01_sarsa.ipynb
│   ├── 02_q_learning.ipynb
│   ├── 03_comparison.ipynb
│   ├── sarsa_rewards.csv
│   └── q_learning_rewards.csv
│
└── results/
    ├── sarsa.png
    ├── q_learning.png
    ├── comparison.png
    └── comparison.txt
```

## 5. Results and Comparison

The performance of SARSA and Q-Learning was evaluated by recording the total reward obtained in each episode.

And for comparison 50-episode moving average was used to smooth the reward curves and understand the overall learning trends.

### SARSA Learning Curve

![SARSA Learning Curve](results/sarsa.png)

### Q-Learning Learning Curve

![Q-Learning Learning Curve](results/q_learning.png)

### SARSA vs Q-Learning

![Algorithm Comparison](results/comparison.png)

### Observations

**SARSA:**
- Demonstrates a relatively stable learning curve.
- Rewards mostly remain around -20 to -30 in this experiment.
- Learns a safer route by considering exploratory actions.

**Q-Learning:**
- Shows greater fluctuations in episode rewards.
- Experiences some significantly lower rewards.
- Its greedy learning target can favor a shorter route closer to the cliff.

**Overall Comparison:**

In this experiment, SARSA demonstrates more stable episode rewards than Q-Learning.

This illustrates an important difference between On-Policy and Off-Policy learning approaches.

## 6. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/KunalAggarwal18/Cliff-Walking-Reinforcement-Learning.git
```

### Step 2: Navigate to the project directory

```bash
cd Cliff-Walking-Reinforcement-Learning
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment (Windows)

```bash
.venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the notebooks

Open the notebooks folder in Jupyter Notebook or VS Code.

Recommended execution order:

1. `01_sarsa.ipynb`
2. `02_q_learning.ipynb`
3. `03_comparison.ipynb`

Run the first two notebooks to generate the reward CSV files, then run the comparison notebook to generate the comparison graph.

## 7. Key Learnings

Through this project, I explored:

- Fundamentals of Reinforcement Learning.
- Temporal Difference learning.
- On-Policy vs Off-Policy learning.
- Exploration vs Exploitation using epsilon-greedy.
- Q-table initialization and updates.
- Performance comparison using learning curves.

## 8. Conclusion

This project demonstrates the implementation and comparison of SARSA and Q-Learning in the Cliff Walking environment.

It highlights how different learning strategies influence an agent's behaviour, particularly when balancing exploration, reward maximization, and risk avoidance.

The experiment helped me understand the practical differences between On-Policy and Off-Policy Reinforcement Learning algorithms.

### Comparison Graph

![Comparison](results/comparison.png)
