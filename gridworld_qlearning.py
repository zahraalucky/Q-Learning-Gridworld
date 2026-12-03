"""Tabular PyTorch Q-learning on a deterministic 6×6 Grid World."""
import csv
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.colors import ListedColormap

SIZE = 6
START, GOAL = (0, 0), (5, 5)
WALLS = {(0, 3), (1, 1), (1, 3), (2, 3), (3, 1), (3, 4), (4, 2)}
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
SEEDS = (11, 22, 33, 44, 55)
EPISODES, LIMIT = 400, 100
BASELINE = (0.5, 0.95)
OUTPUT = Path(__file__).resolve().parent / "results"


def step(state, action):
    """Return the next state, reward, and goal-termination flag."""
    dr, dc = MOVES[action]
    row, col = state[0] + dr, state[1] + dc
    candidate = (row, col)
    if not (0 <= row < SIZE and 0 <= col < SIZE) or candidate in WALLS:
        return state, -3, False
    if candidate == GOAL:
        return candidate, 20, True
    return candidate, -1, False


def train(alpha, gamma, seed):
    rng = Random(seed)
    q = torch.zeros((SIZE, SIZE, len(MOVES)), dtype=torch.float64)
    history = []
    for episode in range(EPISODES):
        epsilon = max(0.05, 1 - episode / 250)
        state, total = START, 0
        for length in range(1, LIMIT + 1):
            values = q[state]
            if rng.random() < epsilon:
                action = rng.randrange(len(MOVES))
            else:
                ties = (values == values.max()).nonzero(as_tuple=True)[0].tolist()
                action = rng.choice(ties)
            following, reward, goal = step(state, action)
            target = reward
            if not goal:
                # The step cap truncates sampling. Only the goal is terminal.
                target += gamma * q[following].max().item()
            index = (*state, action)
            q[index] += alpha * (target - q[index])
            state = following
            total += reward
            if goal:
                break
        history.append((episode + 1, epsilon, total, length, goal))
    return q, history


def evaluate(q):
    state, total = START, 0
    path = [state]
    for _ in range(LIMIT):
        action = q[state].argmax().item()
        state, reward, goal = step(state, action)
        path.append(state)
        total += reward
        if goal:
            break
    return path, total, goal


def plot_path(path, reward):
    grid = [[int((row, col) in WALLS) for col in range(SIZE)] for row in range(SIZE)]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid, cmap=ListedColormap(["#f6f8fc", "#334155"]), vmin=0, vmax=1)
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        ax.annotate("", (c2, r2), (c1, r1),
                    arrowprops={"arrowstyle": "->", "color": "#087e8b", "lw": 2.4,
                                "shrinkA": 10, "shrinkB": 10})
    for (row, col), label in [(START, "S"), (GOAL, "G")]:
        ax.text(col, row, label, ha="center", va="center", weight="bold", color="#073b4c")
    ax.set(xticks=range(SIZE), yticks=range(SIZE), xlabel="Column", ylabel="Row",
           title=f"Greedy policy · {len(path)-1} steps · total reward {reward}")
    borders = [i - 0.5 for i in range(SIZE + 1)]
    ax.set_xticks(borders, minor=True)
    ax.set_yticks(borders, minor=True)
    ax.grid(which="minor", color="#cbd5e1")
    fig.tight_layout()
    fig.savefig(OUTPUT / "learned_path.png", dpi=175)
    plt.close(fig)


def write_csv(name, headers, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(exist_ok=True)
    raw, summary = [], []
    fig, (episode_ax, comparison_ax) = plt.subplots(1, 2, figsize=(13, 4.8))
    for alpha, gamma in product((0.1, 0.5, 0.9), (0.5, 0.8, 0.95)):
        runs, greedy_steps = [], []
        for seed in SEEDS:
            q, history = train(alpha, gamma, seed)
            path, reward, goal = evaluate(q)
            runs.append(history)
            raw.extend((alpha, gamma, seed, *record) for record in history)
            if goal:
                greedy_steps.append(len(path) - 1)
            if (alpha, gamma) == BASELINE and seed == SEEDS[0]:
                assert goal and len(path) == 11 and reward == 11
                plot_path(path, reward)
                write_csv("learned_path.csv", ("step", "row", "column"),
                          ((i, *state) for i, state in enumerate(path)))
                episode_ax.plot(range(1, EPISODES + 1), [r[2] for r in history], lw=0.85)
        per_episode = [mean(r[2] for r in records) for records in zip(*runs)]
        window = 20
        smoothed = [mean(per_episode[i-window:i]) for i in range(window, EPISODES + 1)]
        comparison_ax.plot(range(window, EPISODES + 1), smoothed, label=f"α={alpha}, γ={gamma}")
        late = [record for history in runs for record in history[-50:]]
        summary.append((alpha, gamma, len(greedy_steps), mean(greedy_steps) if greedy_steps else "",
                        sum(s == 10 for s in greedy_steps), round(mean(per_episode[:50]), 3),
                        round(mean(r[2] for r in late), 3), round(100 * mean(r[4] for r in late), 2)))

    episode_ax.set_title("Episode rewards · α=0.5, γ=0.95, seed 11")
    comparison_ax.set_title("Mean of 5 seeds · 20-episode moving average")
    comparison_ax.legend(ncols=2, fontsize=8)
    for ax in (episode_ax, comparison_ax):
        ax.set(xlabel="Episode", ylabel="Total reward")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "episode_rewards.png", dpi=175)
    plt.close(fig)
    write_csv("episode_data.csv", ("alpha", "gamma", "seed", "episode", "epsilon", "reward", "steps", "goal"), raw)
    write_csv("summary.csv", ("alpha", "gamma", "greedy_goals_of_5", "mean_successful_greedy_steps",
                             "shortest_paths_of_5", "avg_reward_first_50", "avg_reward_last_50",
                             "training_goal_pct_last_50"), summary)
    print((OUTPUT / "summary.csv").read_text())


if __name__ == "__main__":
    main()
