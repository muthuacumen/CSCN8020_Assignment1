"""Logging and plotting helpers shared by the notebook.

* ``setup_logger`` creates the assignment's log file (a graded feature):
  every agent writes its start/end time, parameters, sweep/episode
  progress, and final results there.
* The plotting helpers draw the value-function heatmaps and policy-arrow
  grids used in Problems 3 and 4.
"""

import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ----------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------
def setup_logger(log_path="logs/sample_execution.log", name="cscn8020a1",
                 overwrite=True):
    """Create (or fetch) the assignment logger writing to ``log_path``.

    Each line is timestamped, so the log doubles as a record of algorithm
    start/end times. ``overwrite=True`` starts a fresh file per notebook
    run, keeping the committed log small and readable.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()          # avoid duplicate handlers on re-run
    handler = logging.FileHandler(log_path, mode="w" if overwrite else "a",
                                  encoding="utf-8")
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False         # keep notebook output clean
    return logger


def show_log_tail(log_path="logs/sample_execution.log", lines=15):
    """Print the last few log lines inside the notebook as evidence."""
    with open(log_path, encoding="utf-8") as f:
        tail = f.readlines()[-lines:]
    print(f"--- last {len(tail)} lines of {log_path} ---")
    print("".join(tail))


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def plot_value_function(V, title, ax=None, grey_states=(), goal_state=None,
                        fmt=".2f"):
    """Heatmap of a value function with grey/goal cells outlined."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(V, annot=True, fmt=fmt, cmap="RdYlGn", center=0,
                linewidths=0.5, linecolor="white", cbar=True, ax=ax,
                annot_kws={"fontsize": 11})
    # Outline the special cells so they are easy to spot
    for (i, j) in grey_states:
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False,
                                   edgecolor="dimgray", lw=3))
    if goal_state is not None:
        gi, gj = goal_state
        ax.add_patch(plt.Rectangle((gj, gi), 1, 1, fill=False,
                                   edgecolor="blue", lw=3))
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("column j")
    ax.set_ylabel("row i")
    return ax


def plot_policy(arrows, title, ax=None, grey_states=(), goal_state=None):
    """Grid of policy arrows (ties show multiple arrows in one cell)."""
    arrows = np.asarray(arrows, dtype=object)
    size = arrows.shape[0]
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.invert_yaxis()                    # row 0 on top, like a matrix
    ax.set_xticks(range(size + 1))
    ax.set_yticks(range(size + 1))
    ax.grid(True, color="lightgray")
    ax.set_aspect("equal")
    for i in range(size):
        for j in range(size):
            cell = str(arrows[i, j])
            color = "blue" if cell == "G" else "black"
            if (i, j) in set(grey_states):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color="lightgray"))
            if goal_state is not None and (i, j) == tuple(goal_state):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color="lightgreen"))
            ax.text(j + 0.5, i + 0.5, cell, ha="center", va="center",
                    fontsize=16, color=color)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("column j")
    ax.set_ylabel("row i")
    return ax


def value_function_table(V, caption=""):
    """Value function as a labelled pandas DataFrame (nice in notebooks)."""
    size = V.shape[0]
    df = pd.DataFrame(V,
                      index=[f"row {i}" for i in range(size)],
                      columns=[f"col {j}" for j in range(size)])
    styled = df.style.format("{:.2f}").background_gradient(
        cmap="RdYlGn", axis=None)
    if caption:
        styled = styled.set_caption(caption)
    return styled
