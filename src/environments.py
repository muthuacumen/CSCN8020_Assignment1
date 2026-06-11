"""Gridworld environments built on the Gymnasium API.

Think of an environment as the "game board": it knows where the agent is,
which moves are legal, and how many points each move is worth. The agent
(see ``agents.py``) only talks to the board through a small set of methods.

Design notes (how this connects to the course code)
----------------------------------------------------
* The class ``GridWorldEnv`` generalizes ``playground/lec3_DP/gridworld.py``
  (the 5x5 GridWorld used in Lecture 3) into a proper ``gymnasium.Env``
  subclass, following the ``env.reset()`` / ``env.step(action)`` loop first
  seen in ``HelloGymMaze/helloGymMaze.py`` (Week 1's RL loop).
* Like the class code, transitions are deterministic: P(s'|s,a) = 1 for a
  single landing state, and an invalid move (into a wall) leaves the agent
  where it is — exactly like the maze walls discussed in Week 2.
* The reward function is stored as a *grid (list) of rewards*, built from
  each state's category (terminal / grey / regular), as required by
  Problem 3, Task 1 of the assignment.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class GridWorldEnv(gym.Env):
    """A deterministic NxN gridworld as a Gymnasium environment.

    Parameters
    ----------
    size : int
        Side length of the square grid (2 for Problem 2, 5 for Problems 3-4).
    reward_grid : np.ndarray
        An NxN array where entry (i, j) is the reward associated with state
        s_{i,j}. This is the "list of rewards" required by Problem 3 Task 1.
    terminal_states : iterable of (int, int)
        States that end the episode (empty for Problem 2's 2x2 world).
    reward_on : {"next", "current"}
        Reward convention.
        * "next"    -> reward depends on the state you LAND in, R(s').
                       This matches lecture 3's gridworld.py, where
                       ``reward = self.reward[next_i, next_j]``.
        * "current" -> reward depends on the state you LEAVE, R(s),
                       "for all actions a" — the convention written in
                       Problem 2's 2x2 gridworld.
    max_episode_steps : int
        Safety cap so a random agent cannot wander forever (avoids the
        "infinite episode" problem; Monte Carlo needs episodes that END).
    start_state : (int, int) or None
        Fixed start for reset(). If None, reset() picks a random
        non-terminal state (an "exploring starts" flavour, Sutton & Barto
        section 5.3, which improves state coverage for Monte Carlo).
    """

    metadata = {"render_modes": ["ansi"]}

    # Same action ordering and meaning as playground/lec3_DP/gridworld.py
    ACTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # Right, Left, Down, Up
    ACTION_NAMES = ["Right", "Left", "Down", "Up"]
    ACTION_ARROWS = ["→", "←", "↓", "↑"]  # → ← ↓ ↑

    def __init__(self, size, reward_grid, terminal_states=(),
                 reward_on="next", max_episode_steps=2000, start_state=(0, 0)):
        super().__init__()
        if reward_on not in ("next", "current"):
            raise ValueError("reward_on must be 'next' or 'current'")

        self.size = size
        self.reward_grid = np.asarray(reward_grid, dtype=float)
        self.terminal_states = {tuple(t) for t in terminal_states}
        self.reward_on = reward_on
        self.max_episode_steps = max_episode_steps
        self.start_state = start_state

        # Gymnasium spaces: states are flattened to a single integer
        # (row * size + col), exactly like FrozenLake in lec4_MC.
        self.observation_space = spaces.Discrete(size * size)
        self.action_space = spaces.Discrete(len(self.ACTIONS))

        self._agent_state = None
        self._elapsed_steps = 0

    # ------------------------------------------------------------------
    # Index helpers (grid coordinates <-> flat integer observation)
    # ------------------------------------------------------------------
    def state_to_index(self, state):
        """(row, col) -> flat integer, e.g. (1, 2) on a 5x5 grid -> 7."""
        return state[0] * self.size + state[1]

    def index_to_state(self, index):
        """Flat integer -> (row, col)."""
        return divmod(index, self.size)

    # ------------------------------------------------------------------
    # State category helpers
    # ------------------------------------------------------------------
    def is_valid_state(self, i, j):
        """True if (i, j) is inside the grid (same as class gridworld.py)."""
        return 0 <= i < self.size and 0 <= j < self.size

    def is_terminal_state(self, i, j):
        return (i, j) in self.terminal_states

    def non_terminal_states(self):
        """List of every (row, col) that is not terminal."""
        return [(i, j) for i in range(self.size) for j in range(self.size)
                if not self.is_terminal_state(i, j)]

    # ------------------------------------------------------------------
    # The MDP model: P(s'|s,a) and R, queryable WITHOUT moving the agent.
    # Dynamic Programming (Problems 2-3) is "planning with a known model",
    # so the Value Iteration agents call this directly — same idea as the
    # MDPTransitionWrapper.transition(s, a) from HelloGymMaze/secondGymMaze.py.
    # ------------------------------------------------------------------
    def transition(self, state, action_index):
        """Return (next_state, reward, done) for taking action in state.

        Deterministic: P(s'|s,a) = 1.0 for exactly one s'. An action that
        would leave the grid "bounces" — the agent stays where it is.
        """
        i, j = state
        di, dj = self.ACTIONS[action_index]
        next_i, next_j = i + di, j + dj
        if not self.is_valid_state(next_i, next_j):
            next_i, next_j = i, j  # bounced off a wall: s' = s

        if self.reward_on == "next":
            reward = self.reward_grid[next_i, next_j]
        else:  # "current": R(s) for all actions a (Problem 2 convention)
            reward = self.reward_grid[i, j]

        done = self.is_terminal_state(next_i, next_j)
        return (next_i, next_j), reward, done

    # ------------------------------------------------------------------
    # Gymnasium API — the Week 1 RL loop (reset once, then step in a loop)
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        """Start a new episode. Returns (observation, info)."""
        super().reset(seed=seed)
        self._elapsed_steps = 0
        if self.start_state is None:
            # Exploring-starts flavour: drop the agent on a random
            # non-terminal cell so every state gets visited often.
            candidates = self.non_terminal_states()
            self._agent_state = candidates[
                self.np_random.integers(len(candidates))]
        else:
            self._agent_state = tuple(self.start_state)
        return self.state_to_index(self._agent_state), {}

    def step(self, action):
        """One tick of the RL loop.

        Returns (observation, reward, terminated, truncated, info) — the
        exact 5-tuple HelloGymMaze/helloGymMaze.py unpacks in class.
        """
        next_state, reward, terminated = self.transition(self._agent_state,
                                                         int(action))
        self._agent_state = next_state
        self._elapsed_steps += 1
        # truncated = we hit the step cap, not a real ending — this is how
        # we avoid infinite random-walk episodes in Monte Carlo.
        truncated = (not terminated
                     and self._elapsed_steps >= self.max_episode_steps)
        return (self.state_to_index(next_state), reward,
                terminated, truncated, {})

    def render(self):
        """Tiny text rendering: '.' empty, 'A' agent, 'T' terminal."""
        rows = []
        for i in range(self.size):
            row = []
            for j in range(self.size):
                if (i, j) == self._agent_state:
                    row.append("A")
                elif self.is_terminal_state(i, j):
                    row.append("T")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)


# ----------------------------------------------------------------------
# Factory functions — one per assignment problem, so the notebook reads
# like the problem statements.
# ----------------------------------------------------------------------
def make_2x2_gridworld():
    """Problem 2's 2x2 gridworld.

    Layout (Figure 1 of the assignment):
        s1  s2        rewards:  R(s1)=5   R(s2)=10
        s3  s4                  R(s3)=1   R(s4)=2

    * No terminal state (the task only asks for two sweeps of VI).
    * Reward convention "current": R(s) is paid for ALL actions taken
      from s, exactly as written in the problem statement.
    """
    reward_grid = np.array([[5.0, 10.0],
                            [1.0, 2.0]])
    return GridWorldEnv(size=2, reward_grid=reward_grid,
                        terminal_states=(), reward_on="current")


# Problem 3/4 constants, straight from the assignment's reward table
GOAL_STATE = (4, 4)
GREY_STATES = [(2, 2), (3, 0), (0, 4)]
REWARD_GOAL, REWARD_GREY, REWARD_REGULAR = 10.0, -5.0, -1.0


def build_5x5_reward_grid():
    """Problem 3, Task 1: build the reward function as a LIST of rewards.

    Each state gets a reward based on its category:
        terminal (goal) -> +10,  grey -> -5,  regular -> -1.

    This replaces the two hard-coded lines in lecture 3's gridworld.py
    (``reward = np.ones(...) * -1; reward[terminal] = 0``) with a
    category-driven construction.
    """
    grid = np.full((5, 5), REWARD_REGULAR)        # 1) everything regular
    for grey in GREY_STATES:                      # 2) overwrite grey cells
        grid[grey] = REWARD_GREY
    grid[GOAL_STATE] = REWARD_GOAL                # 3) overwrite the goal
    return grid


def make_5x5_gridworld(max_episode_steps=2000, start_state=None):
    """Problems 3-4: the 5x5 gridworld of Figure 2.

    * Terminal/goal state s4,4 (episode ends on arrival, reward +10).
    * Grey states {s2,2, s3,0, s0,4} cost -5 to enter; all others -1.
    * Reward convention "next" (you are paid for the cell you ENTER),
      matching lecture 3's gridworld.py step() implementation.
    * start_state=None -> random non-terminal start on reset(), which the
      Monte Carlo agent (Problem 4) uses for better state coverage.
    """
    return GridWorldEnv(size=5, reward_grid=build_5x5_reward_grid(),
                        terminal_states=[GOAL_STATE], reward_on="next",
                        max_episode_steps=max_episode_steps,
                        start_state=start_state)
