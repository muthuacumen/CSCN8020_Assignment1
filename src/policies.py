"""Policy classes for the assignment.

A policy is the agent's strategy: "when in state s, take action a with
probability pi(a|s)". Problem 4 needs TWO policies at once:

* a behavior policy b(a|s)  — the exploratory one that actually plays
  episodes (here: uniform random, like ``behavior_policy`` in
  ``playground/lec4_MC/mc_frozen_lake.py``), and
* a target policy pi(a|s)   — the greedy one we are trying to learn.

Keeping them as small classes (instead of bare numpy arrays like the class
demo) gives each one a name, a job, and a place for its own logic — the
object-oriented design the assignment asks for.
"""

import numpy as np


class UniformRandomPolicy:
    """Behavior policy b(a|s): every action equally likely in every state.

    This is maximally exploratory and trivially satisfies the *coverage*
    assumption of off-policy learning (b(a|s) > 0 wherever pi(a|s) > 0),
    because EVERY action has probability 1/|A| > 0.
    """

    def __init__(self, num_states, num_actions, seed=42):
        self.num_states = num_states
        self.num_actions = num_actions
        # Full probability table, same shape as the class demo's
        # ``np.ones((nS, nA)) / nA``.
        self.probs = np.ones((num_states, num_actions)) / num_actions
        # Seeded generator so every notebook run produces the same episodes.
        self.rng = np.random.default_rng(seed)

    def probability(self, state, action):
        """b(a|s) — needed for the importance-sampling ratio."""
        return self.probs[state, action]

    def sample(self, state):
        """Draw one action from b(.|s)."""
        return int(self.rng.choice(self.num_actions, p=self.probs[state]))


class GreedyPolicy:
    """Target policy pi(a|s): deterministic, always argmax_a Q(s, a).

    Mirrors ``update_greedy_policy()`` in lecture 4's mc_maze_agent.py,
    where ``pi[s] = argmax(Q[s])`` and the target policy puts probability
    1 on that single action.
    """

    def __init__(self, num_states, num_actions):
        self.num_states = num_states
        self.num_actions = num_actions
        # pi[s] = index of the greedy action in state s (start: action 0)
        self.pi = np.zeros(num_states, dtype=int)

    def update_from_q(self, q_table, state):
        """Re-greedify ONE state after its Q(s, .) row changed.

        Implementation choice: the class demo re-greedified ALL states
        after every single Q update (an O(|S|) loop inside the episode
        loop). Only the updated state's argmax can change, so updating
        just that row is equivalent and much faster.
        """
        self.pi[state] = int(np.argmax(q_table[state]))

    def action(self, state):
        """pi(s) — the greedy action."""
        return int(self.pi[state])

    def probability(self, state, action):
        """pi(a|s) for a deterministic greedy policy: 1 or 0."""
        return 1.0 if action == self.pi[state] else 0.0
