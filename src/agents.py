"""RL agents for the assignment.

Three agents, two families:

* Dynamic Programming (Problems 2-3): ``ValueIterationAgent`` and
  ``InPlaceValueIterationAgent`` — *planning* with a known model, like
  solving a maze on paper when you can see the whole map.
* Monte Carlo (Problem 4): ``OffPolicyMonteCarloAgent`` — *learning* from
  played episodes only, like rating a restaurant by eating there many
  times and averaging.

Course-code lineage
-------------------
``ValueIterationAgent`` adapts ``playground/lec3_DP/value_iteration_agent.py``
plus the main loop of ``value_iteration_solved.py``;
``OffPolicyMonteCarloAgent`` adapts ``playground/lec4_MC/mc_maze_agent.py``.
Differences from the class code are flagged with "Implementation choice".
"""

import time

import numpy as np

from .policies import UniformRandomPolicy, GreedyPolicy


class ValueIterationAgent:
    """Synchronous Value Iteration (Sutton & Barto, section 4.4).

    Repeats the Bellman *optimality* backup for every state until the
    value function stops changing:

        V(s) <- max_a [ r + gamma * V(s') ]

    "Synchronous" means each sweep computes ALL new values from the OLD
    values: we copy V, write updates into the copy, then swap it in —
    exactly the ``new_V = np.copy(...)`` pattern from
    value_iteration_solved.py.
    """

    name = "Synchronous Value Iteration"

    def __init__(self, env, gamma=0.9, theta_threshold=1e-4, logger=None):
        self.env = env
        self.size = env.size
        self.gamma = gamma                      # discount factor (W2's "patience knob")
        self.theta_threshold = theta_threshold  # "close enough" stopping tolerance
        self.logger = logger

        # V(s) starts at 0 everywhere; terminal states stay 0 forever
        # (there is no future after the episode ends).
        self.V = np.zeros((self.size, self.size))
        self.pi_greedy = np.zeros((self.size, self.size), dtype=int)
        self.pi_str = []        # human-readable policy, ties joined by "|"

        # Bookkeeping for the performance comparison (Problem 3 deliverable)
        self.iterations_run = 0
        self.delta_history = []  # max |V_old - V_new| per sweep
        self.elapsed_seconds = None

    # ------------------------------------------------------------------
    def calculate_max_value(self, i, j):
        """Bellman optimality backup for one state: max over the 4 actions.

        Same role as ``calculate_max_value`` in the class agent: try every
        action, ask the model where it leads (env.transition), score it as
        r + gamma * V(s'), and keep the best. Ties are recorded with "|"
        separators (e.g. "Right|Down"), exactly like the class code.
        """
        max_value = float("-inf")
        best_action = 0
        best_actions_str = ""
        for action_index in range(len(self.env.ACTIONS)):
            (next_i, next_j), reward, _ = self.env.transition((i, j),
                                                              action_index)
            value = reward + self.gamma * self.V[next_i, next_j]
            if value > max_value + 1e-12:        # strictly better action
                max_value = value
                best_action = action_index
                best_actions_str = self.env.ACTION_NAMES[action_index]
            elif abs(value - max_value) <= 1e-12:  # tie with current best
                best_actions_str += "|" + self.env.ACTION_NAMES[action_index]
        return max_value, best_action, best_actions_str

    # ------------------------------------------------------------------
    def sweep(self):
        """One synchronous sweep: new values computed from OLD values only.

        Returns delta = the biggest single-state change this sweep.
        """
        new_V = np.copy(self.V)                  # frozen copy of old values
        for (i, j) in self.env.non_terminal_states():
            new_V[i, j], _, _ = self.calculate_max_value(i, j)
        delta = np.max(np.abs(new_V - self.V))
        self.V = new_V                           # swap the copy in
        return delta

    # ------------------------------------------------------------------
    def run(self, max_iterations=1000, log_every=10):
        """Iterate sweeps until delta < theta (or the iteration cap).

        Implementation choice: the in-class runner had the stopping test
        commented out and always ran 1000 sweeps; here the test is active
        so we can compare how many sweeps each variant truly needs.
        """
        if self.logger:
            self.logger.info("%s | START | gamma=%.2f theta=%g grid=%dx%d",
                             self.name, self.gamma, self.theta_threshold,
                             self.size, self.size)
        start = time.perf_counter()
        for iteration in range(1, max_iterations + 1):
            delta = self.sweep()
            self.delta_history.append(delta)
            if self.logger and (iteration % log_every == 0 or delta <= self.theta_threshold):
                self.logger.info("%s | sweep %3d | delta=%.6f",
                                 self.name, iteration, delta)
            if delta <= self.theta_threshold:    # converged: V barely moved
                break
        self.elapsed_seconds = time.perf_counter() - start
        self.iterations_run = iteration
        self.update_greedy_policy()
        if self.logger:
            self.logger.info("%s | DONE | sweeps=%d time=%.4fs",
                             self.name, iteration, self.elapsed_seconds)
            self.logger.info("%s | V* =\n%s", self.name,
                             np.array_str(self.V, precision=3))
            self.logger.info("%s | pi* =\n%s", self.name,
                             "\n".join(str(row) for row in self.pi_str))
        return self.V

    # ------------------------------------------------------------------
    def update_greedy_policy(self):
        """Extract pi*(s) = argmax_a [r + gamma * V*(s')] once at the end."""
        self.pi_str = []
        for i in range(self.size):
            pi_row = []
            for j in range(self.size):
                if self.env.is_terminal_state(i, j):
                    pi_row.append("GOAL")        # class code printed "X"
                    continue
                _, self.pi_greedy[i, j], action_str = \
                    self.calculate_max_value(i, j)
                pi_row.append(action_str)
            self.pi_str.append(pi_row)

    # ------------------------------------------------------------------
    def policy_arrows(self):
        """Policy as arrow strings for plotting (ties show both arrows)."""
        name_to_arrow = dict(zip(self.env.ACTION_NAMES,
                                 self.env.ACTION_ARROWS))
        arrows = []
        for row in self.pi_str:
            arrows.append(["G" if cell == "GOAL" else
                           "".join(name_to_arrow[n] for n in cell.split("|"))
                           for cell in row])
        return arrows


class InPlaceValueIterationAgent(ValueIterationAgent):
    """In-place Value Iteration (Problem 3, Task 2).

    Identical maths, ONE difference: there is no copy of V. Each state's
    new value is written straight into ``self.V`` and is immediately
    visible to the states updated after it in the same sweep. This is the
    simplest form of *asynchronous DP* (Sutton & Barto, section 4.5) and
    was left as a TODO in the in-class value_iteration_solved.py.

    Why it can converge in fewer sweeps: fresh information spreads within
    a sweep instead of waiting for the next one — like gossip travelling
    the same day it is heard rather than the next morning. BUT this only
    helps if the sweep order moves in the same direction the information
    flows (away from the goal). ``sweep_order="reverse"`` lets us test
    that: it visits states bottom-right -> top-left, i.e. goal-first.
    """

    name = "In-Place Value Iteration"

    def __init__(self, env, gamma=0.9, theta_threshold=1e-4, logger=None,
                 sweep_order="forward"):
        super().__init__(env, gamma=gamma, theta_threshold=theta_threshold,
                         logger=logger)
        self.sweep_order = sweep_order
        if sweep_order == "reverse":
            self.name = "In-Place Value Iteration (goal-first sweep)"

    def sweep(self):
        delta = 0.0
        states = self.env.non_terminal_states()
        if self.sweep_order == "reverse":
            states = list(reversed(states))
        for (i, j) in states:
            old_value = self.V[i, j]
            # Write directly into self.V — later states in this same sweep
            # will already see this new value (the ONLY change vs the
            # synchronous parent class).
            self.V[i, j], _, _ = self.calculate_max_value(i, j)
            delta = max(delta, abs(old_value - self.V[i, j]))
        return delta


class OffPolicyMonteCarloAgent:
    """Off-policy Monte Carlo control with WEIGHTED importance sampling.

    Follows Sutton & Barto's "Off-policy MC control" pseudocode
    (section 5.7) — the same algorithm implemented in class in
    ``playground/lec4_MC/mc_maze_agent.py``:

    * play whole episodes with the exploratory behavior policy b,
    * walk each episode BACKWARDS accumulating the return G <- gamma*G + R,
    * update C(s,a) += W and Q(s,a) += (W/C) * (G - Q(s,a)),
    * re-greedify the target policy pi at the visited state,
    * if the behavior action differs from the greedy target action, STOP
      processing this episode (everything earlier has weight 0 under pi),
    * otherwise grow the importance weight W <- W / b(a|s)
      (pi is deterministic, so its numerator is 1).
    """

    name = "Off-Policy Monte Carlo (weighted importance sampling)"

    def __init__(self, env, gamma=0.9, seed=42, logger=None):
        self.env = env
        self.gamma = gamma
        self.logger = logger

        num_states = env.observation_space.n
        num_actions = env.action_space.n
        self.num_states = num_states
        self.num_actions = num_actions

        # Q(s,a): expected return of doing a in s then following pi.
        # Model-free methods need Q, not V — without a model you cannot
        # "look one step ahead" to act greedily from V alone (Week 4).
        self.Q = np.zeros((num_states, num_actions))
        # C(s,a): cumulative sum of importance weights (for weighted IS).
        self.C = np.zeros((num_states, num_actions))

        self.behavior_policy = UniformRandomPolicy(num_states, num_actions,
                                                   seed=seed)
        self.target_policy = GreedyPolicy(num_states, num_actions)

        # Bookkeeping for the Problem 4 comparison with Value Iteration
        self.episodes_run = 0
        self.total_steps = 0
        self.elapsed_seconds = None
        self.episode_lengths = []

    # ------------------------------------------------------------------
    def generate_episode(self, seed=None):
        """Play one full episode with the behavior policy b.

        This is the Week 1 RL loop (reset -> step -> ... -> done), the same
        structure as generate_episode() in the class MC agent. Episodes end
        either at the goal (terminated) or at the step cap (truncated) —
        the cap prevents infinite random walks.
        """
        states, actions, rewards = [], [], []
        state, _ = self.env.reset(seed=seed)
        done = False
        while not done:
            action = self.behavior_policy.sample(state)
            next_state, reward, terminated, truncated, _ = \
                self.env.step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            state = next_state
            done = terminated or truncated
        return states, actions, rewards

    # ------------------------------------------------------------------
    def update_from_episode(self, states, actions, rewards):
        """Backward pass with weighted importance sampling (S&B 5.7).

        Each line maps to one line of the textbook pseudocode — see the
        notebook's Talking Point C for the full mapping table.
        """
        G = 0.0   # the return, built backwards:  G <- gamma * G + R_{t+1}
        W = 1.0   # importance-sampling ratio  prod pi(a|s) / b(a|s)

        for t in range(len(states) - 1, -1, -1):   # loop t = T-1 ... 0
            state, action, reward = states[t], actions[t], rewards[t]

            G = self.gamma * G + reward            # discounted return
            self.C[state, action] += W             # C(s,a) <- C(s,a) + W
            # Weighted-IS incremental update:
            #   Q <- Q + (W / C) * (G - Q)   (the "new <- old + step*(target-old)"
            # template from class, with the step = this episode's weight share)
            self.Q[state, action] += \
                (W / self.C[state, action]) * (G - self.Q[state, action])

            # Policy improvement: re-greedify pi at the visited state only.
            # (Implementation choice: the class demo re-computed argmax for
            # ALL states here; only this state's row changed, so this is
            # equivalent and O(|S|) times cheaper per step.)
            self.target_policy.update_from_q(self.Q, state)

            # If b chose an action the greedy target would NOT choose, the
            # importance weight of everything earlier in the episode is 0
            # under pi — abandon the rest (textbook's "If A_t != pi(S_t)
            # then exit inner loop").
            if action != self.target_policy.action(state):
                break

            # W <- W * pi(a|s)/b(a|s); pi is deterministic so numerator = 1
            W /= self.behavior_policy.probability(state, action)

    # ------------------------------------------------------------------
    def run(self, num_episodes, log_every=2000):
        """Full training loop: generate episodes, learn from each one."""
        if self.logger:
            self.logger.info("%s | START | gamma=%.2f episodes=%d "
                             "max_steps/episode=%d", self.name, self.gamma,
                             num_episodes, self.env.max_episode_steps)
        start = time.perf_counter()
        for episode in range(1, num_episodes + 1):
            states, actions, rewards = self.generate_episode()
            self.episode_lengths.append(len(states))
            self.total_steps += len(states)
            self.update_from_episode(states, actions, rewards)
            if self.logger and episode % log_every == 0:
                self.logger.info(
                    "%s | episode %6d | avg length (last %d)=%.1f steps",
                    self.name, episode, log_every,
                    np.mean(self.episode_lengths[-log_every:]))
        self.elapsed_seconds = time.perf_counter() - start
        self.episodes_run = num_episodes
        if self.logger:
            self.logger.info("%s | DONE | episodes=%d steps=%d time=%.2fs",
                             self.name, num_episodes, self.total_steps,
                             self.elapsed_seconds)
            self.logger.info("%s | V estimate =\n%s", self.name,
                             np.array_str(self.value_function(), precision=3))
        return self.Q, self.target_policy.pi

    # ------------------------------------------------------------------
    def value_function(self):
        """V(s) = Q(s, pi(s)) = max_a Q(s,a), shaped back into the grid.

        Because the target policy is greedy, the state value under pi is
        simply the best action value.
        """
        V = np.max(self.Q, axis=1).reshape(self.env.size, self.env.size)
        for (i, j) in self.env.terminal_states:
            V[i, j] = 0.0   # terminal value is 0 by definition
        return V

    # ------------------------------------------------------------------
    def policy_arrows(self):
        """Greedy target policy as arrows for plotting."""
        arrows = []
        for i in range(self.env.size):
            row = []
            for j in range(self.env.size):
                if self.env.is_terminal_state(i, j):
                    row.append("G")
                else:
                    flat = self.env.state_to_index((i, j))
                    row.append(self.env.ACTION_ARROWS[
                        self.target_policy.action(flat)])
            arrows.append(row)
        return arrows
