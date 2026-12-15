"""Tabular MDP container and exact dynamic-programming tools.

The environments are defined by explicit transition tables, so the experiments need no
simulator package and every quantity the theory uses (v_pi, expected remaining steps, optimal
action values of a reward-shifted MDP, success probability of a greedy policy) can be computed
exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TabularMDP:
    """Finite MDP stored as outcome lists.

    For state ``s`` and action ``a`` the possible outcomes are ``k = 0 .. K-1`` with probability
    ``prob[s, a, k]``, next state ``next_state[s, a, k]`` and reward ``reward[s, a, k]``.
    Unused slots have probability 0.  An episode ends when a terminal state is entered; the
    value of a terminal state is 0 and no action is taken there.
    """

    name: str
    next_state: np.ndarray            # int   [nS, nA, K]
    prob: np.ndarray                  # float [nS, nA, K]
    reward: np.ndarray                # float [nS, nA, K]
    terminal: np.ndarray              # bool  [nS]
    start_states: np.ndarray          # int   [n_start]: default start states (uniform)
    goal_states: tuple = ()
    state_names: tuple = ()
    action_names: tuple = ()
    info: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        nS, nA, K = self.next_state.shape
        assert self.prob.shape == (nS, nA, K) and self.reward.shape == (nS, nA, K)
        assert self.terminal.shape == (nS,)
        live = ~self.terminal
        assert np.allclose(self.prob[live].sum(-1), 1.0), "outcome probabilities must sum to 1"
        assert not np.any(self.terminal[self.start_states]), "start states must be non-terminal"

    # ---- sizes ---------------------------------------------------------------------
    @property
    def n_states(self) -> int:
        return self.next_state.shape[0]

    @property
    def n_actions(self) -> int:
        return self.next_state.shape[1]

    @property
    def n_outcomes(self) -> int:
        return self.next_state.shape[2]

    @property
    def nonterminal_states(self) -> np.ndarray:
        return np.flatnonzero(~self.terminal)

    # ---- sampling tables -----------------------------------------------------------
    @property
    def cum_thresholds(self) -> np.ndarray:
        """Thresholds [nS, nA, K-1]: outcome index = number of thresholds <= u, for u in [0, 1)."""
        c = np.cumsum(self.prob, axis=-1)[..., :-1]
        # after the last outcome with positive probability the threshold must be unreachable
        total = self.prob.sum(-1, keepdims=True)
        return np.where(c >= total - 1e-12, 1.0, c)

    def sample_outcome(self, s: int, a: int, u: float) -> int:
        """Outcome index for a uniform number ``u`` (same rule as the batch engines)."""
        return int(np.sum(u >= self.cum_thresholds[s, a]))

    # ---- dense model ---------------------------------------------------------------
    @property
    def P(self) -> np.ndarray:
        """Transition probabilities [nS, nA, nS]."""
        nS, nA, K = self.next_state.shape
        P = np.zeros((nS, nA, nS))
        s_idx, a_idx, _ = np.indices((nS, nA, K))
        np.add.at(P, (s_idx, a_idx, self.next_state), self.prob)
        return P

    @property
    def R(self) -> np.ndarray:
        """Expected one-step reward [nS, nA]."""
        return (self.prob * self.reward).sum(-1)

    def with_reward_shift(self, c: float) -> "TabularMDP":
        """Same MDP with ``c`` added to the reward of every transition out of a non-terminal state."""
        shifted = self.reward + c * (self.prob > 0)
        return TabularMDP(
            name=f"{self.name}+shift({c:g})", next_state=self.next_state, prob=self.prob, reward=shifted,
            terminal=self.terminal, start_states=self.start_states, goal_states=self.goal_states,
            state_names=self.state_names, action_names=self.action_names, info=dict(self.info),
        )

    def support(self):
        """All transitions with positive probability out of non-terminal states: (s, a, s', r)."""
        out = []
        for s in self.nonterminal_states:
            for a in range(self.n_actions):
                for k in range(self.n_outcomes):
                    if self.prob[s, a, k] > 0:
                        out.append((int(s), a, int(self.next_state[s, a, k]), float(self.reward[s, a, k])))
        return out


# --------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------
def uniform_policy(mdp: TabularMDP) -> np.ndarray:
    return np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)


def greedy_policy(Q: np.ndarray, tie: str = "first") -> np.ndarray:
    """Policy matrix [..., nS, nA] that is greedy for ``Q`` [..., nS, nA].

    ``tie='first'`` puts all mass on the first maximal action (NumPy argmax);
    ``tie='random'`` spreads it uniformly over all maximal actions.
    """
    Q = np.asarray(Q)
    is_max = Q == Q.max(axis=-1, keepdims=True)
    if tie == "first":
        pol = np.zeros(Q.shape)
        np.put_along_axis(pol, is_max.argmax(axis=-1)[..., None], 1.0, axis=-1)
        return pol
    if tie == "random":
        return is_max / is_max.sum(axis=-1, keepdims=True)
    raise ValueError("tie must be 'first' or 'random'")


def tied_states(Q: np.ndarray, mdp: TabularMDP) -> np.ndarray:
    """Number of non-terminal states whose greedy action is tied, for Q [..., nS, nA]."""
    Q = np.asarray(Q)
    n_max = (Q == Q.max(axis=-1, keepdims=True)).sum(-1)
    return (n_max[..., mdp.nonterminal_states] > 1).sum(-1)


# --------------------------------------------------------------------------------------
# Exact evaluation
# --------------------------------------------------------------------------------------
def _policy_model(mdp: TabularMDP, policy: np.ndarray):
    P_pi = np.einsum("sa,sat->st", policy, mdp.P)
    r_pi = np.einsum("sa,sa->s", policy, mdp.R)
    return P_pi, r_pi


def evaluate_policy(mdp: TabularMDP, policy: np.ndarray, gamma: float, reward=None) -> np.ndarray:
    """v_pi by a linear solve on the non-terminal states (terminal values are 0).

    ``reward`` (optional, [nS]) replaces the expected one-step reward, e.g. ``1`` per step.
    With ``gamma = 1`` the policy must terminate with probability 1.
    """
    P_pi, r_pi = _policy_model(mdp, policy)
    if reward is not None:
        r_pi = np.broadcast_to(np.asarray(reward, dtype=float), (mdp.n_states,)).copy()
    n = mdp.nonterminal_states
    A = np.eye(len(n)) - gamma * P_pi[np.ix_(n, n)]
    v = np.zeros(mdp.n_states)
    v[n] = np.linalg.solve(A, r_pi[n])
    return v


def expected_steps(mdp: TabularMDP, policy: np.ndarray, gamma: float) -> np.ndarray:
    """N(s) = E[sum_{t < T} gamma^t | S_0 = s]: the expected discounted number of remaining steps."""
    return evaluate_policy(mdp, policy, gamma, reward=1.0)


def q_from_v(mdp: TabularMDP, v: np.ndarray, gamma: float) -> np.ndarray:
    v = np.where(mdp.terminal, 0.0, v)
    return (mdp.prob * (mdp.reward + gamma * v[mdp.next_state])).sum(-1)


def value_iteration(mdp: TabularMDP, gamma: float, tol: float = 1e-13, max_iter: int = 1_000_000):
    """Optimal action values by synchronous value iteration.  Returns (Q, V, iterations)."""
    v = np.zeros(mdp.n_states)
    for it in range(1, max_iter + 1):
        q = q_from_v(mdp, v, gamma)
        v_new = np.where(mdp.terminal, 0.0, q.max(-1))
        if np.max(np.abs(v_new - v)) < tol:
            v = v_new
            break
        v = v_new
    else:
        raise RuntimeError("value iteration did not converge")
    q = q_from_v(mdp, v, gamma)
    q[mdp.terminal] = 0.0
    return q, v, it


def success_probability(mdp: TabularMDP, policy: np.ndarray, start: int, horizon: int | None = 100) -> np.ndarray:
    """Probability of entering a goal state within ``horizon`` steps under ``policy``.

    ``policy`` may have leading batch dimensions: [..., nS, nA].  ``horizon=None`` gives the
    probability of ever reaching a goal (computed by iterating to convergence).
    """
    policy = np.asarray(policy, dtype=float)
    P_pi = np.einsum("...sa,sat->...st", policy, mdp.P)
    goal = np.zeros(mdp.n_states)
    goal[list(mdp.goal_states)] = 1.0
    live = (~mdp.terminal).astype(float)
    f = np.broadcast_to(goal, policy.shape[:-1]).copy()
    steps = horizon if horizon is not None else 10_000_000
    for _ in range(steps):
        f_new = goal + live * np.einsum("...st,...t->...s", P_pi, f)
        if horizon is None and np.max(np.abs(f_new - f)) < 1e-14:
            f = f_new
            break
        f = f_new
    return f[..., start]


def finite_horizon_return(mdp: TabularMDP, policy: np.ndarray, start: int, horizon: int = 100,
                          gamma: float = 1.0) -> np.ndarray:
    """Expected return of ``policy`` over the first ``horizon`` steps from ``start`` (exact, by DP).

    ``policy`` may have leading batch dimensions: [..., nS, nA].  Terminal states pay nothing.
    This is the score used where reaching a goal is not the whole story (cliff walking): a
    policy that never terminates still gets a finite score.
    """
    policy = np.asarray(policy, dtype=float)
    P_pi = np.einsum("...sa,sat->...st", policy, mdp.P)
    r_pi = np.einsum("...sa,sa->...s", policy, mdp.R)
    live = (~mdp.terminal).astype(float)
    j = np.zeros(policy.shape[:-1])
    for _ in range(horizon):
        j = live * (r_pi + gamma * np.einsum("...st,...t->...s", P_pi, j))
    return j[..., start]


def discounted_start_value(mdp: TabularMDP, policy: np.ndarray, gamma: float, starts=None) -> np.ndarray:
    """v_pi averaged over ``starts`` (default: ``mdp.start_states``), for ``policy`` [..., nS, nA] and gamma < 1.

    Exact, by a linear solve per policy.  Used for continuing tasks, where (1 - gamma) times this
    value is the discounted average reward per step.
    """
    policy = np.asarray(policy, dtype=float)
    starts = mdp.start_states if starts is None else np.asarray(starts)
    P_pi = np.einsum("...sa,sat->...st", policy, mdp.P)
    r_pi = np.einsum("...sa,sa->...s", policy, mdp.R)
    live = (~mdp.terminal).astype(float)
    A = np.eye(mdp.n_states) - gamma * P_pi * live[:, None] * live[None, :]
    v = np.linalg.solve(A, (r_pi * live)[..., None])[..., 0]
    return v[..., starts].mean(-1)
