from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_DEFAULT_INFO = object()


@dataclass(frozen=True)
class TabularMDP:
    name: str
    next_state: np.ndarray  # int   [nS, nA, K]
    prob: np.ndarray  # float [nS, nA, K]
    reward: np.ndarray  # float [nS, nA, K]
    terminal: np.ndarray  # bool  [nS]
    start_states: np.ndarray  # int   [n_start]: default start states (uniform)
    goal_states: tuple = ()
    state_names: tuple = ()
    action_names: tuple = ()
    info: dict = field(default_factory=dict, compare=False)

    def __init__(self, name, next_state, prob, reward, terminal, start_states,
                 goal_states=(), state_names=(), action_names=(), info=_DEFAULT_INFO):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "next_state", next_state)
        object.__setattr__(self, "prob", prob)
        object.__setattr__(self, "reward", reward)
        object.__setattr__(self, "terminal", terminal)
        object.__setattr__(self, "start_states", start_states)
        object.__setattr__(self, "goal_states", goal_states)
        object.__setattr__(self, "state_names", state_names)
        object.__setattr__(self, "action_names", action_names)
        object.__setattr__(self, "info", {} if info is _DEFAULT_INFO else info)
        self.__post_init__()

    def __post_init__(self):
        nS, nA, K = self.next_state.shape
        assert self.prob.shape == (nS, nA, K) and self.reward.shape == (nS, nA, K)
        assert self.terminal.shape == (nS,)
        live = ~self.terminal
        assert np.allclose(self.prob[live].sum(-1), 1.0), "outcome probabilities must sum to 1"
        assert not np.any(self.terminal[self.start_states]), "start states must be non-terminal"

    # ---- sizes ---------------------------------------------------------------------
    @property
    def n_states(self):
        return self.next_state.shape[0]

    @property
    def n_actions(self):
        return self.next_state.shape[1]

    @property
    def n_outcomes(self):
        return self.next_state.shape[2]

    @property
    def nonterminal_states(self):
        return np.flatnonzero(~self.terminal)

    @property
    def cum_thresholds(self):
        c = np.cumsum(self.prob, axis=-1)[..., :-1]
        # after the last outcome with positive probability the threshold must be unreachable
        total = self.prob.sum(-1, keepdims=True)
        return np.where(c >= total - 1e-12, 1.0, c)

    def sample_outcome(self, s, a, u):
        return int(np.sum(u >= self.cum_thresholds[s, a]))

    @property
    def P(self):
        nS, nA, K = self.next_state.shape
        P = np.zeros((nS, nA, nS))
        s_idx, a_idx, _ = np.indices((nS, nA, K))
        np.add.at(P, (s_idx, a_idx, self.next_state), self.prob)
        return P

    @property
    def R(self):
        return (self.prob * self.reward).sum(-1)

    def with_reward_shift(self, c):
        shifted = self.reward + c * (self.prob > 0)
        return TabularMDP(
            name=f"{self.name}+shift({c:g})",
            next_state=self.next_state,
            prob=self.prob,
            reward=shifted,
            terminal=self.terminal,
            start_states=self.start_states,
            goal_states=self.goal_states,
            state_names=self.state_names,
            action_names=self.action_names,
            info=dict(self.info),
        )

    def support(self):
        out = []
        for s in self.nonterminal_states:
            for a in range(self.n_actions):
                for k in range(self.n_outcomes):
                    if self.prob[s, a, k] > 0:
                        out.append(
                            (int(s), a, int(self.next_state[s, a, k]), float(self.reward[s, a, k]))
                        )
        return out


def uniform_policy(mdp):
    return np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)


def greedy_policy(Q, tie="first"):
    Q = np.asarray(Q)
    is_max = Q == Q.max(axis=-1, keepdims=True)
    if tie == "first":
        policy = np.zeros(Q.shape)
        np.put_along_axis(policy, is_max.argmax(axis=-1)[..., None], 1.0, axis=-1)
        return policy
    if tie == "random":
        return is_max / is_max.sum(axis=-1, keepdims=True)
    raise ValueError("tie must be 'first' or 'random'")


def tied_states(Q, mdp):
    Q = np.asarray(Q)
    n_max = (Q == Q.max(axis=-1, keepdims=True)).sum(-1)
    return (n_max[..., mdp.nonterminal_states] > 1).sum(-1)

def _policy_model(mdp, policy):
    transition_matrix = np.einsum("sa,sat->st", policy, mdp.P)
    expected_rewards = np.einsum("sa,sa->s", policy, mdp.R)
    return transition_matrix, expected_rewards


def evaluate_policy(mdp, policy, gamma, reward=None):
    transition_matrix, expected_rewards = _policy_model(mdp, policy)
    if reward is not None:
        expected_rewards = np.broadcast_to(np.asarray(reward, dtype=float), (mdp.n_states,)).copy()
    nonterminal_states = mdp.nonterminal_states
    system_matrix = (
        np.eye(len(nonterminal_states))
        - gamma * transition_matrix[np.ix_(nonterminal_states, nonterminal_states)]
    )
    values = np.zeros(mdp.n_states)
    values[nonterminal_states] = np.linalg.solve(
        system_matrix, expected_rewards[nonterminal_states]
    )
    return values


def expected_steps(mdp, policy, gamma):
    return evaluate_policy(mdp, policy, gamma, reward=1.0)


def q_from_v(mdp, v, gamma):
    v = np.where(mdp.terminal, 0.0, v)
    return (mdp.prob * (mdp.reward + gamma * v[mdp.next_state])).sum(-1)


def value_iteration(mdp, gamma, tol=1e-13, max_iter=1_000_000):
    state_values = np.zeros(mdp.n_states)
    for iteration in range(1, max_iter + 1):
        action_values = q_from_v(mdp, state_values, gamma)
        updated_values = np.where(mdp.terminal, 0.0, action_values.max(-1))
        if np.max(np.abs(updated_values - state_values)) < tol:
            state_values = updated_values
            break
        state_values = updated_values
    else:
        raise RuntimeError("value iteration did not converge")
    action_values = q_from_v(mdp, state_values, gamma)
    action_values[mdp.terminal] = 0.0
    return action_values, state_values, iteration


def success_probability(mdp, policy, start, horizon=100):
    policy = np.asarray(policy, dtype=float)
    transition_matrix = np.einsum("...sa,sat->...st", policy, mdp.P)
    goal_values = np.zeros(mdp.n_states)
    goal_values[list(mdp.goal_states)] = 1.0
    nonterminal_mask = (~mdp.terminal).astype(float)
    probabilities = np.broadcast_to(goal_values, policy.shape[:-1]).copy()
    num_steps = horizon if horizon is not None else 10_000_000
    for _ in range(num_steps):
        updated_probabilities = goal_values + nonterminal_mask * np.einsum(
            "...st,...t->...s", transition_matrix, probabilities
        )
        if horizon is None and np.max(np.abs(updated_probabilities - probabilities)) < 1e-14:
            probabilities = updated_probabilities
            break
        probabilities = updated_probabilities
    return probabilities[..., start]


def finite_horizon_return(mdp, policy, start, horizon=100, gamma=1.0):
    policy = np.asarray(policy, dtype=float)
    transition_matrix = np.einsum("...sa,sat->...st", policy, mdp.P)
    expected_rewards = np.einsum("...sa,sa->...s", policy, mdp.R)
    nonterminal_mask = (~mdp.terminal).astype(float)
    values = np.zeros(policy.shape[:-1])
    for _ in range(horizon):
        values = nonterminal_mask * (
            expected_rewards + gamma * np.einsum("...st,...t->...s", transition_matrix, values)
        )
    return values[..., start]


def discounted_start_value(mdp, policy, gamma, starts=None):
    policy = np.asarray(policy, dtype=float)
    starts = mdp.start_states if starts is None else np.asarray(starts)
    transition_matrix = np.einsum("...sa,sat->...st", policy, mdp.P)
    expected_rewards = np.einsum("...sa,sa->...s", policy, mdp.R)
    nonterminal_mask = (~mdp.terminal).astype(float)
    system_matrix = (
        np.eye(mdp.n_states)
        - gamma * transition_matrix * nonterminal_mask[:, None] * nonterminal_mask[None, :]
    )
    values = np.linalg.solve(system_matrix, (expected_rewards * nonterminal_mask)[..., None])[
        ..., 0
    ]
    return values[..., starts].mean(-1)
