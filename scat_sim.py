import numpy as np
import random
from collections import defaultdict
from math import log

# -----------------------
# ENVIRONMENT
# -----------------------

class GridWorld:
    def __init__(self, size=10, slip_prob=0.1):
        self.size = size
        self.slip_prob = slip_prob
        self.actions = [(0,1),(0,-1),(1,0),(-1,0)]

    def step(self, state, action_idx):
        # stochastic transition; slip replaces intended action uniformly
        action = self.actions[action_idx]
        if random.random() < self.slip_prob:
            action = random.choice(self.actions)
        x, y = state
        dx, dy = action
        return (max(0, min(self.size-1, x+dx)), max(0, min(self.size-1, y+dy)))

    def true_dist(self, state, action_idx):
        # analytic p(s'|s,a) under slip model
        n = len(self.actions)
        dist = defaultdict(float)
        for i, (dx, dy) in enumerate(self.actions):
            x, y = state
            ns = (max(0, min(self.size-1, x+dx)), max(0, min(self.size-1, y+dy)))
            dist[ns] += self.slip_prob / n
            if i == action_idx:
                dist[ns] += 1.0 - self.slip_prob
        return dict(dist)

    def random_state(self):
        return (random.randint(0, self.size-1), random.randint(0, self.size-1))


# -----------------------
# AGENT
# -----------------------

# I_t dim: [x, y, prev_x, prev_y]
# U_feat dim: 4 actions * 2 coords = expected next-state per action
I_DIM = 4
U_DIM = 8

class Agent:
    def __init__(self, mode="memoryless"):
        self.mode = mode
        self.prev_state = None
        # policy input = [I_t | U_feat_t]; output = action logits
        self.W = np.random.randn(4, I_DIM + U_DIM) * 0.1
        # self-model U_t: tabular transition counts
        self.U_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

    def encode_I(self, state):
        x, y = state
        if self.mode == "memoryless" or self.prev_state is None:
            return np.array([x, y, 0.0, 0.0])
        px, py = self.prev_state
        return np.array([x, y, float(px), float(py)])

    def encode_U(self, state):
        # for each action: expected next-state coords under current self-model
        feats = []
        for a in range(4):
            counts = self.U_counts[state][a]
            total = sum(counts.values())
            if total == 0:
                feats.extend([float(state[0]), float(state[1])])
            else:
                ex = sum(s[0]*c for s, c in counts.items()) / total
                ey = sum(s[1]*c for s, c in counts.items()) / total
                feats.extend([ex, ey])
        return np.array(feats)

    def policy(self, I, U_feat):
        # softmax over [I_t | U_feat_t]; self-model now load-bearing
        logits = self.W @ np.concatenate([I, U_feat])
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        return probs

    def act(self, state):
        I = self.encode_I(state)
        U_feat = self.encode_U(state)
        probs = self.policy(I, U_feat)
        a = np.random.choice(4, p=probs)
        return a, I, U_feat

    def update_U(self, s, a, s_next):
        self.U_counts[s][a][s_next] += 1.0

    def update_memory(self, state):
        self.prev_state = state

    def model_dist(self, state, a):
        counts = self.U_counts[state][a]
        total = sum(counts.values())
        if total == 0:
            return {}
        return {s: c/total for s, c in counts.items()}

    def self_model_error(self, env, sample_states):
        # epsilon_t: mean L1(true_dist, model_dist) over sampled (s,a) pairs
        errs = []
        for s in sample_states:
            for a in range(4):
                true_d = env.true_dist(s, a)
                model_d = self.model_dist(s, a)
                keys = set(true_d) | set(model_d)
                errs.append(sum(abs(true_d.get(k, 0) - model_d.get(k, 0)) for k in keys))
        return float(np.mean(errs))


# -----------------------
# SINGLE-AGENT SIMULATION
# -----------------------

def run_simulation(agent, env, steps=100000, eval_every=10000):
    state = env.random_state()
    visit_counts = defaultdict(int)
    error_history = []
    sample_states = [(i, j) for i in range(0, env.size, 2) for j in range(0, env.size, 2)]

    for t in range(steps):
        a, _, _ = agent.act(state)
        next_state = env.step(state, a)

        visit_counts[state] += 1
        agent.update_U(state, a, next_state)
        agent.update_memory(state)

        if t % eval_every == 0:
            error_history.append(agent.self_model_error(env, sample_states))

        state = next_state

    return visit_counts, error_history


# -----------------------
# MULTI-AGENT SIMULATION
# -----------------------

class MultiAgentSim:
    def __init__(self, n_agents=3, env=None):
        self.n = n_agents
        self.env = env or GridWorld()
        self.agents = [Agent("memory") for _ in range(n_agents)]
        # peer_counts[i][j][s][a] — agent i's model of agent j's policy at state s
        # coupling arises here: eps_i tracks eps_j through peer policy modeling;
        # since each agent j has a distinct W, their policies differ and errors diverge
        self.peer_counts = [[defaultdict(lambda: defaultdict(float))
                             for _ in range(n_agents)]
                            for _ in range(n_agents)]

    def peer_policy_error(self, i, j, sample_states):
        # L1 distance between agent i's model of j's policy and j's true softmax policy
        errs = []
        for s in sample_states:
            I = self.agents[j].encode_I(s)
            U = self.agents[j].encode_U(s)
            true_p = self.agents[j].policy(I, U)
            counts = self.peer_counts[i][j][s]
            total = sum(counts.values())
            model_p = (np.array([counts.get(a, 0) / total for a in range(4)])
                       if total > 0 else np.ones(4) / 4)
            errs.append(np.sum(np.abs(true_p - model_p)))
        return float(np.mean(errs))

    def total_error(self, i, sample_states):
        # epsilon_i = env model error + mean peer policy modeling error
        env_err = self.agents[i].self_model_error(self.env, sample_states)
        if self.n == 1:
            return env_err
        peer_err = np.mean([self.peer_policy_error(i, j, sample_states)
                            for j in range(self.n) if j != i])
        return float(env_err + peer_err)

    def run(self, steps=100000, eval_every=10000):
        states = [self.env.random_state() for _ in range(self.n)]
        visit_counts = [defaultdict(int) for _ in range(self.n)]
        error_history = [[] for _ in range(self.n)]
        sample_states = [(x, y) for x in range(0, self.env.size, 2)
                                 for y in range(0, self.env.size, 2)]

        for t in range(steps):
            actions = [self.agents[i].act(states[i])[0] for i in range(self.n)]
            next_states = [self.env.step(states[i], actions[i]) for i in range(self.n)]

            for i, agent in enumerate(self.agents):
                agent.update_U(states[i], actions[i], next_states[i])
                # observe peers: update peer policy model, not env model
                # eps_i is now coupled to eps_j through how well i tracks j's evolving policy
                for j in range(self.n):
                    if j != i:
                        self.peer_counts[i][j][states[j]][actions[j]] += 1.0
                agent.update_memory(states[i])
                visit_counts[i][next_states[i]] += 1

            if t % eval_every == 0:
                for i in range(self.n):
                    error_history[i].append(self.total_error(i, sample_states))

            states = next_states

        return visit_counts, error_history

    def estimate_coupling_matrix(self, error_history):
        # C_ij: partial regression of idiosyncratic delta_eps_i on delta_eps_j
        # residualize against common signal first; prevents degenerate C
        # when agents share environmental learning dynamics
        arr = np.array(error_history)       # (n, T)
        resid = arr - arr.mean(axis=0)      # strip common component

        C = np.zeros((self.n, self.n))
        for i in range(self.n):
            ei = np.diff(resid[i])
            for j in range(self.n):
                if i == j:
                    continue
                ej = np.diff(resid[j])
                C[i, j] = np.dot(ei, ej) / (np.dot(ej, ej) + 1e-12)
        return C


# -----------------------
# MEASURES
# -----------------------

def compute_mu(visit_counts):
    total = sum(visit_counts.values())
    return {s: c/total for s, c in visit_counts.items()}

def compute_entropy(mu):
    return -sum(p * log(p + 1e-12) for p in mu.values())

def compute_support(mu, threshold=1e-4):
    return sum(1 for p in mu.values() if p > threshold)

def tv_distance(mu, mu2):
    # approximates ||mu_eps - mu*||_TV from thm 2
    keys = set(mu) | set(mu2)
    return 0.5 * sum(abs(mu.get(k, 0) - mu2.get(k, 0)) for k in keys)

def kl_divergence(mu, mu2):
    keys = set(mu) | set(mu2)
    return sum(mu.get(k, 1e-12) * log(mu.get(k, 1e-12) / mu2.get(k, 1e-12)) for k in keys)


# -----------------------
# PERTURBATION
# -----------------------

def perturb_agent(agent, noise_scale=0.5):
    # simulates elevated epsilon: policy noise proxies for self-model error
    new_agent = Agent(mode=agent.mode)
    new_agent.W = agent.W + noise_scale * np.random.randn(*agent.W.shape)
    return new_agent


# -----------------------
# EXPERIMENTS
# -----------------------

def single_agent_experiment():
    # tests thm 2: tv_vs_perturbed should scale with noise_scale (proxy for epsilon)
    env = GridWorld(size=10, slip_prob=0.1)
    agents = {"memoryless": Agent("memoryless"), "memory": Agent("memory")}
    results = {}

    for name, agent in agents.items():
        print(f"running {name} agent...")
        visits, err_hist = run_simulation(agent, env)
        mu = compute_mu(visits)

        perturbed = perturb_agent(agent)
        visits2, _ = run_simulation(perturbed, env)
        mu2 = compute_mu(visits2)

        results[name] = {
            "entropy": compute_entropy(mu),
            "support": compute_support(mu),
            "tv_vs_perturbed": tv_distance(mu, mu2),
            "kl_vs_perturbed": kl_divergence(mu, mu2),
            "error_history": err_hist,
            "final_epsilon": err_hist[-1] if err_hist else None,
        }

    return results


def multi_agent_experiment(n_agents=3):
    # tests sec 14-16: coupling matrix, spectral radius, stability condition
    env = GridWorld(size=10, slip_prob=0.1)
    sim = MultiAgentSim(n_agents=n_agents, env=env)

    print(f"running {n_agents}-agent simulation...")
    visit_counts, error_history = sim.run()
    C = sim.estimate_coupling_matrix(error_history)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(C))))

    results = {}
    for i in range(n_agents):
        mu = compute_mu(visit_counts[i])
        results[f"agent_{i}"] = {
            "entropy": compute_entropy(mu),
            "support": compute_support(mu),
            "final_epsilon": error_history[i][-1] if error_history[i] else None,
            "error_history": error_history[i],
        }

    # spectral radius < 1 is assumption B3; violation signals cascade regime
    results["coupling_matrix"] = C
    results["spectral_radius"] = spectral_radius
    results["stable"] = spectral_radius < 1.0

    return results


if __name__ == "__main__":
    print("=== single-agent experiment ===")
    sa = single_agent_experiment()
    print("\nresults:")
    for k, v in sa.items():
        print(k, {k2: v2 for k2, v2 in v.items() if k2 != "error_history"})

    print("\n=== multi-agent experiment ===")
    ma = multi_agent_experiment(n_agents=3)
    print("\nresults:")
    for k, v in ma.items():
        if isinstance(v, dict):
            print(k, {k2: v2 for k2, v2 in v.items() if k2 != "error_history"})
        elif isinstance(v, np.ndarray):
            print(k, "\n", np.round(v, 4))
        else:
            print(k, v)
