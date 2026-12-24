from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from stable_baselines3.common.buffers import ReplayBuffer as SB3ReplayBuffer
from stable_baselines3.common.utils import get_linear_fn, polyak_update, set_random_seed
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from scripts._bench_utils import MetricsTracker, save_experiment_config
from scripts.core.env_utils import env_overrides_from_args, make_env
from scripts.core.log_utils import extract_episode_metrics


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------
def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _init_gru(gru: nn.GRU) -> nn.GRU:
    for name, param in gru.named_parameters():
        if "bias" in name:
            nn.init.constant_(param, 0.0)
        elif "weight" in name:
            nn.init.orthogonal_(param, 1.0)
    return gru


def _unroll_gru(
    gru: nn.GRU, x_seq: torch.Tensor, h0: torch.Tensor, done_seq: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unroll a GRU over (T, B, D), zeroing hidden state whenever done_seq[t] == 1."""
    outputs = []
    h = h0
    for x_t, d_t in zip(x_seq, done_seq):
        h = h * (1.0 - d_t).view(1, -1, 1)
        out_t, h = gru(x_t.unsqueeze(0), h)
        outputs.append(out_t)
    return torch.cat(outputs, dim=0), h


class MAPPOAgent(nn.Module):
    """CTDE MAPPO agent: decentralized actor on local obs, centralized critic on global state.

    When ``recurrent=True``, uses separate single-layer GRUs for the actor and critic
    so global state never leaks into decentralized execution.
    """

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_agents: int,
        act_dim: int,
        *,
        recurrent: bool = False,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.n_agents = n_agents
        self.recurrent = recurrent
        self.hidden_dim = hidden_dim

        if recurrent:
            self.actor_encoder = nn.Sequential(layer_init(nn.Linear(obs_dim, 256)), nn.Tanh())
            self.actor_gru = _init_gru(nn.GRU(256, hidden_dim))
            self.actor_head = layer_init(nn.Linear(hidden_dim, act_dim), std=0.01)

            self.critic_encoder = nn.Sequential(
                layer_init(nn.Linear(state_dim + n_agents, 256)), nn.Tanh()
            )
            self.critic_gru = _init_gru(nn.GRU(256, hidden_dim))
            self.critic_head = layer_init(nn.Linear(hidden_dim, 1), std=1.0)
        else:
            self.critic = nn.Sequential(
                layer_init(nn.Linear(state_dim + n_agents, 256)),
                nn.Tanh(),
                layer_init(nn.Linear(256, 256)),
                nn.Tanh(),
                layer_init(nn.Linear(256, 1), std=1.0),
            )
            self.actor = nn.Sequential(
                layer_init(nn.Linear(obs_dim, 256)),
                nn.Tanh(),
                layer_init(nn.Linear(256, 256)),
                nn.Tanh(),
                layer_init(nn.Linear(256, act_dim), std=0.01),
            )

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-initialized ``(actor_h, critic_h)`` GRU states."""
        return (
            torch.zeros(1, batch_size, self.hidden_dim, device=device),
            torch.zeros(1, batch_size, self.hidden_dim, device=device),
        )

    def get_value(self, critic_in: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_in)

    def get_value_recurrent(
        self, critic_in: torch.Tensor, critic_h: torch.Tensor, done: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze_time = critic_in.ndim == 2
        if squeeze_time:
            critic_in = critic_in.unsqueeze(0)
            done = done.unsqueeze(0)
        encoded = self.critic_encoder(critic_in)
        gru_out, next_h = _unroll_gru(self.critic_gru, encoded, critic_h, done)
        values = self.critic_head(gru_out)
        if squeeze_time:
            values = values.squeeze(0)
        return values, next_h

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        critic_in: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        probs = Categorical(logits=logits, validate_args=False)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(critic_in)

    def get_action_and_value_recurrent(
        self,
        obs: torch.Tensor,
        critic_in: torch.Tensor,
        states: tuple[torch.Tensor, torch.Tensor],
        done: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        squeeze_time = obs.ndim == 2
        if squeeze_time:
            obs = obs.unsqueeze(0)
            critic_in = critic_in.unsqueeze(0)
            done = done.unsqueeze(0)
            if action is not None:
                action = action.unsqueeze(0)

        actor_h, critic_h = states
        actor_out, next_actor_h = _unroll_gru(
            self.actor_gru, self.actor_encoder(obs), actor_h, done
        )
        critic_out, next_critic_h = _unroll_gru(
            self.critic_gru, self.critic_encoder(critic_in), critic_h, done
        )

        logits = self.actor_head(actor_out)
        probs = Categorical(logits=logits, validate_args=False)
        if action is None:
            action = probs.sample()
        logprob = probs.log_prob(action)
        entropy = probs.entropy()
        value = self.critic_head(critic_out)

        if squeeze_time:
            action = action.squeeze(0)
            logprob = logprob.squeeze(0)
            entropy = entropy.squeeze(0)
            value = value.squeeze(0)

        return action, logprob, entropy, value, (next_actor_h, next_critic_h)


class DQNNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, mixing_embed_dim: int = 32) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = mixing_embed_dim

        self.hyper_w_1 = nn.Sequential(
            layer_init(nn.Linear(self.state_dim, self.embed_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(self.embed_dim, self.embed_dim * self.n_agents), std=0.01),
        )
        self.hyper_w_final = nn.Sequential(
            layer_init(nn.Linear(self.state_dim, self.embed_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(self.embed_dim, self.embed_dim), std=0.01),
        )
        self.hyper_b_1 = layer_init(nn.Linear(self.state_dim, self.embed_dim))
        self.V = nn.Sequential(
            layer_init(nn.Linear(self.state_dim, self.embed_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(self.embed_dim, 1)),
        )

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        bs = agent_qs.size(0)
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_qs.view(-1, 1, self.n_agents)

        w1 = torch.abs(self.hyper_w_1(states)).view(-1, self.n_agents, self.embed_dim)
        b1 = self.hyper_b_1(states).view(-1, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)

        w_final = torch.abs(self.hyper_w_final(states)).view(-1, self.embed_dim, 1)
        v = self.V(states).view(-1, 1, 1)

        return (torch.bmm(hidden, w_final) + v).view(bs, -1)


class VDNMixer(nn.Module):
    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        if agent_qs.ndim == 3:
            return agent_qs.sum(dim=2)
        return agent_qs.sum(dim=1, keepdim=True)


# ---------------------------------------------------------------------------
# Joint Replay Buffer (for VDN / QMIX)
# ---------------------------------------------------------------------------
class JointReplayBuffer:
    """Stores joint multi-agent transitions for value-decomposition algorithms."""

    def __init__(
        self, capacity: int, n_agents: int, obs_dim: int, state_dim: int, device: torch.device
    ) -> None:
        self.capacity = capacity
        self.device = device
        self.pos = 0
        self.size = 0
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents), dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        state: np.ndarray,
        next_state: np.ndarray,
        action: np.ndarray,
        reward: float,
        terminated: bool,
    ) -> None:
        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.state[self.pos] = state
        self.next_state[self.pos] = next_state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.terminated[self.pos] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idxs], device=self.device),
            torch.as_tensor(self.next_obs[idxs], device=self.device),
            torch.as_tensor(self.state[idxs], device=self.device),
            torch.as_tensor(self.next_state[idxs], device=self.device),
            torch.as_tensor(self.actions[idxs], device=self.device).long(),
            torch.as_tensor(self.rewards[idxs], device=self.device),
            torch.as_tensor(self.terminated[idxs], device=self.device),
        )


# ---------------------------------------------------------------------------
# Shared CleanRL Setup & Helpers
# ---------------------------------------------------------------------------
@dataclass
class CleanRLRunContext:
    log_dir: Path
    device: torch.device
    env: Any
    env_config: dict[str, Any]
    n_agents: int
    obs_dim: int
    act_dim: int
    state_dim: int
    num_envs_total: int
    tracker: MetricsTracker
    writer: SummaryWriter


def build_critic_input(
    obs_flat: torch.Tensor, num_envs: int, n_agents: int, obs_dim: int
) -> torch.Tensor:
    """Construct centralized critic inputs: [concatenated_global_state, one_hot_agent_id]."""
    obs_by_env = obs_flat.reshape(num_envs, n_agents, obs_dim)
    global_state = obs_by_env.reshape(num_envs, 1, n_agents * obs_dim).expand(-1, n_agents, -1)
    agent_ids = (
        torch.eye(n_agents, device=obs_flat.device, dtype=obs_flat.dtype)
        .unsqueeze(0)
        .expand(num_envs, -1, -1)
    )
    return torch.cat([global_state, agent_ids], dim=-1).reshape(
        num_envs * n_agents, n_agents * obs_dim + n_agents
    )


def _extract_terminal_obs(infos: Any, index: int) -> np.ndarray | None:
    """Return ``terminal_observation`` for slot ``index`` if present in step infos."""
    if isinstance(infos, (list, tuple)) and index < len(infos):
        info_i = infos[index]
        if isinstance(info_i, dict) and "terminal_observation" in info_i:
            return np.asarray(info_i["terminal_observation"], dtype=np.float32)
    elif isinstance(infos, dict):
        if "terminal_observation" in infos:
            mask = infos.get("_terminal_observation")
            if mask is None or mask[index]:
                val = infos["terminal_observation"][index]
                if val is not None:
                    return np.asarray(val, dtype=np.float32)
        if "final_info" in infos:
            mask = infos.get("_final_info")
            if mask is None or mask[index]:
                info_i = infos["final_info"][index]
                if isinstance(info_i, dict) and "terminal_observation" in info_i:
                    return np.asarray(info_i["terminal_observation"], dtype=np.float32)
    return None


def _resolve_real_next_obs(
    next_obs_np: np.ndarray, truncated_np: np.ndarray, infos: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Substitute terminal observations on truncated transitions so bootstrapping is exact.

    Returns:
        (real_next_obs, has_terminal_obs_mask)
    """
    real_next = next_obs_np.copy()
    has_term_obs = np.zeros(len(truncated_np), dtype=bool)
    for i, is_trunc in enumerate(truncated_np):
        if is_trunc:
            term_obs = _extract_terminal_obs(infos, i)
            if term_obs is not None:
                real_next[i] = term_obs.reshape(real_next[i].shape)
                has_term_obs[i] = True
    return real_next, has_term_obs


def _record_episode_metrics(
    infos: Any, global_step: int, tracker: MetricsTracker, writer: SummaryWriter
) -> None:
    for metrics in extract_episode_metrics(infos):
        tracker.on_episode_end(global_step, metrics)
        writer.add_scalar("charts/episodic_return", metrics["reward_total"], global_step)
        writer.add_scalar("charts/episodic_length", metrics["length"], global_step)
        writer.add_scalar("charts/foods_collected", metrics["foods_collected"], global_step)


def _init_cleanrl_context(
    args: argparse.Namespace, algorithm: str, extra_config: dict[str, Any]
) -> CleanRLRunContext:
    algo_upper = algorithm.upper()
    run_name = args.name or f"cleanrl_{algorithm}_{time.strftime('%Y%m%d_%H%M%S')}"
    log_dir = Path("logs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    set_random_seed(args.seed, using_cuda=torch.cuda.is_available() and not args.cpu)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    overrides = env_overrides_from_args(args)
    svo_angle = getattr(args, "svo_angle", None)
    env, env_config = make_env(
        args.preset,
        num_envs=args.num_envs,
        config_overrides=overrides,
        vectorize_for_cleanrl_sb3=True,
        num_cpus=args.num_cpus,
        svo_angle=svo_angle,
    )

    n_agents = int(env_config["players"])
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(env.action_space.n)
    state_dim = n_agents * obs_dim
    num_envs_total = int(env.num_envs)

    tracker = MetricsTracker(log_dir / "metrics.csv")
    save_experiment_config(
        log_dir,
        run_name,
        args.preset,
        algorithm=algo_upper,
        library="CleanRL",
        total_timesteps=args.timesteps,
        env_config=env_config,
        learning_rate=args.lr,
        num_envs=args.num_envs,
        batch_size=args.batch_size,
        gamma=args.gamma,
        seed=args.seed,
        svo_angle=svo_angle,
        **extra_config,
    )
    writer = SummaryWriter(log_dir / "tb")

    return CleanRLRunContext(
        log_dir=log_dir,
        device=device,
        env=env,
        env_config=env_config,
        n_agents=n_agents,
        obs_dim=obs_dim,
        act_dim=act_dim,
        state_dim=state_dim,
        num_envs_total=num_envs_total,
        tracker=tracker,
        writer=writer,
    )


# ---------------------------------------------------------------------------
# Main Runner Dispatch
# ---------------------------------------------------------------------------
def run_cleanrl(args: argparse.Namespace, algorithm: str) -> None:
    if algorithm == "mappo":
        _run_mappo(args)
    elif algorithm == "dqn":
        _run_dqn(args)
    elif algorithm in ("vdn", "qmix"):
        _run_value_decomposition(args, algorithm)
    else:
        raise ValueError(f"CleanRL doesn't support {algorithm}")


# ---------------------------------------------------------------------------
# MAPPO (CTDE: Decentralized Actor + Centralized Global-State Critic)
# ---------------------------------------------------------------------------
def compute_aligned_advantages(
    advantages: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    beta: float,
    num_envs: int,
    n_agents: int,
    initial_past_adv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scale-invariant Proximal Advantage Alignment (PAA) advantages (Duque et al., ICLR 2025).

    Standardizes ``advantages`` to zero mean / unit std before accumulating the
    discounted past-advantage cross-term and normalizes the shaping term by its std,
    so ``beta * gamma`` directly controls the ratio of opponent shaping to own-advantage
    regardless of reward scale:

        A_norm = (A - mean(A)) / (std(A) + 1e-8)
        S_i(t) = (sum_{k < t} gamma^(t - k) A_norm_i(k)) * mean_{j != i} A_norm_j(t)
        A*_i(t) = A_norm_i(t) + beta * gamma * (S_i(t) / (std(S) + 1e-8))

    The discounted past-advantage accumulator resets whenever ``dones[t] == 1`` and is
    returned so callers can carry it seamlessly across rollout boundaries.
    """
    num_steps = advantages.shape[0]
    adv_3d = advantages.reshape(num_steps, num_envs, n_agents)
    dones_3d = dones.reshape(num_steps, num_envs, n_agents)

    if initial_past_adv is None:
        running_past = torch.zeros(
            (num_envs, n_agents), device=advantages.device, dtype=advantages.dtype
        )
    else:
        running_past = initial_past_adv.clone()

    if beta == 0.0 or n_agents <= 1:
        return advantages, running_past

    adv_std = adv_3d.std(unbiased=False)
    norm_adv = (adv_3d - adv_3d.mean()) / (adv_std + 1e-8)

    shaping = torch.empty_like(norm_adv)
    for t in range(num_steps):
        running_past = running_past * (1.0 - dones_3d[t])
        adv_t = norm_adv[t]
        opp_mean_t = (adv_t.sum(dim=-1, keepdim=True) - adv_t) / (n_agents - 1)
        shaping[t] = running_past * opp_mean_t
        running_past = gamma * (running_past + adv_t)

    shaping_std = shaping.std(unbiased=False)
    if shaping_std > 1e-8:
        shaping = shaping / shaping_std

    aligned = norm_adv + (beta * gamma) * shaping
    return aligned.reshape_as(advantages), running_past


def _ppo_minibatch_step(
    args: argparse.Namespace,
    agent: MAPPOAgent,
    optimizer: optim.Optimizer,
    newlogprob: torch.Tensor,
    oldlogprob: torch.Tensor,
    entropy: torch.Tensor,
    newvalue: torch.Tensor,
    mb_advantages: torch.Tensor,
    mb_returns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logratio = newlogprob - oldlogprob
    ratio = logratio.exp()

    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

    pg_loss1 = -mb_advantages * ratio
    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    v_loss = 0.5 * ((newvalue.reshape(-1) - mb_returns) ** 2).mean()
    entropy_loss = entropy.mean()
    loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
    optimizer.step()
    return pg_loss, v_loss, entropy_loss


def _run_mappo(args: argparse.Namespace) -> None:
    recurrent = bool(getattr(args, "recurrent", False))
    adalign_beta = float(getattr(args, "adalign_beta", 0.0))
    ctx = _init_cleanrl_context(
        args,
        "mappo",
        extra_config={
            "recurrent": recurrent,
            "adalign_beta": adalign_beta,
            "num_steps": args.num_steps,
            "gae_lambda": args.gae_lambda,
            "num_minibatches": args.num_minibatches,
            "update_epochs": args.update_epochs,
            "clip_coef": args.clip_coef,
            "ent_coef": args.ent_coef,
            "vf_coef": args.vf_coef,
        },
    )

    batch_size = ctx.num_envs_total * args.num_steps
    minibatch_size = max(1, batch_size // args.num_minibatches)
    num_updates = max(1, args.timesteps // batch_size)
    critic_dim = ctx.state_dim + ctx.n_agents

    agent = MAPPOAgent(
        ctx.obs_dim, ctx.state_dim, ctx.n_agents, ctx.act_dim, recurrent=recurrent
    ).to(ctx.device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    obs_buf = torch.zeros((args.num_steps, ctx.num_envs_total, ctx.obs_dim), device=ctx.device)
    critic_buf = torch.zeros((args.num_steps, ctx.num_envs_total, critic_dim), device=ctx.device)
    actions_buf = torch.zeros(
        (args.num_steps, ctx.num_envs_total), dtype=torch.long, device=ctx.device
    )
    logprobs_buf = torch.zeros((args.num_steps, ctx.num_envs_total), device=ctx.device)
    rewards_buf = torch.zeros((args.num_steps, ctx.num_envs_total), device=ctx.device)
    dones_buf = torch.zeros((args.num_steps, ctx.num_envs_total), device=ctx.device)
    values_buf = torch.zeros((args.num_steps, ctx.num_envs_total), device=ctx.device)

    global_step = 0
    next_obs_np, _ = ctx.env.reset()
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=ctx.device).reshape(
        ctx.num_envs_total, ctx.obs_dim
    )
    next_critic_in = build_critic_input(next_obs, args.num_envs, ctx.n_agents, ctx.obs_dim)
    next_done = torch.zeros(ctx.num_envs_total, device=ctx.device)
    next_states = agent.init_hidden(ctx.num_envs_total, ctx.device) if recurrent else None
    running_past_adv = torch.zeros((args.num_envs, ctx.n_agents), device=ctx.device)

    arch_parts = []
    if adalign_beta != 0.0:
        arch_parts.append(f"PAA(beta={adalign_beta})")
    if recurrent:
        arch_parts.append("GRU")
    arch_parts.append("CTDE")
    arch = "-".join(arch_parts)
    print(f"CleanRL MAPPO ({arch}) | {args.timesteps:,} steps | preset={args.preset}")
    print(
        f"  obs_dim={ctx.obs_dim}  state_dim={ctx.state_dim}  act_dim={ctx.act_dim}  "
        f"n_agents={ctx.n_agents}  num_envs_total={ctx.num_envs_total}"
    )
    print(f"  batch_size={batch_size}  minibatch_size={minibatch_size}  num_updates={num_updates}")
    print(f"  device={ctx.device}\n")

    for update in range(1, num_updates + 1):
        initial_states = (
            (next_states[0].clone(), next_states[1].clone()) if next_states is not None else None
        )
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * args.lr

        for step in range(args.num_steps):
            global_step += ctx.num_envs_total
            obs_buf[step] = next_obs
            critic_buf[step] = next_critic_in
            dones_buf[step] = next_done

            with torch.no_grad():
                if next_states is not None:
                    action, logprob, _, value, next_states = agent.get_action_and_value_recurrent(
                        next_obs, next_critic_in, next_states, next_done
                    )
                else:
                    action, logprob, _, value = agent.get_action_and_value(next_obs, next_critic_in)
                values_buf[step] = value.flatten()

            actions_buf[step] = action
            logprobs_buf[step] = logprob

            next_obs_np, reward_np, terminated_np, truncated_np, infos = ctx.env.step(
                action.cpu().numpy()
            )
            terminated_arr = np.asarray(terminated_np, dtype=bool)
            truncated_arr = np.asarray(truncated_np, dtype=bool)
            done_arr = np.logical_or(terminated_arr, truncated_arr)

            step_rewards = torch.as_tensor(reward_np, dtype=torch.float32, device=ctx.device)

            # Time-limit truncation bootstrapping using true terminal observation when available
            pure_trunc = truncated_arr & ~terminated_arr
            if np.any(pure_trunc):
                real_next_np, has_term = _resolve_real_next_obs(next_obs_np, pure_trunc, infos)
                if np.any(has_term):
                    term_obs_t = torch.as_tensor(
                        real_next_np, dtype=torch.float32, device=ctx.device
                    ).reshape(ctx.num_envs_total, ctx.obs_dim)
                    term_critic_in = build_critic_input(
                        term_obs_t, args.num_envs, ctx.n_agents, ctx.obs_dim
                    )
                    with torch.no_grad():
                        if next_states is not None:
                            zeros_done = torch.zeros(ctx.num_envs_total, device=ctx.device)
                            term_values, _ = agent.get_value_recurrent(
                                term_critic_in, next_states[1], zeros_done
                            )
                            term_values = term_values.flatten()
                        else:
                            term_values = agent.get_value(term_critic_in).flatten()
                    mask_t = torch.as_tensor(has_term, dtype=torch.bool, device=ctx.device)
                    step_rewards = torch.where(
                        mask_t, step_rewards + args.gamma * term_values, step_rewards
                    )

            rewards_buf[step] = step_rewards
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=ctx.device).reshape(
                ctx.num_envs_total, ctx.obs_dim
            )
            next_critic_in = build_critic_input(next_obs, args.num_envs, ctx.n_agents, ctx.obs_dim)
            next_done = torch.as_tensor(done_arr, dtype=torch.float32, device=ctx.device)

            _record_episode_metrics(infos, global_step, ctx.tracker, ctx.writer)

        with torch.no_grad():
            if next_states is not None:
                next_value, _ = agent.get_value_recurrent(next_critic_in, next_states[1], next_done)
                next_value = next_value.flatten()
            else:
                next_value = agent.get_value(next_critic_in).flatten()
            advantages = torch.zeros_like(rewards_buf, device=ctx.device)
            lastgaelam = 0.0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones_buf[t + 1]
                    nextvalues = values_buf[t + 1]
                delta = rewards_buf[t] + args.gamma * nextvalues * nextnonterminal - values_buf[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values_buf
            # Critic trains on unaligned returns; actor uses PAA-aligned advantages when beta != 0
            actor_advantages, running_past_adv = compute_aligned_advantages(
                advantages,
                dones_buf,
                args.gamma,
                adalign_beta,
                args.num_envs,
                ctx.n_agents,
                running_past_adv,
            )

        pg_loss = v_loss = entropy_loss = torch.tensor(0.0)
        if initial_states is not None:
            # Trajectory-preserving minibatching (CleanRL ppo_atari_lstm pattern)
            env_inds = np.arange(ctx.num_envs_total)
            envs_per_batch = max(1, ctx.num_envs_total // args.num_minibatches)
            for _epoch in range(args.update_epochs):
                np.random.shuffle(env_inds)
                for start in range(0, ctx.num_envs_total, envs_per_batch):
                    mb_envs = env_inds[start : start + envs_per_batch]
                    mb_states = (
                        initial_states[0][:, mb_envs],
                        initial_states[1][:, mb_envs],
                    )
                    _, newlogprob, entropy, newvalue, _ = agent.get_action_and_value_recurrent(
                        obs_buf[:, mb_envs],
                        critic_buf[:, mb_envs],
                        mb_states,
                        dones_buf[:, mb_envs],
                        actions_buf[:, mb_envs],
                    )
                    pg_loss, v_loss, entropy_loss = _ppo_minibatch_step(
                        args,
                        agent,
                        optimizer,
                        newlogprob.reshape(-1),
                        logprobs_buf[:, mb_envs].reshape(-1),
                        entropy.reshape(-1),
                        newvalue,
                        actor_advantages[:, mb_envs].reshape(-1),
                        returns[:, mb_envs].reshape(-1),
                    )
        else:
            b_obs = obs_buf.reshape(-1, ctx.obs_dim)
            b_critic = critic_buf.reshape(-1, critic_dim)
            b_logprobs = logprobs_buf.reshape(-1)
            b_actions = actions_buf.reshape(-1)
            b_advantages = actor_advantages.reshape(-1)
            b_returns = returns.reshape(-1)

            b_inds = np.arange(batch_size)
            for _epoch in range(args.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds], b_critic[mb_inds], b_actions[mb_inds]
                    )
                    pg_loss, v_loss, entropy_loss = _ppo_minibatch_step(
                        args,
                        agent,
                        optimizer,
                        newlogprob,
                        b_logprobs[mb_inds],
                        entropy,
                        newvalue,
                        b_advantages[mb_inds],
                        b_returns[mb_inds],
                    )

        ctx.writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        ctx.writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        ctx.writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        ctx.writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)

        if update % max(1, num_updates // 20) == 0 or update == num_updates:
            print(
                f"  Update {update:>4}/{num_updates} | Steps: {global_step:>8,}/{args.timesteps:,}"
            )

    torch.save(agent.state_dict(), ctx.log_dir / "model.pt")
    ctx.tracker.close()
    ctx.writer.close()
    ctx.env.close()


# ---------------------------------------------------------------------------
# DQN (Independent Q-Learning, reusing SB3 ReplayBuffer / Polyak / Schedule)
# ---------------------------------------------------------------------------
def _run_dqn(args: argparse.Namespace) -> None:
    ctx = _init_cleanrl_context(
        args,
        "dqn",
        extra_config={
            "buffer_size": args.buffer_size,
            "tau": args.tau,
            "target_network_frequency": args.target_network_frequency,
            "start_epsilon": args.start_e,
            "end_epsilon": args.end_e,
            "exploration_fraction": args.exploration_fraction,
        },
    )

    q_network = DQNNetwork(ctx.obs_dim, ctx.act_dim).to(ctx.device)
    target_network = DQNNetwork(ctx.obs_dim, ctx.act_dim).to(ctx.device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=args.lr)

    rb = SB3ReplayBuffer(
        args.buffer_size,
        ctx.env.observation_space,
        ctx.env.action_space,
        device=ctx.device,
        n_envs=ctx.num_envs_total,
        handle_timeout_termination=True,
    )
    eps_schedule = get_linear_fn(args.start_e, args.end_e, args.exploration_fraction)

    next_obs_np, _ = ctx.env.reset()
    global_step = 0
    last_train_step = 0
    last_target_step = 0
    last_log_step = 0
    log_interval = max(1, args.timesteps // 20)
    current_loss = 0.0

    print(f"CleanRL DQN | {args.timesteps:,} steps | preset={args.preset}")
    print(f"  obs_dim={ctx.obs_dim}  act_dim={ctx.act_dim}  num_envs_total={ctx.num_envs_total}")
    print(f"  buffer_size={args.buffer_size}  batch_size={args.batch_size}")
    print(f"  device={ctx.device}\n")

    while global_step < args.timesteps:
        progress_remaining = max(0.0, 1.0 - global_step / max(1, args.timesteps))
        epsilon = float(eps_schedule(progress_remaining))

        if random.random() < epsilon:
            actions = np.array([ctx.env.action_space.sample() for _ in range(ctx.num_envs_total)])
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(
                    next_obs_np, dtype=torch.float32, device=ctx.device
                ).reshape(ctx.num_envs_total, ctx.obs_dim)
                actions = q_network(obs_t).argmax(dim=1).cpu().numpy()

        new_obs_np, reward_np, terminated_np, truncated_np, infos = ctx.env.step(actions)
        terminated_arr = np.asarray(terminated_np, dtype=bool)
        truncated_arr = np.asarray(truncated_np, dtype=bool)
        done_arr = np.logical_or(terminated_arr, truncated_arr)

        pure_trunc = truncated_arr & ~terminated_arr
        real_next_obs, has_term_obs = _resolve_real_next_obs(new_obs_np, pure_trunc, infos)
        # Only mark TimeLimit.truncated for SB3 ReplayBuffer when terminal_obs was substituted
        rb_infos = [
            {"TimeLimit.truncated": bool(pure_trunc[i] and has_term_obs[i])}
            for i in range(ctx.num_envs_total)
        ]

        rb.add(
            next_obs_np,
            real_next_obs,
            actions.reshape(ctx.num_envs_total, 1),
            reward_np,
            done_arr,
            rb_infos,
        )
        next_obs_np = new_obs_np
        global_step += ctx.num_envs_total

        _record_episode_metrics(infos, global_step, ctx.tracker, ctx.writer)

        if (
            global_step >= args.learning_starts
            and rb.size() * ctx.num_envs_total >= args.batch_size
            and global_step - last_train_step >= args.train_frequency
        ):
            last_train_step = global_step
            data = rb.sample(args.batch_size)
            s_obs = data.observations.float().reshape(args.batch_size, ctx.obs_dim)
            s_next_obs = data.next_observations.float().reshape(args.batch_size, ctx.obs_dim)
            s_actions = data.actions.long()
            s_rewards = data.rewards.float().squeeze(-1)
            s_dones = data.dones.float().squeeze(-1)

            with torch.no_grad():
                target_max, _ = target_network(s_next_obs).max(dim=1)
                td_target = s_rewards + args.gamma * target_max * (1.0 - s_dones)
            old_val = q_network(s_obs).gather(1, s_actions).squeeze(-1)
            loss = F.mse_loss(old_val, td_target)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_network.parameters(), getattr(args, "max_grad_norm", 10.0))
            optimizer.step()
            current_loss = loss.item()

        if (
            global_step >= args.learning_starts
            and global_step - last_target_step >= args.target_network_frequency
        ):
            last_target_step = global_step
            polyak_update(q_network.parameters(), target_network.parameters(), args.tau)

        if global_step - last_log_step >= log_interval or global_step >= args.timesteps:
            last_log_step = global_step
            print(
                f"  Steps: {global_step:>8,}/{args.timesteps:,} | "
                f"Loss: {current_loss:>7.4f} | Epsilon: {epsilon:.4f}"
            )

    torch.save(q_network.state_dict(), ctx.log_dir / "model.pt")
    ctx.tracker.close()
    ctx.writer.close()
    ctx.env.close()


# ---------------------------------------------------------------------------
# Value Decomposition (Unified VDN & QMIX)
# ---------------------------------------------------------------------------
def _make_mixer(algorithm: str, n_agents: int, state_dim: int) -> nn.Module:
    if algorithm == "qmix":
        return QMixer(n_agents, state_dim)
    if algorithm == "vdn":
        return VDNMixer()
    raise ValueError(f"Unsupported value-decomposition algorithm: {algorithm}")


def _run_value_decomposition(args: argparse.Namespace, algorithm: str) -> None:
    ctx = _init_cleanrl_context(
        args,
        algorithm,
        extra_config={
            "buffer_size": args.buffer_size,
            "tau": args.tau,
            "target_network_frequency": args.target_network_frequency,
            "start_epsilon": args.start_e,
            "end_epsilon": args.end_e,
            "exploration_fraction": args.exploration_fraction,
        },
    )

    q_network = DQNNetwork(ctx.obs_dim, ctx.act_dim).to(ctx.device)
    target_network = DQNNetwork(ctx.obs_dim, ctx.act_dim).to(ctx.device)
    target_network.load_state_dict(q_network.state_dict())

    mixer = _make_mixer(algorithm, ctx.n_agents, ctx.state_dim).to(ctx.device)
    target_mixer = _make_mixer(algorithm, ctx.n_agents, ctx.state_dim).to(ctx.device)
    target_mixer.load_state_dict(mixer.state_dict())

    all_params = list(q_network.parameters()) + list(mixer.parameters())
    optimizer = optim.Adam(all_params, lr=args.lr)
    rb = JointReplayBuffer(args.buffer_size, ctx.n_agents, ctx.obs_dim, ctx.state_dim, ctx.device)
    eps_schedule = get_linear_fn(args.start_e, args.end_e, args.exploration_fraction)

    next_obs_np, _ = ctx.env.reset()
    next_obs_flat = next_obs_np.reshape(args.num_envs, ctx.n_agents, ctx.obs_dim)
    next_state_flat = next_obs_flat.reshape(args.num_envs, ctx.state_dim)

    global_step = 0
    last_train_step = 0
    last_target_step = 0
    last_log_step = 0
    log_interval = max(1, args.timesteps // 20)
    current_loss = 0.0

    print(f"CleanRL {algorithm.upper()} | {args.timesteps:,} steps | preset={args.preset}")
    print(
        f"  obs_dim={ctx.obs_dim}  state_dim={ctx.state_dim}  act_dim={ctx.act_dim}  "
        f"n_agents={ctx.n_agents}"
    )
    print(f"  buffer_size={args.buffer_size}  batch_size={args.batch_size}")
    print(f"  device={ctx.device}\n")

    while global_step < args.timesteps:
        progress_remaining = max(0.0, 1.0 - global_step / max(1, args.timesteps))
        epsilon = float(eps_schedule(progress_remaining))

        if random.random() < epsilon:
            actions_flat = np.array(
                [ctx.env.action_space.sample() for _ in range(ctx.num_envs_total)]
            )
            actions = actions_flat.reshape(args.num_envs, ctx.n_agents)
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(
                    next_obs_flat, dtype=torch.float32, device=ctx.device
                ).reshape(-1, ctx.obs_dim)
                actions = (
                    q_network(obs_t)
                    .argmax(dim=1)
                    .cpu()
                    .numpy()
                    .reshape(args.num_envs, ctx.n_agents)
                )

        new_obs_np, reward_np, terminated_np, truncated_np, infos = ctx.env.step(actions.flatten())
        terminated_arr = np.asarray(terminated_np, dtype=bool)
        truncated_arr = np.asarray(truncated_np, dtype=bool)
        pure_trunc = truncated_arr & ~terminated_arr

        real_next_np, has_term_obs = _resolve_real_next_obs(new_obs_np, pure_trunc, infos)
        real_next_obs_flat = real_next_np.reshape(args.num_envs, ctx.n_agents, ctx.obs_dim)
        real_next_state_flat = real_next_obs_flat.reshape(args.num_envs, ctx.state_dim)

        env_rewards = (
            np.asarray(reward_np, dtype=np.float32).reshape(args.num_envs, ctx.n_agents).sum(axis=1)
        )
        env_terminated = terminated_arr.reshape(args.num_envs, ctx.n_agents).any(axis=1)
        env_pure_trunc = pure_trunc.reshape(args.num_envs, ctx.n_agents).any(axis=1)
        env_has_term = has_term_obs.reshape(args.num_envs, ctx.n_agents).all(axis=1)
        # Only bootstrap across truncation when every agent's true terminal_obs was captured;
        # otherwise mask the transition so we never bootstrap from the next episode's reset obs.
        env_mask_done = env_terminated | (env_pure_trunc & ~env_has_term)

        for i in range(args.num_envs):
            rb.add(
                next_obs_flat[i],
                real_next_obs_flat[i],
                next_state_flat[i],
                real_next_state_flat[i],
                actions[i],
                float(env_rewards[i]),
                bool(env_mask_done[i]),
            )

        next_obs_flat = new_obs_np.reshape(args.num_envs, ctx.n_agents, ctx.obs_dim)
        next_state_flat = next_obs_flat.reshape(args.num_envs, ctx.state_dim)
        global_step += ctx.num_envs_total

        _record_episode_metrics(infos, global_step, ctx.tracker, ctx.writer)

        if (
            global_step >= args.learning_starts
            and rb.size >= args.batch_size
            and global_step - last_train_step >= args.train_frequency
        ):
            last_train_step = global_step
            (
                s_obs,
                s_next_obs,
                s_states,
                s_next_states,
                s_actions,
                s_rewards,
                s_terminated,
            ) = rb.sample(args.batch_size)

            mac_out = q_network(s_obs.view(-1, ctx.obs_dim)).view(
                args.batch_size, ctx.n_agents, ctx.act_dim
            )
            chosen_action_qvals = torch.gather(
                mac_out, dim=2, index=s_actions.unsqueeze(2)
            ).squeeze(2)

            with torch.no_grad():
                s_next_flat = s_next_obs.view(-1, ctx.obs_dim)
                next_actions = (
                    q_network(s_next_flat)
                    .view(args.batch_size, ctx.n_agents, ctx.act_dim)
                    .argmax(dim=2, keepdim=True)
                )
                target_mac_out = target_network(s_next_flat).view(
                    args.batch_size, ctx.n_agents, ctx.act_dim
                )
                target_max_qvals = torch.gather(target_mac_out, dim=2, index=next_actions).squeeze(
                    2
                )

                target_tot = target_mixer(target_max_qvals, s_next_states)
                td_target = s_rewards.unsqueeze(1) + args.gamma * target_tot * (
                    1.0 - s_terminated.unsqueeze(1)
                )

            chosen_action_qvals_tot = mixer(chosen_action_qvals, s_states)
            loss = F.mse_loss(chosen_action_qvals_tot, td_target)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(all_params, getattr(args, "max_grad_norm", 10.0))
            optimizer.step()
            current_loss = loss.item()

        if (
            global_step >= args.learning_starts
            and global_step - last_target_step >= args.target_network_frequency
        ):
            last_target_step = global_step
            polyak_update(q_network.parameters(), target_network.parameters(), args.tau)
            polyak_update(mixer.parameters(), target_mixer.parameters(), args.tau)

        if global_step - last_log_step >= log_interval or global_step >= args.timesteps:
            last_log_step = global_step
            print(
                f"  Steps: {global_step:>8,}/{args.timesteps:,} | "
                f"Loss: {current_loss:>7.4f} | Epsilon: {epsilon:.4f}"
            )

    torch.save(
        {"q_net": q_network.state_dict(), "mixer": mixer.state_dict()},
        ctx.log_dir / "model.pt",
    )
    ctx.tracker.close()
    ctx.writer.close()
    ctx.env.close()
