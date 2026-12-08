import numpy as np
import torch
from torch import nn

from PPO.agent import ActorCritic
from PPO.memory import PPOMemory


class PPO:
    def __init__(
        self,
        state_dim=None,
        action_dim: int = 2,
        batch_size: int = 256,
        buffer_size: int = 4096,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        num_of_epochs: int = 10,
        eps_clip: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        action_sd_init: float = 0.6,
        *,
        use_vision: bool = False,
        telemetry_dim: int = 18,
        gae_lambda: float = 0.95,
        max_grad_norm: float = 0.5,
        target_kl: float | None = 0.03,
        min_action_sd: float = 0.05,
        max_action_sd: float = 1.0,
        device=None,
    ):
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.use_vision = use_vision
        self.telemetry_dim = telemetry_dim
        self.action_dim = int(action_dim)
        self.action_sd = max(min_action_sd, min(max_action_sd, float(action_sd_init)))
        self.min_action_sd = float(min_action_sd)
        self.max_action_sd = float(max_action_sd)

        self.buffer = PPOMemory()

        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.num_of_epochs = num_of_epochs
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl

        self.policy = ActorCritic(
            state_dim=state_dim,
            action_dim=self.action_dim,
            action_sd_init=self.action_sd,
            device=self.device,
            use_vision=use_vision,
            telemetry_dim=telemetry_dim,
            min_action_sd=min_action_sd,
            max_action_sd=max_action_sd,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": list(self.policy.actor.parameters()) + [self.policy.log_std],
                    "lr": lr_actor,
                },
                {
                    "params": self.policy.critic.parameters(),
                    "lr": lr_critic,
                },
            ]
        )

        self.policy_old = ActorCritic(
            state_dim=state_dim,
            action_dim=self.action_dim,
            action_sd_init=self.action_sd,
            device=self.device,
            use_vision=use_vision,
            telemetry_dim=telemetry_dim,
            min_action_sd=min_action_sd,
            max_action_sd=max_action_sd,
        ).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

    def _prepare_single_state(self, state):
        """Return (model_input_on_device, cpu_state_for_buffer)."""
        if isinstance(state, dict):
            tel_cpu = torch.as_tensor(state["telemetry"], dtype=torch.float32).detach().cpu()
            if tel_cpu.dim() == 2 and tel_cpu.shape[0] == 1:
                tel_cpu = tel_cpu.squeeze(0)
            tel_model = tel_cpu.unsqueeze(0).to(self.device)

            if self.use_vision:
                fs_cpu = torch.as_tensor(state["framestack"], dtype=torch.float32).detach().cpu()
                if fs_cpu.dim() == 5 and fs_cpu.shape[0] == 1:
                    fs_cpu = fs_cpu.squeeze(0)
                fs_model = fs_cpu.unsqueeze(0).to(self.device)
                return {"framestack": fs_model, "telemetry": tel_model}, {
                    "framestack": fs_cpu,
                    "telemetry": tel_cpu,
                }

            return {"telemetry": tel_model}, {"telemetry": tel_cpu}

        if self.use_vision:
            raise ValueError("use_vision=True requires dict observations with 'framestack' and 'telemetry'.")

        tel_cpu = torch.as_tensor(state, dtype=torch.float32).detach().cpu()
        if tel_cpu.dim() == 2 and tel_cpu.shape[0] == 1:
            tel_cpu = tel_cpu.squeeze(0)
        tel_model = tel_cpu.unsqueeze(0).to(self.device)
        return tel_model, tel_cpu

    def set_action_sd(self, new_action_sd: float) -> None:
        clamped = max(self.min_action_sd, min(self.max_action_sd, float(new_action_sd)))
        self.action_sd = clamped
        self.policy.set_action_sd(clamped)
        self.policy_old.set_action_sd(clamped)

    def decay_action_sd(self, action_sd_decay_rate: float, min_action_sd: float | None = None) -> None:
        floor = self.min_action_sd if min_action_sd is None else max(self.min_action_sd, float(min_action_sd))
        decayed = max(floor, round(self.action_sd - action_sd_decay_rate, 4))
        self.set_action_sd(decayed)

    def decay_ent_coef(self, ent_coef_decay_rate: float, min_ent_coef_cutoff: float) -> None:
        _ent_coef = self.ent_coef / ent_coef_decay_rate
        self.ent_coef = 0.0 if _ent_coef < min_ent_coef_cutoff else _ent_coef

    def select_action(self, state, deterministic: bool = False) -> np.ndarray:
        self.policy_old.eval()
        with torch.no_grad():
            model_state, cpu_state = self._prepare_single_state(state)
            action, action_logprob, state_val = self.policy_old.act(
                model_state, deterministic=deterministic
            )

        self.buffer.states.append(cpu_state)
        self.buffer.actions.append(action.squeeze(0).detach().cpu())
        self.buffer.logprobs.append(action_logprob.squeeze(0).detach().cpu())
        self.buffer.state_values.append(state_val.reshape(-1)[0].detach().cpu())

        return action.detach().cpu().numpy().flatten().astype(np.float32)

    def compute_value(self, state) -> float:
        self.policy_old.eval()
        with torch.no_grad():
            model_state, _ = self._prepare_single_state(state)
            val = self.policy_old.critic(model_state)
        return float(val.reshape(-1)[0].item())

    def record_transition(
        self,
        reward: float,
        terminated: bool,
        truncated: bool,
        next_state=None,
    ) -> None:
        term = bool(terminated)
        trunc = bool(truncated)
        self.buffer.rewards.append(float(reward))
        self.buffer.dones.append(term)
        self.buffer.truncateds.append(trunc)

        if trunc and not term and next_state is not None:
            bootstrap_val = self.compute_value(next_state)
        else:
            bootstrap_val = 0.0
        self.buffer.bootstrap_values.append(bootstrap_val)

    def sync_old_policy(self) -> None:
        self.policy_old.load_state_dict(self.policy.state_dict())

    def update_from_batch(self, batch: dict, last_value: float = 0.0) -> dict[str, float]:
        rewards_list = batch["rewards"]
        n = len(rewards_list)
        if n == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "approx_kl": 0.0,
                "clip_fraction": 0.0,
            }

        dones = batch["dones"]
        truncateds = batch["truncateds"]
        bootstrap_values = batch["bootstrap_values"]

        old_actions = torch.stack(batch["actions"], dim=0).detach().cpu()
        old_logprobs = torch.stack(batch["logprobs"], dim=0).detach().cpu()
        old_state_values = torch.stack(batch["state_values"], dim=0).detach().cpu()
        rewards = torch.as_tensor(rewards_list, dtype=torch.float32)

        raw_states = batch["states"]
        if isinstance(raw_states[0], dict):
            states_cpu: dict[str, torch.Tensor] | torch.Tensor = {
                "telemetry": torch.stack([s["telemetry"] for s in raw_states], dim=0).detach().cpu()
            }
            if "framestack" in raw_states[0]:
                states_cpu["framestack"] = (
                    torch.stack([s["framestack"] for s in raw_states], dim=0).detach().cpu()
                )
        else:
            states_cpu = torch.stack(raw_states, dim=0).detach().cpu()

        advantages = torch.zeros(n, dtype=torch.float32)
        gae = 0.0
        for t in reversed(range(n)):
            if dones[t]:
                next_non_terminal = 0.0
                next_val = 0.0
            elif truncateds[t]:
                next_non_terminal = 0.0
                next_val = float(bootstrap_values[t])
            else:
                next_non_terminal = 1.0
                next_val = float(last_value) if t == n - 1 else float(old_state_values[t + 1].item())

            delta = float(rewards[t].item()) + self.gamma * next_val - float(old_state_values[t].item())
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[t] = gae

        returns = advantages + old_state_values

        self.policy.train()
        minibatch_size = min(self.batch_size, n)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_clip_fraction = 0.0
        num_updates = 0

        for _ in range(self.num_of_epochs):
            perm = torch.randperm(n)
            epoch_kl_sum = 0.0
            epoch_batches = 0

            for start in range(0, n, minibatch_size):
                mb_idx = perm[start : start + minibatch_size]

                if isinstance(states_cpu, dict):
                    mb_states = {k: v[mb_idx].to(self.device) for k, v in states_cpu.items()}
                else:
                    mb_states = states_cpu[mb_idx].to(self.device)

                mb_actions = old_actions[mb_idx].to(self.device)
                mb_old_logprobs = old_logprobs[mb_idx].to(self.device)
                mb_advantages = advantages[mb_idx].to(self.device)
                mb_returns = returns[mb_idx].to(self.device)

                if len(mb_advantages) > 1:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                logprobs, state_values, dist_entropy = self.policy.evaluate(mb_states, mb_actions)
                state_values = state_values.squeeze(-1)

                log_ratios = logprobs - mb_old_logprobs
                ratios = torch.exp(log_ratios)

                surr1 = ratios * mb_advantages
                surr2 = (
                    torch.clamp(ratios, 1.0 - self.eps_clip, 1.0 + self.eps_clip) * mb_advantages
                )

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = self.MseLoss(state_values, mb_returns)
                entropy_loss = dist_entropy.mean()

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratios - 1.0) - log_ratios).mean().item()
                    clip_fraction = ((ratios - 1.0).abs() > self.eps_clip).float().mean().item()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy_loss.item()
                total_approx_kl += approx_kl
                total_clip_fraction += clip_fraction
                num_updates += 1

                epoch_kl_sum += approx_kl
                epoch_batches += 1

            if self.target_kl is not None and epoch_batches > 0:
                epoch_kl = epoch_kl_sum / epoch_batches
                if epoch_kl > 1.5 * self.target_kl:
                    break

        denom = max(num_updates, 1)
        return {
            "policy_loss": total_policy_loss / denom,
            "value_loss": total_value_loss / denom,
            "entropy": total_entropy / denom,
            "approx_kl": total_approx_kl / denom,
            "clip_fraction": total_clip_fraction / denom,
        }

    def update(self, last_state=None) -> dict[str, float]:
        batch = self.buffer.snapshot_and_clear()
        last_value = self.compute_value(last_state) if last_state is not None else 0.0
        metrics = self.update_from_batch(batch, last_value=last_value)
        self.sync_old_policy()
        return metrics

    def save(self, checkpoint_path: str) -> None:
        torch.save(self.policy_old.state_dict(), checkpoint_path)

    def load(self, checkpoint_path: str) -> None:
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.policy_old.load_state_dict(state_dict)
        self.policy.load_state_dict(state_dict)

    def save_weights(self, path: str) -> None:
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "policy_old_state_dict": self.policy_old.state_dict(),
            },
            path,
        )

    def load_weights(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.policy_old.load_state_dict(checkpoint["policy_old_state_dict"])
