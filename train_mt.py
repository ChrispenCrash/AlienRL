import argparse
import concurrent.futures
import os
import time
from datetime import datetime
from threading import Lock

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from AlienEnv.alienrl_env import AlienRLEnv
from PPO.PPO import PPO


def parse_args():
    parser = argparse.ArgumentParser(description="Asynchronous background-update PPO trainer for AlienRL.")
    parser.add_argument("--timesteps", type=int, default=10_000_000, help="Total training timesteps.")
    parser.add_argument("--buffer-size", type=int, default=4096, help="Rollout buffer size before each PPO update.")
    parser.add_argument("--batch-size", type=int, default=1024, help="Minibatch size for PPO updates.")
    parser.add_argument("--epochs", type=int, default=128, help="Number of PPO optimization epochs per update.")
    parser.add_argument("--use-vision", action="store_true", help="Enable framestack CNN inputs in addition to telemetry.")
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint .pth file to resume from.")
    parser.add_argument("--udp-telemetry", action="store_true", help="Enable UDP reward breakdown broadcasting.")
    parser.add_argument("--lr", type=float, default=0.0003, help="Learning rate for actor and critic optimizers.")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient.")
    parser.add_argument("--eps-clip", type=float, default=0.3, help="PPO clipping epsilon.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor gamma.")
    parser.add_argument("--save-freq", type=int, default=25_000, help="Checkpoint save frequency in timesteps.")
    return parser.parse_args()


def main():
    args = parse_args()
    run_start_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    print_freq = 1
    action_sd = 0.6
    action_sd_decay_rate = 0.05
    min_action_sd = 0.1
    action_sd_decay_freq = 1_000_000

    ent_coef_decay_freq = 1_000_000
    ent_coef_decay_rate = 10
    min_ent_coef_cutoff = 0.001

    vf_coef = 0.5

    env = AlienRLEnv(use_vision=args.use_vision, enable_udp_telemetry=args.udp_telemetry)

    telemetry_dim = env.observation_space["telemetry"].shape[0]
    action_dim = env.action_space.shape[0]

    checkpoint_path = os.path.join("models", f"{run_start_time}_{args.ent_coef}")
    os.makedirs(checkpoint_path, exist_ok=True)

    logs_dir = os.path.join("runs", f"{run_start_time}_{args.ent_coef}")
    writer = SummaryWriter(logs_dir)

    agent = PPO(
        state_dim=None,
        action_dim=action_dim,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        lr_actor=args.lr,
        lr_critic=args.lr,
        gamma=args.gamma,
        num_of_epochs=args.epochs,
        eps_clip=args.eps_clip,
        ent_coef=args.ent_coef,
        vf_coef=vf_coef,
        action_sd_init=action_sd,
        use_vision=args.use_vision,
        telemetry_dim=telemetry_dim,
    )

    if args.resume:
        agent.load(args.resume)
        print(f"Resumed model from {args.resume}")

    print("Initialisation complete.")

    start_time = datetime.now().replace(microsecond=0)
    print("Training started at: ", start_time)

    total_episodes = 0
    global_step_num = 0
    episode_num = 1
    best_reward = -float("inf")

    reward_history = []
    episode_times = []
    agent_update_times = []

    update_lock = Lock()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = None
    agent_update_start_time = 0.0

    try:
        env.controller.set_inputs(0.0, 0.5)

        while global_step_num < args.timesteps:
            episode_start = time.perf_counter()
            state, _ = env.reset()

            episode_reward = 0.0
            terminated = False
            truncated = False

            while not terminated and not truncated:
                if future is not None and future.done():
                    metrics = future.result()
                    agent_update_times.append(float(time.perf_counter() - agent_update_start_time))

                    for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"):
                        if key in metrics:
                            writer.add_scalar(f"PPO/{key}", metrics[key], global_step=global_step_num)

                    with update_lock:
                        agent.sync_old_policy()

                    print("Agent updated and old policy synced.")
                    future = None

                action = agent.select_action(state)
                next_state, reward, terminated, truncated, _info = env.step(action)
                agent.record_transition(reward, terminated, truncated, next_state=next_state)
                state = next_state

                global_step_num += 1
                episode_reward += reward

                if len(agent.buffer) >= args.buffer_size and future is None:
                    agent_update_start_time = time.perf_counter()
                    batch = agent.buffer.snapshot_and_clear()
                    last_value = 0.0 if (terminated or truncated) else agent.compute_value(state)
                    print("Submitting background agent update...")
                    future = executor.submit(agent.update_from_batch, batch, last_value)

                if global_step_num % action_sd_decay_freq == 0:
                    agent.decay_action_sd(action_sd_decay_rate, min_action_sd)

                if global_step_num % ent_coef_decay_freq == 0:
                    agent.decay_ent_coef(ent_coef_decay_rate, min_ent_coef_cutoff)

                if global_step_num % args.save_freq == 0:
                    print("Saving model...")
                    agent.save(os.path.join(checkpoint_path, f"{global_step_num}.pth"))

                if global_step_num >= args.timesteps:
                    break

            episode_times.append(float(time.perf_counter() - episode_start))
            reward_history.append(episode_reward)

            avg_episode_time = float(np.mean(episode_times[-100:]))
            avg_reward = float(np.mean(reward_history[-100:]))
            avg_agent_update_time = float(np.mean(agent_update_times[-100:])) if agent_update_times else 0.0

            if avg_reward > best_reward and len(reward_history) >= 100:
                best_reward = avg_reward

            if (total_episodes + 1) % print_freq == 0:
                print("============================================================================================")
                print(
                    f"Episode: {episode_num} \t Total Steps: {global_step_num} \t "
                    f"Average Reward: {avg_reward:9.02f} \t Best Reward: {best_reward:.02f}"
                )
                print(
                    f"Elapsed Time: {datetime.now().replace(microsecond=0) - start_time} \t "
                    f"Avg Episode Time: {avg_episode_time:.2f}s \t Avg Agent Update Time: {avg_agent_update_time:.2f}s"
                )
                print("============================================================================================")

            writer.add_scalar("Reward", episode_reward, global_step=global_step_num)
            writer.add_scalar("Average Reward", avg_reward, global_step=global_step_num)
            writer.add_scalar("Agent Train Time(s)", avg_agent_update_time, global_step=global_step_num)

            total_episodes += 1
            episode_num += 1
    finally:
        if future is not None and not future.cancel():
            exc = future.exception()
            if exc is not None:
                print(f"Background update failed during shutdown: {exc}")
        executor.shutdown(wait=True)
        writer.close()
        env.close()

    end_time = datetime.now().replace(microsecond=0)
    print()
    print("Started training at: ", start_time)
    print("Finished training at: ", end_time)
    print("Total training time: ", end_time - start_time)


if __name__ == "__main__":
    main()
