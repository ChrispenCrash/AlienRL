import os
from collections import deque
from datetime import datetime

import gymnasium as gym
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from PPO.PPO import PPO


def main() -> None:
    run_start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    env_name = "Pendulum-v1"

    batch_size = 256
    buffer_size = 4096
    max_training_timesteps = 1_000_000

    print_freq = 50
    save_model_freq = 50_000

    action_sd = 0.6
    action_sd_decay_rate = 0.05
    min_action_sd = 0.1
    action_sd_decay_freq = 250_000

    num_of_epochs = 10
    eps_clip = 0.2
    gamma = 0.99
    lr_actor = 3e-4
    lr_critic = 1e-3
    ent_coef = 0.0
    vf_coef = 0.5

    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    checkpoint_path = os.path.join("models", f"{run_start_time}_{ent_coef}")
    os.makedirs(checkpoint_path, exist_ok=True)

    logs_dir = os.path.join("runs", f"{run_start_time}_{ent_coef}")
    writer = SummaryWriter(logs_dir)

    agent = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        batch_size=batch_size,
        buffer_size=buffer_size,
        lr_actor=lr_actor,
        lr_critic=lr_critic,
        gamma=gamma,
        num_of_epochs=num_of_epochs,
        eps_clip=eps_clip,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        action_sd_init=action_sd,
        use_vision=False,
        telemetry_dim=state_dim,
    )

    print("Initialisation complete.")
    start_time = datetime.now().replace(microsecond=0)
    print("Training started at: ", start_time)

    total_episodes = 0
    global_step_num = 0
    episode_num = 1

    reward_history: deque[float] = deque(maxlen=100)
    best_reward = float("-inf")

    while global_step_num <= max_training_timesteps:
        state, _ = env.reset()
        episode_reward = 0.0
        done = False
        trunc = False

        while not done and not trunc:
            action = agent.select_action(state)
            env_action = np.clip(action, env.action_space.low, env.action_space.high)
            state, reward, done, trunc, _ = env.step(env_action)

            agent.record_transition(reward, done, trunc, next_state=state)

            global_step_num += 1
            episode_reward += reward

            if len(agent.buffer) >= buffer_size:
                metrics = agent.update(last_state=None if (done or trunc) else state)
                writer.add_scalar("Loss/Policy", metrics["policy_loss"], global_step=global_step_num)
                writer.add_scalar("Loss/Value", metrics["value_loss"], global_step=global_step_num)
                writer.add_scalar("Policy/Entropy", metrics["entropy"], global_step=global_step_num)
                writer.add_scalar("Policy/ApproxKL", metrics["approx_kl"], global_step=global_step_num)

            if global_step_num % action_sd_decay_freq == 0:
                agent.decay_action_sd(action_sd_decay_rate, min_action_sd)

            if global_step_num % save_model_freq == 0:
                print("Saving model.")
                agent.save(os.path.join(checkpoint_path, f"{global_step_num}.pth"))

        reward_history.append(episode_reward)
        avg_reward = float(np.mean(reward_history))

        if avg_reward > best_reward and len(reward_history) >= 100:
            best_reward = avg_reward

        if (total_episodes + 1) % print_freq == 0:
            print(
                f"Episode: {episode_num} \t Total Steps: {global_step_num} \t "
                f"Average Reward: {avg_reward:.02f} \t Best Reward: {best_reward:.02f}, \t "
                f"Elapsed Time: {datetime.now().replace(microsecond=0) - start_time}"
            )

        writer.add_scalar("Reward", episode_reward, global_step=global_step_num)
        writer.add_scalar("Average Reward", avg_reward, global_step=global_step_num)

        total_episodes += 1
        episode_num += 1

    writer.close()
    env.close()

    end_time = datetime.now().replace(microsecond=0)
    print()
    print("Started training at: ", start_time)
    print("Finished training at: ", end_time)
    print("Total training time: ", end_time - start_time)


if __name__ == "__main__":
    main()
