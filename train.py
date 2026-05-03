"""
train.py
Main training script. Run this to start training the PPO agent.

    python train.py

The agent will:
  1. Attach to the running GTA Vice City process
  2. Read game state from memory every step
  3. Send actions via DirectInput
  4. Train using PPO (Stable-Baselines3)
  5. Save checkpoints to ./models/
  6. Log to TensorBoard — view with: tensorboard --logdir logs/tb

Goal coordinates default to the first safehouse in Vice City.
Edit GOAL_X / GOAL_Y below to set your own target location.
"""

import os
import sys
import time

import yaml
from rich.console import Console
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.env_checker import check_env

from environment.env import GTAViceCityEnv
from utils.callbacks import TrainingStatsCallback

console = Console()

# ------------------------------------------------------------------
# Target location — where should the agent try to drive to?
# Use Cheat Engine or a trainer to find coordinates in-game.
# ------------------------------------------------------------------
GOAL_X = 241.27      # Ocean View Hotel safehouse (starter location)
GOAL_Y = -1279.01

CONFIG_PATH = "config.yaml"


def main():
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    t = cfg["training"]

    console.rule("[bold]GTA Vice City — RL Training[/bold]")
    console.print(f"  Goal: ({GOAL_X}, {GOAL_Y})")
    console.print(f"  Algorithm: {t['algorithm']}")
    console.print(f"  Total timesteps: {t['total_timesteps']:,}")
    console.print()

    # ------------------------------------------------------------------
    # Build environment
    # ------------------------------------------------------------------
    env = GTAViceCityEnv(
        goal=(GOAL_X, GOAL_Y),
        config_path=CONFIG_PATH,
        max_steps=500,  # Reduced for faster episodes
    )

    # Validate the env conforms to Gymnasium API before training
    console.print("[dim]Checking environment...[/dim]")
    check_env(env, warn=True)
    console.print("[green]✓ Environment OK[/green]\n")

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    os.makedirs(t["checkpoint_dir"], exist_ok=True)
    os.makedirs(t["tensorboard_log"], exist_ok=True)

    model = PPO(
        policy           = "MlpPolicy",
        env              = env,
        learning_rate    = t["learning_rate"],
        n_steps          = t["n_steps"],
        batch_size       = t["batch_size"],
        n_epochs         = t["n_epochs"],
        gamma            = t["gamma"],
        gae_lambda       = t["gae_lambda"],
        clip_range       = t["clip_range"],
        ent_coef         = t["ent_coef"],
        tensorboard_log  = t["tensorboard_log"],
        verbose          = 1,
    )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    checkpoint_cb = CheckpointCallback(
        save_freq   = t["save_freq"],
        save_path   = t["checkpoint_dir"],
        name_prefix = "gtavc_ppo",
        verbose     = 1,
    )
    
    stats_cb = TrainingStatsCallback(
        verbose=1,
        log_freq=10,  # Log stats every 10 episodes
    )
    
    callback_list = CallbackList([checkpoint_cb, stats_cb])

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    console.print("[bold green]Starting training — switch to the game window now![/bold green]")
    console.print("Training begins in [bold]5 seconds[/bold]...")
    time.sleep(5)

    try:
        model.learn(
            total_timesteps  = t["total_timesteps"],
            callback         = callback_list,
            tb_log_name      = "gtavc_ppo",
            reset_num_timesteps = True,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user.[/yellow]")
    finally:
        final_path = os.path.join(t["checkpoint_dir"], "gtavc_ppo_final")
        model.save(final_path)
        console.print(f"[green]✓ Model saved to {final_path}.zip[/green]")
        env.close()


if __name__ == "__main__":
    main()
