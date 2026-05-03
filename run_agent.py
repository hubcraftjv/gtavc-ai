"""
run_agent.py
Load a trained model and watch it play.

    python run_agent.py --model models/gtavc_ppo_final.zip
"""

import argparse
import time

from rich.console import Console
from rich.table import Table
from stable_baselines3 import PPO

from environment.env import GTAViceCityEnv

console = Console()

GOAL_X = 225.00
GOAL_Y = -1277.30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .zip model file")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    print(args)

    env = GTAViceCityEnv(goal=(GOAL_X, GOAL_Y), max_steps=2000)
    model = PPO.load(args.model, env=env)

    console.print(f"[green]✓ Loaded model: {args.model}[/green]")
    console.print("Switch to the game window. Starting in 3 seconds...\n")
    time.sleep(3)

    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            ep_reward += reward
            steps     += 1
            done = terminated or truncated

        console.print(
            f"Episode {ep:2d} | "
            f"steps={steps:4d} | "
            f"reward={ep_reward:8.1f} | "
            f"goal={'YES' if info['goal_reached'] else 'no ':3s} | "
            f"dist={info['dist_to_goal']:7.1f}"
        )

    env.close()


if __name__ == "__main__":
    main()
