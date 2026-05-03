"""
utils/callbacks.py
Custom training callbacks for logging detailed stats during training.
"""

import numpy as np
from rich.console import Console
from rich.table import Table
from stable_baselines3.common.callbacks import BaseCallback

console = Console()


class TrainingStatsCallback(BaseCallback):
    """
    Logs detailed training statistics every N episodes.
    Tracks:
    - Episode rewards
    - Success rate (reaching goal)
    - Average distance to goal at episode end
    - Episode length
    - Deaths
    - Health remaining
    """

    def __init__(self, verbose=1, log_freq=10):
        super().__init__(verbose)
        self.log_freq = log_freq
        console.print("[bold cyan]TrainingStatsCallback initialized - will log every 10 episodes[/bold cyan]")
        
        # Episode tracking
        self.episode_count = 0
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_successes = []
        self.episode_deaths = []
        self.episode_distances = []
        self.episode_health = []
        
        # Current episode tracking
        self.current_episode_reward = 0
        self.current_episode_length = 0
        self.total_steps = 0

    def _on_step(self) -> bool:
        """Called after each environment step."""
        self.total_steps += 1
        
        # Print progress every 100 steps
        if self.total_steps % 100 == 0:
            console.print(f"[dim]Steps: {self.total_steps}, Episodes: {self.episode_count}[/dim]", end="\r")
        
        # Accumulate reward for current episode
        reward = self.locals.get("rewards", [0])[0]
        self.current_episode_reward += reward
        self.current_episode_length += 1
        
        # Check if episode ended
        dones = self.locals.get("dones", [False])
        if dones[0]:
            self.episode_count += 1
            
            # Get info from the completed episode
            infos = self.locals.get("infos", [{}])
            info = infos[0] if len(infos) > 0 else {}
            
            # Store episode stats
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.episode_successes.append(info.get("goal_reached", False))
            self.episode_deaths.append(info.get("is_dead", False))
            self.episode_distances.append(info.get("dist_to_goal", 999))
            self.episode_health.append(info.get("health", 0))
            
            # Always print episode completion
            console.print(f"\n[yellow]Episode {self.episode_count} complete:[/yellow] "
                         f"Reward={self.current_episode_reward:.1f}, "
                         f"Length={self.current_episode_length}, "
                         f"Dead={info.get('is_dead', False)}, "
                         f"Goal={info.get('goal_reached', False)}")
            
            # Reset for next episode
            self.current_episode_reward = 0
            self.current_episode_length = 0
            
            # Log stats every N episodes
            if self.episode_count % self.log_freq == 0:
                self._print_stats()
                    
        return True  # Continue training

    def _print_stats(self):
        """Print a nice table of recent training stats."""
        if not self.episode_rewards:
            return
        
        # Calculate stats from recent episodes
        recent_n = min(self.log_freq, len(self.episode_rewards))
        recent_rewards = self.episode_rewards[-recent_n:]
        recent_lengths = self.episode_lengths[-recent_n:]
        recent_successes = self.episode_successes[-recent_n:]
        recent_deaths = self.episode_deaths[-recent_n:]
        recent_distances = self.episode_distances[-recent_n:]
        recent_health = self.episode_health[-recent_n:]
        
        # Build table
        table = Table(title=f"Training Stats (Episode {self.episode_count})")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Avg Reward", f"{np.mean(recent_rewards):.2f}")
        table.add_row("Avg Length", f"{np.mean(recent_lengths):.1f} steps")
        table.add_row("Success Rate", f"{np.mean(recent_successes)*100:.1f}%")
        table.add_row("Death Rate", f"{np.mean(recent_deaths)*100:.1f}%")
        table.add_row("Avg Dist to Goal", f"{np.mean(recent_distances):.1f} units")
        table.add_row("Avg Health Left", f"{np.mean(recent_health):.1f}")
        table.add_row("Total Episodes", str(self.episode_count))
        table.add_row("Total Timesteps", str(self.num_timesteps))
        
        console.print()
        console.print(table)
        console.print()
