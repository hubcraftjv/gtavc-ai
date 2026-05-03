"""
controller/input.py
Sends DirectInput keypresses to GTA Vice City.

pydirectinput is used instead of pyautogui because GTA VC uses DirectInput,
which ignores standard Win32 SendInput messages that pyautogui sends.

Usage:
    ctrl = GameController()
    ctrl.execute(2)      # action index 2 = steer left
    ctrl.release_all()   # always call this on episode end / cleanup
"""

import time
from typing import Optional

import pydirectinput
import yaml
from rich.console import Console
try:
    import win32gui
    WINDOW_FOCUS_AVAILABLE = True
except ImportError:
    WINDOW_FOCUS_AVAILABLE = False

console = Console()

# pydirectinput defaults to 0.1s pause after each call — disable it
# so we can control timing ourselves
pydirectinput.PAUSE = 0.0
pydirectinput.FAILSAFE = False


class GameController:
    """
    Maps discrete action indices to keypresses and sends them to the game.
    All key mappings are read from config.yaml so you can remap without
    touching code.
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        self._hold_duration: float = cfg["game"]["action_hold_duration"]
        self._actions: dict = cfg["actions"]
        self._currently_held: set[str] = set()
        self._n_actions = len(self._actions)
        self._window_title: str = cfg["game"]["window_title"]
        self._check_focus: bool = False  # Disabled by default - causes issues

    @property
    def n_actions(self) -> int:
        return self._n_actions

    # ------------------------------------------------------------------
    # Window focus checking
    # ------------------------------------------------------------------

    def _is_game_window_active(self) -> bool:
        """Check if GTA Vice City window is currently focused."""
        if not WINDOW_FOCUS_AVAILABLE or not self._check_focus:
            return True  # Skip check if win32gui not available
        
        try:
            hwnd = win32gui.GetForegroundWindow()
            window_title = win32gui.GetWindowText(hwnd)
            return self._window_title.lower() in window_title.lower()
        except Exception:
            return True  # Assume active on error

    # ------------------------------------------------------------------
    # Core execute method
    # ------------------------------------------------------------------

    def execute(self, action_index: int):
        """
        Execute a discrete action:
        1. Check if game window is focused (safety)
        2. Release any keys from the previous action that aren't needed now.
        3. Press and hold the new keys for `hold_duration` seconds.
        4. Release them.
        """
        if action_index not in self._actions:
            raise ValueError(f"Unknown action index: {action_index}")

        # Safety: only send input if game is focused
        if not self._is_game_window_active():
            time.sleep(self._hold_duration)
            return

        action = self._actions[action_index]
        new_keys: list[str] = action.get("keys", [])

        # Release keys that are no longer needed
        keys_to_release = self._currently_held - set(new_keys)
        for key in keys_to_release:
            try:
                pydirectinput.keyUp(key)
            except Exception:
                pass

        self._currently_held = set()

        if not new_keys:
            # "idle" action — just sleep
            time.sleep(self._hold_duration)
            return

        # Press all keys for this action simultaneously
        for key in new_keys:
            try:
                pydirectinput.keyDown(key)
                self._currently_held.add(key)
            except Exception as e:
                console.print(f"[yellow]Warning: keyDown('{key}') failed: {e}[/yellow]")

        time.sleep(self._hold_duration)

        # Release all held keys
        for key in list(self._currently_held):
            try:
                pydirectinput.keyUp(key)
            except Exception:
                pass
        self._currently_held.clear()

    def release_all(self):
        """
        Emergency release — call this on episode end, crash, or KeyboardInterrupt
        to make sure no keys stay held down in the game.
        """
        all_keys = {"w", "a", "s", "d", "space", "shift", "ctrl"}
        for key in all_keys | self._currently_held:
            try:
                pydirectinput.keyUp(key)
            except Exception:
                pass
        self._currently_held.clear()

    def action_name(self, action_index: int) -> str:
        """Human-readable name for logging."""
        return self._actions.get(action_index, {}).get("name", f"action_{action_index}")


# ------------------------------------------------------------------
# Quick test — run this file directly to test keypresses
# ------------------------------------------------------------------

if __name__ == "__main__":
    import time

    ctrl = GameController()
    console.print("[bold]Controller test — switch to the game window now![/bold]")
    console.print("Starting in 3 seconds...")
    time.sleep(3)

    for idx in range(ctrl.n_actions):
        name = ctrl.action_name(idx)
        console.print(f"  Executing action {idx}: {name}")
        ctrl.execute(idx)
        time.sleep(0.3)

    ctrl.release_all()
    console.print("[green]✓ All actions tested.[/green]")
