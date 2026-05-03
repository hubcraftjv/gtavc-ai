# GTA Vice City — Memory Reading + RL Agent

Train a reinforcement learning agent to drive in GTA Vice City using
direct memory reading for game state and DirectInput for controls.

## Project structure

```
gtavc-ai/
├── config.yaml          # All addresses, reward weights, hyperparams
├── requirements.txt     # Python dependencies
├── setup.bat            # One-click Windows setup
├── train.py             # Main training script
├── run_agent.py         # Watch a trained model play
│
├── memory/
│   └── reader.py        # Reads RAM → GameState dataclass
│
├── controller/
│   └── input.py         # Maps actions → DirectInput keypresses
│
├── environment/
│   └── env.py           # Gymnasium Env wrapping reader + controller
│
├── models/              # Saved checkpoints (created at runtime)
└── logs/                # TensorBoard logs (created at runtime)
```

## Quick start

### 1. Install dependencies
```bat
setup.bat
```
Or manually (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Find your memory addresses
GTA Vice City has fixed memory addresses (no ASLR).
The defaults in `config.yaml` work for most versions, but verify with Cheat Engine:

1. Open Cheat Engine → attach to `gta-vc.exe`
2. Search for your current HP as a **Float**
3. Take damage, search again for "decreased value"
4. Update `memory.player.health` in `config.yaml` if it differs

### 3. Test the memory reader
```powershell
.\venv\Scripts\Activate.ps1
python memory\reader.py
```
You should see live XYZ, health, speed values updating as you play.

### 4. Test the controller
```bat
python controller\input.py
```
Switch to the game window — it will cycle through all 7 actions.

### 5. Set your goal coordinates
In `train.py`, edit:
```python
GOAL_X = 225.0    # target X world coordinate
GOAL_Y = -1277.0  # target Y world coordinate
```
Use a GTA VC map or trainer to find good coordinates.

### 6. Start training
```bat
python train.py
```
Switch to the game window when prompted.
TensorBoard logs stream to `logs/tb/`. Monitor with:
```bat
tensorboard --logdir logs/tb
```

### 7. Watch the trained agent
```bat
python run_agent.py --model models/gtavc_ppo_final.zip
```

## Tuning the reward

The reward function is entirely controlled by `config.yaml`:

| Parameter | What it does |
|---|---|
| `distance_reduction_scale` | How much to reward getting closer each step |
| `health_loss_penalty` | How strongly to penalize taking damage |
| `wanted_level_penalty` | Per-star-per-step penalty for police attention |
| `goal_reached_bonus` | One-time reward for reaching the target |
| `death_penalty` | One-time penalty for dying |
| `time_penalty` | Small negative per step — prevents idling |

**Start with high `distance_reduction_scale`** and low penalties until
the agent learns to move toward the goal, then tighten the penalties.

## Common issues

| Problem | Fix |
|---|---|
| `ProcessNotFound` on attach | Make sure GTA VC is running before calling `reset()` |
| Values are all zeros | Memory addresses may differ in your version — re-verify with Cheat Engine |
| Agent doesn't respond in-game | Use `pydirectinput` (not `pyautogui`) — VC uses DirectInput |
| Training reward is flat | Increase `ent_coef` in config to encourage more exploration |
| Game crashes during training | Reduce `step_delay` to give the game more time between actions |

## Memory addresses reference (v1.0 / Steam)

| Value | Address | Type |
|---|---|---|
| Player X | `0x00969110` | float |
| Player Y | `0x00969114` | float |
| Player Z | `0x00969118` | float |
| Health | `0x00969178` | float |
| Armor | `0x0096917C` | float |
| Wanted level | `0x0096916C` | int |
| Speed | `0x00969190` | float |
| Car health | `0x00969168` | float |
| Heading | `0x00969184` | float |
