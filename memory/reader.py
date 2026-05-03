"""
memory/reader.py
Attaches to the GTA Vice City process and reads game state from RAM.

Usage:
    reader = MemoryReader()
    reader.attach()
    state = reader.read_state()
    print(state.player_x, state.health)
    reader.detach()
"""

import struct
import time
from dataclasses import dataclass, field
from typing import Optional

import pymem
import pymem.process
import yaml
from rich.console import Console

console = Console()


@dataclass
class GameState:
    """All values read from memory in a single step."""
    player_x:     float = 0.0
    player_y:     float = 0.0
    player_z:     float = 0.0
    health:       float = 100.0
    armor:        float = 0.0
    speed:        float = 0.0
    heading:      float = 0.0
    wanted_level: int   = 0
    car_health:   float = 1000.0
    is_on_foot:   bool  = True
    time_hours:   int   = 0
    is_dead:      bool  = False

    def to_list(self) -> list:
        """Return numeric fields as a flat list for the observation vector."""
        return [
            self.player_x,
            self.player_y,
            self.player_z,
            self.health,
            self.speed,
            self.heading,
            float(self.wanted_level),
        ]


class MemoryReader:
    """
    Attaches to gta-vc.exe and provides typed read methods for each
    address defined in config.yaml.
    """

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
            
        self._cfg = cfg
        self._addrs = cfg["memory"]
        self._process_name = cfg["game"]["process_name"]
        self._pm: Optional[pymem.Pymem] = None
        self._base_address: Optional[int] = None
        self._prev_health = 100.0

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def attach(self) -> bool:
        """Attach to the running GTA VC process. Returns True on success."""
        try:
            self._pm = pymem.Pymem(self._process_name)
            # Get the base address of the main module
            module = pymem.process.module_from_name(self._pm.process_handle, self._process_name)
            self._base_address = module.lpBaseOfDll
            console.print(
                f"[green]✓ Attached to {self._process_name} "
                f"(PID {self._pm.process_id}, Base: 0x{self._base_address:X})[/green]"
            )
            return True
        except pymem.exception.ProcessNotFound:
            console.print(
                f"[red]✗ Could not find '{self._process_name}'. "
                f"Make sure the game is running.[/red]"
            )
            return False
        except Exception as e:
            console.print(f"[red]✗ Attach error: {e}[/red]")
            return False

    def detach(self):
        """Release the handle to the game process."""
        if self._pm:
            self._pm.close_process()
            self._pm = None
            console.print("[yellow]Detached from game process.[/yellow]")

    @property
    def is_attached(self) -> bool:
        return self._pm is not None

    # ------------------------------------------------------------------
    # Low-level read helpers
    # ------------------------------------------------------------------

    def _resolve_address(self, addr_or_pointer, debug=False):
        """Resolve address or pointer string (e.g., 'gta-vc.exe+003E4E94') to actual address.
        
        Supports:
        - Direct int address: 0x123456
        - Direct pointer: "gta-vc.exe+003E4E94"
        - Single-level pointer: {"pointer": "gta-vc.exe+003E4E94", "offset": 354}
        - Multi-level pointer: {"pointer": 0x94AD28, "offsets": [0x5F4, 0x20]}
        """
        # Check if it's a dict (dereferenced pointer with offset)
        if isinstance(addr_or_pointer, dict):
            # Read the pointer address first
            pointer_addr = self._resolve_address(addr_or_pointer["pointer"])
            
            # Check if it's multi-level (offsets array) or single-level (offset)
            if "offsets" in addr_or_pointer:
                # Multi-level pointer: dereference through each offset
                offsets = addr_or_pointer["offsets"]
                
                # Start by dereferencing the base pointer
                current_addr = self._pm.read_int(pointer_addr)
                if debug:
                    console.print(f"[cyan]Base deref: 0x{current_addr:X}[/cyan]")
                
                # For each offset except the last: add offset then dereference
                for i, offset in enumerate(offsets[:-1]):
                    current_addr = self._pm.read_int(current_addr + offset)
                    if debug:
                        console.print(f"[cyan]Level {i+1} (+0x{offset:X}): 0x{current_addr:X}[/cyan]")
                
                # Last offset: just add it (this is where the final value is)
                final_addr = current_addr + offsets[-1]
                if debug:
                    console.print(f"[cyan]Final addr (+0x{offsets[-1]:X}): 0x{final_addr:X}[/cyan]")
                
                return final_addr
            else:
                # Single-level pointer (backward compatibility)
                if debug:
                    console.print(f"[cyan]Step 1 - Pointer location: 0x{pointer_addr:X}[/cyan]")
                
                # Dereference: read the address stored at the pointer location
                target_addr = self._pm.read_int(pointer_addr)
                if debug:
                    console.print(f"[cyan]Step 2 - Dereferenced address: 0x{target_addr:X}[/cyan]")
                
                # Add offset (default to 0 if not specified)
                offset = addr_or_pointer.get("offset", 0)
                final_addr = target_addr + offset
                if debug:
                    console.print(f"[cyan]Step 3 - Final address (+ {offset}): 0x{final_addr:X}[/cyan]")
                
                return final_addr
        
        if isinstance(addr_or_pointer, str):
            # Parse pointer notation: "module+offset"
            if "+" in addr_or_pointer:
                module_name, offset_str = addr_or_pointer.split("+", 1)
                offset = int(offset_str, 16)
                return self._base_address + offset
        # If it's already an int, return as-is
        return addr_or_pointer

    def _read_float(self, addr_or_pointer, debug=False) -> float:
        try:
            address = self._resolve_address(addr_or_pointer)
            value = self._pm.read_float(address)
            
            if debug:
                console.print(f"[green]Final value (float): {value}[/green]")
            
            return value
        except Exception as e:
            if debug:
                console.print(f"[red]Error: {e}[/red]")
            return 0.0

    def _read_int(self, addr_or_pointer) -> int:
        try:
            address = self._resolve_address(addr_or_pointer)
            return self._pm.read_int(address)
        except Exception:
            return 0
    
    def _read_byte(self, addr_or_pointer) -> int:
        try:
            address = self._resolve_address(addr_or_pointer)
            return self._pm.read_uchar(address)
        except Exception:
            return 0

    def _read_bool(self, addr_or_pointer) -> bool:
        try:
            address = self._resolve_address(addr_or_pointer)
            return bool(self._pm.read_uchar(address))
        except Exception:
            return False

    # ------------------------------------------------------------------
    # High-level state reader
    # ------------------------------------------------------------------

    def read_state(self) -> GameState:
        """Read all tracked values and return a GameState snapshot."""
        if not self.is_attached:
            raise RuntimeError("Not attached to game. Call attach() first.")

        p = self._addrs["player"]
        v = self._addrs["vehicle"]
        w = self._addrs["world"]

        health = self._read_float(p["health"])
        player_x = self._read_float(p["x"])
        player_y = self._read_float(p["y"])
        player_z = self._read_float(p["z"])
        
        # is_in_vehicle byte: 0 = on foot, 1 = in vehicle (we invert it)
        is_in_vehicle = self._read_bool(w["is_on_foot"])

        state = GameState(
            player_x = player_x,
            player_y = player_y,
            player_z = player_z,
            health = health,
            armor = self._read_float(p["armor"]),
            speed = self._read_float(v["speed"]),
            heading = self._read_float(v["heading"]),
            wanted_level = self._read_int(p["wanted_level"]),
            car_health = self._read_float(v["car_health"]),
            is_on_foot = not is_in_vehicle,
            time_hours = self._read_byte(w["time_hours"]),
            is_dead = health <= 0.0,
        )

        self._prev_health = health
        return state

    def health_delta(self, current_health: float) -> float:
        """Return how much health was lost since the last read (always >= 0)."""
        delta = self._prev_health - current_health
        return max(0.0, delta)


# ------------------------------------------------------------------
# Quick test — run this file directly to verify addresses
# ------------------------------------------------------------------

if __name__ == "__main__":
    reader = MemoryReader()
    if not reader.attach():
        exit(1)

    console.print("\n[bold]Live memory read — press Ctrl+C to stop[/bold]\n")
    try:
        while True:
            s = reader.read_state()
            on_foot_str = "ON FOOT" if s.is_on_foot else "IN CAR"
            console.print(
                f"XYZ: ({s.player_x:8.2f}, {s.player_y:8.2f}, {s.player_z:5.2f})  "
                f"HP: {s.health:5.1f}  Armor: {s.armor:5.1f}  "
                f"Speed: {s.speed:5.1f}  Heading: {s.heading:5.2f}  "
                f"Wanted: {s.wanted_level}★  {on_foot_str}  "
                f"Car HP: {s.car_health:7.1f}  "
                f"Time: {s.time_hours:02d}:00",
                end="\r",
            )
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        reader.detach()
