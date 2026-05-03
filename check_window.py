"""Quick script to check the actual GTA VC window title"""
import win32gui

hwnd = win32gui.GetForegroundWindow()
title = win32gui.GetWindowText(hwnd)
print(f"Current window title: '{title}'")
print("\nSwitch to GTA Vice City window and run this again to see its title.")
