#!/usr/bin/env python3
"""Install the dependencies required by the advanced wave simulator."""

import subprocess
import sys


REQUIREMENTS = [
    "PyQt5>=5.15.0",
    "numpy>=1.20.0",
    "numba>=0.60.0",
]


def install_requirements() -> None:
    """Install the packages required by the current GUI implementation."""
    print("Installing required packages for the advanced wave simulator...")

    for package in REQUIREMENTS:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

    print("\n✓ All dependencies installed successfully!")
    print("\nTo run the advanced GUI, execute:")
    print("  python wave_simulator_gui_advanced.py")


if __name__ == "__main__":
    try:
        install_requirements()
    except subprocess.CalledProcessError as exc:
        print(f"\n✗ Error installing dependencies: {exc}")
        sys.exit(exc.returncode)
