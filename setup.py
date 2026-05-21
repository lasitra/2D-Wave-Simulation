#!/usr/bin/env python3
"""
Setup script to install dependencies for Wave Simulator GUI
"""
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    requirements = [
        'PyQt5>=5.15.0',
        'numpy>=1.20.0',
        'pygame>=2.0.0'
    ]
    
    print("Installing required packages...")
    for package in requirements:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
    
    print("\n✓ All dependencies installed successfully!")
    print("\nTo run the GUI, execute:")
    print("  python wave_simulator_gui.py")

if __name__ == '__main__':
    try:
        install_requirements()
    except Exception as e:
        print(f"\n✗ Error installing dependencies: {e}")
        sys.exit(1)
