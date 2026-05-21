# Wave Simulator - Advanced GUI Edition

A professional PyQt5-based interface for the 2D wave equation simulator.

## 🚀 Quick Start

### Installation
```bash
python setup.py
```

Or install manually:
```bash
pip install PyQt5 numpy pygame
```

### Run the Application
```bash
python wave_simulator_gui.py
```

## 📋 Features

### Physics Control Panel
- **Wave Speed** (0.1 - 10.0): Controls wave propagation speed
- **Time Step** (0.05 - 0.50): Simulation time increment
- **Damping** (0.990 - 1.000): Energy dissipation (1.0 = lossless, 0.99 = dissipating)
- **Force Strength** (100 - 500): Intensity of mouse clicks
- **Initial Bump Size** (5 - 40): Width of starting wave pattern

### Quick Presets
1. **Calm Water**: Slow waves with minimal damping
2. **Active Waves**: Medium speed with smooth wave propagation
3. **High Energy**: Fast waves for dynamic visualization
4. **Perfect Reflection**: Lossless reflection at boundaries
5. **Dissipating Waves**: Energy slowly decreases over time

### Simulation Controls
- **Play/Pause**: Freeze or resume simulation
- **Reset**: Return to initial state
- **Save State**: Export current wave configuration to JSON
- **Load State**: Import previously saved states

### Mouse Interaction
- **Left-click on canvas**: Push wave UP
- **Right-click on canvas**: Push wave DOWN
- **Drag**: Create continuous force

## 🧮 Physics Model

The simulator uses the **2D wave equation** with finite differences:

$$u_{n+1} = 2u_n - u_{n-1} + c^2 \Delta t^2 \nabla^2 u$$

Where:
- $c$ = wave speed
- $\Delta t$ = time step
- $\nabla^2$ = Laplacian operator (discrete)

## 🎨 Visualization

- **Red regions**: Positive height (wave crest)
- **Blue regions**: Negative height (wave trough)
- **Gray regions**: Flat surface
- Color intensity indicates amplitude

## 💾 Saving/Loading

Save your favorite configurations:
```bash
# Saves to: myconfig.json
# Includes: current wave state + all parameters
```

Restore them later from the Files tab.

## ⚙️ Configuration Tips

**For smooth water:**
- Wave Speed: 1.5
- Damping: 0.995
- Force Strength: 150

**For realistic waves:**
- Wave Speed: 3.0
- Damping: 0.998
- Force Strength: 280

**For energetic, bouncy waves:**
- Wave Speed: 5.0
- Damping: 0.999
- Force Strength: 400

## 🐛 Troubleshooting

**Black screen?**
- Make sure NumPy and PyQt5 are installed
- Try: `pip install --upgrade PyQt5 numpy`

**Slow performance?**
- Reduce wave speed
- Lower force strength to reduce computational load
- Close other applications

**Can't save files?**
- Check folder permissions
- Ensure your Documents folder exists

## 📁 Files

- `wave_simulator_gui.py` - Main GUI application
- `wave_sym_002.py` - Original pygame implementation
- `wavesym.py` - Alternative wave equation solver
- `setup.py` - Dependency installer
- `README.md` - This file
