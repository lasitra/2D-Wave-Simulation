# Wave Simulator - Advanced GUI Edition

A polished PyQt5-based interface for the 2D wave equation simulator, with the current advanced version now living in `wave_simulator_gui_advanced.py`.

## 🔎 What changed

Here are the key updates in the current version:

- The installer now installs the packages required by the advanced GUI.
- The main entry point is `wave_simulator_gui_advanced.py`.
- The simulation uses `numba` for the hot update loop.
- The UI includes improved controls, magnifier behavior, and shape-based obstacle tools.

## 🚀 Quick Start

### Installation
```bash
python setup.py
```

Or install manually:
```bash
pip install PyQt5 numpy numba
```

### Run the Application
```bash
python wave_simulator_gui_advanced.py
```

## 🖼️ Screenshots

<img width="600" height="500" alt="main" src="https://github.com/user-attachments/assets/af21699c-10ca-41ee-aa4e-a82090e70c2d" />
<img width="600" height="500" alt="main_2" src="https://github.com/user-attachments/assets/cfc0b914-ccaa-48f7-8563-0f47cd2ffc44" />
<img width="600" height="500" alt="main_3" src="https://github.com/user-attachments/assets/3cf2d7d7-f18d-4e8d-af9f-be94cbf493fd" />
<img width="600" height="500" alt="main_4" src="https://github.com/user-attachments/assets/a0dd5304-ca4a-4fc3-a281-3c5f17083812" />



### Main GUI

<img width="600" height="500" alt="main_gui" src="https://github.com/user-attachments/assets/a48b1a6f-114e-460c-a036-dab4427caffa" />


### Physics controls

<img width="600" height="500" alt="physics_controls" src="https://github.com/user-attachments/assets/44c79d4f-bc43-4689-a871-0dc08a6c056b" />


### Obstacle / interaction tools

<img width="600" height="500" alt="interaction_tools" src="https://github.com/user-attachments/assets/58db57d0-1822-4aaa-a2af-b175572e4e66" />



## 📋 Current Features

### Physics Control Panel
- **Wave Speed**: controls propagation speed
- **Time Step**: adjusts simulation stability and responsiveness
- **Damping**: reduces energy over time
- **Force Strength**: controls how strong mouse presses affect the wave field
- **Initial Bump Size**: changes the starting disturbance

### Quick Presets
1. **Calm Water**
2. **Active Waves**
3. **High Energy**
4. **Perfect Reflection**
5. **Dissipating Waves**

### Simulation Controls
- **Play/Pause**: freeze or resume the simulation
- **Reset**: restore the default scene
- **Screenshot**: save the current display
- **Save State / Load State**: preserve and restore current wave settings

### Mouse Interaction
- **Left-click**: push the wave upward
- **Right-click**: push the wave downward
- **Drag**: create continuous force

## 🧮 Physics Model

The simulator uses the **2D wave equation** with finite differences:

$$u_{n+1} = 2u_n - u_{n-1} + c^2 \Delta t^2 \nabla^2 u$$

Where:
- $c$ = wave speed
- $\Delta t$ = time step
- $\nabla^2$ = Laplacian operator

## 🎨 Visualization

- **Bright / warm tones**: positive height
- **Cool tones**: negative height
- **Neutral tones**: flat regions
- Color intensity reflects amplitude

## 💾 Saving / Loading

Save your favorite configurations as JSON and restore them later from the interface.

## ⚙️ Configuration Tips

**For smooth water**
- Wave Speed: 1.5
- Damping: 0.995
- Force Strength: 150

**For realistic waves**
- Wave Speed: 3.0
- Damping: 0.998
- Force Strength: 280

**For energetic, bouncy waves**
- Wave Speed: 5.0
- Damping: 0.999
- Force Strength: 400

## 🐛 Troubleshooting

**Black screen?**
- Make sure `PyQt5`, `numpy`, and `numba` are installed
- Re-run `python setup.py`

**Slow performance?**
- Reduce wave speed
- Lower force strength
- Close other applications running on the machine

**Can't save files?**
- Check the folder permissions for the project directory

## 📁 Files

- `wave_simulator_gui_advanced.py` - Main advanced GUI application
- `setup.py` - Dependency installer
- `README.md` - Project overview