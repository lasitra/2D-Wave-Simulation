import sys
import json
import numpy as np
from pathlib import Path
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QSlider, QPushButton, QTabWidget,
    QGridLayout, QFileDialog, QMessageBox, QGroupBox
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
import numpy as np

# ========================== WAVE SIMULATOR CORE ==========================
class WaveSimulator:
    def __init__(self, grid_size=160, wave_speed=2.0, time_step=0.2, 
                 force_strength=280.0, damping=0.999, initial_bump_size=18):
        self.grid_size = grid_size
        self.wave_speed = wave_speed
        self.time_step = time_step
        self.force_strength = force_strength
        self.damping = damping
        self.initial_bump_size = initial_bump_size
        
        self.u = np.zeros((grid_size, grid_size))
        self.u_prev = np.zeros((grid_size, grid_size))
        self.X, self.Y = np.meshgrid(np.arange(grid_size), np.arange(grid_size))
        
        self.c2 = (wave_speed * time_step) ** 2
        self.init_bump()
        
    def init_bump(self):
        """Initialize Gaussian bump at center"""
        x, y = np.meshgrid(np.arange(self.grid_size), np.arange(self.grid_size))
        center = self.grid_size // 2
        dist = np.sqrt((x - center)**2 + (y - center)**2)
        self.u = 6.0 * np.exp(-dist**2 / (2 * self.initial_bump_size**2))
        self.u_prev = self.u.copy()
    
    def step(self):
        """Advance simulation by one timestep"""
        i = slice(1, self.grid_size - 1)
        ip = slice(2, self.grid_size)
        im = slice(0, self.grid_size - 2)
        
        with np.errstate(over='ignore'):  # Suppress overflow warnings
            laplacian = (
                self.u[ip, i] + self.u[im, i] +
                self.u[i, ip] + self.u[i, im] -
                4 * self.u[i, i]
            )
            
            u_next = np.zeros_like(self.u)
            u_next[i, i] = 2 * self.u[i, i] - self.u_prev[i, i] + self.c2 * laplacian
            u_next[i, i] *= self.damping
        
        # Boundary conditions
        u_next[0, :] = 0
        u_next[-1, :] = 0
        u_next[:, 0] = 0
        u_next[:, -1] = 0
        
        # Clamp values to prevent numerical explosion
        u_next = np.clip(u_next, -100, 100)
        
        self.u_prev[:] = self.u[:]
        self.u[:] = u_next[:]
    
    def apply_force(self, x, y, strength=1.0):
        """Apply Gaussian force at position"""
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            sigma = 5.0
            gaussian = np.exp(-((self.X - x)**2 + (self.Y - y)**2) / (2 * sigma**2))
            self.u += strength * self.force_strength * gaussian
            
            # Re-enforce walls
            self.u[0, :] = 0
            self.u[-1, :] = 0
            self.u[:, 0] = 0
            self.u[:, -1] = 0
    
    def get_image(self):
        """Render state to RGB image"""
        height = np.clip(self.u / 8.0, -1.0, 1.0)
        img = np.full((self.grid_size, self.grid_size, 3), 180, dtype=np.uint8)
        
        pos = height > 0
        neg = height < 0
        
        img[:, :, 0][pos] = np.clip(180 + 75 * height[pos], 0, 255).astype(np.uint8)
        img[:, :, 2][neg] = np.clip(180 + 75 * (-height[neg]), 0, 255).astype(np.uint8)
        img[:, :, 0][neg] = np.clip(180 * (1 + height[neg]), 0, 255).astype(np.uint8)
        img[:, :, 2][pos] = np.clip(180 * (1 - height[pos]), 0, 255).astype(np.uint8)
        
        return img
    
    def reset(self):
        """Reset to initial state"""
        self.u[:] = 0
        self.u_prev[:] = 0
        self.init_bump()
    
    def update_params(self, wave_speed=None, time_step=None, damping=None, initial_bump_size=None):
        """Update parameters"""
        if wave_speed is not None:
            self.wave_speed = wave_speed
        if time_step is not None:
            self.time_step = time_step
        if damping is not None:
            self.damping = damping
        if initial_bump_size is not None:
            self.initial_bump_size = initial_bump_size
        
        self.c2 = (self.wave_speed * self.time_step) ** 2
        self.init_bump()
    
    def save_state(self, filename):
        """Save simulation state"""
        data = {
            'u': self.u.tolist(),
            'u_prev': self.u_prev.tolist(),
            'params': {
                'grid_size': self.grid_size,
                'wave_speed': self.wave_speed,
                'time_step': self.time_step,
                'force_strength': self.force_strength,
                'damping': self.damping,
                'initial_bump_size': self.initial_bump_size
            }
        }
        with open(filename, 'w') as f:
            json.dump(data, f)
    
    def load_state(self, filename):
        """Load simulation state"""
        with open(filename, 'r') as f:
            data = json.load(f)
        self.u = np.array(data['u'])
        self.u_prev = np.array(data['u_prev'])


# ========================== PyQt5 GUI ==========================
class WaveSimulatorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wave Simulator - Advanced Control Panel")
        self.setGeometry(100, 100, 1200, 800)
        
        self.sim = WaveSimulator()
        self.scale = 4
        self.paused = False
        self.mouse_force_active = False
        
        # Setup UI
        self.setup_ui()
        
        # Timer for simulation
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(16)  # ~60 FPS
        
        self.show()
    
    def setup_ui(self):
        """Create the UI layout"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout()
        
        # Left: Visualization
        left_layout = QVBoxLayout()
        self.canvas_label = QLabel()
        self.canvas_label.setMinimumSize(660, 660)
        self.canvas_label.setStyleSheet("border: 2px solid #333; background-color: #000;")
        self.canvas_label.mouseMoveEvent = self.canvas_mouse_move
        self.canvas_label.mousePressEvent = self.canvas_mouse_press
        self.canvas_label.mouseReleaseEvent = self.canvas_mouse_release
        left_layout.addWidget(self.canvas_label)
        
        # Controls under canvas
        controls_layout = QHBoxLayout()
        self.play_btn = QPushButton("Pause" if not self.paused else "Play")
        self.play_btn.clicked.connect(self.toggle_pause)
        controls_layout.addWidget(self.play_btn)
        
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self.reset_sim)
        controls_layout.addWidget(reset_btn)
        
        left_layout.addLayout(controls_layout)
        
        # Right: Control Panel
        right_layout = QVBoxLayout()
        
        # Create tabs
        tabs = QTabWidget()
        
        # Tab 1: Physics Parameters
        physics_tab = QWidget()
        physics_layout = QVBoxLayout()
        grid_layout = QGridLayout()
        
        # Wave Speed
        grid_layout.addWidget(QLabel("Wave Speed:"), 0, 0)
        self.wave_speed_slider = QSlider(Qt.Horizontal)
        self.wave_speed_slider.setRange(10, 100)
        self.wave_speed_slider.setValue(int(self.sim.wave_speed * 10))
        self.wave_speed_slider.valueChanged.connect(self.update_wave_speed)
        grid_layout.addWidget(self.wave_speed_slider, 0, 1)
        self.wave_speed_label = QLabel(f"{self.sim.wave_speed:.1f}")
        grid_layout.addWidget(self.wave_speed_label, 0, 2)
        
        # Time Step
        grid_layout.addWidget(QLabel("Time Step:"), 1, 0)
        self.time_step_slider = QSlider(Qt.Horizontal)
        self.time_step_slider.setRange(5, 50)
        self.time_step_slider.setValue(int(self.sim.time_step * 100))
        self.time_step_slider.valueChanged.connect(self.update_time_step)
        grid_layout.addWidget(self.time_step_slider, 1, 1)
        self.time_step_label = QLabel(f"{self.sim.time_step:.2f}")
        grid_layout.addWidget(self.time_step_label, 1, 2)
        
        # Damping
        grid_layout.addWidget(QLabel("Damping:"), 2, 0)
        self.damping_slider = QSlider(Qt.Horizontal)
        self.damping_slider.setRange(990, 1000)
        self.damping_slider.setValue(int(self.sim.damping * 1000))
        self.damping_slider.valueChanged.connect(self.update_damping)
        grid_layout.addWidget(self.damping_slider, 2, 1)
        self.damping_label = QLabel(f"{self.sim.damping:.4f}")
        grid_layout.addWidget(self.damping_label, 2, 2)
        
        # Force Strength
        grid_layout.addWidget(QLabel("Force Strength:"), 3, 0)
        self.force_slider = QSlider(Qt.Horizontal)
        self.force_slider.setRange(100, 500)
        self.force_slider.setValue(int(self.sim.force_strength))
        self.force_slider.valueChanged.connect(self.update_force)
        grid_layout.addWidget(self.force_slider, 3, 1)
        self.force_label = QLabel(f"{self.sim.force_strength:.0f}")
        grid_layout.addWidget(self.force_label, 3, 2)
        
        # Initial Bump Size
        grid_layout.addWidget(QLabel("Initial Bump Size:"), 4, 0)
        self.bump_slider = QSlider(Qt.Horizontal)
        self.bump_slider.setRange(5, 40)
        self.bump_slider.setValue(self.sim.initial_bump_size)
        self.bump_slider.valueChanged.connect(self.update_bump_size)
        grid_layout.addWidget(self.bump_slider, 4, 1)
        self.bump_label = QLabel(f"{self.sim.initial_bump_size}")
        grid_layout.addWidget(self.bump_label, 4, 2)
        
        physics_layout.addLayout(grid_layout)
        physics_layout.addStretch()
        physics_tab.setLayout(physics_layout)
        tabs.addTab(physics_tab, "Physics")
        
        # Tab 2: Presets
        presets_tab = QWidget()
        presets_layout = QVBoxLayout()
        
        preset_group = QGroupBox("Quick Presets")
        preset_group_layout = QVBoxLayout()
        
        presets = [
            ("Calm Water", {"wave_speed": 1.0, "damping": 0.995, "force_strength": 200}),
            ("Active Waves", {"wave_speed": 4.0, "damping": 0.998, "force_strength": 350}),
            ("High Energy", {"wave_speed": 6.0, "damping": 0.999, "force_strength": 400}),
            ("Perfect Reflection", {"wave_speed": 2.0, "damping": 1.0, "force_strength": 280}),
            ("Dissipating Waves", {"wave_speed": 2.0, "damping": 0.990, "force_strength": 280}),
        ]
        
        for name, params in presets:
            btn = QPushButton(name)
            btn.clicked.connect(lambda checked, p=params: self.apply_preset(p))
            preset_group_layout.addWidget(btn)
        
        preset_group.setLayout(preset_group_layout)
        presets_layout.addWidget(preset_group)
        presets_layout.addStretch()
        presets_tab.setLayout(presets_layout)
        tabs.addTab(presets_tab, "Presets")
        
        # Tab 3: File Operations
        file_tab = QWidget()
        file_layout = QVBoxLayout()
        
        save_btn = QPushButton("Save State")
        save_btn.clicked.connect(self.save_state)
        file_layout.addWidget(save_btn)
        
        load_btn = QPushButton("Load State")
        load_btn.clicked.connect(self.load_state)
        file_layout.addWidget(load_btn)
        
        file_layout.addStretch()
        file_tab.setLayout(file_layout)
        tabs.addTab(file_tab, "Files")
        
        right_layout.addWidget(tabs)
        
        # Add info
        info_label = QLabel("LEFT click on canvas to push UP\nRIGHT click to push DOWN\nUse sliders to adjust physics")
        info_label.setStyleSheet("color: #666; font-size: 10px;")
        right_layout.addWidget(info_label)
        
        main_layout.addLayout(left_layout, 2)
        main_layout.addLayout(right_layout, 1)
        
        central_widget.setLayout(main_layout)
    
    def update_simulation(self):
        """Update and render the simulation"""
        if not self.paused:
            self.sim.step()
        
        # Render
        img = self.sim.get_image()
        h, w = img.shape[:2]
        
        # Convert numpy array to QImage with correct RGB format
        rgb_img = np.ascontiguousarray(img)
        bytes_per_line = 3 * w
        q_img = QImage(rgb_img.data, w, h, bytes_per_line, 3)  # Format_RGB888 = 3
        
        pixmap = QPixmap.fromImage(q_img)
        scaled = pixmap.scaledToWidth(660, Qt.SmoothTransformation)
        self.canvas_label.setPixmap(scaled)
    
    def update_wave_speed(self, value):
        self.sim.wave_speed = value / 10.0
        self.sim.c2 = (self.sim.wave_speed * self.sim.time_step) ** 2
        self.wave_speed_label.setText(f"{self.sim.wave_speed:.1f}")
    
    def update_time_step(self, value):
        self.sim.time_step = value / 100.0
        self.sim.c2 = (self.sim.wave_speed * self.sim.time_step) ** 2
        self.time_step_label.setText(f"{self.sim.time_step:.2f}")
    
    def update_damping(self, value):
        self.sim.damping = value / 1000.0
        self.damping_label.setText(f"{self.sim.damping:.4f}")
    
    def update_force(self, value):
        self.sim.force_strength = float(value)
        self.force_label.setText(f"{value}")
    
    def update_bump_size(self, value):
        self.sim.initial_bump_size = value
        self.bump_label.setText(f"{value}")
        self.sim.init_bump()
    
    def apply_preset(self, params):
        """Apply a preset configuration"""
        if 'wave_speed' in params:
            self.wave_speed_slider.setValue(int(params['wave_speed'] * 10))
        if 'damping' in params:
            self.damping_slider.setValue(int(params['damping'] * 1000))
        if 'force_strength' in params:
            self.force_slider.setValue(int(params['force_strength']))
    
    def toggle_pause(self):
        """Toggle pause/play"""
        self.paused = not self.paused
        self.play_btn.setText("Play" if self.paused else "Pause")
    
    def reset_sim(self):
        """Reset simulation"""
        self.sim.reset()
    
    def canvas_mouse_move(self, event):
        """Handle mouse movement on canvas"""
        if self.mouse_force_active:
            x = event.x() // (self.canvas_label.pixmap().width() // self.sim.grid_size)
            y = event.y() // (self.canvas_label.pixmap().height() // self.sim.grid_size)
            if 0 <= x < self.sim.grid_size and 0 <= y < self.sim.grid_size:
                pass  # Visual feedback can be added here
    
    def canvas_mouse_press(self, event):
        """Handle mouse press"""
        self.mouse_force_active = True
        x = event.x() // (self.canvas_label.pixmap().width() // self.sim.grid_size) if self.canvas_label.pixmap() else 0
        y = event.y() // (self.canvas_label.pixmap().height() // self.sim.grid_size) if self.canvas_label.pixmap() else 0
        
        strength = 1.0 if event.button() == Qt.LeftButton else -1.0
        self.sim.apply_force(x, y, strength)
    
    def canvas_mouse_release(self, event):
        """Handle mouse release"""
        self.mouse_force_active = False
    
    def save_state(self):
        """Save current simulation state"""
        filename, _ = QFileDialog.getSaveFileName(self, "Save Simulation", "", "JSON Files (*.json)")
        if filename:
            self.sim.save_state(filename)
            QMessageBox.information(self, "Success", "State saved successfully!")
    
    def load_state(self):
        """Load simulation state"""
        filename, _ = QFileDialog.getOpenFileName(self, "Load Simulation", "", "JSON Files (*.json)")
        if filename:
            try:
                self.sim.load_state(filename)
                QMessageBox.information(self, "Success", "State loaded successfully!")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load state: {str(e)}")


if __name__ == '__main__':
    app = QApplication(sys.argv)
    gui = WaveSimulatorGUI()
    sys.exit(app.exec_())
