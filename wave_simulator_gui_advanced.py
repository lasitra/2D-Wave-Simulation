import sys
import json
import numpy as np
from numba import njit
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QPushButton,
    QTabWidget,
    QComboBox,
    QGridLayout,
    QFileDialog,
    QMessageBox,
    QGroupBox,
    QShortcut,
    QCheckBox,
    QSpinBox,
)
from PyQt5.QtCore import Qt, QTimer, QPoint, QRect
from PyQt5.QtGui import QImage, QPixmap, QPainter, QColor, QPolygon, QKeySequence

# This module combines the simulation engine and the PyQt5 user interface.
# The code is intentionally kept as a single file so the simulator, rendering,
# and controls can be understood and modified together.

# The numerical update loops are compiled with numba to keep the simulation
# responsive while the UI redraws the wave field at a steady frame rate.
@njit(fastmath=True)
def compute_wave_step(u, u_prev, u_next, c2, damping, grid_size, obstacle_mask):
    # Walk the interior of the grid and update each point with the wave equation.
    for y in range(1, grid_size - 1):
        for x in range(1, grid_size - 1):
            if obstacle_mask[y, x]:
                u_next[y, x] = 0.0
            else:
                laplacian = (
                    u[y + 1, x]
                    + u[y - 1, x]
                    + u[y, x + 1]
                    + u[y, x - 1]
                    - 4.0 * u[y, x]
                )
                u_next[y, x] = (2.0 * u[y, x] - u_prev[y, x] + c2 * laplacian) * damping


@njit(fastmath=True)
def render_image_fast(u, img_buffer, colormap_id, pml_thickness, visible_size, contrast):
    # Convert the wave field into RGB values for display without using Python loops.
    for y in range(visible_size):
        for x in range(visible_size):
            val = u[y + pml_thickness, x + pml_thickness]
            h = (val * contrast) / 10.0
            if h < -1.0:
                h = -1.0
            if h > 1.0:
                h = 1.0
            t = (h + 1.0) / 2.0

            if colormap_id == 0:
                c = int(128 + 120 * h)
                img_buffer[y, x, 0] = c
                img_buffer[y, x, 1] = c
                img_buffer[y, x, 2] = c
            elif colormap_id == 1:
                img_buffer[y, x, 0] = int(80 + 175 * t)
                img_buffer[y, x, 1] = int(120 + 135 * t)
                img_buffer[y, x, 2] = int(200 + 55 * t)
            elif colormap_id == 2:
                t1, t2, t3 = t * 2.0, t * 2.0 - 1.0, t * 3.0 - 2.0
                img_buffer[y, x, 0] = 255 if t1 > 1.0 else int(255 * t1)
                img_buffer[y, x, 1] = 0 if t2 < 0.0 else int(255 * t2)
                img_buffer[y, x, 2] = 0 if t3 < 0.0 else int(255 * t3)
            elif colormap_id == 3:
                img_buffer[y, x, 0] = int(255 * abs(t * 2.0 - 1.0))
                img_buffer[y, x, 1] = int(255 * np.sin(np.pi * t))
                img_buffer[y, x, 2] = int(255 * (1.0 - t))
            elif colormap_id == 4:
                img_buffer[y, x, 0] = int(10 + 245 * (t * t))
                img_buffer[y, x, 1] = int(30 + 200 * t)
                img_buffer[y, x, 2] = int(80 + 175 * t)


# The simulation class owns the wave grid, obstacle data, and serialization helpers.
class WaveSimulator:
    def __init__(
        self,
        visible_size=200,
        wave_speed=2.0,
        time_step=0.2,
        force_strength=280.0,
        damping=0.999,
        initial_bump_size=18,
    ):
        # The visible grid is the part the user sees. The padded grid adds a
        # boundary layer so the simulator can damp or clamp edge behavior.
        self.visible_size = visible_size
        self.wave_speed = wave_speed
        self.time_step = time_step
        self.force_strength = force_strength
        self.damping = damping
        self.initial_bump_size = initial_bump_size

        self.boundary_mode = "bounded"
        self.pml_thickness = 50
        self.grid_size = visible_size + 2 * self.pml_thickness

        # The current wave height, the previous time slice, and the next slice.
        self.u = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.u_prev = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.u_next = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        # Coordinate arrays are reused for forces, bump initialization, and obstacle masks.
        self.X, self.Y = np.meshgrid(np.arange(self.grid_size), np.arange(self.grid_size))
        self.obstacle_mask = np.zeros((self.grid_size, self.grid_size), dtype=np.bool_)
        self.shapes = []

        # The image buffer is reused every frame to avoid repeated memory allocations.
        self.img_buffer = np.zeros((self.visible_size, self.visible_size, 3), dtype=np.uint8)

        self._build_pml_mask()
        self.c2 = (wave_speed * time_step) ** 2
        self.init_bump()

    def init_bump(self):
        # The start state is a smooth central bump that behaves like a dropped pebble.
        center = self.grid_size // 2
        dist = np.sqrt((self.X - center) ** 2 + (self.Y - center) ** 2)
        self.u = (6.0 * np.exp(-(dist**2) / (2 * self.initial_bump_size**2))).astype(np.float32)
        self.u_prev = self.u.copy()

    def _build_pml_mask(self):
        # The perfectly matched layer gradually damps outgoing waves near the borders.
        n, t = self.grid_size, self.pml_thickness
        dist = np.minimum(np.minimum(self.Y, n - 1 - self.Y), np.minimum(self.X, n - 1 - self.X))
        depth = np.clip(1.0 - dist / t, 0.0, 1.0)
        self.pml_mask = (1.0 - 0.18 * np.sin(0.5 * np.pi * depth) ** 2).astype(np.float32)

    def step(self):
        # Advance the wave field one step, then enforce the selected boundary behavior.
        compute_wave_step(
            self.u,
            self.u_prev,
            self.u_next,
            self.c2,
            self.damping,
            self.grid_size,
            self.obstacle_mask,
        )

        if self.boundary_mode == "bounded":
            p, v = self.pml_thickness, self.visible_size
            self.u_next[p, p : p + v] = 0
            self.u_next[p + v - 1, p : p + v] = 0
            self.u_next[p : p + v, p] = 0
            self.u_next[p : p + v, p + v - 1] = 0
        else:
            self.u_next *= self.pml_mask
            self.u *= self.pml_mask

        np.clip(self.u_next, -100.0, 100.0, out=self.u_next)
        self.u_prev[:] = self.u[:]
        self.u[:] = self.u_next[:]

    def apply_force(self, x, y, strength=1.0):
        # Convert visible coordinates into padded grid coordinates and add a localized force.
        gx, gy = x + self.pml_thickness, y + self.pml_thickness
        if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
            gaussian = np.exp(-((self.X - gx) ** 2 + (self.Y - gy) ** 2) / 50.0)
            self.u += (strength * self.force_strength * gaussian).astype(np.float32)
            if self.boundary_mode == "bounded":
                p, v = self.pml_thickness, self.visible_size
                self.u[p, p : p + v] = 0
                self.u[p + v - 1, p : p + v] = 0
                self.u[p : p + v, p] = 0
                self.u[p : p + v, p + v - 1] = 0

    def get_image(self, colormap="grayscale", contrast=1.0):
        # Map the current wave state into the selected color scheme for rendering.
        cmap_map = {"grayscale": 0, "fluid": 1, "heat": 2, "phase": 3, "deep": 4}
        render_image_fast(
            self.u,
            self.img_buffer,
            cmap_map.get(colormap, 0),
            self.pml_thickness,
            self.visible_size,
            contrast,
        )
        return self.img_buffer

    def rebuild_obstacle_mask(self):
        # Recompute the grid mask from the currently defined obstacle shapes.
        self.obstacle_mask[:] = False
        for shape in self.shapes:
            gx, gy = shape["x"] + self.pml_thickness, shape["y"] + self.pml_thickness
            angle_rad = np.radians(-shape.get("angle", 0.0))
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            dx, dy = self.X - gx, self.Y - gy
            rx, ry = dx * cos_a - dy * sin_a, dx * sin_a + dy * cos_a

            if shape["type"] == "circle":
                self.obstacle_mask[(dx**2 + dy**2) <= shape["radius"] ** 2] = True
            elif shape["type"] == "rect":
                self.obstacle_mask[
                    (np.abs(rx) <= shape["width"] / 2.0) & (np.abs(ry) <= shape["height"] / 2.0)
                ] = True
            elif shape["type"] == "ellipse":
                rw, rh = max(shape["width"] / 2.0, 1.0), max(shape["height"] / 2.0, 1.0)
                self.obstacle_mask[((rx / rw) ** 2 + (ry / rh) ** 2) <= 1.0] = True
            elif shape["type"] == "diamond":
                self.obstacle_mask[(np.abs(rx) + np.abs(ry)) <= shape["size"]] = True

    def reset(self):
        # Restore the default scene with a fresh initial bump and no obstacles.
        self.u[:] = 0
        self.u_prev[:] = 0
        self.obstacle_mask[:] = False
        self.shapes.clear()
        self.init_bump()

    def add_shape(self, shape_dict):
        self.shapes.append(shape_dict)
        self.rebuild_obstacle_mask()

    def clear_obstacles(self):
        self.shapes.clear()
        self.rebuild_obstacle_mask()

    def remove_last_obstacle(self):
        if self.shapes:
            self.shapes.pop()
            self.rebuild_obstacle_mask()

    def save_state(self, filename):
        # Persist the simulation state and shape list so the scene can be restored later.
        data = {
            "u": self.u.tolist(),
            "u_prev": self.u_prev.tolist(),
            "shapes": self.shapes,
            "params": {
                "visible_size": self.visible_size,
                "wave_speed": self.wave_speed,
                "time_step": self.time_step,
                "force_strength": self.force_strength,
                "damping": self.damping,
                "initial_bump_size": self.initial_bump_size,
            },
        }
        with open(filename, "w") as f:
            json.dump(data, f)

    def load_state(self, filename):
        # Load a saved wave field and rebuild the obstacle geometry from the stored shapes.
        with open(filename, "r") as f:
            data = json.load(f)

        self.u, self.u_prev = np.array(data["u"], dtype=np.float32), np.array(data["u_prev"], dtype=np.float32)

        if self.u.shape[0] != self.grid_size:
            self.grid_size = self.u.shape[0]
            self.visible_size = self.grid_size - 2 * self.pml_thickness
            self.X, self.Y = np.meshgrid(np.arange(self.grid_size), np.arange(self.grid_size))
            self.obstacle_mask = np.zeros((self.grid_size, self.grid_size), dtype=np.bool_)
            self._build_pml_mask()

        self.shapes = data.get("shapes", [])
        self.rebuild_obstacle_mask()


# The GUI class binds the simulator to the controls, canvas, and keyboard shortcuts.
class WaveSimulatorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wave Simulator - Smart Control Panel")
        self.setGeometry(100, 100, 1200, 800)

        self.sim = WaveSimulator()
        self.paused = False
        self.mouse_force_active = False
        self.shape_type = "circle"
        self.shape_size = 16
        self.last_mouse_pos = (0, 0)
        self.magnifier_enabled = False
        self.magnifier_zoom = 0.5
        self.colormap = "grayscale"
        self.contrast = 1.0
        self.imported_groups = {}

        self.selected_shape_idx = -1
        self.is_dragging_shape = False

        self.setup_ui()
        self.apply_dark_theme()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.timer.start(16)
        self.show()

    def setup_ui(self):
        # Build the main split view: the simulation canvas on the left and the
        # control tabs on the right.
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout()

        left_layout = QVBoxLayout()
        self.canvas_label = QLabel()
        self.canvas_label.setMinimumSize(660, 660)
        self.canvas_label.setStyleSheet("border: 2px solid #333; background-color: #000;")
        self.canvas_label.setMouseTracking(True)
        self.canvas_label.setAlignment(Qt.AlignCenter)
        self.canvas_label.mouseMoveEvent = self.canvas_mouse_move
        self.canvas_label.mousePressEvent = self.canvas_mouse_press
        self.canvas_label.mouseReleaseEvent = self.canvas_mouse_release
        left_layout.addWidget(self.canvas_label)

        controls_layout = QHBoxLayout()
        self.play_btn = QPushButton("Pause" if not self.paused else "Play")
        self.play_btn.clicked.connect(self.toggle_pause)
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self.reset_sim)
        self.screenshot_btn = QPushButton("Screenshot")
        self.screenshot_btn.clicked.connect(self.save_screenshot)
        self.magnifier_btn = QPushButton("Magnifier OFF")
        self.magnifier_btn.setCheckable(True)
        self.magnifier_btn.clicked.connect(self.toggle_magnifier)
        self.res_btn = QPushButton("Res: 1×")
        self.res_btn.clicked.connect(self.toggle_resolution)
        for btn in [self.play_btn, reset_btn, self.screenshot_btn, self.magnifier_btn, self.res_btn]:
            controls_layout.addWidget(btn)
        left_layout.addLayout(controls_layout)

        self.magnifier_preview = QLabel()
        self.magnifier_preview.setFixedSize(170, 170)
        self.magnifier_preview.setStyleSheet("background-color: #11121b; border: 1px solid #2f3345;")
        self.magnifier_preview.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.magnifier_preview)

        mag_zoom_layout = QHBoxLayout()
        mag_zoom_minus = QPushButton("−")
        mag_zoom_minus.setFixedWidth(36)
        mag_zoom_minus.clicked.connect(self.decrease_magnifier)
        self.magnifier_zoom_label = QLabel(f"Zoom ×{self.magnifier_zoom:.1f}")
        self.magnifier_zoom_label.setAlignment(Qt.AlignCenter)
        mag_zoom_plus = QPushButton("+")
        mag_zoom_plus.setFixedWidth(36)
        mag_zoom_plus.clicked.connect(self.increase_magnifier)
        mag_zoom_layout.addWidget(mag_zoom_minus)
        mag_zoom_layout.addWidget(self.magnifier_zoom_label)
        mag_zoom_layout.addWidget(mag_zoom_plus)
        left_layout.addLayout(mag_zoom_layout)

        right_layout = QVBoxLayout()
        tabs = QTabWidget()

        # Physics controls let the user change the numerical behavior of the wave model.
        physics_tab = QWidget()
        physics_layout = QVBoxLayout()
        grid_layout = QGridLayout()

        grid_layout.addWidget(QLabel("Wave Speed:"), 0, 0)
        self.wave_speed_slider = QSlider(Qt.Horizontal)
        self.wave_speed_slider.setRange(10, 100)
        self.wave_speed_slider.setValue(int(self.sim.wave_speed * 10))
        self.wave_speed_slider.valueChanged.connect(self.update_wave_speed)
        grid_layout.addWidget(self.wave_speed_slider, 0, 1)
        self.wave_speed_label = QLabel(f"{self.sim.wave_speed:.1f}")
        grid_layout.addWidget(self.wave_speed_label, 0, 2)

        grid_layout.addWidget(QLabel("Time Step:"), 1, 0)
        self.time_step_slider = QSlider(Qt.Horizontal)
        self.time_step_slider.setRange(5, 50)
        self.time_step_slider.setValue(int(self.sim.time_step * 100))
        self.time_step_slider.valueChanged.connect(self.update_time_step)
        grid_layout.addWidget(self.time_step_slider, 1, 1)
        self.time_step_label = QLabel(f"{self.sim.time_step:.2f}")
        grid_layout.addWidget(self.time_step_label, 1, 2)

        grid_layout.addWidget(QLabel("Damping:"), 2, 0)
        self.damping_slider = QSlider(Qt.Horizontal)
        self.damping_slider.setRange(990, 1000)
        self.damping_slider.setValue(int(self.sim.damping * 1000))
        self.damping_slider.valueChanged.connect(self.update_damping)
        grid_layout.addWidget(self.damping_slider, 2, 1)
        self.damping_label = QLabel(f"{self.sim.damping:.4f}")
        grid_layout.addWidget(self.damping_label, 2, 2)

        grid_layout.addWidget(QLabel("Force Strength:"), 3, 0)
        self.force_slider = QSlider(Qt.Horizontal)
        self.force_slider.setRange(100, 500)
        self.force_slider.setValue(int(self.sim.force_strength))
        self.force_slider.valueChanged.connect(self.update_force)
        grid_layout.addWidget(self.force_slider, 3, 1)
        self.force_label = QLabel(f"{self.sim.force_strength:.0f}")
        grid_layout.addWidget(self.force_label, 3, 2)

        grid_layout.addWidget(QLabel("Initial Bump Size:"), 4, 0)
        self.bump_slider = QSlider(Qt.Horizontal)
        self.bump_slider.setRange(5, 40)
        self.bump_slider.setValue(self.sim.initial_bump_size)
        self.bump_slider.valueChanged.connect(self.update_bump_size)
        grid_layout.addWidget(self.bump_slider, 4, 1)
        self.bump_label = QLabel(f"{self.sim.initial_bump_size}")
        grid_layout.addWidget(self.bump_label, 4, 2)

        grid_layout.addWidget(QLabel("Space Mode:"), 5, 0)
        self.boundary_combo = QComboBox()
        self.boundary_combo.addItems(["Bounded", "Infinite"])
        self.boundary_combo.currentTextChanged.connect(self.set_boundary_mode)
        grid_layout.addWidget(self.boundary_combo, 5, 1, 1, 2)

        grid_layout.addWidget(QLabel("PML Thickness:"), 6, 0)
        self.pml_slider = QSlider(Qt.Horizontal)
        self.pml_slider.setRange(5, 50)
        self.pml_slider.setValue(self.sim.pml_thickness)
        self.pml_slider.valueChanged.connect(self.update_pml_thickness)
        grid_layout.addWidget(self.pml_slider, 6, 1)
        self.pml_label = QLabel(str(self.sim.pml_thickness))
        grid_layout.addWidget(self.pml_label, 6, 2)

        grid_layout.addWidget(QLabel("Colormap:"), 7, 0)
        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(["Grayscale", "Fluid", "Heat", "Phase", "Deep"])
        self.colormap_combo.currentTextChanged.connect(self.set_colormap)
        grid_layout.addWidget(self.colormap_combo, 7, 1, 1, 2)

        grid_layout.addWidget(QLabel("Visual Contrast:"), 8, 0)
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(10, 50)
        self.contrast_slider.setValue(10)
        self.contrast_slider.valueChanged.connect(self.update_contrast)
        grid_layout.addWidget(self.contrast_slider, 8, 1)
        self.contrast_label = QLabel("1.0x")
        grid_layout.addWidget(self.contrast_label, 8, 2)

        physics_layout.addLayout(grid_layout)
        physics_layout.addStretch()
        physics_tab.setLayout(physics_layout)
        tabs.addTab(physics_tab, "Physics")

        # The presets tab uses quick buttons to apply common parameter combinations.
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

        # File operations allow saving and loading the current simulation state.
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

        # Shape controls let the user create and modify obstacles in the simulation.
        shape_tab = QWidget()
        shape_layout = QVBoxLayout()

        shape_layout.addWidget(QLabel("Current Shape Type:"))
        self.shape_type_combo = QComboBox()
        self.shape_type_combo.addItems(["Circle", "Rectangle", "Ellipse", "Diamond"])
        self.shape_type_combo.currentTextChanged.connect(self.set_shape_type)
        shape_layout.addWidget(self.shape_type_combo)

        shape_layout.addWidget(QLabel("Current Shape Size:"))
        self.shape_size_slider = QSlider(Qt.Horizontal)
        self.shape_size_slider.setRange(6, 80)
        self.shape_size_slider.setValue(self.shape_size)
        self.shape_size_slider.valueChanged.connect(self.update_shape_size)
        shape_layout.addWidget(self.shape_size_slider)

        self.edit_group = QGroupBox("Selected Shape Editor")
        edit_layout = QVBoxLayout()
        self.snap_check = QCheckBox("Enable Grid Snapping")
        edit_layout.addWidget(self.snap_check)

        snap_layout = QHBoxLayout()
        snap_layout.addWidget(QLabel("Grid Size (px):"))
        self.grid_spinbox = QSpinBox()
        self.grid_spinbox.setRange(1, 100)
        self.grid_spinbox.setValue(10)
        snap_layout.addWidget(self.grid_spinbox)
        edit_layout.addLayout(snap_layout)

        rot_layout = QHBoxLayout()
        self.rotation_label = QLabel("0°")
        self.rotation_label.setStyleSheet("color: white; font-weight: bold; font-size: 14px;")
        self.rotation_label.setFixedWidth(40)
        rot_layout.addWidget(self.rotation_label)
        self.rotation_slider = QSlider(Qt.Horizontal)
        self.rotation_slider.setRange(0, 360)
        self.rotation_slider.setValue(0)
        self.rotation_slider.setEnabled(False)
        self.rotation_slider.valueChanged.connect(self.update_shape_rotation)
        rot_layout.addWidget(self.rotation_slider)
        edit_layout.addWidget(QLabel("Rotation:"))
        edit_layout.addLayout(rot_layout)
        self.edit_group.setLayout(edit_layout)
        shape_layout.addWidget(self.edit_group)

        import_ops = QHBoxLayout()
        import_btn = QPushButton("Import")
        import_btn.clicked.connect(self.import_shapes)
        export_btn = QPushButton("Export")
        export_btn.clicked.connect(self.export_shapes)
        clear_btn = QPushButton("Clear All")
        clear_btn.clicked.connect(self.clear_shapes)
        import_ops.addWidget(import_btn)
        import_ops.addWidget(export_btn)
        import_ops.addWidget(clear_btn)
        shape_layout.addLayout(import_ops)
        shape_layout.addStretch()
        shape_tab.setLayout(shape_layout)
        tabs.addTab(shape_tab, "Shapes")

        # The guide tab documents the mouse and keyboard interactions for new users.
        guide_tab = QWidget()
        guide_layout = QVBoxLayout()
        guide_info = QLabel(
            "<span style='color: #79A3ED; font-weight: bold; font-size: 14px;'>SMART INTERACTION:</span><br/>"
            "<span style='color: white;'>"
            "• <b>L-Click Empty:</b> Apply Wave Force<br/>"
            "• <b>L-Click Shape:</b> Select/Move<br/>"
            "• <b>Shift + L-Click:</b> Place Shape<br/>"
            "• <b>R-Click Shape:</b> Delete<br/><br/>"
            "</span>"
            "<span style='color: #79A3ED; font-weight: bold; font-size: 14px;'>SCROLL WHEEL:</span><br/>"
            "<span style='color: white;'>"
            "• <b>Default:</b> Adjust Shape Size<br/>"
            "• <b>Shape Selected:</b> Adjust Rotation<br/>"
            "• <b>Magnifier ON:</b> Adjust Zoom Level<br/><br/>"
            "</span>"
            "<span style='color: #79A3ED; font-weight: bold; font-size: 14px;'>KEYBOARD SHORTCUTS:</span><br/>"
            "<span style='color: white;'>"
            "• <b>Space:</b> Play / Pause Simulation<br/>"
            "• <b>R:</b> Reset Simulation<br/>"
            "• <b>E:</b> Toggle Grid Snapping<br/>"
            "• <b>M:</b> Toggle Magnifier<br/>"
            "• <b>S:</b> Save Screenshot"
            "</span>"
        )
        guide_info.setAlignment(Qt.AlignTop)
        guide_layout.addWidget(guide_info)
        guide_layout.addStretch()
        guide_tab.setLayout(guide_layout)
        tabs.addTab(guide_tab, "Guide")

        right_layout.addWidget(tabs)
        main_layout.addLayout(left_layout, 2)
        main_layout.addLayout(right_layout, 1)
        central_widget.setLayout(main_layout)

        QShortcut(QKeySequence("Space"), self, activated=self.toggle_pause)
        QShortcut(QKeySequence("R"), self, activated=self.reset_sim)
        QShortcut(QKeySequence("E"), self, activated=self.snap_check.toggle)
        QShortcut(QKeySequence("M"), self, activated=lambda: self.magnifier_btn.click())
        QShortcut(QKeySequence("S"), self, activated=lambda: self.screenshot_btn.click())

    def apply_dark_theme(self):
        # The theme keeps the UI readable and consistent with the dark simulation canvas.
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #101016; color: #e8e8f0; }
            QLabel, QGroupBox, QCheckBox { color: #e8e8f0; }
            QPushButton { background-color: #1f2430; border: 1px solid #33394b; padding: 8px; border-radius: 4px; }
            QPushButton:hover { background-color: #2a3142; }
            QTabWidget::pane { border: 1px solid #333; }
            QSlider::groove:horizontal { height: 8px; background: #2b3040; border-radius: 4px; }
            QSlider::handle:horizontal { width: 16px; background: #5b8dff; border-radius: 8px; margin: -4px 0; }
            QComboBox, QSpinBox { background: #1f2430; border: 1px solid #33394b; padding: 4px; color: white;}
            QTabBar::tab { background: #181b25; color: #bfc3d0; padding: 10px 14px; border: 1px solid #2c3246; }
            QTabBar::tab:selected { background: #212639; color: #ffffff; }
            """
        )

    def wheelEvent(self, event):
        # Mouse wheel scrolling changes either the zoom, rotation, or shape size.
        delta = 1 if event.angleDelta().y() > 0 else -1
        if self.magnifier_enabled:
            if delta > 0:
                self.increase_magnifier()
            else:
                self.decrease_magnifier()
        elif self.selected_shape_idx >= 0:
            curr = self.rotation_slider.value()
            self.rotation_slider.setValue((curr + delta * 5) % 360)
        else:
            self.shape_size_slider.setValue(self.shape_size_slider.value() + delta * 2)

    def update_shape_rotation(self, value):
        # Update the visible rotation label and rebuild the obstacle mask for the new angle.
        self.rotation_label.setText(f"{value}°")
        if 0 <= self.selected_shape_idx < len(self.sim.shapes):
            self.sim.shapes[self.selected_shape_idx]["angle"] = float(value)
            self.sim.rebuild_obstacle_mask()

    def update_contrast(self, value):
        # Recompute the contrast factor used by the renderer.
        self.contrast = value / 10.0
        self.contrast_label.setText(f"{self.contrast:.1f}x")

    def _canvas_inner_size(self):
        # The visible canvas area is slightly smaller than the QLabel due to its border.
        return self.canvas_label.width() - 4, self.canvas_label.height() - 4

    def update_simulation(self):
        # Advance the simulator and redraw the current wave field whenever the timer fires.
        if not self.paused:
            self.sim.step()

        img = self.sim.get_image(self.colormap, self.contrast)
        h, w = img.shape[:2]
        rgb_img = np.ascontiguousarray(img)
        q_img = QImage(rgb_img.data, w, h, 3 * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        iw, ih = self._canvas_inner_size()
        from PyQt5.QtCore import QSize

        scaled = pixmap.scaled(QSize(iw, ih), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.canvas_label.setPixmap(self.draw_shape_overlay(scaled))

        if self.magnifier_enabled:
            self.update_magnifier_preview()

    def draw_shape_overlay(self, pixmap):
        # Overlay the obstacle shapes on top of the rendered wave image.
        if not self.sim.shapes:
            return pixmap

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h, v = pixmap.width(), pixmap.height(), self.sim.visible_size

        for i, shape in enumerate(self.sim.shapes):
            cx, cy = int(round(shape["x"] * w / v)), int(round(shape["y"] * h / v))
            angle = shape.get("angle", 0.0)

            painter.setPen(
                QColor(255, 255, 255, 255)
                if i == self.selected_shape_idx
                else QColor(130, 160, 195, 200)
            )
            painter.setBrush(
                QColor(60, 140, 255, 200)
                if i == self.selected_shape_idx
                else QColor(22, 26, 38, 235)
            )
            painter.save()
            painter.translate(cx, cy)
            painter.rotate(angle)

            if shape["type"] == "circle":
                r = max(int(round(shape["radius"] * w / v)), 2)
                painter.drawEllipse(-r, -r, r * 2, r * 2)
            elif shape["type"] == "rect":
                rw, rh = max(int(round(shape["width"] * w / v)), 2), max(int(round(shape["height"] * h / v)), 2)
                painter.drawRect(-rw // 2, -rh // 2, rw, rh)
            elif shape["type"] == "ellipse":
                rw, rh = max(int(round(shape["width"] * w / v)), 2), max(int(round(shape["height"] * h / v)), 2)
                painter.drawEllipse(-rw // 2, -rh // 2, rw, rh)
            elif shape["type"] == "diamond":
                s = max(int(round(shape["size"] * w / v)), 2)
                painter.drawPolygon(QPolygon([QPoint(0, -s), QPoint(s, 0), QPoint(0, s), QPoint(-s, 0)]))
            painter.restore()

        painter.end()
        return pixmap

    def map_canvas_to_grid(self, event):
        # Convert a QLabel click position into the simulator's visible grid coordinate system.
        pixmap = self.canvas_label.pixmap()
        if not pixmap:
            return 0, 0

        pw, ph = pixmap.width(), pixmap.height()
        lx, ly = event.x() - 2, event.y() - 2

        iw, ih = self._canvas_inner_size()
        x_off, y_off = (iw - pw) / 2.0, (ih - ph) / 2.0

        px, py = min(max(lx - x_off, 0), pw - 1), min(max(ly - y_off, 0), ph - 1)
        v = self.sim.visible_size
        return (
            min(max(int(round(px * v / pw)), 0), v - 1),
            min(max(int(round(py * v / ph)), 0), v - 1),
        )

    def select_shape_at(self, x, y):
        # Find the top-most obstacle that contains the clicked point.
        for i in range(len(self.sim.shapes) - 1, -1, -1):
            s = self.sim.shapes[i]
            if np.sqrt((s["x"] - x) ** 2 + (s["y"] - y) ** 2) <= s.get(
                "radius",
                s.get("size", max(s.get("width", 0), s.get("height", 0)) / 2),
            ) + 5:
                return i
        return -1

    def canvas_mouse_press(self, event):
        # Handle left clicks for forces, right clicks for deletions, and Shift-click for placement.
        self.last_mouse_pos = (event.x(), event.y())
        x, y = self.map_canvas_to_grid(event)
        shape_idx = self.select_shape_at(x, y)

        if event.modifiers() == Qt.ShiftModifier and event.button() == Qt.LeftButton:
            self.selected_shape_idx = -1
            self.rotation_slider.setEnabled(False)
            if self.shape_type in self.imported_groups:
                for s in self.imported_groups[self.shape_type]:
                    self.sim.add_shape(
                        {
                            **s,
                            "x": int(min(max(x + s["dx"], 0), self.sim.visible_size - 1)),
                            "y": int(min(max(y + s["dy"], 0), self.sim.visible_size - 1)),
                        }
                    )
            else:
                sd = {"type": self.shape_type, "x": x, "y": y, "angle": 0.0}
                if self.shape_type == "circle":
                    sd["radius"] = self.shape_size
                elif self.shape_type == "rectangle":
                    side = int(self.shape_size * 1.77)
                    sd.update({"type": "rect", "width": side, "height": side})
                elif self.shape_type == "ellipse":
                    sd.update({"width": int(self.shape_size * 2.8), "height": int(self.shape_size * 1.43)})
                elif self.shape_type == "diamond":
                    sd["size"] = int(self.shape_size * 1.25)
                self.sim.add_shape(sd)

        elif shape_idx >= 0:
            if event.button() == Qt.LeftButton:
                self.selected_shape_idx, self.is_dragging_shape = shape_idx, True
                self.rotation_slider.setEnabled(True)
                self.rotation_slider.blockSignals(True)
                self.rotation_slider.setValue(int(self.sim.shapes[self.selected_shape_idx].get("angle", 0)))
                self.rotation_label.setText(f"{self.rotation_slider.value()}°")
                self.rotation_slider.blockSignals(False)
            elif event.button() == Qt.RightButton:
                self.sim.shapes.pop(shape_idx)
                self.sim.rebuild_obstacle_mask()
                self.selected_shape_idx = -1
                self.rotation_slider.setEnabled(False)
        else:
            self.selected_shape_idx, self.mouse_force_active = -1, True
            self.rotation_slider.setEnabled(False)
            self.sim.apply_force(x, y, 1.0 if event.button() == Qt.LeftButton else -1.0)

        self.update_simulation()
        if self.magnifier_enabled:
            self.update_magnifier_preview()

    def canvas_mouse_move(self, event):
        # While dragging, move the selected obstacle or apply a continuous force.
        self.last_mouse_pos = (event.x(), event.y())
        x, y = self.map_canvas_to_grid(event)

        if self.mouse_force_active and event.buttons() & Qt.LeftButton:
            self.sim.apply_force(x, y, 0.6)
        elif self.is_dragging_shape and self.selected_shape_idx >= 0:
            if self.snap_check.isChecked():
                grid = self.grid_spinbox.value()
                x, y = round(x / grid) * grid, round(y / grid) * grid
            self.sim.shapes[self.selected_shape_idx]["x"] = x
            self.sim.shapes[self.selected_shape_idx]["y"] = y
            self.sim.rebuild_obstacle_mask()

        if self.magnifier_enabled:
            self.update_magnifier_preview()

    def canvas_mouse_release(self, event):
        self.mouse_force_active = False
        self.is_dragging_shape = False

    def toggle_resolution(self):
        # Switch between the 200×200 and 350×350 simulation resolutions.
        nv = 350 if self.sim.visible_size == 200 else 200
        self.res_btn.setText(f"Res: {2 if nv == 350 else 1}×")
        self.sim = WaveSimulator(
            visible_size=nv,
            wave_speed=self.sim.wave_speed,
            time_step=self.sim.time_step,
            force_strength=self.sim.force_strength,
            damping=self.sim.damping,
            initial_bump_size=self.sim.initial_bump_size,
        )
        self.sim.boundary_mode = "bounded" if self.boundary_combo.currentText() == "Bounded" else "open"

    def toggle_magnifier(self, enabled=None):
        # Turn the magnifier overlay on or off and keep the button state synchronized.
        self.magnifier_enabled = not self.magnifier_enabled if enabled is None else enabled
        self.magnifier_btn.setChecked(self.magnifier_enabled)
        self.magnifier_btn.setText("Magnifier ON" if self.magnifier_enabled else "Magnifier OFF")
        self.update_magnifier_preview()

    def update_magnifier_preview(self):
        # Draw a zoomed-in crop of the canvas under the current cursor position.
        preview = QPixmap(self.magnifier_preview.size())
        preview.fill(QColor(16, 18, 24))
        if not self.magnifier_enabled or not self.canvas_label.pixmap():
            return self.magnifier_preview.setPixmap(preview)

        pixmap = self.canvas_label.pixmap()
        pw, ph = pixmap.width(), pixmap.height()
        iw, ih = self._canvas_inner_size()

        mx, my = self.last_mouse_pos[0] - 2, self.last_mouse_pos[1] - 2
        sx, sy = (
            max(min(mx - max((iw - pw) // 2.0, 0), pw - 1), 0),
            max(min(my - max((ih - ph) // 2.0, 0), ph - 1), 0),
        )

        cs = max(8, min(pw, ph, int(self.magnifier_preview.width() / self.magnifier_zoom)))
        x0, y0 = max(sx - cs // 2, 0), max(sy - cs // 2, 0)
        x1, y1 = min(x0 + cs, pw), min(y0 + cs, ph)

        scaled = pixmap.copy(int(x0), int(y0), int(x1 - x0), int(y1 - y0)).scaled(
            self.magnifier_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        painter = QPainter(preview)
        painter.drawPixmap(
            (preview.width() - scaled.width()) // 2,
            (preview.height() - scaled.height()) // 2,
            scaled,
        )
        painter.setPen(QColor(120, 180, 255))
        painter.drawRect(0, 0, preview.width() - 1, preview.height() - 1)
        painter.end()
        self.magnifier_preview.setPixmap(preview)

    def increase_magnifier(self):
        self.magnifier_zoom = min(16.0, self.magnifier_zoom * 1.5)
        self.magnifier_zoom_label.setText(f"Zoom ×{self.magnifier_zoom:.2f}")
        self.update_magnifier_preview()

    def decrease_magnifier(self):
        self.magnifier_zoom = max(0.25, self.magnifier_zoom / 1.5)
        self.magnifier_zoom_label.setText(f"Zoom ×{self.magnifier_zoom:.2f}")
        self.update_magnifier_preview()

    def save_screenshot(self):
        # Pause the timer so the screenshot is captured from a stable frame.
        self.timer.stop()
        try:
            fn, _ = QFileDialog.getSaveFileName(
                self,
                "Save Screenshot",
                "wave_screenshot.png",
                "PNG Files (*.png)",
            )
            if fn:
                img = self.sim.get_image(self.colormap, self.contrast)
                QImage(
                    np.ascontiguousarray(img).data,
                    img.shape[1],
                    img.shape[0],
                    3 * img.shape[1],
                    QImage.Format_RGB888,
                ).save(fn if fn.lower().endswith(".png") else fn + ".png", "PNG")
                QMessageBox.information(self, "Saved", f"Saved to:\n{fn}")
        finally:
            self.timer.start(16)

    def import_shapes(self):
        # Load a JSON file and convert its shape list into draggable obstacles.
        fn, _ = QFileDialog.getOpenFileName(self, "Import Shapes", "", "JSON Files (*.json)")
        if not fn:
            return

        with open(fn, "r") as f:
            shapes = json.load(f).get("shapes", [])

        valid = [s for s in shapes if "type" in s and "x" in s and "y" in s]
        if not valid:
            return

        cx, cy = sum(s["x"] for s in valid) / len(valid), sum(s["y"] for s in valid) / len(valid)
        label = f"group_{len(self.imported_groups) + 1}"
        self.imported_groups[label] = [{**s, "dx": s["x"] - cx, "dy": s["y"] - cy} for s in valid]
        self.shape_type_combo.addItem(label)
        self.shape_type_combo.setCurrentText(label)

    def export_shapes(self):
        # Save the currently placed shapes so they can be reused in a later session.
        fn, _ = QFileDialog.getSaveFileName(self, "Export Shapes", "", "JSON Files (*.json)")
        if fn:
            with open(fn, "w") as f:
                json.dump({"shapes": self.sim.shapes}, f, indent=2)

    def save_state(self):
        # Let the user serialize the whole simulation scene to a JSON file.
        fn, _ = QFileDialog.getSaveFileName(self, "Save Simulation", "", "JSON Files (*.json)")
        if fn:
            self.sim.save_state(fn)

    def load_state(self):
        # Restore a saved simulation state back into the live simulator.
        fn, _ = QFileDialog.getOpenFileName(self, "Load Simulation", "", "JSON Files (*.json)")
        if fn:
            self.sim.load_state(fn)

    def apply_preset(self, p):
        # Apply a predefined combination of physics settings.
        if "wave_speed" in p:
            self.wave_speed_slider.setValue(int(p["wave_speed"] * 10))
        if "damping" in p:
            self.damping_slider.setValue(int(p["damping"] * 1000))
        if "force_strength" in p:
            self.force_slider.setValue(int(p["force_strength"]))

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

    def update_pml_thickness(self, value):
        self.sim.pml_thickness = value
        self.sim._build_pml_mask()
        self.pml_label.setText(str(value))

    def update_shape_size(self, value):
        self.shape_size = value

    def set_colormap(self, name):
        self.colormap = name.lower()

    def toggle_pause(self):
        self.paused = not self.paused
        self.play_btn.setText("Play" if self.paused else "Pause")

    def reset_sim(self):
        self.sim.reset()

    def set_boundary_mode(self, mode):
        self.sim.boundary_mode = "bounded" if mode.lower().startswith("b") else "open"

    def set_shape_type(self, mode):
        self.shape_type = mode.strip().lower() if mode.strip().lower() in ("circle", "rectangle", "ellipse", "diamond") else mode

    def clear_shapes(self):
        self.sim.clear_obstacles()


if __name__ == "__main__":
    # Start the application and show the window as soon as the event loop begins.
    app = QApplication(sys.argv)
    gui = WaveSimulatorGUI()
    sys.exit(app.exec_())
