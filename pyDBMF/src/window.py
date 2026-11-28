import math
import traceback
from decimal import Decimal
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QFrame,
    QGridLayout, QGroupBox, QLabel, QMainWindow, QPushButton, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from superqt import QRangeSlider
from ..utils.colors import BIN1, TP, FP
from ..utils.log import LogWidget
from .evaluation import calculate_coverage
from .view import DataMatrixView, BasisMatrixView, OccMatrixView


def _color_style(color):
    """Convert a shared RGB color constant to a Qt stylesheet value."""
    red, green, blue = (round(float(channel) * 255) for channel in color)
    return f"background-color: rgb({red}, {green}, {blue}); border: 1px solid #777;"


class CoverageSummary(QWidget):
    """Legend and reconstruction quality summary for the data matrices."""

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.value_labels = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        layout.addStretch(1)

        title = QLabel("Summary")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title)

        legend = QGridLayout()
        legend.setHorizontalSpacing(10)
        legend.setVerticalSpacing(8)
        for row, (label, color) in enumerate((
            ("Data", BIN1),
            ("Coverage", TP),
            ("Over-coverage", FP),
        )):
            swatch = QFrame()
            swatch.setFixedSize(18, 18)
            swatch.setStyleSheet(_color_style(color))
            legend.addWidget(swatch, row, 0, alignment=Qt.AlignRight)
            legend.addWidget(QLabel(label), row, 1)
        legend.setColumnStretch(0, 1)
        legend.setColumnStretch(2, 1)
        layout.addLayout(legend)

        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        layout.addWidget(separator)

        ratios = QGridLayout()
        ratios.setHorizontalSpacing(12)
        ratios.setVerticalSpacing(8)
        headers = ("Dataset", "Coverage", "Over-coverage")
        for column, text in enumerate(headers):
            header = QLabel(text)
            header.setAlignment(Qt.AlignCenter)
            header.setStyleSheet("font-weight: bold;")
            ratios.addWidget(header, 0, column)

        for row, name in enumerate(("A", "F"), start=1):
            dataset = QLabel(name)
            dataset.setAlignment(Qt.AlignCenter)
            ratios.addWidget(dataset, row, 0)
            for column, metric in enumerate(("coverage", "over_coverage"), start=1):
                value = QLabel("N/A")
                value.setAlignment(Qt.AlignCenter)
                ratios.addWidget(value, row, column)
                self.value_labels[(name, metric)] = value

        layout.addLayout(ratios)
        layout.addStretch(1)
        self.refresh()


    def refresh(self):
        def _format_ratio(value):
                return f"{value:.2%}" if math.isfinite(value) else "N/A"
        for name, matrix in self.controller.get_data_matrix().items():
            metrics = calculate_coverage(matrix, matrix.get_reconstruction())
            for metric in ("coverage", "over_coverage"):
                self.value_labels[(name, metric)].setText(_format_ratio(metrics[metric]))


class AlgorithmParameters(QWidget):
    """A self-contained form for the parameters of one algorithm."""

    parameters_changed = pyqtSignal()

    def __init__(self, fields, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        self.inputs = {}

        for name, config in fields.items():
            if config["type"] is int:
                widget = QSpinBox()
            else:
                widget = QDoubleSpinBox()
                step = Decimal(str(config["step"]))
                decimals = max(0, -step.as_tuple().exponent)
                widget.setDecimals(decimals)

            widget.setRange(*config["range"])
            widget.setSingleStep(config["step"])
            widget.setValue(config["default"])

            form.addRow(f"{name}:", widget)
            self.inputs[name] = widget
            widget.valueChanged.connect(
                lambda _value, changed=self.parameters_changed: changed.emit()
            )

    def values(self):
        return {name: widget.value() for name, widget in self.inputs.items()}

    def set_value(self, name, value):
        if name in self.inputs:
            widget = self.inputs[name]
            signals_were_blocked = widget.blockSignals(True)
            try:
                widget.setValue(value)
            finally:
                widget.blockSignals(signals_were_blocked)


class LiveFigureWindow(QMainWindow):
    """A standalone Matplotlib window synchronized with an ``AppSession``."""

    closed = pyqtSignal(object)

    def __init__(self, session, renderer, title="Live visualization", size=(600, 700)):
        super().__init__()
        self.session = session
        self.renderer = renderer
        self._refresh_pending = False

        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self.resize(*size)

        self.figure = Figure(figsize=(size[0] / 100, size[1] / 100))
        self.canvas = FigureCanvas(self.figure)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        self.setCentralWidget(central)

        self.session.controller.state_changed.connect(self.request_refresh)

    def show_next_to(self, reference_window):
        """Place the figure beside the GUI while keeping it on the same screen."""
        reference = reference_window.frameGeometry()
        screen = QApplication.screenAt(reference.center()) or QApplication.primaryScreen()
        available = screen.availableGeometry()

        x = reference.right() + 1
        if x + self.width() > available.right():
            x = max(available.left(), reference.left() - self.width())
        y = min(max(reference.top(), available.top()),
                max(available.top(), available.bottom() - self.height() + 1))
        self.move(x, y)
        self.show()

    def request_refresh(self):
        """Coalesce repeated GUI updates into one render on the Qt event loop."""
        if self._refresh_pending:
            return
        self._refresh_pending = True
        QTimer.singleShot(0, self.refresh)

    def refresh(self):
        self._refresh_pending = False
        self.figure.clear()
        try:
            self.renderer(self.figure, self.session)
        except Exception as exc:
            traceback.print_exc()
            ax = self.figure.add_subplot()
            ax.axis("off")
            ax.text(0.5, 0.5, f"Live visualization error:\n{exc}",
                    ha="center", va="center", wrap=True)
        self.canvas.draw_idle()

    def closeEvent(self, event):
        try:
            self.session.controller.state_changed.disconnect(self.request_refresh)
        except (TypeError, RuntimeError):
            pass
        self.closed.emit(self)
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        
        self.setWindowTitle("pyDBMF")

        central = QWidget()
        self.setCentralWidget(central)

        self.grid = QGridLayout()
        self.grid.setSpacing(2)
        self.grid.setContentsMargins(2,2,2,2)
        central.setLayout(self.grid)
        
        # Register views at the controller
        self.matrix_views = {
            "A": DataMatrixView(self.controller, name='A'),
            "F": DataMatrixView(self.controller, name='F'),
            "B": BasisMatrixView(self.controller, name='B'),
            "C": OccMatrixView(self.controller, name='C'),
            "D": OccMatrixView(self.controller, name='D'),
        }
        
        
        self.fData_slider = QRangeSlider(Qt.Vertical)
        self.fData_slider.setRange(0,1)
        self.fData_slider.valueChanged.connect(self.on_fData_slider_changed)
        
        self.fOccu_slider = QRangeSlider(Qt.Vertical)
        self.fOccu_slider.setRange(0,1)
        self.fOccu_slider.valueChanged.connect(self.on_fOccu_slider_changed)

        self.tA_slider = QRangeSlider(Qt.Horizontal)
        self.tA_slider.setRange(0,1)
        self.tA_slider.valueChanged.connect(self.on_tA_slider_changed)
        
        self.tF_slider = QRangeSlider(Qt.Horizontal)
        self.tF_slider.setRange(0,1)
        self.tF_slider.valueChanged.connect(self.on_tF_slider_changed)

        
        self.grid.addWidget(self.fData_slider,0,0)
        self.grid.addWidget(self.matrix_views["A"],0,1)
        self.grid.addWidget(self.matrix_views["F"],0,2)
        self.grid.addWidget(self.matrix_views["B"],0,3)
        self.grid.addWidget(self.fOccu_slider,1,0)
        self.grid.addWidget(self.matrix_views["C"],1,1)
        self.grid.addWidget(self.matrix_views["D"],1,2)
        self.coverage_summary = CoverageSummary(self.controller)
        self.grid.addWidget(self.coverage_summary,1,3)
        
        self.grid.addWidget(self.tA_slider,2,1)
        self.grid.addWidget(self.tF_slider,2,2)
        
        self.grid.setRowStretch(0, self.controller.L)
        self.grid.setRowStretch(1, self.controller.K)
        self.grid.setColumnStretch(1, self.controller.M)
        self.grid.setColumnStretch(2, self.controller.N)
        self.grid.setColumnStretch(3, self.controller.K)        

    def update_coverage_summary(self):
        self.coverage_summary.refresh()

    def on_fData_slider_changed(self, value):
        v_min, v_max = value
        v_min, v_max = self.fData_slider.maximum() - v_max, self.fData_slider.maximum() - v_min
        
        
        self.matrix_views["A"].adjust_im_range(v_min=v_min, v_max=v_max)
        self.matrix_views["F"].adjust_im_range(v_min=v_min, v_max=v_max)
        self.matrix_views["B"].adjust_im_range(v_min=v_min, v_max=v_max)
        
    def on_fOccu_slider_changed(self, value):
        v_min, v_max = value
        v_min, v_max = self.fOccu_slider.maximum() - v_max, self.fOccu_slider.maximum() - v_min
        self.matrix_views["C"].adjust_im_range(v_min=v_min, v_max=v_max)
        self.matrix_views["D"].adjust_im_range(v_min=v_min, v_max=v_max)
        self.matrix_views["B"].adjust_im_range(h_min=v_min, h_max=v_max)
        
    def on_tA_slider_changed(self, value):
        h_min, h_max = value
        self.matrix_views["A"].adjust_im_range(h_min=h_min, h_max=h_max)
        self.matrix_views["C"].adjust_im_range(h_min=h_min, h_max=h_max)
   
    def on_tF_slider_changed(self, value):      
        h_min, h_max = value
        self.matrix_views["F"].adjust_im_range(h_min=h_min, h_max=h_max)
        self.matrix_views["D"].adjust_im_range(h_min=h_min, h_max=h_max)        
        
                                        
    def update_ratio(self):
        # Adjust slider ranges according to current K, L, M, N
        # Do not change value if range is the same, otherwise set to full range
        prev_max = self.fData_slider.maximum()
        if self.controller.L != prev_max:
            self.fData_slider.setRange(0, max(self.controller.L,1))
            self.fData_slider.setValue((0, max(self.controller.L,1)))
        
        prev_max = self.fOccu_slider.maximum()
        if self.controller.K != prev_max:
            self.fOccu_slider.setRange(0, max(self.controller.K,1))
            self.fOccu_slider.setValue((0, max(self.controller.K,1)))

        prev_max = self.tA_slider.maximum()
        if self.controller.M != prev_max:
            self.tA_slider.setRange(0, max(self.controller.M,1))
            self.tA_slider.setValue((0, max(self.controller.M,1)))
        
        prev_max = self.tF_slider.maximum()
        if self.controller.N != prev_max:
            self.tF_slider.setRange(0, max(self.controller.N,1))
            self.tF_slider.setValue((0, max(self.controller.N,1)))
        
        
        # Adjust scaling ratio 
        self.grid.setRowStretch(1, self.controller.K)
        self.grid.setColumnStretch(3, self.controller.K)
        
        
class ControlWindow(QMainWindow):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.setWindowTitle("Parameters")
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout()
        
        # Parameters
        param_form = QFormLayout()
        self.algorithm = QComboBox()
        self.parameter_pages = {
            "adasso": AlgorithmParameters({
                "K": {"type": int, "range": (1, self.controller.L), "step": 1, "default": 10},
                "tau": {"type": float, "range": (0.0, 1.0), "step": 0.1, "default": 0.5},
                "err_ov": {"type": float, "range": (0.0, 1.0), "step": 0.0001, "default": 0.9},
            }),

        }
        self.auto_calculate_timer = QTimer(self)
        self.auto_calculate_timer.setSingleShot(True)
        self.auto_calculate_timer.setInterval(250)
        self.auto_calculate_timer.timeout.connect(self.on_click_apply)
        for page in self.parameter_pages.values():
            page.parameters_changed.connect(self.schedule_calculation)

        self.algorithm.addItems(list(self.parameter_pages))
        self.algorithm.currentTextChanged.connect(self.on_change_algorithm)
        param_form.addRow("Algorithm:", self.algorithm)

        # Pages for holding parameters for different algorithms
        self.backend_params = QStackedWidget()
        for page in self.parameter_pages.values():
            self.backend_params.addWidget(page)
        param_form.addRow(self.backend_params)
        
        
        # Display mode
        self.display_mode = QComboBox()
        self.display_mode.addItems(["coverage", "reconstruction"])
        self.display_mode.currentTextChanged.connect(self.on_change_display_mode)
        # send the pre-select option
        self.on_change_display_mode(self.display_mode.currentText())
        
        # Sort
        self.sort_mode = QComboBox()
        self.sort_mode.addItems(["original", "A coverage", "F coverage"])
        self.sort_mode.currentTextChanged.connect(self.on_change_sort_mode)
        
        # Select/Deselect all basis
        self.all_basis_button = QPushButton("Select/Deselect All Basis")
        self.all_basis_button.clicked.connect(self.on_click_all_basis)
    
        # Crop the data matrix to the current view
        self.crop_button = QPushButton("Crop to View")
        self.crop_button.clicked.connect(self.on_click_crop_to_view)
        
        # Clear log
        self.clear_log_button = QPushButton("Clear Log")
        self.clear_log_button.clicked.connect(self.clear_log)
        
        
        # Info display
        self.info = LogWidget()

     
     
        # Calculation button
        self.calc_button = QPushButton("Calculate")
        self.calc_button.clicked.connect(self.on_click_apply)
        
        # Create group
        group_calc = QGroupBox("Calculation")
        layout_calc = QVBoxLayout()
        layout_calc.addLayout(param_form)
        layout_calc.addWidget(self.calc_button)
        group_calc.setLayout(layout_calc)
        
        group_vis = QGroupBox("Display")
        layout_vis = QVBoxLayout()
        
        form_vis = QFormLayout()
        form_vis.addRow("Show:", self.display_mode)
        form_vis.addRow("Sort:", self.sort_mode)
        layout_vis.addLayout(form_vis)
        layout_vis.addWidget(self.all_basis_button)
        layout_vis.addWidget(self.crop_button)
        layout_vis.addWidget(self.clear_log_button)
        group_vis.setLayout(layout_vis)
        
        group_info = QGroupBox("Log")
        layout_info = QVBoxLayout()
        layout_info.addWidget(self.info)
        group_info.setLayout(layout_info)
        
        

        # Add each component to main layout        
        main_layout.addWidget(group_calc)
        main_layout.addWidget(group_vis)
        main_layout.addWidget(group_info)
        central.setLayout(main_layout)
        
        
    def on_change_display_mode(self,text):
        self.controller.clear_hover()
        self.controller.set_display_mode(text)

    def on_change_algorithm(self, algorithm):
        self.backend_params.setCurrentWidget(self.parameter_pages[algorithm])

    def get_algorithm_parameters(self):
        algorithm = self.algorithm.currentText()
        return algorithm, self.parameter_pages[algorithm].values()

    def set_parameter(self, name, value):
        """Keep matching fields in independent forms in sync after cropping."""
        for page in self.parameter_pages.values():
            page.set_value(name, value)

    def schedule_calculation(self):
        """Calculate shortly after the user finishes changing a parameter."""
        self.auto_calculate_timer.start()
        
        
    def on_click_apply(self):
        # Prevent a pending automatic run from following a manual click.
        self.auto_calculate_timer.stop()
        self.controller.on_click_apply()
        
    def on_change_sort_mode(self):
        self.controller.set_sort_mode()
        
        
    def on_click_all_basis(self):
        self.controller.toggle_all_basis()
        
    def append_log(self, text):
        self.info.append_log(text)
        
    def on_click_crop_to_view(self):
        self.controller.crop_to_view()
        
    def clear_log(self):
        self.info.clear_log()
