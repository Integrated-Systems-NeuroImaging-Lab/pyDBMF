import sys
import numpy as np
import matplotlib.patches as patches

from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QGridLayout
from PyQt5.QtCore import QEventLoop, QTimer, QObject, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from .algorithms.adasso import adasso
from .src.window import MainWindow, ControlWindow, LiveFigureWindow
from .src.data import Matrix, ReconstructMatrix
from .src.evaluation import calculate_coverage, calculate_sort_idxes, calculate_score
from .utils.log import tr_select, explain_basis




class Controller(QObject):
    state_changed = pyqtSignal()

    def __init__(self, A, F):     
        super().__init__()
        self.matrix_views = {}
        
        self.display_mode = None
        
        # Data matrix
        self.A = ReconstructMatrix(A,dtype=bool)
        self.F = ReconstructMatrix(F,dtype=bool)  
        
        # Matrix dimensions used by the views.
        self.L = self.A.shape[0]
        self.M = self.A.shape[1]
        self.N = self.F.shape[1]
        
        # Results matrix
        self.B = None
        self.C = None
        self.D = None
        self.active_basis_index = 0
        
        
        # Views and widnows
        self.main_window = MainWindow(self)
        self.main_window.setGeometry(0,0,800,600)
        self.main_window.show()
        
        ref_geo = self.main_window.geometry()
        
        self.param_window = ControlWindow(self)
        self.param_window.setGeometry(ref_geo.x()+ref_geo.width(),ref_geo.y(), 200,ref_geo.height())
        self.param_window.show()
        
        self.hover_preview = False
        self.adasso_backend = adasso
        
        self._init_view_mat()
        self._refresh_views()

    # Derive K from B if available
    @property
    def K(self):
        """Number of bases currently displayed, or the initial view size."""
        return self.B.shape[1] if self.B is not None else min(100, self.L)


    def log(self, text):
        self.param_window.append_log(text)

    # Views management
    def register(self, view):
        if view.name in ['A', 'F', 'B', 'C', 'D']:
            self.matrix_views.update({view.name: view})
        
    def unregister(self, view):
        if view.name in ['A', 'F', 'B', 'C', 'D']:
             self.matrix_views.pop(view.name)

    def handle_hover(self, input_view_name, row, col):       
        # Control how each window will perform when hovering mouse
        if not all ([view.mat for _, view in self.matrix_views.items()]): return
        
        # Basis selection can come from B, C or D
        if input_view_name == "B":
            basis = col
        elif input_view_name in ["C", "D"]:
            basis = row
        else:
            return

        # Basis matrix: select column (basis)
        view = self.matrix_views['B']
        view.draw_hovering_basis(basis)
        
        # Occurrence matrix: select row (occurrence of basis)
        for key in ['C', 'D']:
            view = self.matrix_views[key]
            view.draw_hovering_basis_occurrence(basis)
        
        
        # Data matrix: show reconstruction preview
        # Can be very slow when data is large
        if self.hover_preview:
            mask_B = np.zeros_like(self.B)
            mask_C = np.zeros_like(self.C)
            mask_D = np.zeros_like(self.D)
            mask_B[:,basis] = True
            mask_C[basis,:] = True
            mask_D[basis,:] = True
            
            basis = self.B * mask_B
            C_occur = self.C * mask_C
            D_occur = self.D * mask_D
            
            A_recon = Matrix(basis @ C_occur)
            F_recon = Matrix(basis @ D_occur)
            
            # If sort applied, set hovering recon with same sort index for correct visualization
            A_recon._row_sort_idxes = self.A._row_sort_idxes
            F_recon._row_sort_idxes = self.F._row_sort_idxes
            
            if self.display_mode == "coverage":    
                self.matrix_views['A'].draw_hovering_coverage(A_recon)
                self.matrix_views['F'].draw_hovering_coverage(F_recon)
            elif self.display_mode == "reconstruction":
                self.matrix_views['A'].draw_hovering_reconstruction(A_recon)
                self.matrix_views['F'].draw_hovering_reconstruction(F_recon)            
            
 
    def handle_click(self, input_view_name, row, col):
        if not all ([view.mat for _, view in self.matrix_views.items()]): return
        # Basis selection mode: allow input from the basis view only
        
        # Basis selection can come from B, C or D
        if input_view_name == "B":
            basis = col
        elif input_view_name in ["C", "D"]:
            basis = row
        else:
            return

        self.active_basis_index = basis
        

        # Basis matrix: determine if basis is selcted or deselected
        selected = self.matrix_views['B'].toggle_basis(basis)
        
        # Occurrence matrix: select row (occurrence of basis)
        for key in ['C', 'D']:
            view = self.matrix_views[key]
            view.toggle_basis_occurrence(basis)
        
        self.log(f">selected basis: B[:,[{tr_select(selected)}]]\n")
        # self.log(explain_basis(self.B[:, selected], self.C[selected,:], self.D[selected,:]))
    
        # Data matrix: calculate reconstruction and errors based on current basis selection   
        self._calculate_selected_reconstruction()    
        self._refresh_views()


    # Responses to user interactions
    def on_click_apply(self):
        # Fetch values from the selected algorithm's independent form.
        algorithm, parameters = self.param_window.get_algorithm_parameters()

        # Calculate the selected algorithm and reconstruction
        self._calculate_backend(algorithm, parameters)
        self._calculate_total_reconstruction()

        self._init_view_mat()
        self._refresh_views()
    
    def toggle_all_basis(self):
        if self.B is None:
            self.log("No basis to select yet, please apply calculation first.\n")
            return
        if not np.all(self.B._ui_get_selection()):
            self.B.toggle_all(select=True)
            self.C.toggle_all(select=True)
            self.D.toggle_all(select=True)
            self.log(f">selected all basis\n")
            # self.log(explain_basis(self.B, self.C, self.D))
        else:
            self.B.toggle_all(select=False)
            self.C.toggle_all(select=False)
            self.D.toggle_all(select=False)
            self.log(f">deselected all basis\n")
        self._calculate_selected_reconstruction()    
        self._refresh_views()
        
    def set_sort_mode(self):
        mode = self.param_window.sort_mode.currentText()
               
        if mode == "original":
            self._remove_sort_idxes()    
        
        if mode == "A coverage":
            self._set_sort_idxes("A")
            
        elif mode == "F coverage":
            self._set_sort_idxes("F")
  
        self._refresh_views()

    # Visualization mode
    def set_display_mode(self, mode):
        if mode not in ["coverage", "reconstruction"]:
            raise ValueError(f"{mode} not defined")
        self.display_mode = mode
        self._refresh_views()

    def clear_hover(self):
        # Remove all hovering rectangles
        for _, view in self.matrix_views.items():
            view._clear_hover()
            
    def remove_selection(self):
        # Remove all matrix selections
        for _, mat in self.get_plot_matrix().items():
            if mat is not None:
                mat.reset_selection()



    def _calculate_backend(self, algorithm, parameters):
        # Drop previous selections since results are re-calculated
        self.A.reset_selection()
        self.A.reset_reconstruction()
        self.F.reset_selection()
        self.F.reset_reconstruction()
        if algorithm == "adasso":
            B, C, D, *_ = self.adasso_backend(self.A, self.F, **parameters)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        parameter_log = ", ".join(
            f"{name}={value}" if isinstance(value, int) else f"{name}={value:.2f}"
            for name, value in parameters.items()
        )
        log = f">{algorithm}(A:{self.A.shape}, F:{self.F.shape}, {parameter_log})\n"

        # Update results
        self.B = Matrix(B,dtype=bool)
        self.active_basis_index = 0
        # B retains the sort index of A and F
        self.B.set_row_sort_idxes(self.A.get_row_sort_idxes())
        
        self.C = Matrix(C,dtype=bool)
        self.D = Matrix(D,dtype=bool)
        # Update info view
        self.log(log)

    def _set_sort_idxes(self, mat_name):
        if self.B is None:
            self.log("No reconstruction to sort, please apply calculation first.\n")
            self.param_window.sort_mode.setCurrentText("original")
            return
        
        
        if mat_name == "A":
            A_recon = self.A.get_reconstruction()
            sort_idxes = calculate_sort_idxes(self.A, A_recon)
            
        elif mat_name == "F":
            F_recon = self.F.get_reconstruction()
            sort_idxes = calculate_sort_idxes(self.F, F_recon)
            
        # Set sort index for A, F and B
        self.log(f">sorted rows by coverage on {mat_name}\n")
        self.A.set_row_sort_idxes(sort_idxes)
        self.F.set_row_sort_idxes(sort_idxes)
        self.B.set_row_sort_idxes(sort_idxes)
    
    def _remove_sort_idxes(self):
        if self.A is not None:
            self.A.reset_row_sort_idxes()
        if self.F is not None:
            self.F.reset_row_sort_idxes()
        if self.B is not None: 
            self.B.reset_row_sort_idxes()   
        self.log(f">sort removed\n")
 
    
    # After calculating B, C, D, set them to views for visualization
    def _init_view_mat(self):
        # Update views
        for name, matrix in self.get_plot_matrix().items():
            self.matrix_views[name].set_matrix(matrix)

    def _refresh_views(self):
        # Update views
        for _, view in self.matrix_views.items():
            view.draw_matrix()
        # Update aspect ratio of window holding views
        self.main_window.update_ratio()
        
        # Update summary of coverage and over-coverage
        self.main_window.update_coverage_summary()

        # Let optional presentation figures redraw from the latest GUI state
        self.state_changed.emit()
            
    def _calculate_total_reconstruction(self):
        # Select all basis and occurrence
        self.B.toggle_all(select=True)
        self.C.toggle_all(select=True)
        self.D.toggle_all(select=True)
        self.log(f">selected all basis\n")
        # self.log(explain_basis(self.B, self.C, self.D))
        self._calculate_selected_reconstruction()
        
    def _calculate_selected_reconstruction(self):
        
        A_recon = (self.B.get_selected_array() @ self.C.get_selected_array()).astype(bool)
        F_recon = (self.B.get_selected_array() @ self.D.get_selected_array()).astype(bool)
        
        # Update reconstruction results in data matrix for plotting
        self.A.set_reconstruction(A_recon)
        self.F.set_reconstruction(F_recon)
        
        ret = calculate_coverage(self.A, A_recon)
        log = f" A:"
        for key, value in ret.items():
            if key in ['coverage','over_coverage']:
                log += f" {key}={value*100:.2f}%;"
            else:
                log += f" {key}={value:.2f};"
        log += "\n"
        self.log(log)
        ret = calculate_coverage(self.F, F_recon)
        log = f" F:"
        for key, value in ret.items():
            if key in ['coverage','over_coverage']:
                log += f" {key}={value*100:.2f}%;"
            else:
                log += f" {key}={value:.2f};"
        log += "\n"
        self.log(log)
        
        log = f"Asymmetric reconstruction score: {calculate_score(self.A, A_recon, self.F, F_recon):.3f}"
        self.log(log)
        
        
    def get_plot_matrix(self):
        ret = {
            'A': self.A,
            'F': self.F,
            'B': self.B,
            'C': self.C,
            'D': self.D,
        }
        return ret
        
    def get_data_matrix(self):
        ret = {
            'A': self.A,
            'F': self.F, 
        }
        return ret


    def crop_to_view(self):
        # Get current view ranges for A and F
        for key in ['A', 'F', 'B', 'C', 'D']:
            view = self.matrix_views[key]
            h_min, h_max = view.ax.get_xlim()
            v_max, v_min = view.ax.get_ylim()
            h_min, h_max, v_min, v_max = int(h_min), int(h_max), int(v_min), int(v_max)
            mat = getattr(self, key)
            if mat is not None:
                mat._ui_crop(h_min, h_max, v_min, v_max)
                rows, cols = mat.get_retained_idxes()
                self.log(f">cropped {key}, retained rows:[{tr_select(rows)}] cols:[{cols[0]}:{cols[-1]}]\n")
        
        
        # Update matrix dimensions according to new shapes.
        self.L = self.A.shape[0]
        self.M = self.A.shape[1]
        self.N = self.F.shape[1]
        
        # Some basis may have been removed; reflect the displayed count in both
        # algorithm forms without storing it as controller parameter state.
        if self.B is not None:
            self.param_window.set_parameter("K", self.B.shape[1])
        

        self._init_view_mat()
        self._refresh_views()
            


class AppSession:
    def __init__(self, A, F):
        self._live_figure_windows = []
        # For working with jupyter notebook, check if there is already an existing QApplication instance (created by Jupyter), if not create one (for standard script mode)
        app = QApplication.instance()     
        if app is None: # Running in standard script mode, create QApplication and start event loop
            self.app = QApplication([])
            self.controller = Controller(A, F)
            self.app.exec_()
        else:
            # Running in Jupyter, just create controller and windows, without starting event loop since it's already running by Jupyter   
            self.controller = Controller(A, F)

        
    @property
    def A(self):
        return self.controller.A

    @property
    def F(self):
        return self.controller.F

    @property
    def B(self):
        return self.controller.B

    @property
    def C(self):
        return self.controller.C

    @property
    def D(self):
        return self.controller.D

    def values(self):
        return self.A, self.F, self.B, self.C, self.D

    @property
    def active_basis_index(self):
        """Index of the basis most recently clicked in the GUI."""
        return self.controller.active_basis_index

    def show_live_figure(self, renderer, title="Live visualization", size=(600, 700)):
        """Show a Matplotlib figure that redraws whenever the GUI state changes.

        ``renderer`` is called as ``renderer(figure, app_session)``.  Keeping the
        figure window on the session prevents Qt from garbage-collecting it while
        a notebook cell is idle.
        """
        window = LiveFigureWindow(self, renderer, title=title, size=size)
        window.closed.connect(self._forget_live_figure)
        self._live_figure_windows.append(window)
        window.show_next_to(self.controller.param_window)
        window.request_refresh()
        return window

    def _forget_live_figure(self, window):
        if window in self._live_figure_windows:
            self._live_figure_windows.remove(window)
