from PyQt5.QtWidgets import QWidget, QVBoxLayout, QTextEdit, QGroupBox, QPushButton
from PyQt5.QtCore import Qt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.ticker import FuncFormatter
from matplotlib.gridspec import GridSpec
from ..utils.drawing import draw_rectange, confusion_to_hover_mask, confusion_to_image, bool_to_image, bool_to_select_mask, bool_to_reconstruction, bool_to_hover_reconstruction
from ..utils.event import get_row_col
from ..utils.log import tr_ticks
import numpy as np



class MatrixView(QWidget):
    # Parent class, basic function for visualizing a matrix
    def __init__(self, controller, name):
        super().__init__()
        
        self.name = name
        
        # Control
        self.controller = controller
        controller.register(self)
        
        # Data
        self.mat = None
        
        # Figure
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot()
        self.ax.set_title(self.name)
        self.ax.xaxis.set_major_formatter(FuncFormatter(tr_ticks))
        self.ax.yaxis.set_major_formatter(FuncFormatter(tr_ticks))
        # Interaction status
        # Each matrix is visualized with 3 layers:
        
        
        # mat: pixels showing the original data
        self.mat_im = None
        # selected item: stored selections show as highlighted pixel
        self.selected_item = None
        # hovering item: temporary selections, such as rectanges and masks
        self.hovering_item = []
       
        # Click and drag function
        self.dragging = False
        self.last_loc = None
        
        # Possible interaction with window
        
        # Hovering and single selection
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        self.canvas.mpl_connect("button_press_event", self.on_click)
        
        # Dragging
        self.canvas.mpl_connect("button_press_event", self.start_dragging)
        self.canvas.mpl_connect("motion_notify_event", self.on_dragging)
        self.canvas.mpl_connect("button_release_event", self.end_dragging)
        
        # Interface
        layout = QVBoxLayout()
        layout.addWidget(self.canvas, 1)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)
        self.setMinimumSize(200, 200)
    

    
    # Make sure consistent margin size during resizing
    def resizeEvent(self,event):
        width_px, height_px = self.canvas.width(), self.canvas.height()
        left = 50 / width_px
        bottom = 30 / height_px
        right = 1 - 20 / width_px  
        top = 1 - 30 / height_px   
        self.figure.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

    # Close window
    def closeEvent(self, event):
        self.controller.unregister(self.name)
        event.accept()   
    
    # Dragging interaction support           
    def start_dragging(self,event):
        if event.inaxes is not self.ax or not self.mat:
            return
        if not self.dragging:
            self.dragging = True
        row, col = get_row_col(event)
        self.last_loc = (row, col)

    # Select all cells dragged through
    def on_dragging(self,event):
        if not self.dragging:
            return
        if event.inaxes is not self.ax or not self.mat:
            self.dragging = False
            self.last_loc = None
            return
        r0, c0 = get_row_col(event)
        r1, c1 = self.last_loc
        if (r0, c0) != (r1, c1):
            # Interpolate all intermediate positions to avoid missing cells
            steps = max(abs(r0 - r1), abs(c0 - c1), 1)
            for i in range(1, steps + 1):
                ri = round(r1 + (r0 - r1) * i / steps)
                ci = round(c1 + (c0 - c1) * i / steps)
                self.send_click_loc(ri, ci)

        self.last_loc = (r0,c0)
            
    def end_dragging(self, event):
            self.dragging = False
            self.last_loc = None
            return

    # Hovering interaction support
    def on_hover(self, event):
        # When moving mouse outside view, remove the hover items
        if event.inaxes is not self.ax or self.mat is None:
            self.controller.clear_hover()
            return
        
        row, col = get_row_col(event)
        self.send_hover_loc(row, col)

    def send_hover_loc(self, row, col):
        if self.mat.check_row_col(row, col):
            self.controller.handle_hover(self.name, row, col)
    
    # Clicking interaction support
    def on_click(self, event):
        if event.inaxes is not self.ax or self.mat is None:
            return
        row, col = get_row_col(event)
        self.send_click_loc(row, col)
        
    def send_click_loc(self, row, col):
        if self.mat.check_row_col(row, col):
            self.controller.handle_click(self.name, row, col)  
        
    # Received updated data from controller
    def set_matrix(self, matrix):
        self.mat = matrix
        
    # Display persistent data
    def draw_matrix(self):
        self._draw_mat()    
        self._draw_selection()  
          
    # Adjust display range of the image, used for zooming in and out 
    def adjust_im_range(self, h_min=None, h_max=None, v_min=None, v_max=None):
        # Get current range and use as default if not specified
        h_min_, h_max_ = self.ax.get_xlim()
        v_max_, v_min_ = self.ax.get_ylim()

        h_min = h_min_ if h_min is None else h_min
        h_max = h_max_ if h_max is None else h_max
        v_max = v_max_ if v_max is None else v_max
        v_min = v_min_ if v_min is None else v_min

        self.ax.set_xlim(h_min, h_max)
        self.ax.set_ylim(v_max, v_min)
        self.canvas.draw_idle()
          
    def _draw_mat(self):
        self._clear_im()
        if self.mat is None: return
        im_data = bool_to_image(self.mat._ui_get_array())
        self.mat_im = self.ax.imshow(im_data, aspect='auto', interpolation='none',extent=[0, im_data.shape[1], im_data.shape[0], 0])
        self.canvas.draw_idle()
        

    def _draw_selection(self):   
        self._clear_selection()
        if self.mat is None: return
        im_data = bool_to_select_mask(self.mat._ui_get_selected_array())
        self.selected_item = self.ax.imshow(im_data, aspect='auto', interpolation='none',extent=[0, im_data.shape[1], im_data.shape[0], 0])
        self.canvas.draw_idle()
    
    
    # Remove image data
    def _clear_im(self):
        if self.mat_im:
            self.mat_im.remove()
            self.mat_im = None
            self.canvas.draw_idle()
            
    # Remove selection
    def _clear_selection(self):
        if self.selected_item:
            self.selected_item.remove()
            self.selected_item = None
            self.canvas.draw_idle()
            
    # Remove temporary hovering element
    def _clear_hover(self):
        if self.hovering_item:
            for item in self.hovering_item:
                item.remove()
            self.hovering_item = []
            self.canvas.draw_idle()



 # Data matrix (A, F)   
class DataMatrixView(MatrixView):
   
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def draw_matrix(self):
        if self.controller.display_mode == "coverage":
            self._draw_coverage()
        elif self.controller.display_mode == "reconstruction":
            self._draw_reconstruction()

    # Show presistent data
    def _draw_coverage(self):
        self._clear_im()
        if self.mat is None: return
        im_data = confusion_to_image(self.mat._ui_get_array(), self.mat._ui_get_reconstruction())
        self.mat_im = self.ax.imshow(im_data, aspect='auto', interpolation='none',extent=[0, im_data.shape[1], im_data.shape[0], 0])
        self.canvas.draw_idle()
        
    def _draw_reconstruction(self):
        self._clear_im()
        if self.mat is None: return
        im_data = bool_to_reconstruction(self.mat._ui_get_reconstruction())    
        self.mat_im = self.ax.imshow(im_data, aspect='auto', interpolation='none',extent=[0, im_data.shape[1], im_data.shape[0], 0])
        self.canvas.draw_idle()        


        
    # Show overlayed preview
    def draw_hovering_coverage(self, recon_mat):
        self._clear_hover()
        im_data = confusion_to_hover_mask(self.mat._ui_get_array(), recon_mat._ui_get_array())
        mask = self.ax.imshow(im_data, aspect='auto', interpolation='none',extent=[0, im_data.shape[1], im_data.shape[0], 0])
        self.hovering_item.append(mask)
        self.canvas.draw_idle()


    def draw_hovering_reconstruction(self, recon_mat):
        self._clear_hover()
        im_data = bool_to_hover_reconstruction(recon_mat._ui_get_array())
        mask = self.ax.imshow(im_data, aspect='auto', interpolation='none',extent=[0, im_data.shape[1], im_data.shape[0], 0])
        self.hovering_item.append(mask)
        self.canvas.draw_idle()
    


# Basis matrix (B)
class BasisMatrixView(MatrixView):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    # Show overlayed preview
    def draw_hovering_basis(self, basis_idx):
        self._clear_hover()
        rect = draw_rectange(self.mat.shape,col=basis_idx)
        self.hovering_item.append(rect)
        self.ax.add_patch(rect)
        self.canvas.draw_idle()
    
    # Click selection
    def toggle_basis(self, basis_idx):
        self.mat._ui_toggle_row_col(col=basis_idx)
        self._draw_selection()
        # Return all selected basis index
        idx = np.argwhere(self.mat._ui_get_selection().any(axis=0)).flatten()
        return idx
    
    # When dragging, only send column selection
    def on_dragging(self,event):
        if not self.dragging:
            return
        if event.inaxes is not self.ax or not self.mat:
            self.dragging = False
            self.last_loc = None
            return
        r0, c0 = get_row_col(event)
        _, c1 = self.last_loc
        if c0 != c1:
            # Interpolate all intermediate columns to avoid missing any
            steps = abs(c0 - c1)
            for i in range(1, steps + 1):
                ci = round(c1 + (c0 - c1) * i / steps)
                self.send_click_loc(r0, ci)

        self.last_loc = (r0, c0)
        


# Occurrence matrix (C, D)
class OccMatrixView(MatrixView):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
    # Show overlayed preview
    def draw_hovering_basis_occurrence(self, basis_idx):
        self._clear_hover()
        rect = draw_rectange(self.mat.shape,row=basis_idx)
        self.hovering_item.append(rect)
        self.ax.add_patch(rect)
        self.canvas.draw_idle()
        
    # Click selection    
    def toggle_basis_occurrence(self, basis_idx):
        self.mat._ui_toggle_row_col(row = basis_idx)
        self._draw_selection()


    
    # When dragging, only send row selection
    def on_dragging(self,event):
        if not self.dragging:
            return
        if event.inaxes is not self.ax or not self.mat:
            self.dragging = False
            self.last_loc = None
            return
        r0, c0 = get_row_col(event)
        r1, _ = self.last_loc
        if r0 != r1:
            # Interpolate all intermediate rows to avoid missing any
            steps = abs(r0 - r1)
            for i in range(1, steps + 1):
                ri = round(r1 + (r0 - r1) * i / steps)
                self.send_click_loc(ri, c0)

        self.last_loc = (r0, c0)