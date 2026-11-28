import matplotlib.patches as patches
import numpy as np
from .colors import *

def draw_rectange(mat_shape, row=None, col=None, cell_boundary=0.1, color=SELECT_RECT):
    total_row, total_col = mat_shape
    
    if row is not None and col is not None:
        rect = patches.Rectangle(
            (col+cell_boundary, row+cell_boundary), 1-2*cell_boundary, 1-2*cell_boundary,
            linewidth=1, edgecolor=color, facecolor='none'
        )
        
    elif row is not None:
        rect = patches.Rectangle(
            (cell_boundary, row+cell_boundary), total_col-2*cell_boundary, 1-2*cell_boundary,
            linewidth=1, edgecolor=color, facecolor='none'
        )
        
    elif col is not None:
        rect = patches.Rectangle(
            (col+cell_boundary, cell_boundary), 1-2*cell_boundary, total_row-2*cell_boundary,
            linewidth=1, edgecolor=color, facecolor='none'
        )   

    return rect

# Convert bool matrix to rgba image (with transparency)
def bool_to_rgba(bool_matrix, true_color=(0, 0, 0), false_color=(1, 1, 1), true_alpha=1.0, false_alpha=1.0):

    if not np.issubdtype(bool_matrix.dtype, np.bool_):
        raise ValueError("Input matrix must be of bool type.")
    
    # Ensure colors are arrays
    true_color = np.asarray(true_color)
    false_color = np.asarray(false_color)
    
    if true_color.shape != (3,) or false_color.shape != (3,):
        raise ValueError("Colors must be RGB tuples of length 3.")
    
    h, w = bool_matrix.shape
    
    # Create RGBA output
    rgba = np.zeros((h, w, 4), dtype=float)
    
    # RGB channels
    rgba[..., :3] = np.where(bool_matrix[..., None], true_color, false_color)
    
    # Alpha channel
    rgba[..., 3] = np.where(bool_matrix, true_alpha, false_alpha)
    
    return rgba

# calculate confusion matrix, show as rgba image
def confusion_to_rgba(mat_ref, mat_est, tp_color=(1, 1, 1), tn_color=(1, 1, 1), fp_color=(1, 1, 1), fn_color=(1, 1, 1), tp_alpha=1.0, tn_alpha=1.0, fp_alpha=1.0, fn_alpha=1.0):

    # Ensure colors are arrays
    tp_color = np.asarray(tp_color)
    tn_color = np.asarray(tn_color)
    fp_color = np.asarray(fp_color)
    fn_color = np.asarray(fn_color)
    
    if mat_ref.shape != mat_est.shape:
        raise ValueError(f"Two input matrix must have identical shape, got {mat_ref.shape} and {mat_est.shape}")
    
    h, w = mat_ref.shape
    
    # Create RGBA output
    rgba = np.zeros((h, w, 4), dtype=float)
    
    # RGB channels
    rgba[..., :3] = np.where((mat_ref*mat_est)[..., None]>0, tp_color, rgba[..., :3])
    rgba[..., :3] = np.where((np.logical_not(mat_ref)*np.logical_not(mat_est))[..., None]>0, tn_color, rgba[..., :3])
    rgba[..., :3] = np.where((np.logical_not(mat_ref)*mat_est)[..., None]>0, fp_color, rgba[..., :3])
    rgba[..., :3] = np.where((mat_ref*np.logical_not(mat_est))[..., None]>0, fn_color, rgba[..., :3])
    
    # Alpha channel
    rgba[..., 3] = np.where((mat_ref*mat_est)>0, tp_alpha, rgba[..., 3])
    rgba[..., 3] = np.where((np.logical_not(mat_ref)*np.logical_not(mat_est))>0, tn_alpha, rgba[..., 3])
    rgba[..., 3] = np.where((np.logical_not(mat_ref)*mat_est)>0, fp_alpha, rgba[..., 3])
    rgba[..., 3] = np.where((mat_ref*np.logical_not(mat_est))>0, fn_alpha, rgba[..., 3])
    return rgba

# Color configurations for each mode
def confusion_to_hover_mask(mat1, mat2):
    return confusion_to_rgba(mat1, mat2, tp_color=TP, tn_color=BIN0, fp_color=FP, fn_color=BIN1, tp_alpha=1.0, tn_alpha=0.0, fp_alpha=1.0, fn_alpha=0.0)

def confusion_to_image(mat1, mat2):
    return confusion_to_rgba(mat1, mat2, tp_color=TP, tn_color=BIN0, fp_color=FP, fn_color=BIN1, tp_alpha=1.0, tn_alpha=1.0, fp_alpha=1.0, fn_alpha=1.0)

def bool_to_image(mat):
    return bool_to_rgba(mat, true_color=BIN1, false_color=BIN0, true_alpha=1.0, false_alpha=1.0)

def bool_to_select_mask(mat):
    return bool_to_rgba(mat, true_color=SELECTED, false_color=(0,0,0), true_alpha=1, false_alpha=0)

def bool_to_hover_mask(mat):
    return bool_to_rgba(mat, true_color=BIN1, false_color=(0,0,0), true_alpha=1, false_alpha=0)


def bool_to_reconstruction(mat):
    return bool_to_rgba(mat, true_color=TP, false_color=BIN0, true_alpha=1, false_alpha=1)

def bool_to_hover_reconstruction(mat):
    return bool_to_rgba(mat, true_color=TP, false_color=(0,0,0), true_alpha=1, false_alpha=0)