import numpy as np

class Matrix:
    # 2D Numpy array with data and selection for visualization
    # If required, return sorted data for display and row or column selection, but always keep original data for calculation
    def __init__(self, array, *args, **kwargs):
        # data
        self._array = np.asarray(array, *args, **kwargs)
        
        # data selection
        self._array_select = np.zeros_like(array,dtype=bool)
        
        # sorting index for displaying the matrix
        self._row_sort_idxes = np.arange(self._array.shape[0])
        
        # a record of original raw and column indices for selection
        self._row_idxes = np.arange(self._array.shape[0])
        self._col_idxes = np.arange(self._array.shape[1])

    # Assessing original data for calculation
    def __array__(self, dtype=None):
        return np.asarray(self._array, dtype=dtype)

    def __getattr__(self, name):
        return getattr(self._array, name)
    
    def __getitem__(self, key):
        return self._array[key]

    def __setitem__(self, key, value):
        self._array[key] = value

    def __repr__(self):
        return f"MatrixData({repr(self._array)}, retained rows: {self._row_idxes}, retained cols: {self._col_idxes})"
    
    def __matmul__(self, other): 
        # Always on unsorted data for calculation
        return self._array @ other._array
    
    def check_row_col(self, row = None, col = None):
        # Check if the provided row and column indices are within the bounds of the matrix dimensions
        if row is not None and row not in np.arange(self._array.shape[0]):
            return False
        
        if col is not None and col not in np.arange(self._array.shape[1]):
            return False
        
        return True
    
    # Basic field manipulations
    
    # Get index with respect to the initial data
    def get_retained_idxes(self):
        return self._row_idxes, self._col_idxes
    
    def get_selected_array(self):
        return self._array * self._array_select
    
    def get_row_sort_idxes(self):
        return self._row_sort_idxes

    def set_row_sort_idxes(self, idxes):
        if len(idxes) != self._array.shape[0]:
            raise ValueError("Index array length does not match matrix row count")
        self._row_sort_idxes = np.array(idxes)
   
    def reset_selection(self):
        self._array_select = np.zeros_like(self._array,dtype=bool)
    
    def toggle_all(self, select=True):
        if select:
            self._array_select = np.ones_like(self._array_select)
        else:
            self.reset_selection()
        
    def reset_row_sort_idxes(self):
        self._row_sort_idxes = np.arange(self._array.shape[0])
     
    # For UI-based display and interaction, apply the presence of sort index        
    def _ui_toggle_row_col(self, row=None, col=None):        
        if not self.check_row_col(row,col):
            raise ValueError(f'Matrix shape {self._array.shape}, trying to mark ({row}, {col})')
        

        if row is not None:
            row = self._row_sort_idxes[row]
        
        # Add or remove a row, column, or cell selection
        if row is not None and col is not None:
            self._array_select[row, col] = np.logical_not(self._array_select[row, col])

        elif row is not None and col is None:
            self._array_select[row, :] = np.logical_not(self._array_select[row, :])
 
        elif col is not None and row is None:
            self._array_select[:, col] = np.logical_not(self._array_select[:, col])


            
    def _ui_crop(self, h_min, h_max, v_min, v_max):
        # Crop the matrix to the specified range
        # Get current row index
        row_idx = np.arange(v_min, v_max)

        # Get the real row index of _array
        real_row_idxes = np.sort(self._row_sort_idxes[row_idx])
        
        # Crop the original array
        self._array = self._array[real_row_idxes, h_min:h_max]
        self._array_select = self._array_select[real_row_idxes, h_min:h_max]

        # The new sort index is the ranking of each index in the previous sequence
        self._row_sort_idxes = np.argsort(np.argsort(self._row_sort_idxes[row_idx]))
        
        # Record what has been preserved from the initial matrix
        self._row_idxes = self._row_idxes[real_row_idxes]
        self._col_idxes = self._col_idxes[h_min:h_max]
        
        
    
                
    
    # Return display matrix
    def _ui_get_array(self):
        result = self._array
        return result[self._row_sort_idxes, :]
        
    # Return bool type element selection
    def _ui_get_selection(self):
        result = self._array_select
        return result[self._row_sort_idxes, :]
    
    # Return selected element (original array with non-selected part zeroed)
    def _ui_get_selected_array(self, sorted=False):
        return self._ui_get_array() * self._ui_get_selection()






# Data matrix (A and F) that can store reconstruction
class ReconstructMatrix(Matrix):
    def __init__(self, array, *args, **kwargs):
        super().__init__(array, *args, **kwargs)
        self._array_reconstruct = np.zeros_like(self._array)

    def set_reconstruction(self, mat):
        self._array_reconstruct = mat
        
    def reset_reconstruction(self):
        self._array_reconstruct = np.zeros_like(self._array)
        
    def get_reconstruction(self):
        return self._array_reconstruct
        
    def _ui_get_reconstruction(self): 
        result = self._array_reconstruct   
        return result[self._row_sort_idxes, :]
    
    def _ui_crop(self, h_min, h_max, v_min, v_max):
        # Get current row index
        row_idx = np.arange(v_min, v_max)
        # Get the real row index of _array
        real_row_idxes = np.sort(self._row_sort_idxes[row_idx])
        self._array_reconstruct = self._array_reconstruct[real_row_idxes, h_min:h_max]
        # Handle the remaining
        super()._ui_crop(h_min, h_max, v_min, v_max)
