def get_row_col(event):
    col = int(round(event.xdata))
    row = int(round(event.ydata))
    return row, col