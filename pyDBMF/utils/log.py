from PyQt5.QtWidgets import QPlainTextEdit
import numpy as np
def tr_ticks(y, _pos):
    y_int = int(round(y))
    if len(str(abs(y_int))) <= 4:
        return f"{y_int}"
    return f"{y_int:.0e}".replace("e+", "e")

def tr_select(selection, max_len=10):
    end = ""
    if len(selection) >= max_len:
        end = f"...{selection[-1]}"
        selection=selection[:max_len]
    
    return ",".join(map(str, selection)) + end

def explain_basis(B, C, D):
    string = ""
    if B is not None:
        for i in range(B.shape[1]):
            b = B[:, i]
            string += f">Pattern {i+1}: {np.where(b)[0]}\n"
    return string

class LogWidget(QPlainTextEdit):
    def __init__(self, max_lines=500):
        super().__init__()
        self.setReadOnly(True)
        self.max_lines = max_lines

    def append_log(self, text):
        self.appendPlainText(text)

        # Auto-scroll to bottom
        self.verticalScrollBar().setValue(
            self.verticalScrollBar().maximum()
        )

        # Trim old lines (rolling behavior)
        doc = self.document()
        if doc.blockCount() > self.max_lines:
            cursor = self.textCursor()
            cursor.movePosition(cursor.Start)
            cursor.select(cursor.BlockUnderCursor)
            cursor.removeSelectedText()
            cursor.deleteChar()
            
            
    def clear_log(self):
        self.clear()