import os
import cv2
import numpy as np
from PyQt6 import QtWidgets, QtCore


# ================================================================
#  MASK WATERMARK DETECTION
# ================================================================
def detect_small_bottom_right_mask(frame, area_ratio=0.07):
    
    h, w = frame.shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)

    wh = int(w * area_ratio)
    hh = int(h * area_ratio)

    x1 = w - wh
    y1 = h - hh

    mask[y1:h, x1:w] = 255

    
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

    return mask


# ================================================================
#  THREAD Process VIDEO
# ================================================================
class VideoProcessor(QtCore.QThread):
    progress_update = QtCore.pyqtSignal(int, str)
    finished_signal = QtCore.pyqtSignal(str)

    def __init__(self, filepath):
        super().__init__()
        self.filepath = filepath

    def run(self):
        input_path = self.filepath
        folder = os.path.dirname(input_path)
        filename = os.path.basename(input_path)

        name, ext = os.path.splitext(filename)
        output_path = os.path.join(folder, f"{name}_no_wm.mp4")

        self.progress_update.emit(5, "Membuka video...")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            self.finished_signal.emit("Gagal membuka video!")
            return

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    
        ret, first_frame = cap.read()
        if not ret:
            self.finished_signal.emit("Gagal membaca frame pertama!")
            return

        mask = detect_small_bottom_right_mask(first_frame)

    
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cleaned = cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)
            out.write(cleaned)

            frame_idx += 1
            progress = int((frame_idx / total_frames) * 100)
            self.progress_update.emit(progress, f"Memproses frame {frame_idx}/{total_frames}")

        cap.release()
        out.release()

        self.finished_signal.emit(f"Selesai! Hasil disimpan di:\n{output_path}")


# ================================================================
# GUI PyQt6
# ================================================================
class MainWindow(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Watermark Remover (Bottom-Right, Small)")
        self.setMinimumWidth(500)

        layout = QtWidgets.QVBoxLayout(self)

        self.btn = QtWidgets.QPushButton("Pilih File Video")
        self.btn.clicked.connect(self.pick_file)
        layout.addWidget(self.btn)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.status = QtWidgets.QLabel("Belum ada proses.")
        layout.addWidget(self.status)

        self.worker = None

    def pick_file(self):
        file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Pilih Video",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v);;All Files (*)"
        )

        if file:
            self.status.setText("Memulai...")
            self.progress.setValue(0)

            self.worker = VideoProcessor(file)
            self.worker.progress_update.connect(self.update_progress)
            self.worker.finished_signal.connect(self.finish)
            self.worker.start()

    def update_progress(self, percent, text):
        self.progress.setValue(percent)
        self.status.setText(text)

    def finish(self, msg):
        self.progress.setValue(100)
        self.status.setText(msg)


# ================================================================
#  MAIN
# ================================================================
if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    win = MainWindow()
    win.show()
    app.exec()
