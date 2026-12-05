import sys
import os
import cv2
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QLabel, QLineEdit,
    QFileDialog, QTextEdit, QComboBox, QDoubleSpinBox
)
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt


# ------------------ 解决 OpenCV 中文路径问题 ------------------
def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """支持中文路径的 imread"""
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, img):
    """支持中文路径的 imwrite"""
    ext = os.path.splitext(path)[1]
    success, buf = cv2.imencode(ext, img)
    if success:
        buf.tofile(path)
    return success
# -------------------------------------------------------------


class PCBImageProcessor:
    def __init__(self, scheme="Blue", use_lab=True, pcb_width_mm=80, pcb_height_mm=60, dpi=254):
        # 默认颜色表 BGR对应十六进制
        self.baseColors = {
            "DGreen": "#193522",   # 深绿
            "Green": "#F9E195",    # 浅绿
            "Black": "#061008",    # 黑（裸铜）
            "White": "#E6EAEB",    # 白（丝印）
        }

        # 可选的替换组
        self.colorSchemes = {
            "Blue": {
                "DBlue": "#161F7D",
                "Blue": "#5DA7E3",
            },
            "Red": {
                "DRed": "#7D1616",
                "Red": "#E35D5D",
            },
            "Purple": {
                "DPurple": "#3E166C",
                "Purple": "#B85DE3",
            },
            "Yellow": {
                "DYellow": "#7D6F16",
                "Yellow": "#E3D65D",
            }
        }
        self.use_lab = use_lab
        self.pcb_width_mm = pcb_width_mm
        self.pcb_height_mm = pcb_height_mm
        self.dpi = dpi  # 1英寸=25.4mm，254dpi = 10像素/mm
        self.set_scheme(scheme)

    def set_scheme(self, scheme):
        """设置当前配色方案"""
        if scheme not in self.colorSchemes:
            scheme = "Blue"
        self.hexColors = {**self.baseColors, **self.colorSchemes[scheme]}
        self.colors = {name: self.hex_to_BGR(value) for name, value in self.hexColors.items()}
        # 预准备LAB颜色表（用于LAB量化）
        self.lab_color_list = []
        for bgr in self.colors.values():
            bgr_img = np.uint8([[bgr]])
            lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)[0,0]
            self.lab_color_list.append(lab)
        self.lab_color_list = np.array(self.lab_color_list)

    def hex_to_BGR(self, hex_color):
        hex_color = hex_color.lstrip('#')
        return np.array([int(hex_color[i:i + 2], 16) for i in (4, 2, 0)], dtype=np.uint8)

    def _remove_small_noise(self, bin_img, min_area=15):
        """去除面积小于min_area的孤立噪点，二值图，白色为前景"""
        num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
        out = np.zeros_like(bin_img)
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                out[labels == i] = 255
        return out

    def simplify_colors(self, input_path, output_dir="./1.颜色简化结果/"):
        image = imread_unicode(input_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图片: {input_path}")

        # 按PCB毫米尺寸缩放图片，固定像素/mm
        target_w = int(self.pcb_width_mm / 25.4 * self.dpi)
        target_h = int(self.pcb_height_mm / 25.4 * self.dpi)
        image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

        reshaped = image.reshape((-1, 3))
        color_values = np.array(list(self.colors.values()), dtype=np.uint8)

        if self.use_lab:
            # LAB色彩空间量化，更符合人眼
            img_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            reshaped_lab = img_lab.reshape(-1,3)
            distances = np.linalg.norm(reshaped_lab[:, None] - self.lab_color_list[None, :], axis=2)
        else:
            # 原始BGR欧氏距离
            distances = np.linalg.norm(reshaped[:, None] - color_values[None, :], axis=2)

        nearest_color_idx = np.argmin(distances, axis=1)
        simplified = color_values[nearest_color_idx].reshape(image.shape)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        base_name = os.path.splitext(os.path.basename(input_path))[0]
        out_path = os.path.join(output_dir, f"{base_name}_simplified.png")
        imwrite_unicode(out_path, simplified)
        return out_path

    def separate_colors(self, simplified_path, output_dir="./2.颜色分离结果/"):
        image = imread_unicode(simplified_path)
        if image is None:
            raise FileNotFoundError(f"无法读取简化图片: {simplified_path}")

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        mask_dict = {}
        for name, hex_color in self.hexColors.items():
            bgr_color = self.hex_to_BGR(hex_color)
            mask = cv2.inRange(image, bgr_color, bgr_color)
            mask = self._remove_small_noise(mask, min_area=100) # 去噪
            mask_dict[name] = mask
            mask_color = cv2.bitwise_and(image, image, mask=mask)
            imwrite_unicode(os.path.join(output_dir, f"{name}.png"), mask_color)
            # 额外保存二值掩码（黑白图，后面合成图层优先用这个）
            imwrite_unicode(os.path.join(output_dir, f"{name}_mask_bin.png"), mask)
        return output_dir, mask_dict

    def combine_colors(self, separated_dir="./2.颜色分离结果/", output_dir="./3.颜色合并结果/"):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        def load_bin_mask(name):
            p = os.path.join(separated_dir, f"{name}_mask_bin.png")
            img = imread_unicode(p, flags=cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"找不到掩码 {name}")
            return img

        scheme_keys = [k for k in self.hexColors.keys() if k not in self.baseColors]
        deep, light = scheme_keys[:2] if len(scheme_keys)>=2 else (None, None)

        # 顶层阻焊层：深色 + 浅色区域（有阻焊油墨）
        if deep and light:
            top_solder = cv2.bitwise_or(load_bin_mask(deep), load_bin_mask(light))
            # ⚠️ 立创EDA阻焊规则：白色=油墨，黑色=开窗；导出原图，导入EDA时勾选反转
            imwrite_unicode(os.path.join(output_dir, "顶层阻焊层.png"), top_solder)

            # 顶层铜皮层：浅色 + Black裸铜区域（保留铜，其余区域铜要去掉）
            top_copper = cv2.bitwise_or(load_bin_mask(light), load_bin_mask("Black"))
            imwrite_unicode(os.path.join(output_dir, "顶层铜皮层.png"), top_copper)

        # 顶层丝印层：白色区域
        top_silk = load_bin_mask("White")
        imwrite_unicode(os.path.join(output_dir, "顶层丝印层.png"), top_silk)

        # 底层铜皮层：DGreen
        bot_copper = load_bin_mask("DGreen")
        imwrite_unicode(os.path.join(output_dir, "底层铜皮层.png"), bot_copper)

        # 底层阻焊层：Green
        bot_solder = load_bin_mask("Green")
        imwrite_unicode(os.path.join(output_dir, "底层阻焊层.png"), bot_solder)

        return output_dir


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.processor = PCBImageProcessor()
        self.last_simplified_path = None # 保存简化后的图片路径，修复硬编码
        self.setWindowTitle("PCB图片处理软件")

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # 输入框 + 浏览按钮
        input_layout = QHBoxLayout()
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("输入图片路径或点击浏览...")
        browse_btn = QPushButton("浏览")
        browse_btn.clicked.connect(self.browse_file)
        input_layout.addWidget(self.input_edit)
        input_layout.addWidget(browse_btn)
        layout.addLayout(input_layout)

        # PCB尺寸设置
        size_layout = QHBoxLayout()
        size_layout.addWidget(QLabel("PCB宽度(mm):"))
        self.spin_w = QDoubleSpinBox()
        self.spin_w.setValue(80)
        self.spin_w.setRange(10,200)
        size_layout.addWidget(self.spin_w)
        size_layout.addWidget(QLabel("PCB高度(mm):"))
        self.spin_h = QDoubleSpinBox()
        self.spin_h.setValue(60)
        self.spin_h.setRange(10,200)
        size_layout.addWidget(self.spin_h)
        layout.addLayout(size_layout)

        # 颜色方案下拉框
        scheme_layout = QHBoxLayout()
        scheme_label = QLabel("PCB颜色方案:")
        self.scheme_combo = QComboBox()
        self.scheme_combo.addItems(["Blue", "Red", "Purple", "Yellow"])
        self.scheme_combo.currentTextChanged.connect(self.change_scheme)
        scheme_layout.addWidget(scheme_label)
        scheme_layout.addWidget(self.scheme_combo)
        layout.addLayout(scheme_layout)

        # LAB选项
        lab_layout = QHBoxLayout()
        self.lab_combo = QComboBox()
        self.lab_combo.addItems(["LAB(推荐，人眼)", "BGR(原始)"])
        self.lab_combo.currentTextChanged.connect(self.change_lab)
        lab_layout.addWidget(QLabel("色彩量化模式："))
        lab_layout.addWidget(self.lab_combo)
        layout.addLayout(lab_layout)

        # 功能按钮
        btn_layout = QHBoxLayout()
        simplify_btn = QPushButton("1.颜色简化")
        separate_btn = QPushButton("2.颜色分离")
        combine_btn = QPushButton("3.颜色合成")
        simplify_btn.clicked.connect(self.run_simplify)
        separate_btn.clicked.connect(self.run_separate)
        combine_btn.clicked.connect(self.run_combine)
        btn_layout.addWidget(simplify_btn)
        btn_layout.addWidget(separate_btn)
        btn_layout.addWidget(combine_btn)
        layout.addLayout(btn_layout)

        # 预览区
        self.image_label = QLabel("预览区")
        self.image_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.image_label)

        # 状态区
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log)

    def browse_file(self):
        file, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.bmp)")
        if file:
            self.input_edit.setText(file)
            self.show_image(file)
            self.log_message(f"已选择图片：{file}")

    def show_image(self, path):
        image = QImage(path)
        if image.isNull():
            return
        pixmap = QPixmap.fromImage(image).scaled(400, 300, Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)

    def log_message(self, msg):
        self.log.append(msg)

    def change_scheme(self, scheme):
        self.processor.set_scheme(scheme)
        self.log_message(f"切换颜色方案: {scheme}")

    def change_lab(self, txt):
        self.processor.use_lab = (txt == "LAB(推荐，人眼)")
        self.log_message(f"色彩量化模式切换为：{txt}")

    def run_simplify(self):
        path = self.input_edit.text().strip()
        if not path:
            self.log_message("请先选择图片")
            return
        # 更新PCB尺寸
        self.processor.pcb_width_mm = self.spin_w.value()
        self.processor.pcb_height_mm = self.spin_h.value()
        try:
            out = self.processor.simplify_colors(path)
            self.last_simplified_path = out
            self.log_message(f"颜色简化完成: {out}")
            self.show_image(out)
        except Exception as e:
            self.log_message(f"{str(e)}")

    def run_separate(self):
        if self.last_simplified_path is None:
            self.log_message("请先执行【颜色简化】！")
            return
        try:
            out_dir, mask_dict = self.processor.separate_colors(self.last_simplified_path)
            self.log_message(f"颜色分离完成，输出目录：{out_dir}")
        except Exception as e:
            self.log_message(f"{str(e)}")

    def run_combine(self):
        try:
            out_dir = self.processor.combine_colors()
            self.log_message(f"图层合成完成，PCB图层目录：{out_dir}")
            self.log_message("导入立创EDA提示：阻焊图层导入时【勾选反转图片】")
        except Exception as e:
            self.log_message(f"{str(e)}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(850,700)
    win.show()
    sys.exit(app.exec())
