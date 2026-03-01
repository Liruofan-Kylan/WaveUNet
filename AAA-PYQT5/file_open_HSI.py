import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QVBoxLayout, QWidget, QMessageBox
from PyQt5 import QtCore, QtGui, QtWidgets
import numpy as np
import matplotlib.pyplot as plt
from PyQt5.QtCore import pyqtSignal

class MyMainWindow(QtWidgets.QMainWindow):
    # 定义信号，用于向主窗口传递 HDR 数据
    hdr_data_signal = pyqtSignal(dict)
    # 定义一个信号来传递 HDR 和 RAW 数据
    data_signal = pyqtSignal(dict, np.ndarray)  # 发送 HDR 数据和 RAW 数据

    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.raw_file_path = ""
        self.hdr_file_path = ""
        self.hdr_data = None
        self.raw_data = None

        # 选raw文件
        self.ui.pushButton.clicked.connect(self.select_raw_file)
        # 选hdr文件
        self.ui.pushButton_2.clicked.connect(self.select_hdr_file)
        # 上传两个文件
        self.ui.pushButton_3.clicked.connect(self.upload_files)
        # 生成RGB图像
        self.ui.pushButton_4.clicked.connect(self.generate_rgb_image)

        self.raw_file_path = ""
        self.hdr_file_path = ""
        self.selected_bands = []

        self.hdr_data = None
        self.raw_data = None

    # 选择raw文件
    def select_raw_file(self):
        # 打开文件选择对话框，选择.raw文件
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.ExistingFiles)
        file_dialog.setNameFilter("RAW Files (*.raw)")
        file_dialog.setViewMode(QFileDialog.List)

        if file_dialog.exec_():
            file_paths = file_dialog.selectedFiles()
            if file_paths:
                self.raw_file_path = file_paths[0]
                self.ui.lineEdit.setText(self.raw_file_path)

    # 选择hdr文件
    def select_hdr_file(self):
        # 打开文件选择对话框，选择.hdr文件
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.ExistingFiles)
        file_dialog.setNameFilter("HDR Files (*.hdr)")
        file_dialog.setViewMode(QFileDialog.List)

        if file_dialog.exec_():
            file_paths = file_dialog.selectedFiles()
            if file_paths:
                self.hdr_file_path = file_paths[0]
                self.ui.lineEdit_2.setText(self.hdr_file_path)

    # 上传两个文件
    def upload_files(self):
        # 读取HDR文件，获取波段数并显示在lineEdit_3中
        if self.hdr_file_path:
            hdr_data = self.read_hdr_file(self.hdr_file_path)
            if hdr_data:
                self.hdr_data = hdr_data
                band_count = hdr_data.get("bands", 0)
                self.ui.lineEdit_3.setText(str(band_count))
                self.create_band_tree(band_count)  # 创建波段树
                # 在此发送信号传递 HDR 数据给主窗口
                self.hdr_data_signal.emit(self.hdr_data)
                # 输出读取的HDR文件数据到控制台
                if self.raw_file_path:
                    raw_data = self.read_raw_file(self.raw_file_path, hdr_data['width'], hdr_data['height'], band_count)
                    if raw_data is not None:
                        # 发射信号传递 HDR 和 RAW 数据
                        self.data_signal.emit(self.hdr_data, raw_data)
                        # print(f"读取的HDR数据: {self.hdr_data}")
                        # print(f"读取的RAW数据形状: {raw_data.shape}")
                    else:
                        QtWidgets.QMessageBox.warning(self, "Error", "无法读取RAW数据")
                else:
                    QtWidgets.QMessageBox.warning(self, "Error", "RAW文件路径为空")
            else:
                QtWidgets.QMessageBox.warning(self, "Error", "无法读取HDR文件")
        else:
            QtWidgets.QMessageBox.warning(self, "Error", "请先选择HDR文件")

    # 读取 hdr 文件
    def read_hdr_file(self, hdr_file_path):
        try:
            hdr_data = {}
            with open(hdr_file_path, 'r') as f:
                for line in f:
                    if line.startswith("samples"):
                        hdr_data['width'] = int(line.split('=')[1].strip())
                    elif line.startswith("lines"):
                        hdr_data['height'] = int(line.split('=')[1].strip())
                    elif line.startswith("bands"):
                        hdr_data['bands'] = int(line.split('=')[1].strip())
            return hdr_data
        except Exception as e:
            print(f"读取HDR文件时出错: {e}")
            return None

    # 读取RAW数据
    def read_raw_file(self, raw_file_path, width, height, band_count):
        try:
            # 读取 RAW 数据，假设数据类型为 np.float32
            raw_data = np.fromfile(raw_file_path, dtype=np.float32)

            # 检查数据大小是否与期望的形状匹配
            expected_size = width * height * band_count
            if raw_data.size != expected_size:
                raise ValueError(f"RAW 文件大小不匹配，实际大小: {raw_data.size}, 预期大小: {expected_size}")

            # 将数据重塑为三维数组(高，宽，波段数)
            raw_data = raw_data.reshape((height, width, band_count))
            return raw_data
        except Exception as e:
            print(f"读取 RAW 文件时出错: {e}")
            return None

    # 生成波段树
    def create_band_tree(self, band_count):
        # 创建树模型
        model = QtGui.QStandardItemModel()
        root_node = QtGui.QStandardItem(self.hdr_file_path.split('/')[-1])  # 根节点为文件名
        model.appendRow(root_node)

        # 创建每个波段的子节点
        for i in range(band_count):
            band_item = QtGui.QStandardItem(f"波段 {i + 1}")
            band_item.setCheckable(True)  # 使波段项可选
            root_node.appendRow(band_item)

        # 设置树视图的模型
        self.ui.treeView.setModel(model)
        self.ui.treeView.expandAll()  # 展开所有节点

        # 连接波段选择事件
        self.ui.treeView.clicked.connect(self.handle_band_selection)

        # 保存当前的波段数目
        self.band_count = band_count
        self.selected_bands = []  # 存储已选择的红绿蓝通道

    # 选择波段
    def handle_band_selection(self, index):
        item = self.ui.treeView.model().itemFromIndex(index)  # 获取点击的项
        if item is None or not item.isCheckable():
            return

        band_name = item.text()

        # 如果当前波段是选中的状态
        if item.checkState() == QtCore.Qt.Checked:
            if len(self.selected_bands) < 3:
                # 将该波段加入已选择列表
                self.selected_bands.append(band_name)
                self.update_band_colors()  # 更新波段颜色
            else:
                item.setCheckState(QtCore.Qt.Unchecked)  # 选择的波段已满，取消选中
                QtWidgets.QMessageBox.warning(self, "提示", "最多只能选择三个波段作为RGB通道")
        else:
            # 取消选择时移除通道
            if band_name in self.selected_bands:
                self.selected_bands.remove(band_name)
                self.update_band_colors()  # 更新波段颜色

    # 更新颜色
    def update_band_colors(self):
        # 清除所有已选择的波段颜色
        model = self.ui.treeView.model()
        root_node = model.item(0)  # 获取根节点
        for row in range(root_node.rowCount()):
            band_item = root_node.child(row)
            band_item.setBackground(QtGui.QColor(255, 255, 255))  # 恢复为白色背景

        # 分配新的颜色给选中的波段
        for i, band_name in enumerate(self.selected_bands):
            model = self.ui.treeView.model()
            root_node = model.item(0)
            for row in range(root_node.rowCount()):
                band_item = root_node.child(row)
                if band_item.text() == band_name:
                    if i == 0:
                        band_item.setBackground(QtGui.QColor(255, 0, 0))  # 红色通道
                    elif i == 1:
                        band_item.setBackground(QtGui.QColor(0, 255, 0))  # 绿色通道
                    elif i == 2:
                        band_item.setBackground(QtGui.QColor(0, 0, 255))  # 蓝色通道
                    break

    # 生成RGB图像
    def generate_rgb_image(self):
        if len(self.selected_bands) != 3:
            QtWidgets.QMessageBox.warning(self, "Error", "请选中三个波段用于生成RGB图像")
            return

        if self.hdr_data and self.raw_file_path:
            width = self.hdr_data['width']
            height = self.hdr_data['height']
            band_count = self.hdr_data['bands']

            # 输出读取的HDR文件相关信息
            # print(f"读取的HDR文件信息: 宽度={width}, 高度={height}, 波段数={band_count}")

            # 读取RAW数据
            self.raw_data = self.read_raw_file(self.raw_file_path, width, height, band_count)

            if self.raw_data is None:
                QtWidgets.QMessageBox.warning(self, "Error", "无法读取RAW数据")
                return

            # 根据选中的波段生成RGB图像
            band_indices = [int(band.split()[-1]) - 1 for band in self.selected_bands]  # 获取波段的索引
            # print(f"计算得到的波段索引: {band_indices}")  # 输出波段的索引

            rgb_data = np.zeros((height, width, 3), dtype=np.uint8)
            # 选择波段：假设波段 10 对应蓝色，20 对应绿色，30 对应红色
            red_band = self.raw_data[:, :, band_indices[0]]
            green_band = self.raw_data[:, :, band_indices[1]]
            blue_band = self.raw_data[:, :, band_indices[2]]
            # 将数据归一化到 [0, 255] 范围
            rgb_data[:, :, 0] = np.clip((red_band - red_band.min()) / (red_band.max() - red_band.min()) * 255, 0,
                                        255).astype(np.uint8)
            rgb_data[:, :, 1] = np.clip((green_band - green_band.min()) / (green_band.max() - green_band.min()) * 255,
                                        0,
                                        255).astype(np.uint8)
            rgb_data[:, :, 2] = np.clip((blue_band - blue_band.min()) / (blue_band.max() - blue_band.min()) * 255, 0,
                                        255).astype(np.uint8)
            # rgb_image = rgb_data
            # self.show_image(rgb_image)
            return rgb_data  # 返回生成的RGB图像
            # 显示图像

        else:
            QtWidgets.QMessageBox.warning(self, "Error", "请确保已上传RAW文件和HDR文件")

    # 显示RGB图像
    def show_image(self, rgb_image):
        plt.imshow(rgb_image)
        plt.axis('off')
        plt.show()

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(420, 577)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.verticalLayout = QtWidgets.QVBoxLayout(self.centralwidget)
        self.verticalLayout.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout.setSpacing(0)
        self.verticalLayout.setObjectName("verticalLayout")

        self.frame = QtWidgets.QFrame(self.centralwidget)
        self.frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame.setObjectName("frame")
        self.formLayout = QtWidgets.QFormLayout(self.frame)
        self.formLayout.setObjectName("formLayout")

        # HDR地址框
        self.lineEdit_2 = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_2.setMinimumSize(QtCore.QSize(300, 0))
        self.lineEdit_2.setObjectName("lineEdit_2")
        self.formLayout.setWidget(4, QtWidgets.QFormLayout.LabelRole, self.lineEdit_2)

        self.pushButton_2 = QtWidgets.QPushButton(self.frame)
        self.pushButton_2.setMinimumSize(QtCore.QSize(80, 0))
        self.pushButton_2.setObjectName("pushButton_2")
        self.formLayout.setWidget(4, QtWidgets.QFormLayout.FieldRole, self.pushButton_2)

        self.pushButton_3 = QtWidgets.QPushButton(self.frame)
        self.pushButton_3.setMinimumSize(QtCore.QSize(80, 0))
        self.pushButton_3.setObjectName("pushButton_3")
        self.formLayout.setWidget(6, QtWidgets.QFormLayout.FieldRole, self.pushButton_3)

        # RAW地址框
        self.lineEdit = QtWidgets.QLineEdit(self.frame)
        self.lineEdit.setMinimumSize(QtCore.QSize(300, 0))
        self.lineEdit.setMaximumSize(QtCore.QSize(16777215, 16777215))
        self.lineEdit.setObjectName("lineEdit")
        self.formLayout.setWidget(3, QtWidgets.QFormLayout.LabelRole, self.lineEdit)

        self.pushButton = QtWidgets.QPushButton(self.frame)
        self.pushButton.setMinimumSize(QtCore.QSize(80, 0))
        self.pushButton.setMaximumSize(QtCore.QSize(16777215, 16777215))
        self.pushButton.setObjectName("pushButton")
        self.formLayout.setWidget(3, QtWidgets.QFormLayout.FieldRole, self.pushButton)
        # 波段树
        self.treeView = QtWidgets.QTreeView(self.frame)
        self.treeView.setMinimumSize(QtCore.QSize(0, 270))
        self.treeView.setObjectName("treeView")
        self.formLayout.setWidget(16, QtWidgets.QFormLayout.SpanningRole, self.treeView)

        self.label_2 = QtWidgets.QLabel(self.frame)
        self.label_2.setObjectName("label_2")
        self.formLayout.setWidget(15, QtWidgets.QFormLayout.LabelRole, self.label_2)

        self.label = QtWidgets.QLabel(self.frame)
        self.label.setObjectName("label")
        self.formLayout.setWidget(10, QtWidgets.QFormLayout.LabelRole, self.label)

        self.lineEdit_3 = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_3.setMinimumSize(QtCore.QSize(250, 0))
        self.lineEdit_3.setObjectName("lineEdit_3")
        self.formLayout.setWidget(11, QtWidgets.QFormLayout.SpanningRole, self.lineEdit_3)

        self.pushButton_4 = QtWidgets.QPushButton(self.frame)
        self.pushButton_4.setObjectName("pushButton_4")
        self.formLayout.setWidget(22, QtWidgets.QFormLayout.FieldRole, self.pushButton_4)

        self.verticalLayout.addWidget(self.frame)
        MainWindow.setCentralWidget(self.centralwidget)
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "上传-HSI"))
        self.pushButton_2.setText(_translate("MainWindow", "选择.hdr文件"))
        self.pushButton_3.setText(_translate("MainWindow", "上传"))
        self.pushButton.setText(_translate("MainWindow", "选择.raw文件"))
        self.label_2.setText(_translate("MainWindow", "选择三个波段生成伪彩色图像："))
        self.label.setText(_translate("MainWindow", "波段数："))
        self.pushButton_4.setText(_translate("MainWindow", "生成图像"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环

if __name__ == "__main__":
    main()
