import numpy as np
import spectral
import sys
import os
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

class MyMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 连接按钮事件
        self.ui.pushButton_npy.clicked.connect(self.upload_npy)
        self.ui.pushButton_hdr.clicked.connect(self.select_hdr_folder)
        self.ui.pushButton_raw.clicked.connect(self.select_raw_folder)
        self.ui.pushButton_zhuanhuan.clicked.connect(self.convert_npy_to_hdr_raw)

        # 存储用户选择的路径
        self.npy_file_path = ""
        self.hdr_folder_path = ""
        self.raw_folder_path = ""

    def upload_npy(self):
        """选择 .npy 文件"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择 .npy 文件", "", "NumPy Files (*.npy)")
        if file_path:
            self.npy_file_path = file_path
            self.ui.lineEdit_npy.setText(file_path)

    def select_hdr_folder(self):
        """选择 .hdr 保存文件夹"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择 .hdr 保存路径")
        if folder_path:
            self.hdr_folder_path = folder_path
            self.ui.lineEdit_hdr.setText(folder_path)

    def select_raw_folder(self):
        """选择 .raw 保存文件夹"""
        folder_path = QFileDialog.getExistingDirectory(self, "选择 .raw 保存路径")
        if folder_path:
            self.raw_folder_path = folder_path
            self.ui.lineEdit_raw.setText(folder_path)

    def convert_npy_to_hdr_raw(self):
        """执行 .npy 转换为 .hdr 和 .raw"""
        if not self.npy_file_path:
            QMessageBox.warning(self, "警告", "请先上传 .npy 文件")
            return
        if not self.hdr_folder_path:
            QMessageBox.warning(self, "警告", "请选择 .hdr 文件的保存路径")
            return
        if not self.raw_folder_path:
            QMessageBox.warning(self, "警告", "请选择 .raw 文件的保存路径")
            return

        # 读取 .npy 数据
        data = np.load(self.npy_file_path)

        # 解析数据形状
        if len(data.shape) != 3:
            QMessageBox.critical(self, "错误", "数据维度必须为 (lines, samples, bands) 三维")
            return

        lines, samples, bands = data.shape  # 行、列、波段数

        # 生成 .hdr 和 .raw 文件名
        base_name = os.path.splitext(os.path.basename(self.npy_file_path))[0]
        hdr_path = os.path.join(self.hdr_folder_path, base_name + ".hdr")
        raw_path = os.path.join(self.raw_folder_path, base_name + ".raw")

        # 更新进度条
        self.ui.progressBar_jindutiao.setValue(10)

        # 默认波长信息（如果 `wavelength` 不存在，可手动定义）
        wavelength = np.linspace(450, 750, bands)  # 例如，450nm 到 750nm 均匀分布

        # 构造 ENVI 头文件参数
        metadata = {
            'description': 'File Imported into ENVI.',
            'samples': samples,
            'lines': lines,
            'bands': bands,
            'header offset': 0,
            'file type': 'ENVI Standard',
            'data type': 4,  # float32
            'interleave': 'bip',
            'sensor type': 'Unknown',
            'byte order': 0,
            'x start': 0,
            'y start': 0,
            'wavelength units': 'Unknown',
            'wavelength': list(wavelength)  # 添加波长信息
        }

        # 使用 spectral 库保存 .hdr 和 .raw
        spectral.envi.save_image(hdr_path, data, dtype=np.float32, metadata=metadata, force=True, ext='.raw')

        # 读取 hdr 文件并替换 .img 为 .raw（防止 spectral 自动使用 .img）
        with open(hdr_path, 'r') as file:
            hdr_content = file.read()
        hdr_content = hdr_content.replace('.img', '.raw')

        # 重新写入 hdr 文件
        with open(hdr_path, 'w') as file:
            file.write(hdr_content)

        # 更新进度条到 100%
        self.ui.progressBar_jindutiao.setValue(100)
        QMessageBox.information(self, "完成", f"转换完成！\nHDR: {hdr_path}\nRAW: {raw_path}")

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(607, 481)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.gridLayout = QtWidgets.QGridLayout(self.centralwidget)
        self.gridLayout.setContentsMargins(0, 0, 0, 0)
        self.gridLayout.setSpacing(0)
        self.gridLayout.setObjectName("gridLayout")
        self.frame = QtWidgets.QFrame(self.centralwidget)
        self.frame.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.frame.setFrameShadow(QtWidgets.QFrame.Raised)
        self.frame.setObjectName("frame")
        self.gridLayout_2 = QtWidgets.QGridLayout(self.frame)
        self.gridLayout_2.setObjectName("gridLayout_2")
        self.pushButton_npy = QtWidgets.QPushButton(self.frame)
        self.pushButton_npy.setObjectName("pushButton_npy")
        self.gridLayout_2.addWidget(self.pushButton_npy, 1, 1, 1, 1)
        self.label_npy = QtWidgets.QLabel(self.frame)
        self.label_npy.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_npy.setObjectName("label_npy")
        self.gridLayout_2.addWidget(self.label_npy, 0, 0, 1, 1)
        self.label_zhuanhuan = QtWidgets.QLabel(self.frame)
        self.label_zhuanhuan.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_zhuanhuan.setObjectName("label_zhuanhuan")
        self.gridLayout_2.addWidget(self.label_zhuanhuan, 6, 0, 1, 2)
        self.label_baocun = QtWidgets.QLabel(self.frame)
        self.label_baocun.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_baocun.setObjectName("label_baocun")
        self.gridLayout_2.addWidget(self.label_baocun, 3, 0, 1, 1)
        self.progressBar_jindutiao = QtWidgets.QProgressBar(self.frame)
        self.progressBar_jindutiao.setProperty("value", 0)
        self.progressBar_jindutiao.setObjectName("progressBar_jindutiao")
        self.gridLayout_2.addWidget(self.progressBar_jindutiao, 7, 0, 1, 2)
        self.lineEdit_npy = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_npy.setObjectName("lineEdit_npy")
        self.gridLayout_2.addWidget(self.lineEdit_npy, 1, 0, 1, 1)
        self.lineEdit_hdr = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_hdr.setObjectName("lineEdit_hdr")
        self.gridLayout_2.addWidget(self.lineEdit_hdr, 4, 0, 1, 1)
        self.pushButton_hdr = QtWidgets.QPushButton(self.frame)
        self.pushButton_hdr.setObjectName("pushButton_hdr")
        self.gridLayout_2.addWidget(self.pushButton_hdr, 4, 1, 1, 1)
        self.lineEdit_raw = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_raw.setObjectName("lineEdit_raw")
        self.gridLayout_2.addWidget(self.lineEdit_raw, 5, 0, 1, 1)
        self.pushButton_raw = QtWidgets.QPushButton(self.frame)
        self.pushButton_raw.setObjectName("pushButton_raw")
        self.gridLayout_2.addWidget(self.pushButton_raw, 5, 1, 1, 1)
        self.pushButton_zhuanhuan = QtWidgets.QPushButton(self.frame)
        self.pushButton_zhuanhuan.setObjectName("pushButton_zhuanhuan")
        self.gridLayout_2.addWidget(self.pushButton_zhuanhuan, 8, 1, 1, 1)
        self.gridLayout.addWidget(self.frame, 0, 0, 1, 1)
        MainWindow.setCentralWidget(self.centralwidget)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "MainWindow"))
        self.pushButton_npy.setText(_translate("MainWindow", "上传"))
        self.label_npy.setText(_translate("MainWindow", "选择想要转换的.npy文件："))
        self.label_zhuanhuan.setText(_translate("MainWindow", "转换进度... ..."))
        self.label_baocun.setText(_translate("MainWindow", "转换后的.hdr和.raw保存至："))
        self.pushButton_hdr.setText(_translate("MainWindow", ".hdr选择"))
        self.pushButton_raw.setText(_translate("MainWindow", ".raw选择"))
        self.pushButton_zhuanhuan.setText(_translate("MainWindow", "转换"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环

if __name__ == "__main__":
    main()