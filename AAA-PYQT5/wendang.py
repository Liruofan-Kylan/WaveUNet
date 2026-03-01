import sys
import os
from PyQt5 import QtCore, QtGui, QtWidgets
from docx import Document
from PyQt5.QtWidgets import QApplication


class MyMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.display_docx_content()  # 在初始化时调用显示文档内容的函数

    def display_docx_content(self):
        # 文档路径
        docx_path = "H:/AAA-PYQT5/wendang_xt.docx"
        if not os.path.exists(docx_path):
            print("文档路径不存在！")
            return

        # 解析 DOCX 文件
        document = Document(docx_path)
        html_content = ""
        image_dir = "temp_images"  # 临时存储图像的目录

        if not os.path.exists(image_dir):
            os.makedirs(image_dir)

        # 遍历文档中的内容
        for para in document.paragraphs:
            html_content += f"<p>{para.text}</p>"

        # 遍历文档中的图像
        for rel in document.part.rels.values():
            if "image" in rel.target_ref:
                image_path = rel.target_part.filename
                image_name = os.path.basename(image_path)
                image_save_path = os.path.join(image_dir, image_name)

                with open(image_save_path, 'wb') as img_file:
                    img_file.write(rel.target_part.blob)

                # 将图像插入 HTML 内容中
                html_content += f'<img src="file:///{image_save_path}" style="max-width:100%; max-height:500px;" /><br>'

        # 将内容显示到 QTextBrowser 中
        self.ui.textBrowser_bxt.setHtml(html_content)  # 使用 ui 中的 textBrowser_bxt 控件

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(1400, 800)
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
        self.toolBox = QtWidgets.QToolBox(self.frame)
        self.toolBox.setObjectName("toolBox")
        self.page_xt = QtWidgets.QWidget()
        self.page_xt.setGeometry(QtCore.QRect(0, 0, 679, 198))
        self.page_xt.setObjectName("page_xt")
        self.gridLayout_3 = QtWidgets.QGridLayout(self.page_xt)
        self.gridLayout_3.setObjectName("gridLayout_3")
        self.textBrowser_bxt = QtWidgets.QTextBrowser(self.page_xt)
        self.textBrowser_bxt.setObjectName("textBrowser_bxt")
        self.gridLayout_3.addWidget(self.textBrowser_bxt, 0, 0, 1, 1)
        self.toolBox.addItem(self.page_xt, "")
        self.page_yh = QtWidgets.QWidget()
        self.page_yh.setGeometry(QtCore.QRect(0, 0, 679, 198))
        self.page_yh.setObjectName("page_yh")
        self.gridLayout_4 = QtWidgets.QGridLayout(self.page_yh)
        self.gridLayout_4.setObjectName("gridLayout_4")
        self.textBrowser_yh = QtWidgets.QTextBrowser(self.page_yh)
        self.textBrowser_yh.setObjectName("textBrowser_yh")
        self.gridLayout_4.addWidget(self.textBrowser_yh, 0, 0, 1, 1)
        self.toolBox.addItem(self.page_yh, "")
        self.page_sc = QtWidgets.QWidget()
        self.page_sc.setGeometry(QtCore.QRect(0, 0, 679, 198))
        self.page_sc.setObjectName("page_sc")
        self.gridLayout_5 = QtWidgets.QGridLayout(self.page_sc)
        self.gridLayout_5.setObjectName("gridLayout_5")
        self.textBrowser_sc = QtWidgets.QTextBrowser(self.page_sc)
        self.textBrowser_sc.setObjectName("textBrowser_sc")
        self.gridLayout_5.addWidget(self.textBrowser_sc, 0, 0, 1, 1)
        self.toolBox.addItem(self.page_sc, "")
        self.page_xz = QtWidgets.QWidget()
        self.page_xz.setGeometry(QtCore.QRect(0, 0, 679, 198))
        self.page_xz.setObjectName("page_xz")
        self.gridLayout_6 = QtWidgets.QGridLayout(self.page_xz)
        self.gridLayout_6.setObjectName("gridLayout_6")
        self.textBrowser_xz = QtWidgets.QTextBrowser(self.page_xz)
        self.textBrowser_xz.setObjectName("textBrowser_xz")
        self.gridLayout_6.addWidget(self.textBrowser_xz, 0, 0, 1, 1)
        self.toolBox.addItem(self.page_xz, "")
        self.page_ycl = QtWidgets.QWidget()
        self.page_ycl.setGeometry(QtCore.QRect(0, 0, 679, 198))
        self.page_ycl.setObjectName("page_ycl")
        self.gridLayout_7 = QtWidgets.QGridLayout(self.page_ycl)
        self.gridLayout_7.setObjectName("gridLayout_7")
        self.textBrowser_ycl = QtWidgets.QTextBrowser(self.page_ycl)
        self.textBrowser_ycl.setObjectName("textBrowser_ycl")
        self.gridLayout_7.addWidget(self.textBrowser_ycl, 0, 0, 1, 1)
        self.toolBox.addItem(self.page_ycl, "")
        self.page_fg = QtWidgets.QWidget()
        self.page_fg.setGeometry(QtCore.QRect(0, 0, 679, 198))
        self.page_fg.setObjectName("page_fg")
        self.gridLayout_8 = QtWidgets.QGridLayout(self.page_fg)
        self.gridLayout_8.setObjectName("gridLayout_8")
        self.textBrowser_fg = QtWidgets.QTextBrowser(self.page_fg)
        self.textBrowser_fg.setObjectName("textBrowser_fg")
        self.gridLayout_8.addWidget(self.textBrowser_fg, 0, 0, 1, 1)
        self.toolBox.addItem(self.page_fg, "")
        self.page_zx = QtWidgets.QWidget()
        self.page_zx.setGeometry(QtCore.QRect(0, 0, 679, 198))
        self.page_zx.setObjectName("page_zx")
        self.gridLayout_9 = QtWidgets.QGridLayout(self.page_zx)
        self.gridLayout_9.setObjectName("gridLayout_9")
        self.textBrowser_zx = QtWidgets.QTextBrowser(self.page_zx)
        self.textBrowser_zx.setObjectName("textBrowser_zx")
        self.gridLayout_9.addWidget(self.textBrowser_zx, 0, 0, 1, 1)
        self.toolBox.addItem(self.page_zx, "")
        self.gridLayout_2.addWidget(self.toolBox, 0, 0, 1, 1)
        self.gridLayout.addWidget(self.frame, 0, 0, 1, 1)
        MainWindow.setCentralWidget(self.centralwidget)

        self.retranslateUi(MainWindow)
        self.toolBox.setCurrentIndex(0)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "MainWindow"))
        self.toolBox.setItemText(self.toolBox.indexOf(self.page_xt), _translate("MainWindow", "关于-本系统"))
        self.toolBox.setItemText(self.toolBox.indexOf(self.page_yh), _translate("MainWindow", "关于-用户"))
        self.toolBox.setItemText(self.toolBox.indexOf(self.page_sc), _translate("MainWindow", "关于-上传"))
        self.toolBox.setItemText(self.toolBox.indexOf(self.page_xz), _translate("MainWindow", "关于-下载"))
        self.toolBox.setItemText(self.toolBox.indexOf(self.page_ycl), _translate("MainWindow", "关于-预处理"))
        self.toolBox.setItemText(self.toolBox.indexOf(self.page_fg), _translate("MainWindow", "关于-分割"))
        self.toolBox.setItemText(self.toolBox.indexOf(self.page_zx), _translate("MainWindow", "致谢"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环

if __name__ == "__main__":
    main()