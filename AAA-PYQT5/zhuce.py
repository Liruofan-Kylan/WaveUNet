import pymysql
import sys
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtWidgets import QApplication, QMessageBox


class MyMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 绑定注册按钮事件
        self.ui.pushButton_zhuce.clicked.connect(self.register_user)

        # 设置 label_denglu 为可点击的超链接
        self.ui.label_denglu.setOpenExternalLinks(False)  # 取消自动打开网页
        self.ui.label_denglu.linkActivated.connect(self.open_login_window)

    def register_user(self):
        """处理用户注册逻辑"""
        username = self.ui.lineEdit_yonghuming.text().strip()
        password = self.ui.lineEdit_mima.text().strip()
        confirm_password = self.ui.lineEdit_queren.text().strip()
        phone_number = self.ui.lineEdit_shoujihao.text().strip()

        # 确保所有字段都填写
        if not username or not password or not confirm_password or not phone_number:
            QMessageBox.warning(self, "警告", "所有字段均不能为空！")
            return

        # 验证密码是否一致
        if password != confirm_password:
            QMessageBox.warning(self, "警告", "两次输入的密码不一致，请确认后重新输入！")
            return

        # 验证手机号是否为数字
        if not phone_number.isdigit():
            QMessageBox.warning(self, "警告", "手机号只能包含数字！")
            return

        # 连接数据库
        try:
            connection = pymysql.connect(
                host="localhost",
                user="root",
                password="Lrf16643763687",  # 这里填写你的 MySQL 密码
                database="user",
                port=3306,
                charset="utf8mb4"
            )
            cursor = connection.cursor()

            # 检查用户名是否已存在
            cursor.execute("SELECT * FROM user WHERE name=%s", (username,))
            if cursor.fetchone():
                QMessageBox.warning(self, "警告", "该用户名已被注册，请使用其他用户名！")
                connection.close()
                return

            # 插入新用户数据
            query = "INSERT INTO user (name, num, mima) VALUES (%s, %s, %s)"
            cursor.execute(query, (username, phone_number, password))
            connection.commit()
            connection.close()

            QMessageBox.information(self, "成功", "注册成功！")


        except pymysql.MySQLError as e:
            QMessageBox.critical(self, "数据库错误", f"无法连接数据库：\n{str(e)}")

    def open_login_window(self):
        """打开登录窗口，并关闭当前注册窗口"""
        # 连接登录窗口
        from denglu import MyMainWindow as Denglu
        self.login_window = Denglu()  # 创建登录窗口
        self.login_window.show()  # 显示登录窗口
        self.close()  # 关闭注册窗口


class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(487, 510)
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
        spacerItem = QtWidgets.QSpacerItem(20, 40, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem, 1, 0, 1, 1)
        # 输入密码
        self.lineEdit_mima = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_mima.setObjectName("lineEdit_mima")
        self.gridLayout_2.addWidget(self.lineEdit_mima, 7, 0, 1, 1)
        # 输入账号
        self.lineEdit_shoujihao = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_shoujihao.setObjectName("lineEdit_shoujihao")
        self.gridLayout_2.addWidget(self.lineEdit_shoujihao, 3, 0, 1, 1)
        spacerItem1 = QtWidgets.QSpacerItem(10, 20, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding)
        self.gridLayout_2.addItem(spacerItem1, 10, 0, 1, 1)
        # 账号字
        self.label_shoujihao = QtWidgets.QLabel(self.frame)
        self.label_shoujihao.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_shoujihao.setObjectName("label_shoujihao")
        self.gridLayout_2.addWidget(self.label_shoujihao, 2, 0, 1, 1)
        # 注册按钮
        self.pushButton_zhuce = QtWidgets.QPushButton(self.frame)
        self.pushButton_zhuce.setObjectName("pushButton_zhuce")
        self.gridLayout_2.addWidget(self.pushButton_zhuce, 11, 0, 1, 1)
        # 返回登陆超链接
        self.label_denglu = QtWidgets.QLabel(self.frame)
        self.label_denglu.setObjectName("label_denglu")
        self.gridLayout_2.addWidget(self.label_denglu, 12, 0, 1, 1)
        # 用户字
        self.label_yonghuming = QtWidgets.QLabel(self.frame)
        self.label_yonghuming.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_yonghuming.setObjectName("label_yonghuming")
        self.gridLayout_2.addWidget(self.label_yonghuming, 4, 0, 1, 1)
        # 确认字
        self.label_queren = QtWidgets.QLabel(self.frame)
        self.label_queren.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_queren.setObjectName("label_queren")
        self.gridLayout_2.addWidget(self.label_queren, 8, 0, 1, 1)
        # 再次输入密码
        self.lineEdit_queren = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_queren.setObjectName("lineEdit_queren")
        self.gridLayout_2.addWidget(self.lineEdit_queren, 9, 0, 1, 1)
        # 输入用户名
        self.lineEdit_yonghuming = QtWidgets.QLineEdit(self.frame)
        self.lineEdit_yonghuming.setObjectName("lineEdit_yonghuming")
        self.gridLayout_2.addWidget(self.lineEdit_yonghuming, 5, 0, 1, 1)

        self.label_mima = QtWidgets.QLabel(self.frame)
        self.label_mima.setMaximumSize(QtCore.QSize(16777215, 20))
        self.label_mima.setObjectName("label_mima")
        self.gridLayout_2.addWidget(self.label_mima, 6, 0, 1, 1)
        self.label_zhuce = QtWidgets.QLabel(self.frame)
        self.label_zhuce.setMaximumSize(QtCore.QSize(16777215, 40))
        self.label_zhuce.setObjectName("label_zhuce")
        self.gridLayout_2.addWidget(self.label_zhuce, 0, 0, 1, 1)
        self.gridLayout.addWidget(self.frame, 0, 0, 1, 1)
        MainWindow.setCentralWidget(self.centralwidget)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "用户注册"))
        self.label_shoujihao.setText(_translate("MainWindow", "请输入手机号："))
        self.pushButton_zhuce.setText(_translate("MainWindow", "注册"))
        self.label_denglu.setText(_translate("MainWindow",
                                             "<html><head/><body><p align=\"center\">"
                                             "<a href='#' style='text-decoration: underline; color: blue;'>已有账号？返回登录</a>"
                                             "</p></body></html>"))
        self.label_yonghuming.setText(_translate("MainWindow", "请输入用户名："))
        self.label_queren.setText(_translate("MainWindow", "再次输入密码："))
        self.label_mima.setText(_translate("MainWindow", "输入密码："))
        self.label_zhuce.setText(_translate("MainWindow", "<html><head/><body><p align=\"center\">用户注册</p></body></html>"))

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环

if __name__ == "__main__":
    main()