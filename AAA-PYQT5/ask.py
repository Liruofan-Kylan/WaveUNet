import sys
import json
import requests
from PyQt5.QtCore import QTimer
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QApplication, QMainWindow, QTextEdit, QPushButton, QVBoxLayout, QWidget, QFileDialog
from PyQt5.QtGui import QTextCursor
from PyQt5.QtCore import QDateTime

USER_AVATAR = "H:/AAA-PYQT5/ui_image/ask.png"
BOT_AVATAR = "H:/AAA-PYQT5/ui_image/answer.png"

class MyMainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 绑定发送按钮点击事件
        self.ui.pushButton_fasong.clicked.connect(self.send_message)
        # 绑定保存按钮点击事件
        self.ui.pushButton_baocun.clicked.connect(self.save_conversation)


    # 获取当前时间
    def get_current_time(self):
        """获取当前时间，格式化为 '2025/3/13 19:09:23'"""
        current_time = QDateTime.currentDateTime()
        return current_time.toString("yyyy/M/d HH:mm:ss")

    # 用户输入消息并调用大模型获取回复
    def send_message(self):
        """用户输入消息并调用大模型获取回复"""
        user_text = self.ui.textEdit_liaotian.toPlainText().strip()
        if not user_text:
            return  # 避免发送空消息

        # 立即将用户的消息添加到聊天框
        self.append_message(user_text, sender="user")

        # 清空输入框
        self.ui.textEdit_liaotian.clear()

        # 重置进度条
        self.update_progress_bar(0)

        # 启动一个新线程或异步操作来调用 API 获取回复
        QTimer.singleShot(0, self.get_ai_reply)  # 使用 QTimer 触发异步操作
    # 调用API获取回复
    def get_ai_reply(self):
        user_text = self.ui.textEdit_duihua.toPlainText()  # 获取用户的最新输入
        # 模拟生成回复的进度
        self.update_progress_bar(0)  # 重置进度条
        progress = 0
        while progress < 100:
            progress += 10
            self.update_progress_bar(progress)
            QTimer.singleShot(300, lambda: None)  # 等待300ms模拟生成进度
            if progress == 100:
                ai_reply = get_answer_from_ernie(user_text)  # 获取 AI 回复
                # 将 AI 回复添加到聊天框
                self.append_message(ai_reply, sender="bot")
                # 重置进度条
                self.update_progress_bar(0)  # 清零进度条
                break

    def update_progress_bar(self, value):
        """更新进度条"""
        self.ui.progressBar_jindutiao.setValue(value)

    # 用户和模型对话
    def append_message(self, text, sender="user"):
        """将消息添加到对话框，并按照用户和AI都靠左的方式呈现。
           AI 回答的内容会逐字显示，类似打字机效果。
        """
        alignment = "flex-start"  # 用户和AI消息都靠左
        current_time = self.get_current_time()  # 获取当前时间

        # 获取聊天框的宽度，并计算 80% 的宽度
        chat_width = self.ui.textEdit_duihua.width()
        max_message_width = int(chat_width * 0.8)  # 80% 宽度

        if sender == "user":
            avatar = USER_AVATAR
            float_side = "right"  # 用户头像放左边
            name = "你"

            # 在用户问题和模型回答之间添加空行
            self.ui.textEdit_duihua.append("<div style='margin-bottom: 10px;'></div>")  # 添加空行

            # 用户的消息直接显示
            message_html = f"""
            <div style="width: 100%; display: flex; justify-content: {alignment}; align-items: flex-start; margin: 10px 0;">
                <img src="{avatar}" width="40" height="40" style="border-radius: 50%; margin-{float_side}: 5px;">
                <span style="font-size: 14px; color: #666; margin-{float_side}: 5px;">{name}</span>
                <span style="font-size: 12px; color: #999; margin-left: 10px;">{current_time}</span> <!-- 显示时间 -->
            </div>
            <div style="width: 100%; display: flex; justify-content: {alignment}; margin: 5px 0;">
                <div style="max-width: {max_message_width}px; padding: 10px; border-radius: 10px; border: 1px solid #ccc; word-wrap: break-word; color: black;">
                    {text}
                </div>
            </div>
            """
            self.ui.textEdit_duihua.append(message_html)
            self.ui.textEdit_duihua.moveCursor(QTextCursor.End)  # 滚动到底部

            # 在用户问题和模型回答之间添加空行
            self.ui.textEdit_duihua.append("<div style='margin-bottom: 10px;'></div>")  # 添加空行

        else:
            avatar = BOT_AVATAR
            float_side = "right"  # 系统头像放左边
            name = "智能回答"

            # 先添加 AI 的头像和名称
            self.ui.textEdit_duihua.append(f"""
            <div style="width: 100%; display: flex; justify-content: {alignment}; align-items: flex-start; margin: 10px 0;">
                <img src="{avatar}" width="40" height="40" style="border-radius: 50%; margin-{float_side}: 5px;">
                <span style="font-size: 14px; color: #666; margin-{float_side}: 5px;">{name}</span>
                <span style="font-size: 12px; color: #999; margin-left: 10px;">{current_time}</span> <!-- 显示时间 -->
            </div>
            """)

            # 创建一个空的 AI 消息框
            self.typing_text = ""
            self.typing_index = 0
            self.full_text = text  # 需要逐字显示的完整文本

            self.typing_message_html = f"""
            <div id="ai_message" style="width: 100%; display: flex; justify-content: {alignment}; margin: 5px 0;">
                <div id="typing_box" style="max-width: {max_message_width}px; padding: 10px; border-radius: 10px; 
                            border: 1px solid #ccc; word-wrap: break-word; color: black;">
                </div>
            </div>
            """
            self.ui.textEdit_duihua.append(self.typing_message_html)
            self.ui.textEdit_duihua.moveCursor(QTextCursor.End)  # 滚动到底部

            # 启动 QTimer 逐字打印
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.update_typing_text)
            self.timer.start(30)  # 每 50ms 显示一个字

    # 打印效果
    def update_typing_text(self):
        """逐字显示 AI 回复，不换行，颜色保持黑色"""
        if self.typing_index < len(self.full_text):
            self.typing_text += self.full_text[self.typing_index]
            self.typing_index += 1

            # 直接更新 QTextEdit 里的 HTML，而不是 append 新内容，避免换行
            cursor = self.ui.textEdit_duihua.textCursor()
            cursor.movePosition(cursor.End)  # 移动光标到最后
            cursor.insertHtml(f'<span style="color: black;">{self.full_text[self.typing_index - 1]}</span>')
            self.ui.textEdit_duihua.moveCursor(cursor.End)

        else:
            self.timer.stop()  # 打印完成后停止定时器

    # 保存到本地
    def save_conversation(self):
        """将聊天框内容保存到本地文件"""
        # 获取聊天框的内容
        conversation_text = self.ui.textEdit_duihua.toPlainText()

        # 弹出文件保存对话框
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "保存对话", "", "Text Files (*.txt);;All Files (*)", options=options)

        if file_path:
            # 保存内容到文件
            with open(file_path, "w", encoding="utf-8") as file:
                file.write(conversation_text)

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(911, 705)
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.gridLayout = QtWidgets.QGridLayout(self.centralwidget)
        self.gridLayout.setObjectName("gridLayout")
        self.textEdit_liaotian = QtWidgets.QTextEdit(self.centralwidget)
        self.textEdit_liaotian.setMaximumSize(QtCore.QSize(16777215, 200))
        self.textEdit_liaotian.setObjectName("textEdit_liaotian")
        self.gridLayout.addWidget(self.textEdit_liaotian, 5, 0, 1, 3)
        spacerItem = QtWidgets.QSpacerItem(40, 20, QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Minimum)
        self.gridLayout.addItem(spacerItem, 6, 0, 1, 1)
        self.pushButton_fasong = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_fasong.setObjectName("pushButton_fasong")
        self.gridLayout.addWidget(self.pushButton_fasong, 6, 2, 1, 1)
        self.textEdit_duihua = QtWidgets.QTextEdit(self.centralwidget)
        self.textEdit_duihua.setObjectName("textEdit_duihua")
        self.textEdit_duihua.setReadOnly(True)  # 设置为只读
        self.gridLayout.addWidget(self.textEdit_duihua, 0, 0, 1, 3)
        self.label_jindutiao = QtWidgets.QLabel(self.centralwidget)
        self.label_jindutiao.setObjectName("label_jindutiao")
        self.gridLayout.addWidget(self.label_jindutiao, 1, 0, 1, 1)
        self.pushButton_baocun = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_baocun.setObjectName("pushButton_baocun")
        self.gridLayout.addWidget(self.pushButton_baocun, 6, 1, 1, 1)
        self.progressBar_jindutiao = QtWidgets.QProgressBar(self.centralwidget)
        self.progressBar_jindutiao.setProperty("value", 0)
        self.progressBar_jindutiao.setObjectName("progressBar_jindutiao")
        self.gridLayout.addWidget(self.progressBar_jindutiao, 4, 0, 1, 3)
        MainWindow.setCentralWidget(self.centralwidget)

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(_translate("MainWindow", "智能聊天助手"))
        self.pushButton_fasong.setText(_translate("MainWindow", "发送"))
        self.label_jindutiao.setText(_translate("MainWindow", "正在生成回复......"))
        self.pushButton_baocun.setText(_translate("MainWindow", "保存"))

def get_access_token():
    url = "https://aip.baidubce.com/oauth/2.0/token"
    params = {
        "grant_type": "client_credentials",
        "client_id": "t8wWoKx04zjTzkRipWgPXyq4",  # API Key
        "client_secret": "p9IH9lRDkz62LA5lfQ2ZAhPmkLV5S884"  # Secret Key
    }
    response = requests.post(url, params=params)
    return response.json().get("access_token")

#调用百度文心一言 API 进行智能问答
def get_answer_from_ernie(question):
    token = get_access_token()
    url = f"https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat/ernie_speed?access_token={token}"
    payload = json.dumps({
        "messages": [
            {"role": "user", "content": question}
        ]
    })
    headers = {"Content-Type": "application/json"}
    response = requests.post(url, headers=headers, data=payload)
    response.raise_for_status()  # 抛出异常（如果请求失败）
    answer_data = response.json()
    return answer_data.get('result', '抱歉，我无法回答这个问题。')

def main():
    app = QApplication(sys.argv)
    window = MyMainWindow()  # 创建主窗口
    window.show()  # 显示窗口
    sys.exit(app.exec_())  # 进入主事件循环

if __name__ == "__main__":
    main()
