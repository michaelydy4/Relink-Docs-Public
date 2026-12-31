# Relink · 用脑电控制电脑

读论文时，你想查一个公式。能不能让双手留在原处，移动光标、点开解释，再回到原来的段落？Relink 正在探索怎样用非侵入式头皮脑电（EEG）完成这类操作。

**V1 目标**　让用户控制鼠标的方向与速度，停在目标上，完成点击、拖动和滚动，再通过屏幕键盘逐字输入。长期希望缩短佩戴时间，让设备更轻便，尽可能在本地处理信号。

**目前进展**　已在三名公开数据参与者的 270 个片段上测试静息与左右手运动想象分类。这个学习实验叫 R01。它还不能证明用户能实时控制鼠标。下一步先在模拟窗口验证移动、停稳和选择目标，并观察没有指令时会不会误触。

## 从哪里开始

- **第一次了解项目**　先读[愿景](01_项目规划/VISION.md)，再看[路线图](01_项目规划/ROADMAP.md)。
- **想看实验结果**　读[R01 报告](02_实验记录/R01_运动想象/RESEARCH.md)。比较回答次数和误判次数，了解为什么拒绝判断也有代价。
- **想继续上课**　将仓库克隆到本机，用浏览器打开 [20 小时互动课](06_学习资料/Relink-20h.html)。课程内置公开数据节选，可离线使用。GitHub 的 HTML 文件页面显示源码。
- **想接着开发**　查看[更新日志](CHANGELOG.md)和[系统架构](03_研发与代码/ARCHITECTURE.md)。重新获取公开数据的方法见[运行手册](03_研发与代码/Relink-R01/START.html)。

## 研究导航

**小型化研究**　[长期终端形态](01_项目规划/VISION.md#长期形态与下一代手机) · [8 路与 3 路对照](02_实验记录/R01_运动想象/RESEARCH.md#channel-study)

**协作与复盘**　[六条合作原则与首轮 20 小时复盘](05_团队与安全/TEAM.md#长期合作原则)

| 文件夹 | 内容与入口 |
|---|---|
| 01 项目规划 | 产品定义、V1–V5 与验收任务 |
| 02 实验记录 | [R01 实验报告](02_实验记录/R01_运动想象/RESEARCH.md)、逐次结果、[实验模板](02_实验记录/实验模板.md) |
| 03 研发与代码 | [架构](03_研发与代码/ARCHITECTURE.md)、[运行手册](03_研发与代码/Relink-R01/START.html)、源代码、公开数据读取工具、早期原型 |
| 05 团队与安全 | [职责](05_团队与安全/TEAM.md)、[安全边界](05_团队与安全/SAFETY.md) |
| 06 学习资料 | [20 小时互动实验课](06_学习资料/Relink-20h.html)、[28 天实验课](06_学习资料/Relink-28.html)及未来课程笔记 |

## 在另一台电脑上阅读

打开此公开仓库即可阅读 Markdown 文档。想用互动课，可以直接下载 HTML 文件，用本地浏览器打开。课程引用的公开脑电数据来自 [PhysioNet EEGMMIDB](https://doi.org/10.13026/C28G6P)，署名和数据许可见课件。公开版不包含个人脑电、私有日志、账本或模型。

## English overview

Relink explores hands-free mouse control using non-invasive scalp EEG. V1 aims to move, stop and click a pointer, then type on an on-screen keyboard. The R01 learning experiment uses public recordings to study classification errors and abstention. Real-time cursor control remains unverified.
