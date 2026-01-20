### 项目介绍
练手

### 使用方法

## 安装Python依赖
pip install torch numpy matplotlib

## 训练模式
修改MODE = "train"后运行：python3 ppo_quic_real.py

## 预测模式
修改MODE = "predict"后运行：python3 ppo_quic_real.py

## 命令行参数运行
训练模式：python3 ppo_quic_real.py --mode train --episodes 1000 --port 8888

预测模式：python3 ppo_quic_real.py --mode predict --port 8888 --model my_model.pth