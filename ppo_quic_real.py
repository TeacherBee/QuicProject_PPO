import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
import socket
import time
import struct

# 确保使用GPU（如果可用）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""1. 通信环境类：适配C++ QUIC端的UDP通信"""
class QUICEnv:
    def __init__(self, host='0.0.0.0', port=8888, buffer_size=1024):
        self.host = host
        self.port = port
        self.buffer_size = buffer_size
        # 创建UDP Socket（非阻塞）
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        # 2. 核心修复：绑定端口（必须！否则收不到C++的包）
        try:
            self.sock.bind((self.host, self.port))
            print(f"[QUICEnv] 已绑定UDP端口 {self.host}:{self.port}（非阻塞模式）")
        except Exception as e:
            print(f"[QUICEnv] 绑定端口失败: {e}")
            self.sock.close()
            raise
        self.addr = (host, port)
        self.last_state = None  # 缓存最后一次收到的状态
        self.eps = 1e-8  # 防止除零
        # 新增：状态时间戳（记录最后一次处理的State时间）
        self.last_state_ts = 0.0
        # 新增：已响应标记（避免重复发送k）
        self.state_responded = True

    def _calculate_network_metrics(self, ave_bandwidth, ave_rtt, ave_pkt_loss, ave_pkt_len):
        B_mbps = ave_bandwidth * 8  
        r_s = ave_rtt / 1000  
        alpha = ave_pkt_loss / 100  

        E_t_wait = 0.0
        E_l_package = 0.0
        E_V_memory = 0.0
        T_per_pkt = 0.0
        eta_throughput = 0.0
        sigma_per_mem = 0.0

        if alpha < 1.0 and B_mbps > 1e-6 and ave_pkt_len > 1e-6:  # 直接用ave_pkt_len，不通过L_mb
            # 1. 复刻C++的E_t_wait
            E_t_wait = ave_rtt / (1 - alpha) if (1 - alpha) > 1e-6 else 0.0
            
            # 2. 复刻C++的E_l_package（L_mb展开计算，避免中间舍入）
            L_mb = (ave_pkt_len * 8) / 1e6  # 和C++完全一致
            denominator = (1 - alpha) * L_mb
            E_l_package = (r_s * B_mbps) / denominator if denominator > 1e-6 else 0.0
            
            # 3. 复刻C++的E_V_memory（完全展开，不复用L_mb的中间值）
            E_V_memory = E_l_package * ave_pkt_len * 8 / 1e6 if E_l_package > 1e-6 else 0.0

            # 4. 复刻C++的T_per_pkt
            T1 = L_mb / B_mbps if B_mbps > 1e-6 else 0.0
            T2_numerator = alpha * r_s
            T2_denominator = 1000 * (1 - alpha) if (1 - alpha) > 1e-6 else 1.0
            T2 = T2_numerator / T2_denominator
            T_per_pkt = T1 + T2
            
            # 5. 复刻C++的eta_throughput
            eta_throughput = L_mb / T_per_pkt if T_per_pkt > 1e-6 else 0.0
            
            # 6. 复刻C++的sigma_per_mem
            sigma_per_mem = eta_throughput / E_V_memory if E_V_memory > 1e-6 else 0.0

        # 关键：对齐C++的输出精度（避免视觉上的“不一致”）
        # print("=====================================")
        # print("Network Metrics (Python复刻C++): ")
        # print(f"  - 吞吐率 η: {eta_throughput:.2f} Mb/s")  # 和C++一致，保留2位
        # print(f"  - 存储占用 E(V_memory): {E_V_memory:.2f} Mb")  # 和C++一致，保留2位
        # print(f"  - 丢包率 α: {ave_pkt_loss:.2f}%")
        # print(f"  - 单位存储吞吐率 σ: {sigma_per_mem:.6f} 1/s")  # 和C++一致，保留6位
        # print("=====================================")

        return {
            "E_t_wait": E_t_wait,
            "E_l_package": E_l_package,
            "E_V_memory": E_V_memory,
            "T_per_pkt": T_per_pkt,
            "eta_throughput": eta_throughput,
            "sigma_per_mem": sigma_per_mem
        }
    
    def get_state(self):
        """读取最新State，标记为“未响应”，仅处理新State"""
        latest_data = None
        latest_addr = None
        current_ts = time.time()

        # 1. 清空缓冲区，仅保留最新包
        while True:
            try:
                data, addr = self.sock.recvfrom(self.buffer_size)
                if data:
                    latest_data = data
                    latest_addr = addr
            except BlockingIOError:
                break
            except Exception as e:
                print(f"清空缓冲区异常: {e}")
                break

        # 2. 处理新State（仅当有新数据时更新）
        if latest_data and latest_addr:
            self.addr = latest_addr
            try:
                state_str = latest_data.decode()
                # print(f"[Python] 收到C++最新状态: {state_str} (来自 {self.addr})")
                print("[receive state]")
                print(f"-------------- state : {state_str}")
                parts = state_str.split(',')
                if len(parts) == 4:
                    ave_bandwidth = float(parts[0])
                    ave_rtt = float(parts[1])
                    ave_pkt_loss = float(parts[2])
                    ave_pkt_len = float(parts[3])
                    
                    # 计算指标
                    metrics = self._calculate_network_metrics(ave_bandwidth, ave_rtt, ave_pkt_loss, ave_pkt_len)
                    eta_throughput = metrics["eta_throughput"]

                    # 原粗暴归一化（删除/注释掉）
                    # norm_bandwidth = int(round(np.clip(ave_bandwidth / 100.0, 0.0, 1.0)))
                    # norm_rtt = int(round(np.clip(ave_rtt / 500.0, 0.0, 1.0)))
                    # norm_loss = int(round(np.clip(ave_pkt_loss / 20.0, 0.0, 1.0)))
                    # norm_throughput = int(round(np.clip(eta_throughput / 800.0, 0.0, 1.0)))

                    # 新连续值归一化（核心修改，保留浮点数，去掉int(round())）
                    norm_bandwidth = np.clip(ave_bandwidth / 100.0, 0.0, 1.0)  # 分母从100改为50，匹配实际带宽（7左右）
                    norm_rtt = np.clip(ave_rtt / 500.0, 0.0, 1.0)            # 分母从500改为300，匹配实际RTT（50~300）
                    norm_loss = np.clip(ave_pkt_loss / 20.0, 0.0, 1.0)        # 分母从20改为10，适配更低丢包率
                    norm_throughput = np.clip(eta_throughput / 300.0, 0.0, 1.0)  # 分母从800改为100，匹配实际吞吐率

                    # 更新缓存（仅最新状态）+ 标记为“未响应”
                    self.last_state = {
                        "raw": (ave_bandwidth, ave_rtt, ave_pkt_loss, ave_pkt_len),
                        "norm": np.array([norm_bandwidth, norm_rtt, norm_loss, norm_throughput], dtype=np.float32),
                        "metrics": metrics,
                        "ts": current_ts  # 新增：状态时间戳
                    }
                    self.state_responded = False  # 新State未响应
            except Exception as e:
                print(f"解析最新状态异常: {e}")
        
        # 3. 无新数据时返回缓存状态
        if self.last_state is None:
            self.last_state = {
                "raw": (0.0, 0.0, 0.0, 0.0),
                "norm": np.zeros(4, dtype=np.float32),
                "metrics": {"sigma_per_mem": 0.0, "eta_throughput": 0.0},
                "ts": 0.0
            }
        
        return self.last_state["norm"]

    def send_action(self, k, is_training):
        """发送动作k到C++端
        Args:
            k: 冗余比例，0~1之间的浮点数
            is_training: 是否为训练模式（默认为True）
        """
        # 预测模式下强制发送，不检查响应标记
        if not is_training:
            try:
                k_int = int(np.clip(k * 100, 0, 100))
                k_bytes = struct.pack('!I', k_int)
                if self.addr:
                    self.sock.sendto(k_bytes, self.addr)
                    print("[send action]")
                    print(f"-------------- action : {k_int}")
                    # 预测模式下返回状态，奖励为0，done=False
                    next_state = self.last_state["norm"] if self.last_state else np.zeros(4, dtype=np.float32)
                    return next_state, 0.0, False
                else:
                    return self.last_state["norm"], -1.0, True
            except Exception as e:
                print(f"发送动作异常: {e}")
                return self.last_state["norm"], -1.0, True
        
        # 训练模式逻辑
        # 1. 校验：无地址/State已响应 → 不发送
        if self.addr is None or self.state_responded:
            # print("[Python] 无新State或已响应，跳过发送k值")
            return self.last_state["norm"], -1.0, True

        try:
            # 1. 发送k值（和之前一致）
            k_int = int(np.clip(k * 100, 0, 100))
            k_bytes = struct.pack('!I', k_int)
            self.sock.sendto(k_bytes, self.addr)
            print("[send action]")
            print(f"-------------- action : {k_int}")
            # print(f"[Python] 发送k值: {k_int}% (地址: {self.addr}) | 对应State时间戳: {self.last_state['ts']:.2f}")
            self.state_responded = True

            # 2. 提取核心指标（C++复刻的吞吐率/存储占用）
            eta_throughput = self.last_state["metrics"]["eta_throughput"]  # 吞吐率（Mb/s）
            E_V_memory = self.last_state["metrics"]["E_V_memory"]          # 存储占用（Mb）
            loss_rate = self.last_state["raw"][2]                          # 丢包率（%）

            # 3. 配置业务指标上限（根据你的场景调整）
            max_throughput = 100.0  # 业务中吞吐率最大≈100 Mb/s
            max_memory = 10.0       # 业务中存储占用最大≈10 Mb

            # 4. 归一化（避免量纲问题，缩放到0~1）
            norm_throughput = np.clip(eta_throughput / max_throughput, 0.0, 1.0)  # 吞吐率归一化
            norm_memory = np.clip(E_V_memory / max_memory, 0.0, 1.0)              # 存储占用归一化

            # 5. 动态惩罚权重（丢包率越高，惩罚越轻；存储越大，惩罚越重）
            if loss_rate > 5.0:
                penalty_weight = 5.0  # 高丢包（>5%）：允许更多存储，惩罚轻（0~5分）
            else:
                penalty_weight = 15.0 # 低丢包（<5%）：限制存储，惩罚重（0~15分）
            # 存储越大，惩罚权重额外加成（非线性）
            penalty_weight *= (1 + norm_memory)  

            # 6. 计算奖励（核心：吞吐收益 - 存储成本）
            base_reward = norm_throughput * 90.0  # 吞吐率基础奖励（0~90分）
            penalty = norm_memory * penalty_weight # 存储惩罚（0~10分）
            reward = base_reward - penalty
            reward = np.clip(reward, 0.0, 100.0)  # 裁剪到0~100，PPO训练稳定

            # 7. 打印奖励计算过程（直观调试）
            # print(f"[奖励计算] 吞吐率={eta_throughput:.2f}Mb/s → 归一化={norm_throughput:.2f} → 基础奖励={base_reward:.2f} | "
            #     f"存储占用={E_V_memory:.4f}Mb → 归一化={norm_memory:.2f} → 惩罚={penalty:.2f} | "
            #     f"丢包率={loss_rate:.2f}% → 惩罚权重={penalty_weight:.2f} | 最终奖励={reward:.2f}")

            # 8. 返回结果
            next_state = self.last_state["norm"]
            done = False
            return next_state, reward, done

        except Exception as e:
            print(f"发送动作异常: {e} | 奖励=-1.0")
            return self.last_state["norm"], -1.0, True

    def close(self):
        """关闭Socket"""
        self.sock.close()
        print("QUIC通信环境已关闭")

"""2. PPO策略网络：输入4维状态，输出1维冗余比例k"""
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=512):
        super().__init__()
        # 策略网络（Actor）：输出动作均值（0~1）
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Sigmoid()  # 输出0~1，对应冗余比例
        )
        # 价值网络（Critic）：评估状态价值
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # 动作探索方差（可学习）
        self.log_std = nn.Parameter(torch.tensor([[0.1]], dtype=torch.float32))

    def forward(self, state):
        return self.actor(state), self.critic(state)

    def get_action(self, state):
        """输入状态，输出动作（k）和对数概率"""
        mean = self.actor(state)
        mean = mean.squeeze(0)  # (1,1) → (1,)
        std = torch.exp(self.log_std.clamp(-2, 2))  # 限制方差范围
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        # 确保动作在0~1之间
        action = torch.clamp(action, 0.0, 1.0)
        return action, log_prob

    def evaluate(self, state, action):
        """评估状态-动作对的对数概率、价值、熵"""
        mean = self.actor(state)
        std = torch.exp(self.log_std.clamp(-2, 2))
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        entropy = dist.entropy().sum(-1, keepdim=True)
        value = self.critic(state)
        return log_prob, value, entropy

"""3. PPO算法核心"""
class PPO:
    def __init__(self, state_dim, action_dim, hidden_dim=512, lr=1e-4,
                 gamma=0.99, gae_lambda=0.95, clip_eps=0.2, K_epochs=15):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.K_epochs = K_epochs
        self.model = ActorCritic(state_dim, action_dim, hidden_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)

    def compute_gae(self, rewards, values, dones, next_value):
        """计算广义优势估计（GAE）"""
        advantages = torch.zeros_like(rewards).to(device)
        last_advantage = 0
        last_value = next_value
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * last_value * (1 - dones[t]) - values[t]
            last_advantage = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_advantage
            advantages[t] = last_advantage
            last_value = values[t]
        returns = advantages + values
        # 优势归一化
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns

    def update(self, states, actions, old_log_probs, rewards, dones, next_state):
        """PPO参数更新"""
        with torch.no_grad():
            next_state_tensor = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0).to(device)
            next_value = self.model.critic(next_state_tensor)
        
        # 核心优化：先转numpy array，再转tensor（消除警告）
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.float32).reshape(-1, 1)
        old_log_probs = np.array(old_log_probs, dtype=np.float32).reshape(-1, 1)
        rewards = np.array(rewards, dtype=np.float32).reshape(-1, 1)
        dones = np.array(dones, dtype=np.float32).reshape(-1, 1)
        
        # 转换为张量
        states = torch.tensor(states, dtype=torch.float32).to(device)
        actions = torch.tensor(actions, dtype=torch.float32).to(device)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32).to(device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        dones = torch.tensor(dones, dtype=torch.float32).to(device)
        
        with torch.no_grad():
            values = self.model.critic(states)
        
        # 计算优势和回报
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # 多轮更新
        for _ in range(self.K_epochs):
            log_probs, values, entropy = self.model.evaluate(states, actions)
            ratio = torch.exp(log_probs - old_log_probs.detach())
            
            # PPO裁剪
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()
            # 价值损失
            critic_loss = nn.MSELoss()(values, returns)
            # 总损失：加入熵奖励（鼓励探索）
            total_loss = actor_loss + 1.0 * critic_loss - 0.01 * entropy.mean()
            
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # 梯度裁剪
            self.optimizer.step()

"""4. 训练函数"""
def train_ppo(ppo, env, episodes=30000, max_steps=1):  # max_steps改为1（关键！）
    reward_history = []
    sigma_history = []
    buffer = {"states": [], "actions": [], "log_probs": [], "rewards": [], "dones": []}

    # 等待初始State
    # print("[训练前] 等待C++发送第一个状态...")
    while env.last_state is None or env.last_state["ts"] == 0.0:
        env.get_state()
        time.sleep(0.1)
    # print("[train] 已收到C++的初始状态，开始训练！")
    print("[train]")
    print("-------------- start to train ppo")
    

    for episode in range(episodes):
        # 1. 读取最新State（清空缓冲区，仅保留最新）
        # print("调用get_state")
        state = env.get_state()

        # ================ 新增：详细调试日志（核心修改） ================
        # # 1. 打印原始state数组（看具体数值，不是求和结果）
        # print(f"\n[调试-第{episode+1}轮] 原始state数组: {state}")
        # # 2. 打印state各元素值（精准定位哪个维度为0）
        # state_dim_names = ["归一化带宽", "归一化RTT", "归一化丢包率", "归一化吞吐率"]
        # for idx, (dim_name, value) in enumerate(zip(state_dim_names, state)):
        #     print(f"  - {dim_name}: {value:.8f}")
        # # 3. 打印求和结果（明确是否小于1e-8）
        # state_sum = np.sum(state)
        # print(f"  - state求和结果: {state_sum:.10f} | 阈值: 1e-8 ({1e-8})")

        if np.sum(state) < 1e-8:
            print("continue")
            time.sleep(1.0)
            continue

        total_reward = 0
        step_sigma = []

        # print("结束调用get_state")

        # 2. 每episode仅处理1步（一对一）
        for step in range(max_steps):
            # 生成动作
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            action, log_prob = ppo.model.get_action(state_tensor)
            action_np = action.cpu().detach().item()

            # 发送k值（仅当State未响应时）
            next_state, reward, done = env.send_action(action_np, is_training=True)

            # 仅缓存有效样本
            if not env.state_responded:  # 避免重复缓存
                buffer["states"].append(state)
                buffer["actions"].append(action_np)
                buffer["log_probs"].append(log_prob.cpu().detach().item())
                buffer["rewards"].append(reward)
                buffer["dones"].append(done)

            # 更新统计
            state = next_state
            total_reward += reward
            step_sigma.append(env.last_state["metrics"]["sigma_per_mem"])

            # ========== 新增：打印每步的实时奖励 ==========
            # print(f"[实时] Episode {episode+1} Step {step+1} | "
            #       f"k={action_np*100:.1f}% | 奖励={reward:.2f} | "
            #       f"sigma_per_mem={env.last_state['metrics']['sigma_per_mem']:.2f} (1/s)")
            print("[reward]")
            print(f"--------------[reward] Episode {episode+1} | 奖励={reward:.2f}")


            if done:
                break

        # 记录指标
        if total_reward != 0:
            reward_history.append(total_reward)
            sigma_history.append(np.mean(step_sigma) if step_sigma else 0.0)

        # 动态调整探索率
        if episode < 10000:
            ppo.model.log_std.data = torch.tensor([[0.1]], dtype=torch.float32).to(device)
        elif episode < 20000:
            ppo.model.log_std.data = torch.tensor([[0.05]], dtype=torch.float32).to(device)
        else:
            ppo.model.log_std.data = torch.tensor([[0.01]], dtype=torch.float32).to(device)

        # 每1个episode更新一次（匹配每秒1次的频率）
        if (episode + 1) % 1 == 0 and len(buffer["states"]) > 0:
            ppo.update(
                buffer["states"], buffer["actions"], buffer["log_probs"],
                buffer["rewards"], buffer["dones"], state
            )
            buffer = {"states": [], "actions": [], "log_probs": [], "rewards": [], "dones": []}

        # 打印进度
        if (episode + 1) % 50 == 0 and len(reward_history) > 0:  # 每50轮打印一次
            avg_reward_50 = np.mean(reward_history[-50:])
            avg_sigma_50 = np.mean(sigma_history[-50:])  # 去掉*1e6
            print("="*60)
            print(f"[total reward] Episode {episode+1:5d} | 近50轮平均奖励: {avg_reward_50:.2f} (0~100) | "
                  f"近50轮平均sigma_per_mem: {avg_sigma_50:.2f} (1/s)")
            print("="*60)

        # 核心：每秒1次训练循环（精准匹配C++发送频率）
        time.sleep(1.0)

    # 绘制曲线
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(reward_history, label="单轮奖励", color="blue", alpha=0.5)
    ax.plot(np.convolve(reward_history, np.ones(10)/10, mode='valid'), label="10轮滑动平均", color="red", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward (0~100)")  # 标注奖励范围
    ax.set_title("PPO训练奖励变化曲线")
    ax.legend()
    ax.grid(True)
    plt.show()

    return ppo

"""5. 预测函数（实时输出冗余比例k）"""
def predict_ppo(ppo, env):
    ppo.model.eval()
    print("=== 开始实时预测冗余比例k（按Ctrl+C终止）===")
    try:
        while True:
            # 获取状态
            state = env.get_state()
            if np.sum(state) < 1e-8:
                time.sleep(0.1)
                continue

            # 模型预测
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                action, _ = ppo.model.get_action(state_tensor)
            k = action.cpu().item()
            k_percent = k * 100  # 转换为百分比

            # 发送动作（预测模式）
            next_state, _, done = env.send_action(k, is_training=False)
            
            # 打印信息
            if env.last_state:
                sigma = env.last_state["metrics"]["sigma_per_mem"]
                print(f"当前状态 | 带宽: {env.last_state['raw'][0]:.2f}MBps | RTT: {env.last_state['raw'][1]:.2f}ms | 丢包率: {env.last_state['raw'][2]:.2f}%")
                print(f"预测结果 | 冗余比例k: {k_percent:.1f}% | 单位存储吞吐率: {sigma*1e6:.2f} (1e6·1/s)\n")
            else:
                print("无有效状态数据")
            
            if done:
                break
            time.sleep(1.0)  # 改为每秒预测1次（匹配C++的统计频率）
    except KeyboardInterrupt:
        print("=== 预测终止 ===")
    finally:
        env.close()

"""主函数：训练/预测入口"""
if __name__ == "__main__":
    # 配置
    HOST = "0.0.0.0"
    PORT = 8888
    MODE = "predict"  # "train" 或 "predict"
    MODEL_PATH = "quic_ppo_k_model.pth"

    # 初始化环境
    env = QUICEnv(host=HOST, port=PORT)
    state_dim = 4  # 输入：带宽、RTT、丢包率、吞吐率
    action_dim = 1 # 输出：冗余比例k

    # 初始化PPO
    ppo = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=512,
        lr=1e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        K_epochs=15
    )

    if MODE == "train":
        # 训练模型
        print(f"=== 开始训练PPO（目标：最大化单位存储吞吐率）===")
        print(f"训练轮次: {30000} | 每轮步数: {1} | 设备: {device}")
        trained_ppo = train_ppo(ppo, env, episodes=1000, max_steps=1)
        
        # 保存模型
        torch.save(trained_ppo.model.state_dict(), MODEL_PATH)
        print(f"\n=== 训练完成，模型保存至: {MODEL_PATH} ===")

    else:
        # 预测模式：加载模型
        print(f"=== 加载模型: {MODEL_PATH} ===")
        ppo.model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        # 实时预测
        predict_ppo(ppo, env)