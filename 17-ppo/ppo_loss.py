import torch
import torch.nn.functional as F

def ppo_loss(logp, logp_old, adv, value, ret, entropy, clip=0.2, vf_coef=0.5, ent_coef=0.01):
    # ---------- 0. 约定: 优势与目标一律是常数, 不带梯度 ----------
    adv = adv.detach()          # 优势由旧价值网络算出, 不该把梯度回传给新参数
    ret = ret.detach()          # 目标若带梯度, critic 会"追自己", 目标跟着预测跑, 学不到东西

    # ---------- 1. 策略项: clip 目标 ----------
    log_ratio = (logp - logp_old).clamp(-20.0, 20.0)
    # 为什么要先夹一层: 若先 exp 后 clamp, log 差一旦很大(如 100)会先上溢成 inf,
    # 再乘上 adv=0 就得到 nan, 整个 batch 的 loss 被污染。夹住 log 差等价且安全。
    ratio = log_ratio.exp()                            # =1 表示新旧策略在该动作上概率相同
    surr1 = ratio * adv                                # 未截断的替代目标
    surr2 = ratio.clamp(1.0 - clip, 1.0 + clip) * adv  # 比值夹到 [0.8,1.2] 后再乘优势
    pi_loss = -torch.min(surr1, surr2).mean()
    # min 的几何含义: 只惩罚"变差"的方向。
    #   adv>0 时, ratio 涨过 1+ε 就取常数 (1+ε)A, 梯度为 0 → 不再鼓励继续加大概率
    #   adv<0 时, ratio 跌过 1-ε 就取常数 (1-ε)A, 梯度为 0 → 不再鼓励继续压低概率
    # 于是同一批数据可以在 K 轮里反复用, 而策略不会被一步推离旧分布太远。

    # ---------- 2. 价值项: 回归 GAE 给出的回报目标 ----------
    v_loss = 0.5 * F.mse_loss(value, ret)
    # 乘 0.5 让梯度恰好等于 (V - R̂), 与策略项梯度同量级, 省去反复调 vf_coef。
    # 口径提醒: 此处 0.5*MSE 再乘 vf_coef=0.5, 等效系数 0.25; 若把 vf_coef 直接作用于
    # MSE(常见写法), 同样的 0.5 含义相差 2 倍, 讨论系数时要说明用的是哪种。

    # ---------- 3. 熵项: 鼓励探索 ----------
    ent_mean = entropy.mean()   # 逐样本熵先平均, 使 ent_coef 语义稳定为"平均熵的权重"
    total = pi_loss + vf_coef * v_loss - ent_coef * ent_mean
    # 减号的意义: 最小化 total 等于最大化熵, 防止策略过早塌成 one-hot、丧失探索。

    return total

if __name__ == "__main__":
    B = 4                                             # minibatch 内样本数(转移条数)
    logp_old = torch.randn(B)                         # 占位: 真实值来自 dist.log_prob(a).detach(), 且恒 <= 0
    adv = torch.tensor([1.0, -0.5, 2.0, -1.0])        # 正负各二 → 才能覆盖 clip 的上/下两个分支
    val = torch.zeros(B)                              # V_θ(s) 填 0
    ret = torch.ones(B)                               # R̂ 填 1 → MSE=1 → v_loss=0.5
    ent = torch.rand(B)                               # 熵填 [0,1) 随机数, 让熵项真正参与数值

    lp = logp_old.clone().requires_grad_(True)        # 与 logp_old 同值的新叶子 → ratio 恒为 1
    loss = ppo_loss(lp, logp_old, adv, val, ret, ent)
    loss.backward()                                   # log 相减 → clamp → exp → min 整链可反传