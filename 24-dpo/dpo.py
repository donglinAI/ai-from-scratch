
import torch.nn.functional as F

def dpo_loss(
    # 四个入参都是 [B]：对 chosen / rejected 各做一次前向、只对 response token 求和得到的整条 log 概率
    pi_w,           # [B] 策略 π_θ 对 chosen 的整条 log 概率：  log π_θ(y_w|x)
    pi_l,           # [B] 策略 π_θ 对 rejected 的整条 log 概率： log π_θ(y_l|x)
    ref_w,          # [B] 冻结 reference 对 chosen 的 log 概率： log π_ref(y_w|x)
    ref_l,          # [B] 冻结 reference 对 rejected 的 log 概率：log π_ref(y_l|x)
    beta=0.1,       # KL 约束强度，越大越贴近 reference
):
    # ① 隐式奖励：奖励不是独立网络，而是"策略 / reference 的对数概率比"再乘温度 β
    r_w = beta * (pi_w - ref_w)          # chosen   的隐式奖励 β·log(π_θ(y_w)/π_ref(y_w))
    r_l = beta * (pi_l - ref_l)          # rejected 的隐式奖励 β·log(π_θ(y_l)/π_ref(y_l))

    # ② 奖励差：β·logZ(x) 只与 prompt 有关，两条回答相减时抵消 → 不需要 reward model
    margin = r_w - r_l                   # margin = r(x, y_w) - r(x, y_l)

    # ③ Bradley–Terry 的负对数似然
    loss = -F.logsigmoid(margin).mean()  # 等价 -log σ(margin)；用 logsigmoid 而非 sigmoid().log()，数值更稳
    return loss