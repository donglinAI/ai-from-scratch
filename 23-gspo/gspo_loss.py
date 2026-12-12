import torch
import torch.nn as nn
import torch.nn.functional as F

def gspo_loss(logits_new, logits_old, resp_ids, rewards, group_size, eps=0.01, eps_std=1e-8):
    B, L, V = logits_new.shape # B：样本总数，L：单条回答序列长度，V：词表大小
    assert B % group_size == 0, "batch 必须按组对齐"

    # 新策略、旧策略逐 token 对数概率
    logp_new = F.log_softmax(logits_new, dim=-1)
    logp_old = F.log_softmax(logits_old, dim=-1)

    logp_new_tok = torch.gather(logp_new, -1, resp_ids.unsqueeze(-1)).squeeze(-1) # gather 取出采样回答 token 对应的对数概率
    logp_old_tok = torch.gather(logp_old, -1, resp_ids.unsqueeze(-1)).squeeze(-1)

    log_rho_tok = logp_new_tok - logp_old_tok # 逐 token 对数比率

    # ==========【重点行✅ GSPO 核心：序列几何平均比率 s_i】 ==========
    # 一条回答内所有 token 的 log 比率求和，除以长度再取 exp，等价几何平均
    log_s = log_rho_tok.sum(dim=-1) / L
    s = torch.exp(log_s)

    # 奖励重塑为 [组数, 组内样本数量]，组内标准化
    reward_groups = rewards.view(-1, group_size) 
    mu_g = reward_groups.mean(dim=1, keepdim=True)
    sigma_g = reward_groups.std(dim=1, keepdim=True)
    advantage_groups = (reward_groups - mu_g) / (sigma_g + eps_std) # 组相对优势，和原生 GRPO 一致：z-score 标准化
    # 扩维：整条回答所有 token 共享同一个优势 + 同一个 s_i
    advantage = advantage_groups.view(-1, 1)
    s = s.view(-1, 1)
    # 序列比率 s 做裁剪（序列级裁剪，不是每个 token 各自裁剪）
    s_clipped = torch.clamp(s, 1 - eps, 1 + eps)
    clip_obj = torch.min(s * advantage, s_clipped * advantage)

    # ==========【重点行】单条回答长度归一，再全部样本平均 ==========
    loss = - (clip_obj.sum(dim=-1) / L).mean()
    return loss


if __name__ == "__main__":
    vocab, seq_len, gsize = 100, 16, 4   # 词表大小、单条序列长度、单个prompt采样回答数量
    batch = gsize * 2                    # 一共两组 prompt，每组 4 条回答，batch=8

    policy = nn.Linear(32, vocab)        # 模拟策略网络：输入隐向量，输出每个 token 的 logits
    policy_old = nn.Linear(32, vocab)    # 旧策略副本，训练冻结，用来计算重要性比率
    policy_old.load_state_dict(policy.state_dict()) # 初始化同步新旧策略权重
    policy_old.requires_grad_(False)     # 关闭旧策略梯度，旧策略不参与更新

    h = torch.randn(batch, seq_len, 32)  # 模拟模型中间隐状态特征
    logits_n, logits_o = policy(h), policy_old(h) # 拿到新策略、旧策略的 logits
    resp = torch.randint(0, vocab, (batch, seq_len)) # 模拟采样出来的回答 token id
    r = torch.randn(batch)               # 每条回答对应的标量奖励

    loss = gspo_loss(logits_n, logits_o, resp, r, gsize) # 计算 GSPO-token 损失
    loss.backward()                      # 反向传播，给新策略计算梯度
    print("GSPO loss:", loss.item())     # 打印损失标量
    # policy_old.load_state_dict(policy.state_dict()) # 一轮更新后同步旧策略，放在 optimizer.step 之后
