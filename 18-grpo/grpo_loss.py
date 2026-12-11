import torch
import torch.nn as nn
import torch.nn.functional as F

def grpo_loss(logits_new, logits_old, resp_ids, rewards, group_size, eps=0.2, eps_std=1e-8):
    B, L, V = logits_new.shape          # 取出维度：B=样本总数，L=单条序列长度，V=词表大小
    assert B % group_size == 0, "batch 必须按组对齐"
    
    logp_new = F.log_softmax(logits_new, dim=-1) # 当前策略 logits 转逐 token 对数概率
    logp_old = F.log_softmax(logits_old, dim=-1) # 冻结旧策略 logits 转逐 token 对数概率

    # gather：取出模型实际输出 token 对应的对数概率
    logp_new_tok = torch.gather(logp_new, -1, resp_ids.unsqueeze(-1)).squeeze(-1)
    logp_old_tok = torch.gather(logp_old, -1, resp_ids.unsqueeze(-1)).squeeze(-1)

    # 逐 token 重要性权重 rho_tok = exp(logp_new - logp_old)
    rho_tok = torch.exp(logp_new_tok - logp_old_tok)

    reward_groups = rewards.view(-1, group_size)        # 将奖励 reshape：[组数, 每组样本数量]，方便组内统计
    mu_g = reward_groups.mean(dim=1, keepdim=True)      # 计算每组内奖励均值
    sigma_g = reward_groups.std(dim=1, keepdim=True)    # 计算每组内奖励标准差
    # ==========【重点行】原生 GRPO z-score 标准化优势 ==========
    advantage_groups = (reward_groups - mu_g) / (sigma_g + eps_std)
    # 扩维：同一条回答的全部 token 共享同一个优势值 A_i
    advantage = advantage_groups.view(-1, 1)

    # 对称裁剪 rho，限制策略更新幅度，防止更新步长爆炸
    rho_clipped = torch.clamp(rho_tok, 1 - eps, 1 + eps)
    # 裁剪目标：取原始目标与裁剪目标里面较小的值
    clip_obj = torch.min(rho_tok * advantage, rho_clipped * advantage)
    # ==========【重点行】单条回答长度归一，再样本平均 ==========
    loss = - (clip_obj.sum(dim=-1) / L).mean()
    return loss


if __name__ == "__main__":
    vocab, seq_len, gsize = 100, 16, 4   # 词表大小、单条序列长度、单个prompt采样回答数量
    batch = gsize * 2                    # 一共两组prompt，每组4条回答，batch=8

    policy = nn.Linear(32, vocab)        # 模拟策略网络：输入隐向量，输出每个token的logits
    policy_old = nn.Linear(32, vocab)    # 旧策略副本，训练时冻结，用来计算重要性采样比
    policy_old.load_state_dict(policy.state_dict()) # 初始同步新旧策略权重
    policy_old.requires_grad_(False)     # 关闭旧策略梯度，不参与更新

    h = torch.randn(batch, seq_len, 32)  # 模拟模型输出的隐状态特征
    logits_n, logits_o = policy(h), policy_old(h) # 得到新、旧策略的logits
    resp = torch.randint(0, vocab, (batch, seq_len)) # 模拟采样出来的回答token id序列
    r = torch.randn(batch)               # 每条回答对应的标量奖励

    loss = grpo_loss(logits_n, logits_o, resp, r, gsize) # 计算GRPO损失
    loss.backward()                      # 反向传播，给新策略算梯度
    print("GRPO loss:", loss.item())     # 打印损失标量值
    # policy_old.load_state_dict(policy.state_dict()) # 一轮更新完成后同步旧策略（放到优化器step之后）
