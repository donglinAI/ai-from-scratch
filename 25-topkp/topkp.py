
# Top-K 实现方式
import torch

logits = torch.tensor([2.1, 0.8, 3.2, -1.5, 1.3])
temp = 0.7  # 温度系数，越小分布越尖锐
k = 3       # top-k 保留候选数量

logits = logits / temp                                  # 缩放logits：tensor([3.0000, 1.1429, 4.5714, -2.1429, 1.8571])
values, indices = torch.topk(logits, k)                 # 取前k大：values=[4.5714,3.0000,1.8571], indices=[2,0,4]
mask = torch.full_like(logits, -float('inf'))           # 初始化mask全为负无穷：tensor([-inf, -inf, -inf, -inf, -inf])
mask[indices] = values                                  # 仅topk位置保留原值，其余负无穷：tensor([3.0000, -inf, 4.5714, -inf, 1.8571])
probs = torch.softmax(mask, dim=-1)                     # softmax得到概率：tensor([0.1835, 0.0000, 0.7920, 0.0000, 0.0245])
next_token = torch.multinomial(probs, num_samples=1)    # 按概率采样一个token，示例输出tensor([2])
print("采样token id：", next_token.item())

# Top-P 实现方式
import torch
logits = torch.tensor([2.1, 0.8, 3.2, -1.5, 1.3])               # 原始输出：tensor([ 2.1000,  0.8000,  3.2000, -1.5000,  1.3000])
temp = 0.7                                                      # 温度：0.7
p = 0.98                                                        # top-p阈值：0.98

logits = logits / temp                                          # 温度缩放：tensor([3.0000, 1.1429, 4.5714, -2.1429, 1.8571])
sorted_vals, sorted_idx = torch.sort(logits, descending=True)   # 排序值：[4.5714, 3.0000, 1.8571, 1.1429, -2.1429]; 下标：[2, 0, 4, 1, 3]
soft_vals = torch.softmax(sorted_vals, dim=-1)                  # 排序后概率：tensor([0.7920, 0.1835, 0.0245, 0.0000, 0.0000])
cum_probs = soft_vals.cumsum(dim=-1)                            # 累积概率：tensor([0.7920, 0.9755, 1.0000, 1.0000, 1.0000])
keep_len = (cum_probs <= p).sum().item()                        # 保留长度：2（0.7920、0.9755 都 ≤0.98）
mask = torch.full_like(logits, -float('inf'))                   # 初始化mask：tensor([-inf, -inf, -inf, -inf, -inf])
mask[sorted_idx[:keep_len]] = sorted_vals[:keep_len]            # 填充保留项：tensor([3.0000, -inf, 4.5714, -inf, -inf])
probs = torch.softmax(mask, dim=-1)                             # 最终采样概率：tensor([0.1879, 0., 0.8121, 0., 0.])
next_token = torch.multinomial(probs, num_samples=1)            # 采样结果示例：tensor([2])
print("采样token id：", next_token.item())                          # 输出：采样token id： 2 或 0，带随机性
