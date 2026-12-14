import torch
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, mask=None):
    # d = 4 
    d = q.size(-1)
    # attn_score: 
    # tensor([[[[ 0.6998,  1.5222,  0.0887],
    #         [ 0.9777,  2.2872,  1.3546],
    #         [-0.0764, -0.2165, -0.0325]]]])
    attn_score = torch.matmul(q, k.transpose(-2, -1)) / (d ** 0.5)
    if mask is not None:
        # tensor([[[[ 0.6998,    -inf,    -inf],
        #         [ 0.9777,  2.2872,    -inf],
        #         [-0.0764, -0.2165, -0.0325]]]])
        attn_score = attn_score.masked_fill(mask == 0, -torch.inf)
    # attn_weight: 
    # tensor([[[[1.0000, 0.0000, 0.0000],
    #           [0.2126, 0.7874, 0.0000],
    #           [0.3432, 0.2983, 0.3586]]]])
    attn_weight = F.softmax(attn_score, dim=-1)
    # out: 
    # tensor([[[[-1.4643,  1.8204,  0.1548,  0.3919],
    #           [-0.5627,  0.5476, -0.1264,  0.9601],
    #           [ 0.1164,  0.9697,  0.3346, -0.3115]]]])
    out = torch.matmul(attn_weight, v)
    return out, attn_weight

if __name__ == "__main__":
    B, h, L, D = 1, 1, 3, 4
    q = torch.randn(B, h, L, D)
    k = torch.randn(B, h, L, D)
    v = torch.randn(B, h, L, D)
    # mask: 
    # tensor([[1., 0., 0.],
    #         [1., 1., 0.],
    #         [1., 1., 1.]])
    mask = torch.tril(torch.ones(L, L))
    res, w = scaled_dot_product_attention(q, k, v, mask)
    print("output shape:", res.shape)
    print("attention weight:\n", w)
