import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F 
import numpy as np
import math
import matplotlib.pyplot as plt
from CFC import Cfc


def soft_continuous_mask(w, K=32, T=1e-3):
    B, _, L = w.shape  # (B, 1, T)
    
    # 1. 滑动窗口卷积：每个位置对应长度为K的窗口得分
    kernel = torch.ones(1, 1, K, device=w.device)
    window_sums = F.conv1d(w, kernel, padding=0)  # shape: (B, 1, L - K + 1)

    # 2. softmax 得到起点概率（可导）
    probs = F.softmax(window_sums / T, dim=-1)  # shape: (B, 1, L - K + 1)

    # 3. 构造一个滑动窗口矩阵，每个窗口是一段长度为K的1，其余为0
    mask_bank = torch.zeros((L - K + 1, L), device=w.device)
    for i in range(L - K + 1):
        mask_bank[i, i:i+K] = 1.0  # 每一行是一个滑动窗口

    # 4. 通过批次矩阵乘法计算 soft mask（每个样本独立）
    soft_mask = torch.matmul(probs.reshape(B, L - K + 1), mask_bank)  # (B, T)
    soft_mask = soft_mask.unsqueeze(1)  # (B, 1, T)
    
    return soft_mask  # ∈ [0, 1]，每个样本都有一段连续掩膜


def window_partition(x: torch.Tensor,
                  window_size: int = 8,
                  overlap: float = 0.0) -> torch.Tensor:

    # assert 0 < overlap < 1, "overlap 必须在 (0,1) 范围"
    stride = int(window_size * (1 - overlap))
    unfold = nn.Unfold(kernel_size=window_size, stride=stride)

    B, C, H, W = x.shape
    patches = unfold(x)                     # (B, C*ks*ks, N)
    patches = patches.transpose(1, 2)       # (B, N, C*ks*ks)
    patches = patches.reshape(
        B, -1, C, window_size, window_size) # (B, N, C, ks, ks)
    
    NH = (H - window_size) // stride + 1
    NW = (W - window_size) // stride + 1
    
    return patches, NH, NW


def window_reverse(windows: torch.Tensor,
                output_size: tuple[int, int],
                window_size: int = 8,
                overlap: float = 0.0) -> torch.Tensor:
    
    # assert 0 < overlap < 1
    stride = int(window_size * (1 - overlap))
    B, N, C, ks, _ = windows.shape

    windows = windows.reshape(B, N, C * ks * ks).transpose(1, 2)  # (B, C*ks*ks, N)
    fold = nn.Fold(output_size=output_size,
                   kernel_size=window_size,
                   stride=stride)
    x_sum = fold(windows)                                      # (B, C, H, W)

    # --- 归一化：对重叠位置做平均 ---
    # 计算每个像素被覆盖了多少次
    ones = torch.ones((B, C, *output_size), device=windows.device,
                      dtype=windows.dtype)
    unfold_ = nn.Unfold(kernel_size=window_size, stride=stride)
    denom = fold(unfold_(ones))                                # (B, C, H, W)

    x_recon = x_sum / denom
    return x_recon

    
class IntensityAttentionFusion(nn.Module):
    def __init__(self, k):
        super().__init__()

        self.k = k
        
        self.gru = nn.GRU(1, 8, 1, batch_first=True)
        self.proj = nn.Linear(13, 8)

    def spatial_moments(self, SA):
        B, T, H, W = SA.shape

        W_peak = SA.squeeze(1)

        # 4. 坐标网格
        xs = torch.arange(H, device=SA.device, dtype=SA.dtype).reshape(1, H, 1)
        ys = torch.arange(W,  device=SA.device, dtype=SA.dtype).reshape(1, 1, W)

        # 5. 总质量
        M_b = W_peak.reshape(B, -1).sum(dim=1, keepdim=True)  # (B, 1)

        # 6. 一阶矩 (质心)
        x_bar = (W_peak * xs).reshape(B, -1).sum(dim=1, keepdim=True) / (M_b + 1e-6)
        y_bar = (W_peak * ys).reshape(B, -1).sum(dim=1, keepdim=True) / (M_b + 1e-6)

        # 7. 二阶中心矩 (方差 & 协方差)
        var_x = (((xs - x_bar.reshape(B,1,1))**2) * W_peak).reshape(B, -1).sum(dim=1, keepdim=True) / (M_b + 1e-6)
        var_y = (((ys - y_bar.reshape(B,1,1))**2) * W_peak).reshape(B, -1).sum(dim=1, keepdim=True) / (M_b + 1e-6)
        cov_xy = (((xs - x_bar.reshape(B,1,1)) * (ys - y_bar.reshape(B,1,1)) * W_peak)
                .reshape(B, -1).sum(dim=1, keepdim=True) / (M_b + 1e-6))

        # 8. 拼接输出
        feats = torch.cat([x_bar, y_bar, var_x, var_y, cov_xy], dim=1)  # (B, 5)
        return feats

    def forward(self, V, time_mask, SA, NH, NW):
        B, T, H, W = V.shape
        V = V.reshape(B, T, H*W).permute(0, 2, 1)  
        V = torch.sum(V * time_mask, dim=1, keepdim=True).permute(0, 2, 1)
        
        _, Tfeat = self.gru(V)  
        Tfeat = Tfeat.squeeze(0).reshape(-1, NH*NW, 8)

        Sfeat = self.spatial_moments(SA).reshape(-1, NH*NW, 5)
        feat = self.proj(torch.cat([Tfeat, Sfeat], dim=-1))
        
        s_matrix = F.softmax(feat@feat.transpose(1, 2), dim=-1)

        #####################################################################################
        
        time_mask = time_mask.reshape(-1, NH*NW, T)
        d_matrix = F.softmax(time_mask@time_mask.transpose(1, 2), dim=-1)

        #####################################################################################

        ys = torch.arange(NH, device=V.device)                           
        xs = torch.arange(NW, device=V.device)                          
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')       
        coords = torch.stack([grid_y, grid_x], dim=-1) 
        coords = coords.reshape(-1, 2).float()           
        dist_matrix = torch.cdist(coords, coords, p=2) 
        dist_matrix = dist_matrix + torch.eye(NH*NW, device=V.device)
        dist_matrix = -(dist_matrix - torch.max(dist_matrix))
        dist_matrix = F.softmax(dist_matrix.unsqueeze(0).repeat(B//NH//NW, 1, 1), dim=-1)
        
        top_val, top_idx = torch.topk(dist_matrix, k=21, dim=-1, sorted=False)
        dist_mask = torch.zeros_like(dist_matrix, dtype=torch.bool)
        dist_mask.scatter_(-1, top_idx, True)

        #####################################################################################

        top_val, top_idx = torch.topk(s_matrix * d_matrix * dist_mask, k=self.k, dim=-1, sorted=False)
        mask = torch.zeros_like(s_matrix, dtype=torch.bool)
        mask.scatter_(-1, top_idx, True)
        
        return mask.float()


class WienerFilter(nn.Module):
    def __init__(self, T, k):
        super().__init__()
        self.freq = T // 2 + 1     
        self.k = k

        self.CFC = Cfc(1, hidden_size=16, out_feature=16, 
                        hparams={
                            "backbone_activation": "lecun",
                            "backbone_dr": 0.1,
                            "forget_bias": 1.0,
                            "backbone_units": 64,
                            "backbone_layers": 1,
                            "use_mixed": False,
                            "no_gate": False,
                            "minimal": True,
                        }, return_sequences=True)

        # self.GRU = nn.GRU(1, 16, 1, bias=False, batch_first=True)

        # self.Q = nn.Linear(1, 16)
        # self.K = nn.Linear(1, 16)
        # self.V = nn.Linear(1, 16)
        # self.MHA = nn.MultiheadAttention(16, 4, batch_first=True)
        # self.MLP = nn.Sequential(nn.Linear(16, 128), nn.GELU(), nn.Linear(128, 16))

        self.FC = nn.Linear(16, 1)

        self.BFC = nn.Sequential(nn.Linear(self.freq, 1), nn.Sigmoid())


    def forward(self, hist_cube, s_matrix, NH, NW):

        B, T, H, W = hist_cube.shape
        device     = hist_cube.device

        Y_f = torch.fft.rfft(hist_cube, dim=1, norm='ortho') 
        Y_f = torch.fft.fft2(Y_f, dim=(2, 3), norm='ortho')
        energy = Y_f.abs().pow(2)

        penergy = torch.sum(energy, dim=1).reshape(B, -1)
        top_val, top_idx = torch.topk(penergy, k=4, dim=-1, sorted=False)
        mask = torch.zeros_like(penergy, dtype=torch.bool)
        mask.scatter_(-1, top_idx, True)
        mask = mask.float().unsqueeze(1).repeat(1, self.freq, 1)

        mean_energy = (torch.sum(energy.reshape(B, self.freq, -1) * mask, dim=-1) / 4).unsqueeze(1)

        x_pool1 = F.adaptive_avg_pool1d(mean_energy, self.freq // 2)
        x_pool2 = F.adaptive_avg_pool1d(x_pool1, self.freq // 4)
        mean_energy_up = F.interpolate((F.interpolate(x_pool2, self.freq // 2, mode='linear') + x_pool1), self.freq, mode='linear') + mean_energy
        
        mean_energy_up = mean_energy_up.reshape(-1, NH*NW, self.freq)
        mean_energy = (s_matrix @ mean_energy_up / self.k).reshape(B, self.freq, 1)

        ts = torch.full((B, self.freq), 1, device=hist_cube.device)
        feat = self.CFC(mean_energy, ts)

        # feat, _ = self.GRU(mean_energy)

        # feat, _ = self.MHA(self.Q(mean_energy), self.K(mean_energy), self.V(mean_energy))
        # feat = F.layer_norm(feat, normalized_shape=(16, ))
        # feat = self.MLP(feat)
        # feat = F.layer_norm(feat, normalized_shape=(16, ))

        BHW = F.sigmoid(self.FC(feat).unsqueeze(-1).repeat(1, 1, H, W))

        energy = energy.reshape(B, self.freq, H*W).permute(0, 2, 1)
        res = energy - mean_energy.permute(0, 2, 1)
        # res = F.adaptive_avg_pool1d(res, self.freq)
        gamma = self.BFC(res).permute(0, 2, 1).reshape(B, 1, H, W)
        gamma = 1 + gamma * 9

        HW = 1 - 1 / (1 + torch.exp(gamma * (BHW - 0.5))) + 1e-8
        Y_f = Y_f * HW

        y = torch.fft.irfftn(
                        Y_f,
                        s=(T, H, W),                 
                        dim=(1, 2, 3),
                        norm='ortho'
                    ).real
        return y


class WNO(nn.Module):
    def __init__(self, H=192, W=192, window_size=8, input_length=1024, k=8):

        super(WNO, self).__init__()
        self.input_length = input_length
        self.t = input_length
        self.k = k
        
        self.H, self.W = H, W
        self.window_size = window_size
        
        self.IAF = IntensityAttentionFusion(self.k)

        self.LW = WienerFilter(self.t, self.k)

        
    def forward(self, x, time_window=32, x_fsa=None):
        x = x.permute(0, 2, 1).reshape(-1, self.input_length, self.H, self.W)

        x, NH, NW = window_partition(x, self.window_size)
        B, num_windows, T_dim, p, p = x.shape
        x = x.reshape(B * num_windows, self.t, p * p).transpose(1, 2)

        x_pool = torch.sum(x, dim=1, keepdim=True)
        x_pool1 = F.adaptive_avg_pool1d(x_pool, T_dim // 2)
        x_pool2 = F.adaptive_avg_pool1d(x_pool1, T_dim // 4)
        x_pool_up = F.interpolate((F.interpolate(x_pool2, T_dim // 2, mode='linear') + x_pool1), T_dim, mode='linear') + x_pool
        
        mask = soft_continuous_mask(x_pool_up, K=time_window, T=1e-8)

        x_fsa = window_partition(x_fsa, self.window_size)[0].reshape(-1, 1, p, p)
        
        x = x.permute(0, 2, 1).reshape(-1, self.t, p, p)
        s_matrix = self.IAF(x, mask, x_fsa, NH, NW)
        
        x = self.LW(x, s_matrix, NH, NW) 
        x = x.reshape(-1, self.t, p*p).permute(0, 2, 1)
        
        x = x.transpose(1, 2).reshape(B, num_windows, T_dim, p, p)
        x = window_reverse(x, (self.H, self.W), self.window_size)
    
        x = (x).reshape(B, -1, self.H*self.W).permute(0, 2, 1)
    
        return x
        