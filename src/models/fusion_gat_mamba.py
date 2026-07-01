import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from mamba_ssm import Mamba
from src.models.audio_stream import Audio_Encoder
from src.models.video_stream import Video_Encoder

class HeteroGraphInputProcessor(nn.Module):
    def __init__(self, audio_dim, visual_dim, hidden_dim, max_len=500):
        super().__init__()
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        
        # positional encoding
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, audio_feat, visual_feat):
        # project audio and visual features to a common hidden dimension
        H_A = self.audio_proj(audio_feat) 
        H_V = self.visual_proj(visual_feat)
        
        # add positional encoding to the features
        seq_len = audio_feat.size(1)
        pe = self.pe[:seq_len, :].unsqueeze(0)
        
        H_A = H_A + pe
        H_V = H_V + pe
        return H_A, H_V


def build_neighbor_idx(T, max_hop=3, va_shift=0):
    """Pre-calculate the neighbor index for each node, and use -1 for padding."""
    k = 2 * max_hop + 1
    neighbor_idx = torch.full((T, k), -1, dtype=torch.long)
    neighbor_idx_VA = torch.full((T, k), -1, dtype=torch.long)
    for t in range(T):
        col = 0
        for h in range(-max_hop, max_hop + 1):
            nb_a = t + h
            if 0 <= nb_a < T:
                neighbor_idx[t, col] = nb_a
            col += 1
        
        col = 0
        for h in range(-max_hop, max_hop + 1):
            nb_v = t + h + va_shift
            if 0 <= nb_v < T:
                neighbor_idx_VA[t, col] = nb_v
            col += 1
    return neighbor_idx, neighbor_idx_VA  # [T, k], [T, k]

def gather_neighbors(H, neighbor_idx):
    """
    H: [B, T, D]
    neighbor_idx: [T, k], with -1 for padding
    return: [B, T, k, D]
    """
    B, T, D = H.shape
    k = neighbor_idx.shape[1]
    
    valid_idx = neighbor_idx.clamp(min=0)  # [T, k]
    
    idx = valid_idx.unsqueeze(0).expand(B, -1, -1)  # [B, T, k]
    H_nb = torch.gather(
        H.unsqueeze(2).expand(-1, -1, k, -1),
        1,
        idx.unsqueeze(-1).expand(-1, -1, -1, D)
    )  # [B, T, k, D]
    
    pad_mask = (neighbor_idx == -1).unsqueeze(0).unsqueeze(-1)  # [1, T, k, 1]
    H_nb = H_nb.masked_fill(pad_mask, 0.0)
    
    return H_nb, (neighbor_idx != -1)  # features, valid_mask

class SparseHeteroGATv2Layer(nn.Module):
    """
    HGFF layer:
        AA: GATv2 dynamic attention
        VA: GATv2 dynamic attention
        VV: GCN mean aggregation
    GATv2 dynamic attention(shared W variant):
        e_ij = a^T · LeakyReLU(W·h_i + W·h_j)
    """
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        # AA：audio self-attention
        self.W_AA  = nn.Linear(d_in, d_out, bias=False)
        self.a_AA  = nn.Linear(d_out, 1,    bias=False)
 
        # VA：visual→audio cross-attention
        self.W_VA  = nn.Linear(d_in, d_out, bias=False)
        self.a_VA  = nn.Linear(d_out, 1,    bias=False)
 
        # VV：visual intra-modal(GCN mean)
        self.W_VV  = nn.Linear(d_in, d_out)
 
        self.tau_AA = nn.Parameter(torch.ones(1))
        self.tau_VA = nn.Parameter(torch.ones(1))

        # Residual projection（only d_in ≠ d_out）
        self.res_A = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.res_V = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
 
        self.norm_A  = nn.LayerNorm(d_out)
        self.norm_V  = nn.LayerNorm(d_out)
        self.dropout = nn.Dropout(0.1)
        self.leaky   = nn.LeakyReLU(0.2)
 
    def forward(self, H_A, H_V, nb_idx, nb_idx_VA):
        """
        H_A, H_V  : [B, T, d_in]
        nb_idx     : [T, k] audio/visual intra-modal
        nb_idx_VA  : [T, k] visual→audio cross-modal
        """
        B, T, _ = H_A.shape
        k = nb_idx.shape[1]
 
        # ── Audio-Audio GATv2 ──────────────────────────────────
        H_AA_nb, mask_AA = gather_neighbors(H_A, nb_idx)         # [B,T,k,d_in]
        q_AA = self.W_AA(H_A).unsqueeze(2).expand(-1, -1, k, -1) # [B,T,k,d_out]
        k_AA = self.W_AA(H_AA_nb.reshape(B * T * k, -1)
                         ).reshape(B, T, k, -1)
        e_AA = self.a_AA(self.leaky(q_AA + k_AA)).squeeze(-1)     # [B,T,k]
        e_AA = e_AA / self.tau_AA.clamp(min=0.05)  # temperature scaling
        e_AA = e_AA.masked_fill(~mask_AA.unsqueeze(0), float('-inf'))
        alpha_AA = torch.softmax(e_AA, dim=-1)                     # [B,T,k]
        msg_AA = (alpha_AA.unsqueeze(-1) * k_AA).sum(dim=2)       # [B,T,d_out]
 
        # ── Visual-Audio GATv2 ─────────────────────────────────
        H_VA_nb, mask_VA = gather_neighbors(H_V, nb_idx_VA)
        q_VA = self.W_VA(H_A).unsqueeze(2).expand(-1, -1, k, -1)
        k_VA = self.W_VA(H_VA_nb.reshape(B * T * k, -1)
                         ).reshape(B, T, k, -1)
        e_VA = self.a_VA(self.leaky(q_VA + k_VA)).squeeze(-1)
        e_VA = e_VA / self.tau_VA.clamp(min=0.05)  # temperature scaling
        e_VA = e_VA.masked_fill(~mask_VA.unsqueeze(0), float('-inf'))
        alpha_VA = torch.softmax(e_VA, dim=-1)
        msg_VA = (alpha_VA.unsqueeze(-1) * k_VA).sum(dim=2)
 
        # ── Audio update ──────────────────────────────────────
        out_A = self.norm_A(self.res_A(H_A) + self.dropout(msg_AA + msg_VA))
 
        # ── Visual-Visual GCN mean ────────────────────────────
        H_VV_nb, mask_VV = gather_neighbors(H_V, nb_idx)
        mask_f = mask_VV.unsqueeze(0).unsqueeze(-1).float()       # [1,T,k,1]
        mean_VV = ((H_VV_nb * mask_f).sum(dim=2)
                   / mask_f.sum(dim=2).clamp(min=1.0))            # [B,T,d_in]
        msg_VV = self.W_VV(mean_VV)

        # ── Visual update ─────────────────────────────────────
        out_V  = self.norm_V(self.res_V(H_V) + self.dropout(msg_VV))
 
        return out_A, out_V
 

class UNetGATv2Backbone(nn.Module):
    """
      HGFF (4 layers + skip addition)
      enc1: 400 → 160
      enc2: 160 → 64   ← bottleneck
      dec1: 64 → 160   
      dec2: 160 → 400   ← enc1 output skip add to dec2 input
    """
    def __init__(self):
        super().__init__()
        self.enc1 = SparseHeteroGATv2Layer(400, 160)
        self.enc2 = SparseHeteroGATv2Layer(160, 64)
        self.dec1 = SparseHeteroGATv2Layer(64, 160)
        self.dec2 = SparseHeteroGATv2Layer(160, 400)
 
    def forward(self, H_A, H_V, nb_idx, nb_idx_VA):
        # Encoder
        e1_A, e1_V = self.enc1(H_A,  H_V,  nb_idx, nb_idx_VA)  # 400→160
        e2_A, e2_V = self.enc2(e1_A, e1_V, nb_idx, nb_idx_VA)  # 160→64
 
        # Decoder
        d1_A, d1_V = self.dec1(e2_A, e2_V, nb_idx, nb_idx_VA)  # 64→160
        d1_A = d1_A + e1_A   # skip from enc1 [B,T,160]
        d1_V = d1_V + e1_V   # skip from enc1 [B,T,160]
        d2_A, d2_V = self.dec2(d1_A, d1_V, nb_idx, nb_idx_VA)  # 160→400
 
        return d2_A, d2_V

class FusionGAT_Sequential(nn.Module):
    def __init__(self, embedding_size, hidden_dim=400, sequential_type='mamba', max_hop=3, va_shift=0):
        super(FusionGAT_Sequential, self).__init__()
        self.embedding_size = embedding_size
        self.sequential_type = sequential_type.lower() if sequential_type else 'none'
        self.max_hop = max_hop
        self.va_shift = va_shift

        self.audio_encoder = Audio_Encoder()
        self.video_encoder = Video_Encoder(self.embedding_size)  
        
        self.audio_feat_dim = 2056 
        self.visual_feat_dim = self.embedding_size 

        self.input_proc = HeteroGraphInputProcessor(self.audio_feat_dim, self.visual_feat_dim, hidden_dim)
        self.backbone = UNetGATv2Backbone()
        self._adj_cache = None  

        if self.sequential_type == 'lstm':
            self.temporal_core = nn.LSTM(
                input_size=hidden_dim, hidden_size=hidden_dim,
                num_layers=1, batch_first=True, bidirectional=False, bias=True
            )
            self.rnn_norm = nn.LayerNorm(hidden_dim)
        elif self.sequential_type == 'mamba':
            if Mamba is None: raise ImportError("Mamba not installed.")
            self.temporal_core = Mamba(
                d_model=hidden_dim, d_state=64, d_conv=4, expand=2
            )
            self.mamba_norm = nn.LayerNorm(hidden_dim) 

        self.fc1 = nn.Linear(hidden_dim, 600)
        self.fc2 = nn.Linear(600, 600)
        self.fc3 = nn.Linear(600, 600)
        self.mag_mask = nn.Linear(600, 257) 

        self.skip_proj = nn.Linear(self.audio_feat_dim, 400)
        self.fusion_norm = nn.LayerNorm(400)


    def forward(self, mag_spec, face_embed, max_hop=None, va_shift=None):
        # Feature Extraction 
        audio_encoded = self.audio_encoder(mag_spec) 
        audio_encoded = audio_encoded.permute(0, 2, 1, 3) 
        B, T, _, _ = audio_encoded.size()
        audio_encoded = audio_encoded.reshape(B, T, -1) # [B, T, 2056]
        identity_audio = audio_encoded.clone()

        concat_feat = self.video_encoder(face_embed)

        # Build Neighbor Index (with caching)
        if self._adj_cache is None or self._adj_cache[0] != T:
            nb_idx, nb_idx_VA = build_neighbor_idx(
                T, max_hop=max_hop if max_hop is not None else self.max_hop, 
                va_shift=va_shift if va_shift is not None else self.va_shift
            ) 
            nb_idx = nb_idx.to(audio_encoded.device)
            nb_idx_VA = nb_idx_VA.to(audio_encoded.device)
            self._adj_cache = (T, nb_idx, nb_idx_VA)
        _, nb_idx, nb_idx_VA = self._adj_cache

        # Heterogeneous Graph Aggregation
        H_A, H_V = self.input_proc(audio_encoded, concat_feat)
        H_A, H_V = self.backbone(H_A, H_V, nb_idx, nb_idx_VA)

        audio_nodes = H_A 

        # Sequential Refinement
        if self.sequential_type == 'lstm':
            core_out, _ = self.temporal_core(audio_nodes)
            audio_nodes = self.rnn_norm(audio_nodes + core_out) 
        elif self.sequential_type == 'mamba':
            core_out = self.temporal_core(audio_nodes)
            audio_nodes = self.mamba_norm(audio_nodes + core_out) 

        # Final MLP and Masking
        skip_feat = self.skip_proj(identity_audio)
        out = self.fusion_norm(audio_nodes + skip_feat)
        out = F.relu(self.fc1(out))
        out = F.relu(self.fc2(out))
        out = F.relu(self.fc3(out)) 

        mag_mask = torch.sigmoid(self.mag_mask(out)) 
        mag_spec_est = mag_mask * mag_spec
        return mag_spec_est