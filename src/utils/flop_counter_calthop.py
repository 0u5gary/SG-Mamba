import torch
import torch.nn as nn
from calflops import calculate_flops

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None
    print("⚠️ Warning: 'mamba_ssm' not found. Mamba FLOPs cannot be calculated.")

def calculate_mha_macs_manual(model, batch_size, seq_len):
    total_macs = 0.0
    for m in model.modules():
        if isinstance(m, nn.MultiheadAttention):
            d_model = m.embed_dim
            
            # Q * K^T MACs: B * T_q * T_k * D
            attn_scores_macs = batch_size * seq_len * seq_len * d_model
            
            # Scores * V MACs: B * T_q * T_k * D
            attn_values_macs = batch_size * seq_len * seq_len * d_model
            
            total_macs += (attn_scores_macs + attn_values_macs)
            
    return total_macs

def calculate_mamba_flops_manual(model, batch_size, seq_len):
    if Mamba is None: return 0.0
    total_macs = 0.0
    for m in model.modules():
        if isinstance(m, Mamba):
            d_model = m.d_model
            d_inner = m.d_inner 
            d_conv = m.d_conv
            dt_rank = m.dt_rank
            d_state = m.d_state
            
            proj_flops = batch_size * seq_len * d_model * (2 * d_inner)
            conv_flops = batch_size * d_inner * seq_len * d_conv
            ssm_flops = batch_size * seq_len * d_inner * (dt_rank + d_state * 2)
            out_flops = batch_size * seq_len * d_inner * d_model
            dt_flops = batch_size * seq_len * dt_rank * d_inner
            x_flops = batch_size * seq_len * d_inner * (dt_rank + 2 * d_state)

            block_flops = proj_flops + conv_flops + ssm_flops + out_flops + dt_flops + x_flops
            block_macs = block_flops / 2.0
            total_macs += block_macs
    return total_macs

def format_number(num):
    if num >= 1e9:
        return f"{num / 1e9:.3f} G"
    elif num >= 1e6:
        return f"{num / 1e6:.3f} M"
    elif num >= 1e3:
        return f"{num / 1e3:.3f} K"
    else:
        return f"{num:.3f}"

def count_model_macs(model, embedding_size=512, seq_len=500, device='cuda'):
  
    dummy_mag = torch.randn(1, seq_len, 257).to(device) 
    dummy_phase = torch.randn(1, seq_len, 257).to(device)
    video_len = seq_len // 4 
    dummy_video = torch.randn(1, video_len, embedding_size).to(device)

    model = model.to(device)
    model.eval()

    try:
        base_flops, base_macs, base_params = calculate_flops(
            model=model, 
            args=[dummy_mag, dummy_video], 
            print_results=False,   
            print_detailed=False,  
            output_as_string=False 
        )
        
        # Add Mamba's CUDA Kernels FLOPs
        mamba_macs = calculate_mamba_flops_manual(model, batch_size=1, seq_len=seq_len)
        # Add MultiheadAttention MACs
        mha_macs = calculate_mha_macs_manual(model, batch_size=1, seq_len=seq_len)
        
        final_macs = base_flops / 2.0 + mamba_macs + mha_macs
        
        macs_formatted = format_number(final_macs)
        params_formatted = format_number(base_params)
        
        print(f"{'='*40}")
        print(f"Calculating MACs based on 5 seconds of audio (500 frames)...")
        print(f"🔹 Model: {model.__class__.__name__}")
        print(f"🔹 Total MACs: {macs_formatted}MACs")    
        print(f"🔹 Total Params: {params_formatted}")
        print(f"{'='*40}\n")
        
        return final_macs, base_params
        
    except Exception as e:
        print(f"❌ MACs calculation failed: {e}")
        import traceback
        traceback.print_exc()
        
        total_params = sum(p.numel() for p in model.parameters())
        return 0, total_params