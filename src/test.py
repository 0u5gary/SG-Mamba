import argparse
from src.models.system import System
from src.models.fusion_lstm import Fusion
from src.models.fusion_gat_mamba import FusionGAT_Sequential
from src.models.fusion_mamba import FusionMamba
from src.data.datamodule_L import LRS3DataModule
from src.data.datamodule_V import VOX2DataModule
from src.losses.complex_mse import PSA_MSE
from pytorch_lightning import Trainer
from torchmetrics.audio import SignalNoiseRatio, PerceptualEvaluationSpeechQuality, ScaleInvariantSignalDistortionRatio
from torchmetrics.audio import ShortTimeObjectiveIntelligibility
import torch.nn as nn
import os
import multiprocessing
import warnings
import src.config as config


def fxn():
    warnings.warn("deprecated", DeprecationWarning)


def test(visual_encoder, ckpt_path, test_condition, test_snr, embedding_size, batch_size, num_workers, dataset, max_hop, va_shift, fusion_method='lstm'):
    if dataset == "LRS3":
        datamodule = LRS3DataModule(
            data_path=config.LRS3_FOLDER_PATH,
            visual_encoder=visual_encoder,
            embedding_size=embedding_size,
            batch_size=batch_size,
            num_workers=num_workers
        )
    elif dataset == "VOX2":
        datamodule = VOX2DataModule(
            data_path=config.VOX2_FOLDER_PATH,
            visual_encoder=visual_encoder,
            embedding_size=embedding_size,
            batch_size=batch_size,
            num_workers=num_workers
        )
    datamodule.setup(test_condition=test_condition, test_snr=test_snr)
    test_loader = datamodule.test_dataloader()

    # --- Model Selection Logic ---
    if fusion_method == 'lstm':
        print("Initializing Standard LSTM Fusion Model...")
        fusion_network = Fusion(embedding_size=embedding_size)
    elif fusion_method == 'gat_mamba':
        print("Initializing Graph Fusion (GAT + Mamba) Model...")
        fusion_network = FusionGAT_Sequential(embedding_size=embedding_size, hidden_dim=400, sequential_type='mamba')
    elif fusion_method == 'gat_lstm':
        print("Initializing Graph Fusion (GAT + LSTM) Model...")
        fusion_network = FusionGAT_Sequential(embedding_size=embedding_size, hidden_dim=400, sequential_type='lstm') 
    elif fusion_method == 'mamba':
        # [Ablation] Pure Mamba
        print("Initializing Standard Mamba Fusion Model...")
        fusion_network = FusionMamba(embedding_size=embedding_size, hidden_dim=400)
    elif fusion_method == 'mamba_film':
        # [Ablation] film Mamba
        print("Initializing Mamba Fusion (FiLM + Mamba) Model...")
        fusion_network = FusionMamba(embedding_size=embedding_size, hidden_dim=400, fusion_type='film')
    elif fusion_method == 'mamba_linear':
        # [Ablation] linear Mamba
        print("Initializing Mamba Fusion (Linear + Mamba) Model...")
        fusion_network = FusionMamba(embedding_size=embedding_size, hidden_dim=400, fusion_type='linear_attn')
    elif fusion_method == 'mamba_cross':
        # [Ablation] cross Mamba
        print("Initializing Mamba Fusion (Cross + Mamba) Model...")
        fusion_network = FusionMamba(embedding_size=embedding_size, hidden_dim=400, fusion_type='cross_attn')
    else:
        raise ValueError(f"Unknown fusion method: {fusion_method}")

    loss = PSA_MSE()
    metrics = {
        'snr': SignalNoiseRatio(),
        'pesq': PerceptualEvaluationSpeechQuality(16000, 'wb'),
        'sisdr': ScaleInvariantSignalDistortionRatio(),
        'estoi': ShortTimeObjectiveIntelligibility(16000, True)
    }

    condition_folder_name = f"{test_condition}_{test_snr}"
    model = System(fusion_network, loss, metrics, max_hop=max_hop, va_shift=va_shift, fusion_method=fusion_method, condition_name=condition_folder_name, encoder_name=visual_encoder)

    trainer = Trainer(accelerator='gpu', devices=1, logger=False) 
    trainer.test(model, dataloaders=test_loader, ckpt_path=ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test AV fusion model")

    parser.add_argument("--visual_encoder", type=str, required=True,
                        choices=config.TEST_VISUAL_ENCODERS,
                        help="Visual encoder to use")
    parser.add_argument("--ckpt_path", type=str, required=True, 
                        help="Path to model checkpoint")
    parser.add_argument("--test_condition", type=str, default=config.TEST_CONDITION,
                        choices=config.TEST_ALL_CONDITIONS,
                        help="Test condition")
    parser.add_argument("--test_snr", type=str, default=config.TEST_SNR,
                        choices=config.TEST_ALL_SNRs,
                        help="Test SNR value")
    parser.add_argument("--embedding_size", type=int,
                        help="Embedding size; defaults to encoder-specific value")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size for DataLoader")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of workers for DataLoader")
    parser.add_argument("--dataset", type=str, default="LRS3",
                        choices=["LRS3", "VOX2"],
                        help="Dataset to use")
    parser.add_argument("--max_hop", type=int, default=3)
    parser.add_argument("--va_shift", type=int, default=0)
    parser.add_argument("--fusion_method", type=str, default="gat_mamba", 
                    choices=["lstm", "gat_mamba", "gat_lstm", "mamba", "mamba_film", "mamba_linear", "mamba_cross"])

    args = parser.parse_args()

    embedding_size = args.embedding_size or config.embedding_size_dict[args.visual_encoder]
    print(f"Using embedding size: {embedding_size}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fxn()

    os.environ["GLOG_minloglevel"] = "3"
    
    try:
        multiprocessing.set_start_method('spawn', True)
    except RuntimeError:
        pass

    test(
        visual_encoder=args.visual_encoder,
        ckpt_path=args.ckpt_path,
        test_condition=args.test_condition,
        test_snr=args.test_snr,
        embedding_size=embedding_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dataset=args.dataset,
        max_hop=args.max_hop,
        va_shift=args.va_shift,
        fusion_method=args.fusion_method  
    )
