"""
Generate CSV files for LRS3 and DNS-Challenge dataset splits.
 
LRS3 Splitting Rules:
- Test Set: All assigned to 'test'.
- Pretrain Set: All assigned to 'train'.
- Trainval Set: All assigned to 'val'.
VOX2 Splitting Rules:
- dev Set: We only use Test Set, so this part can be ignored.
- test Set: All assigned to 'test'.
DNS-Challenge Noise Dataset Splitting Rules:
- Randomly split noise files into Train (80%), Val (10%), and Test (10%).
"""

import os
import glob
import random
import pandas as pd
from sklearn.model_selection import train_test_split
import src.config as config

# ================= setting paths =================
LRS3_ROOT = config.LRS3_FOLDER_PATH
DNS_NOISE_ROOT = config.DNS_FOLDER_PATH
VOX2_ROOT = config.VOX2_FOLDER_PATH

# output csv path
OUTPUT_DIR = os.path.join(config.PROJECT_ROOT, "data")
# =================================================

def generate_lrs3_split(root_dir, output_path):
    print(f"Processing LRS3 dataset: {root_dir} ...")
    
    data = []
    
    # dataset structure: .../{subset}/{speaker_id}/{file}.wav
    target_subsets = ['pretrain', 'trainval', 'test']
    
    for subset in target_subsets:
        subset_root = os.path.join(root_dir, subset)
        
        if not os.path.exists(subset_root):
            print(f"[Warning] Folder not found: {subset_root}. Skipping {subset} subset.")
            continue
            
        # Get all speaker IDs (subfolders) in the current subset
        speaker_ids = [d for d in os.listdir(subset_root) if os.path.isdir(os.path.join(subset_root, d))]
        
        if not speaker_ids:
            print(f"[Warning] No speaker folders found in {subset}.")
            continue
            
        print(f"Found {len(speaker_ids)} speakers in {subset} subset.")
        
        speaker_split_map = {}
        if subset == 'pretrain':
            for spk in speaker_ids:
                speaker_split_map[spk] = 'train'
        elif subset == 'trainval':
            for spk in speaker_ids:
                speaker_split_map[spk] = 'val'
        elif subset == 'test':
            for spk in speaker_ids:
                speaker_split_map[spk] = 'test'

        file_count = 0
        for spk_id in speaker_ids:
            spk_path = os.path.join(subset_root, spk_id)
            current_split = speaker_split_map[spk_id]
            
            mp4_files = glob.glob(os.path.join(spk_path, "*.mp4"))
            
            for mp4_path in mp4_files:
                # get wav path (need modify)
                wav_path = mp4_path.replace("/corpus", "/your/path").replace("/lrs3","/lrs3_audio").replace(".mp4", ".wav")
                
                if not os.path.exists(wav_path):
                    print(f"[Skip] Missing video for {wav_path}")
                    continue
                
                filename = os.path.basename(wav_path)
                file_id = os.path.splitext(filename)[0]
                
                # use unique file ID: "SpeakerID_FileID"
                unique_id = f"{spk_id}_{file_id}"
                
                entry = {
                    'id': unique_id,           
                    'split': current_split,    
                    'clean_path': wav_path,    
                    'video_path': mp4_path,
                    'subset_source': subset
                }
                
                data.append(entry)
                file_count += 1

    if not data:
        print("[Error] Generation failed. Please check the dataset structure and paths.")
        return

    df = pd.DataFrame(data)
    df = df[['id', 'split', 'clean_path', 'video_path', 'subset_source']]
    df.to_csv(output_path, index=False)
    
    counts = df['split'].value_counts()

    print(f"\nLRS3 processing completed.")
    print(f"Split: Train={counts.get('train', 0)}, Val={counts.get('val', 0)}, Test={counts.get('test', 0)}")
    print(f"Save csv file path: {output_path}\n")

def generate_dns_noise_split(root_dir, output_path):
    print(f"Processing DNS Noise dataset: {root_dir} ...")
    
    noise_files = glob.glob(os.path.join(root_dir, '**/*.wav'), recursive=True)
    
    if not noise_files:
        print("[Error] No DNS noise files found (.wav).")
        return

    noise_files.sort()  # Ensure consistent order before shuffling
    print(f"Total found {len(noise_files)} noise files")

    random.seed(42)
    random.shuffle(noise_files)

    # 80% Train, 10% Val, 10% Test
    total = len(noise_files)
    train_end = int(total * 0.8)
    val_end = int(total * 0.9)

    data = []
    for i, f in enumerate(noise_files):
        if i < train_end:
            split = 'train'
        elif i < val_end:
            split = 'val'
        else:
            split = 'test'
        
        data.append({'path': f, 'split': split})

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    
    counts = df['split'].value_counts()
    print(f"\nDNS Noise processing completed.")
    print(f"Split: Train={counts.get('train', 0)}, Val={counts.get('val', 0)}, Test={counts.get('test', 0)}")
    print(f"Save csv file path: {output_path}\n")

def generate_vox2_split(root_dir, output_path):
    print(f"Processing Vox2 dataset: {root_dir} ...")
    
    random.seed(42)  # For reproducibility
    data = []
    
    # dataset structure: .../{subset}/{speaker_id}/{name}/{file}.wav
    target_subsets = ['dev', 'test']
    
    for subset in target_subsets:
        subset_root = os.path.join(root_dir, subset, "aac")
        
        if not os.path.exists(subset_root):
            print(f"[Warning] Folder not found: {subset_root}. Skipping {subset} subset.")
            continue
            
        # Get all speaker IDs (subfolders) in the current subset
        speaker_ids = [d for d in os.listdir(subset_root) if os.path.isdir(os.path.join(subset_root, d))]

        if not speaker_ids:
            print(f"[Warning] No speaker folders found in {subset}.")
            continue
            
        print(f"Found {len(speaker_ids)} speakers in {subset} subset.")
        
        speaker_split_map = {}
        if subset == 'dev':
            random.shuffle(speaker_ids)
            split_point = int(len(speaker_ids) * 0.8)
            train_speakers = speaker_ids[:split_point]
            val_speakers = speaker_ids[split_point:]
            for spk in train_speakers:
                speaker_split_map[spk] = 'train'
            for spk in val_speakers:
                speaker_split_map[spk] = 'val'
        elif subset == 'test':
            for spk in speaker_ids:
                speaker_split_map[spk] = 'test'

        file_count = 0
        for spk_id in speaker_ids:
            spk_path = os.path.join(subset_root , spk_id)
            current_split = speaker_split_map[spk_id]
            
            wav_files = glob.glob(os.path.join(spk_path, "**", "*.wav"), recursive=True)
            mp4_files = [wav_file.replace("/aac","/mp4").replace(".wav", ".mp4") for wav_file in wav_files]

            for mp4_path in mp4_files:
                if not os.path.exists(mp4_path):
                    print(f"[Skip] Missing video for {mp4_path}")
                    continue
                
                wav_path = mp4_path.replace("/mp4", "/aac").replace(".mp4", ".wav")

                remaining_path, filename = os.path.split(mp4_path)
                remaining_path, name_dir = os.path.split(remaining_path)
                
                file_id = os.path.splitext(filename)[0]
                
                # use unique file ID: "SpeakerID_Name_FileID"
                unique_id = f"{spk_id}_{name_dir}_{file_id}"
            
                entry = {
                    'id': unique_id,           
                    'split': current_split, # to indicate train/val/test split based on speaker assignment
                    'clean_path': wav_path,    
                    'video_path': mp4_path,
                    'subset_source': subset # to indicate original subset (dev/test)
                }
                
                data.append(entry)
                file_count += 1

    if not data:
        print("[Error] Generation failed. Please check the dataset structure and paths.")
        return

    df = pd.DataFrame(data)
    df = df[['id', 'split', 'clean_path', 'video_path', 'subset_source']]
    df.to_csv(output_path, index=False)
    
    counts = df['split'].value_counts()

    print(f"\nVox2 processing completed.")
    print(f"Split: Train={counts.get('train', 0)}, Val={counts.get('val', 0)}, Test={counts.get('test', 0)}")
    print(f"Save csv file path: {output_path}\n")

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    lrs3_csv_path = os.path.join(OUTPUT_DIR, "lrs3_split.csv")
    dns_csv_path = os.path.join(OUTPUT_DIR, "dns_noise_split_b.csv")
    vox2_csv_path = os.path.join(OUTPUT_DIR, "vox2_split.csv")
    
    generate_lrs3_split(LRS3_ROOT, lrs3_csv_path)
    generate_dns_noise_split(DNS_NOISE_ROOT, dns_csv_path)
    generate_vox2_split(VOX2_ROOT, vox2_csv_path)
    
    print("All CSV files generated successfully!")