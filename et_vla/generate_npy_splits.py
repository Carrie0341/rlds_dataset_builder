# -*- coding: utf-8 -*-
"""
步驟一：將您的自訂 ET 資料集預處理為中間的 .npy 格式。

這個腳本會自動掃描您已標註的構圖資料，並結合對應的軌跡檔案和影片檔案，
將每個影片片段的所有 step 資訊 (影像, action, state...) 打包成一個 .npy 檔案，
並直接分割為 train/val/test 資料夾。

作者：Gemini
日期：2025年10月12日 (v4)

使用方法：
1. 將此腳本放置在您的 `et-data` 資料夾**內**。
2. 在終端機中執行，例如：
   # 完整執行，10% 驗證集
   python generate_npy_splits.py --data_root /mnt/nas/Dataset/et-data --output_dir /mnt/nas/Dataset/et-data/et-npy-intermediate/data/splits --val_split 0.1
   # 測試執行，隨機抽 20 個樣本
   python generate_npy_splits.py --data_root /mnt/nas/Dataset/et-data --output_dir /mnt/nas/Dataset/et-data/et-npy-intermediate-test/data/splits --test_samples 20
"""

import os
import json
import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import cv2
from tqdm import tqdm
from scipy.spatial.transform import Rotation

# === 姿態計算輔助函式 ===

def matrix_to_pos_quat(matrix):
    """將 4x4 姿態矩陣轉換為 7D 向量 [pos, quat(xyzw)]"""
    pos = matrix[:3, 3]
    # Scipy quat is [x, y, z, w]
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return np.concatenate([pos, quat]).astype(np.float32)

def calculate_relative_pose_7d(pose_start, pose_end):
    """
    計算從 pose_start 到 pose_end 的相對變換，並擴充為 7D action。
    返回一個 7D 向量 [dx, dy, dz, d_roll, d_pitch, d_yaw, gripper_placeholder]。
    """
    T_start_inv = np.linalg.inv(pose_start)
    T_delta = T_start_inv @ pose_end
    
    translation_delta = T_delta[:3, 3]
    # 'xyz' euler angles in radians
    euler_delta = Rotation.from_matrix(T_delta[:3, :3]).as_euler('xyz', degrees=False)
    
    # 新增第 7 維作為夾具/Zoom 的佔位符
    gripper_placeholder = np.array([-1.0], dtype=np.float32)
    
    # *** 最終修正：確保輸出的 action 陣列為 float32 ***
    return np.concatenate([translation_delta, euler_delta, gripper_placeholder]).astype(np.float32)

# === 主要處理邏輯 ===

def find_labeled_samples(data_root, test_samples=None):
    """掃描 composition 資料夾，找出所有已標註且資料齊全的樣本。"""
    print(">>> 步驟 1/3: 正在掃描已標註的樣本...")
    
    composition_dir = data_root / 'composition'
    traj_dir = data_root / 'traj'
    frames_dir = data_root / 'frames'
    
    valid_samples = []
    
    scan_limit = None
    if test_samples:
        scan_limit = test_samples * 20
        print(f"  (測試模式) 將最多掃描 {scan_limit} 個樣本作為抽樣池。")

    year_dirs = sorted([d for d in composition_dir.iterdir() if d.is_dir()])
    
    with tqdm(total=scan_limit if scan_limit else None, desc="掃描樣本", unit="samples") as pbar:
        for year_dir in year_dirs:
            for json_file in year_dir.glob('*.json'):
                with open(json_file, 'r', encoding='utf-8') as f:
                    try:
                        data = json.load(f)
                    except json.JSONDecodeError:
                        continue
                
                label = data.get("label")
                if data.get("processed") and label and label.lower() != 'none':
                    video_id = json_file.stem
                    traj_path = traj_dir / f"{video_id}.txt"
                    video_path = frames_dir / f"{video_id}.mp4"
                    
                    if traj_path.exists() and video_path.exists():
                        formatted_label_text = label.replace('_', ' ')
                        instruction = f"Move the camera to match the {formatted_label_text} composition."
                        
                        valid_samples.append({
                            'id': video_id,
                            'instruction': instruction,
                            'label': label,
                            'traj_path': traj_path,
                            'video_path': video_path
                        })
                        # if pbar: pbar.update(1)
                        pbar.update(1)


                if scan_limit and len(valid_samples) >= scan_limit:
                    # if pbar and pbar.n < pbar.total:
                    if pbar.total is not None and pbar.n < pbar.total:

                        pbar.update(pbar.total - pbar.n)
                    print(f"\n>>> 步驟 1/3 完成！已掃描到足夠的樣本池 ({len(valid_samples)} 個)。")
                    return valid_samples

    print(f"\n>>> 步驟 1/3 完成！共找到 {len(valid_samples)} 個有效的已標註樣本。")
    return valid_samples

def process_single_video(sample, output_path):
    """處理單一影片片段，將其轉換為一個 .npy 檔案。"""
    try:
        raw_traj = np.loadtxt(sample['traj_path'])
        if raw_traj.ndim == 1:
            raw_traj = np.expand_dims(raw_traj, axis=0)
        
        trajectory_matrices = []
        for row in raw_traj:
            matrix = np.eye(4)
            matrix[:3, :] = row.reshape(3, 4)
            trajectory_matrices.append(matrix)
        
        num_traj_frames = len(trajectory_matrices)

        cap = cv2.VideoCapture(str(sample['video_path']))
        if not cap.isOpened(): return

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames.append(frame)
        cap.release()
        
        num_steps_to_process = min(len(frames), num_traj_frames)
        if num_steps_to_process <= 1: return

        episode_steps = []
        for t in range(num_steps_to_process - 1):
            frame_t = frames[t]
            frame_t_rgb = cv2.cvtColor(frame_t, cv2.COLOR_BGR2RGB)
            resized_frame = cv2.resize(frame_t_rgb, (224, 224), interpolation=cv2.INTER_AREA)

            state_t = matrix_to_pos_quat(trajectory_matrices[t])
            action_t = calculate_relative_pose_7d(trajectory_matrices[t], trajectory_matrices[t+1])

            episode_steps.append({
                'image': resized_frame,
                'state': state_t,
                'action': action_t,
                'label': sample['label'],
                'language_instruction': sample['instruction'],
            })
        
        np.save(output_path, episode_steps, allow_pickle=True)
    
    except Exception as e:
        print(f"處理 {sample['id']} 時發生錯誤: {e}")

def main(args):
    """主執行函式"""
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)

    sample_pool = find_labeled_samples(data_root, args.test_samples)
    if not sample_pool:
        print("未找到任何有效的已標註樣本，程式結束。")
        return

    print(f"\n>>> 步驟 2/3: 準備輸出目錄與樣本分割...")
    if output_dir.exists():
        print(f"  警告：輸出目錄 {output_dir} 已存在，將先被移除。")
        shutil.rmtree(output_dir)
    
    os.makedirs(output_dir, exist_ok=True)


    if args.test_samples:
        print(f"  執行小規模測試模式，從 {len(sample_pool)} 個樣本池中隨機抽取 {args.test_samples} 個樣本。")
        train_dir = output_dir / 'train'
        val_dir = output_dir / 'val'
        train_dir.mkdir(exist_ok=True)
        val_dir.mkdir(exist_ok=True)
        
        # Calculate sample sizes for val and test with 3:2 ratio
        total_samples = min(args.test_samples, len(sample_pool))
        train_count = int(total_samples * 0.6)  # 3/5 of samples for training
        val_count = total_samples - train_count  # 2/5 of samples for validation
        
        random.shuffle(sample_pool)
        train_samples_list = sample_pool[:train_count]
        val_samples_list = sample_pool[train_count:total_samples]
        
        splits = {
            'train': (train_samples_list, train_dir),
            'val': (val_samples_list, val_dir)
        }
        print(f"  驗證集樣本數: {len(train_samples_list)}, 測試集樣本數: {len(val_samples_list)}")

    else:
        print(f"  執行完整轉換模式，驗證集比例: {args.val_split}")
        train_dir = output_dir / 'train'
        val_dir = output_dir / 'val'
        train_dir.mkdir(exist_ok=True)
        val_dir.mkdir(exist_ok=True)
        
        random.shuffle(sample_pool)
        split_idx = int(len(sample_pool) * (1 - args.val_split))
        train_samples = sample_pool[:split_idx]
        val_samples = sample_pool[split_idx:]
        splits = {
            'train': (train_samples, train_dir),
            'val': (val_samples, val_dir)
        }
        print(f"  訓練集樣本數: {len(train_samples)}, 驗證集樣本數: {len(val_samples)}")

    print(f"\n>>> 步驟 3/3: 開始轉換為 .npy 檔案...")
    for split_name, (samples, split_dir) in splits.items():
        for sample in tqdm(samples, desc=f"正在處理 {split_name} 集"):
            output_path = split_dir / f"{sample['id']}.npy"
            process_single_video(sample, output_path)

    print(f"\n>>> 全部完成！中間格式 .npy 檔案已生成至: {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="步驟一：將自訂 ET 資料集預處理為 .npy 格式。")
    parser.add_argument('--data_root', type=str, required=True, help='您的 et-data 資料集根目錄路徑。')
    parser.add_argument('--output_dir', type=str, required=True, help='生成的 .npy 檔案要儲存的中間目錄。')
    parser.add_argument('--val_split', type=float, default=0.1, help='用於驗證集的資料比例 (例如 0.1 代表 10%)。')
    parser.add_argument('--test_samples', type=int, help='若提供此參數，則進入測試模式，只處理指定數量的隨機樣本。')
    
    args = parser.parse_args()
    main(args)

