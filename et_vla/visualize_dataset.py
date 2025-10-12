# -*- coding: utf-8 -*-
"""
步驟 1.5：視覺化驗證 .npy 格式的 episode 資料。

這個腳本會讀取一個目錄中所有的 .npy 檔案，並為每一個檔案
啟動一個互動式視窗來檢視影像序列和 3D 相機軌跡。

作者：Gemini
日期：2025年10月12日 (v5)

使用方法：
1. 將此腳本放置在您的 `et-data` 資料夾**內**。
2. 確認已安裝必要的函式庫: matplotlib, scipy, numpy, opencv-python
   pip install matplotlib scipy numpy opencv-python
3. 在終端機中，切換到 `et-data` 目錄並執行，指向一個包含 .npy 檔案的目錄：
   python visualize_npy_episode.py --npy_dir /mnt/nas/Dataset/et-data/et-npy-intermediate-test/data/val
   python visualize_npy_episode.py --npy_dir /mnt/nas/Dataset/et-data/et-npy-intermediate/data/val
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.spatial.transform import Rotation

# === 修正：解決 Matplotlib 中文顯示問題 ===
# 嘗試使用系統中可能存在的支援中文的字體
matplotlib.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Microsoft JhengHei', 'Heiti TC', 'SimHei'] 
matplotlib.rcParams['axes.unicode_minus'] = False # 解決負號顯示問題

def apply_action_to_state(state_7d, action_6d):
    """將 6D action 應用於 7D state，返回新的 7D state"""
    # 從 state 構建 4x4 姿態矩陣
    pos_start, quat_start = state_7d[:3], state_7d[3:]
    rot_start = Rotation.from_quat(quat_start)
    T_start = np.eye(4)
    T_start[:3, :3] = rot_start.as_matrix()
    T_start[:3, 3] = pos_start

    # 從 action 構建 4x4 相對變換矩陣
    delta_pos, delta_euler = action_6d[:3], action_6d[3:]
    delta_rot = Rotation.from_euler('xyz', delta_euler)
    T_delta = np.eye(4)
    T_delta[:3, :3] = delta_rot.as_matrix()
    T_delta[:3, 3] = delta_pos

    # 計算新的姿態矩陣
    T_end = T_start @ T_delta

    # 將新的姿態矩陣轉換回 7D state
    pos_end = T_end[:3, 3]
    quat_end = Rotation.from_matrix(T_end[:3, :3]).as_quat()
    
    return np.concatenate([pos_end, quat_end]).astype(np.float32)


def visualize_episode(npy_path):
    """
    視覺化單一 .npy episode 檔案的輔助函式。
    會開啟一個 blocking 的 Matplotlib 視窗。
    """
    # 載入 episode 資料
    try:
        episode = np.load(npy_path, allow_pickle=True)
        if not isinstance(episode, np.ndarray) or episode.ndim == 0 or len(episode) == 0:
            print(f"  --> 錯誤：檔案 {npy_path.name} 不是一個有效的 episode .npy 檔案，已跳過。")
            return
        print(f"  成功載入 episode，包含 {len(episode)} 個時間步。")
    except Exception as e:
        print(f"  --> 載入 .npy 檔案 {npy_path.name} 時發生錯誤: {e}，已跳過。")
        return

    # 提取視覺化所需的資料
    images = [step['image'] for step in episode]
    states = [step['state'] for step in episode]
    actions = [step['action'] for step in episode]
    instruction = episode[0]['language_instruction']
    
    # --- 修正：補上軌跡的最後一個點 ---
    # `states` 列表包含了 state_0 到 state_{N-2}
    # `actions` 列表包含了 action_0 到 action_{N-2}
    # 我們需要根據 state_{N-2} 和 action_{N-2} 計算出 state_{N-1}
    last_state = states[-1]
    last_action = actions[-1]
    final_state = apply_action_to_state(last_state, last_action)
    
    # 將所有 state (包含計算出的最後一個) 組成完整的軌跡
    full_states = np.vstack([states, final_state])
    positions = full_states[:, :3]

    # 設置 Matplotlib 繪圖介面
    fig = plt.figure(figsize=(16, 8))
    fig.suptitle(f"檔案: {npy_path.name}\n構圖指令: {instruction}", fontsize=14)

    # 左側子圖：影像顯示
    ax_img = fig.add_subplot(1, 2, 1)
    # 影像只有 N-1 幀，對應 N-1 個時間步
    img_display = ax_img.imshow(images[0])
    ax_img.set_title("Frame: 0")
    ax_img.axis('off')
    
    # 在影像下方添加 action 資訊
    action_text = fig.text(0.25, 0.08, "", ha='center', va='center', fontsize=10, wrap=True)

    # 右側子圖：3D 軌跡
    ax_traj = fig.add_subplot(1, 2, 2, projection='3d')
    ax_traj.set_title("相機 3D 軌跡")
    ax_traj.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', label='軌跡路徑')
    
    point, = ax_traj.plot([positions[0, 0]], [positions[0, 1]], [positions[0, 2]], 'ro', markersize=10, label='目前位置')
    
    quiver_cam = None

    # 設定 3D 座標軸標籤
    ax_traj.set_xlabel('X 軸')
    ax_traj.set_ylabel('Y 軸')
    ax_traj.set_zlabel('Z 軸')
    
    # --- 修正：確保 3D 視圖保持原始比例 ---
    axis_ranges = np.array([
        positions[:, 0].max() - positions[:, 0].min(), 
        positions[:, 1].max() - positions[:, 1].min(), 
        positions[:, 2].max() - positions[:, 2].min()
    ])
    
    max_range = axis_ranges.max() / 2.0
    if max_range < 1e-6:
        max_range = 1.0

    mid_x = (positions[:,0].max()+positions[:,0].min()) * 0.5
    mid_y = (positions[:,1].max()+positions[:,1].min()) * 0.5
    mid_z = (positions[:,2].max()+positions[:,2].min()) * 0.5
    ax_traj.set_xlim(mid_x - max_range, mid_x + max_range)
    ax_traj.set_ylim(mid_y - max_range, mid_y + max_range)
    ax_traj.set_zlim(mid_z - max_range, mid_z + max_range)

    # 設定一個較佳的初始視角
    ax_traj.view_init(elev=20., azim=-60)

    ax_traj.legend()

    # 添加滑桿
    ax_slider = plt.axes([0.25, 0.02, 0.65, 0.03])
    slider = Slider(
        ax=ax_slider,
        label='時間步',
        valmin=0,
        valmax=len(images) - 1,
        valinit=0,
        valstep=1
    )

    def draw_camera_orientation(ax, pose_matrix, length=0.1):
        nonlocal quiver_cam
        if quiver_cam:
            quiver_cam.remove()

        origin = pose_matrix[:3, 3]
        x_axis, y_axis, z_axis = pose_matrix[:3, 0], pose_matrix[:3, 1], pose_matrix[:3, 2]
        
        quiver_cam = ax.quiver(
            [origin[0]]*3, [origin[1]]*3, [origin[2]]*3,
            [x_axis[0], y_axis[0], z_axis[0]],
            [x_axis[1], y_axis[1], z_axis[1]],
            [x_axis[2], y_axis[2], z_axis[2]],
            colors=['r', 'g', 'b'],
            length=max_range * length,
            normalize=True
        )

    def update(val):
        frame_idx = int(slider.val)
        
        img_display.set_data(images[frame_idx])
        ax_img.set_title(f"Frame: {frame_idx}")
        
        action_vals = actions[frame_idx]
        action_str = (
            f"Action @ t={frame_idx}:\n"
            f"dx={action_vals[0]:.3f}, dy={action_vals[1]:.3f}, dz={action_vals[2]:.3f}\n"
            f"d_roll={np.rad2deg(action_vals[3]):.2f}°, d_pitch={np.rad2deg(action_vals[4]):.2f}°, d_yaw={np.rad2deg(action_vals[5]):.2f}°"
        )
        action_text.set_text(action_str)

        # 這裡的 positions 已經是完整的 N 幀軌跡了
        point.set_data_3d([positions[frame_idx, 0]], [positions[frame_idx, 1]], [positions[frame_idx, 2]])
        
        # 這裡的 full_states 也是 N 幀
        state = full_states[frame_idx]
        pos, quat = state[:3], state[3:]
        rot_matrix = Rotation.from_quat(quat).as_matrix()
        
        pose_matrix = np.eye(4)
        pose_matrix[:3, :3] = rot_matrix
        pose_matrix[:3, 3] = pos
        
        draw_camera_orientation(ax_traj, pose_matrix)

        fig.canvas.draw_idle()

    # 初始繪製
    update(0)
    slider.on_changed(update)
    plt.show()

def main(args):
    """主執行函式"""
    npy_dir = Path(args.npy_dir)
    if not npy_dir.is_dir():
        print(f"錯誤：找不到指定的目錄: {npy_dir}")
        return

    npy_files = sorted(list(npy_dir.glob('*.npy')))
    if not npy_files:
        print(f"錯誤：在目錄 {npy_dir} 中找不到任何 .npy 檔案。")
        return

    print(f"在目錄 {npy_dir} 中找到 {len(npy_files)} 個 episode 檔案。")
    print("將逐一顯示。關閉一個視窗後會自動開啟下一個。")

    for i, npy_path in enumerate(npy_files):
        print(f"\n--- 正在顯示 [{i+1}/{len(npy_files)}]: {npy_path.name} ---")
        visualize_episode(npy_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="視覺化目錄中所有的 .npy episode 檔案。")
    parser.add_argument('--npy_dir', type=str, required=True, help='包含 .npy 檔案的目錄路徑。')
    
    args = parser.parse_args()
    main(args)

