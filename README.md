<div align="center">

# RoboCOIN TO Jsonl

</div>

本目录包含两个将机器人轨迹数据转换为训练用 JSONL 格式的脚本：
- `RoboCOIN_to_jsonl.py`：面向 RoboCOIN/CoRobot 数据结构，支持帧级注释（subtask/scene）的文本对齐
- `lerobot_to_jsonl.py`：面向 Lerobot 官方数据结构的转换（不包含注释合并）

## 目录
- [功能概览](#功能概览)
- [目录结构要求](#目录结构要求)
- [安装依赖](#安装依赖)
- [快速开始](#快速开始)
  - [RoboCOIN/CoRobot](#robocoincorobot)
  - [Lerobot](#lerobot)
- [脚本参数](#脚本参数)
- [输出内容](#输出内容)
- [帧级注释（RoboCOIN）](#帧级注释robocoin)
- [视频解码与帧导出](#视频解码与帧导出)
- [常见问题](#常见问题)
- [维护建议](#维护建议)

## 功能概览
- 从 `data/chunk-XXX/episode_YYYYYY.parquet` 与 `meta/info.json`、`meta/tasks.jsonl` 读取轨迹及元信息
- 自动定位 `videos/chunk-XXX/<view>/episode_YYYYYY.mp4` 并导出帧图像到 `images/<uuid>/<view>_<frame_index>.jpg`
- 计算动作增量表示（delta）：
  - EEPose：`Δxyz + Δ(6D旋转→轴角) + gripper`
  - Qpos：`Δ关节 + gripper`
- 采用分位数归一化到 `[-1, 1]`（默认 1% 与 99% 分位），保存到 `norm_para.json`
- 使用 FAST tokenizer 将归一化后的 delta 动作编码为 `action_eepose_token` 与 `action_qpos_token`
- 输出 `train_data.jsonl`，每条样本包含图像路径、状态/动作（对齐后）、动作 token、以及训练用 prompt

## 目录结构要求
- `data/`：Parquet 轨迹（含 `observation.state`、`action`、`frame_index`、`episode_index`、`task_index` 等）
- `videos/`：每个 episode 的视频，按视角组织，例如：
  - `videos/chunk-000/observation.images.cam_high_rgb/episode_000000.mp4`
  - 视角目录名需与 `image_names` 中的键一致（如 `observation.images.cam_high_rgb`）
- `meta/`：
  - `info.json`：列名/形状/视频编码等信息（例如 AV1 编码、分辨率、FPS）
  - `tasks.jsonl`：任务索引到文本的映射，形如 `{"task_index": int, "task": "..."}`
- `annotations/`（仅 `RoboCOIN_to_jsonl.py` 可选）：
  - `subtask_annotations.jsonl`：`subtask_index` → `subtask` 文本
  - `scene_annotations.jsonl`：`scene_index` → `scene` 文本

## 安装依赖
- Python 包：
  ```
  pip install -U pandas pyarrow opencv-python tqdm scikit-learn transformers scipy
  ```
- FFmpeg（用于视频解码与 AV1 回退）：
  ```
  sudo apt-get update && sudo apt-get install -y ffmpeg
  ```
  或 Conda：
  ```
  conda install -c conda-forge ffmpeg
  ```

## 运行示例

> 建议在项目根目录或 `data_process` 目录下运行以下命令。
- RoboCOIN/CoRobot 数据集转换：
  ```
  python RoboCOIN_to_jsonl.py \
    --data_path /home/kemove/robotics-data-processor/corobot2train_format/data_process/CoRobot \
    --output_data_path /home/kemove/robotics-data-processor/corobot2train_format/data_process/jsonl/CoRobot \
    --chunk 30 --padding 0
  ```
  可选注释路径（默认 `<data_path>/annotations`）：
  ```
  python RoboCOIN_to_jsonl.py \
    --data_path /path/to/CoRobot \
    --output_data_path /path/to/jsonl/CoRobot \
    --annotation_path /path/to/CoRobot/annotations
  ```

- Lerobot 数据集转换：
  ```
  python lerobot_to_jsonl.py \
    --data_path /home/kemove/robotics-data-processor/corobot2train_format/data_process/lerobot/basket_storage_banana \
    --output_data_path /home/kemove/robotics-data-processor/corobot2train_format/data_process/jsonl/basket_storage_banana \
    --chunk 30 --padding 0
  ```

## 脚本参数
- 通用：
  - `--data_path`：输入数据根目录
  - `--output_data_path`：输出目录
  - `--padding`：分块末尾补帧（默认 0）
  - `--chunk`：动作分块长度（默认 30）
- 仅 `RoboCOIN_to_jsonl.py`：
  - `--annotation_path`：注释目录（默认 `<data_path>/annotations`）

## 输出内容
- 归一化参数：`<output_data_path>/norm_para.json`
- 帧图像：`<output_data_path>/images/<uuid>/<view>_<frame_index>.jpg`
- 转换结果：`<output_data_path>/train_data.jsonl`
  - 样本字段（示例）：
    - `sample_id`：`<robot_type>_<task_index>_<episode_index>_<frame_index>`
    - `image`：三视角图片路径数组（按真实帧号命名）
    - `state`：`eepose`（xyz+6D+gripper，去掉末帧对齐）、`qpos`（关节+gripper，去掉末帧）
    - `action`：`eepose`、`qpos` 的 delta
    - `action_eepose_token`、`action_qpos_token`：FAST tokenizer 输出
    - `conversations`：训练用 prompt 与占位 `<action_token>`

### RoboCOIN 帧级注释（仅 `RoboCOIN_to_jsonl.py`）
- `annotation.subtask_annotation`：从 Parquet 当前帧的编码（若为数组取首元素），用 `subtask_annotations.jsonl` 映射为文本
- `annotation.scene_annotation`：从 Parquet 当前帧的编码（若为数组取首元素），用 `scene_annotations.jsonl` 映射为文本
- 已按需求移除其他非检索的状态数组与离散标签（如 `eef_*_state`、`gripper_*_state`、`eef_*`、`gripper_*`）

## 视频解码与帧导出
- 默认使用 OpenCV；如遇 AV1 或中途失败，自动回退 FFmpeg 软件解码：
  - 禁用硬件加速：`-hwaccel none`
  - 滤镜：`trim=start_frame=...:end_frame=...,scale=640:480,setpts=N/FRAME_RATE/TB`
- 图片命名统一为 `<view>_<frame_index>.jpg`，以确保与时间对齐

## 常见问题
- 帧导出失败：确认 FFmpeg 已安装且支持 AV1（建议 `libdav1d`）。旧版 FFmpeg 可能无法解码某些 AV1 封装
- JSON 序列化错误：脚本已将 `numpy` 类型统一转换为可序列化类型，如仍报错请检查新增字段是否需要 `.tolist()` 处理
- 任务映射不生效：检查 `meta/tasks.jsonl` 与 Parquet 的 `task_index` 是否一致

## 维护建议
- 不同数据集的视角命名可能不同，如需自动发现可在脚本中扩展按 `videos/chunk-XXX` 子目录枚举视角
- 如需在 `lerobot_to_jsonl.py` 中对齐到真实 `frame_index` 命名或加入注释合并，可参考 `RoboCOIN_to_jsonl.py` 的实现模式
## 示例 JSON 条目

以下为 `train_data.jsonl` 的示例条目（字段仅用于演示，路径和数值以实际运行为准）：

```json
{
  "sample_id": "agilex_cobot_decoupled_magic_0_0_40",
  "raw_task": "the left gripper grasp one corner of the bag, the right gripper pull the green zipper, the left gripper put down the bag.",
  "task": "the left gripper grasp one corner of the bag, the right gripper pull the green zipper, the left gripper put down the bag.",
  "image": [
    "/.../images/agilex_cobot_decoupled_magic_0_0/observation_images_cam_high_rgb_40.jpg",
    "/.../images/agilex_cobot_decoupled_magic_0_0/observation_images_cam_left_wrist_rgb_40.jpg",
    "/.../images/agilex_cobot_decoupled_magic_0_0/observation_images_cam_right_wrist_rgb_40.jpg"
  ],
  "action_eepose_token": [[339, 282, 674, ...]],
  "action_qpos_token": [[282, 319, 348, ...]],
  "state": {
    "eepose": [[...]],
    "qpos": [[...]]
  },
  "action": {
    "eepose": [[...]],
    "qpos": [[...]]
  },
  "annotation": {
    "subtask_annotation": "Pick up the transparent plastic bag with the left gripper",
    "scene_annotation": "The big zipper is positioned at the center of the image."
  },
  "conversations": [
    {"from": "human", "value": "You are controlling a dual-arm robot..."},
    {"from": "gpt", "value": "<action_token>"}
  ]
}
```

## 许可证

本目录下脚本为项目内部工具，除非另行声明，遵循与主仓库一致的授权策略。

