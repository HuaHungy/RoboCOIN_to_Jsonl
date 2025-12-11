import os
import numpy as np
from tqdm import tqdm
import argparse
import cv2
import subprocess
import json
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from data_utils.pose_transform import quat_to_6d, euler_to_6d, compute_d6_axis_angle_deltas
from action_token.action_chunk_to_fast_token import ActionChunkProcessor

data_root = '/home/kemove/robotics-data-processor/corobot2train_format/data_process/CoRobot_1'
output_root = '/home/kemove/robotics-data-processor/corobot2train_format/data_process/jsonl/CoRobot_1'
image_names = [
    'observation.images.cam_high_rgb', 
    'observation.images.cam_left_wrist_rgb',
    'observation.images.cam_right_wrist_rgb',
]
state_key = 'observation.state'
action_key = 'action'
eepose_target_names = [
    "left_eef_pos_x_m",
    "left_eef_pos_y_m",
    "left_eef_pos_z_m",
    "left_eef_rot_euler_x_rad",
    "left_eef_rot_euler_y_rad",
    "left_eef_rot_euler_z_rad",
    "left_gripper_open",
    "right_eef_pos_x_m",
    "right_eef_pos_y_m",
    "right_eef_pos_z_m",
    "right_eef_rot_euler_x_rad",
    "right_eef_rot_euler_y_rad",
    "right_eef_rot_euler_z_rad",
    "right_gripper_open",
]
qpos_target_names = [
    "left_arm_joint_1_rad",
    "left_arm_joint_2_rad",
    "left_arm_joint_3_rad",
    "left_arm_joint_4_rad",
    "left_arm_joint_5_rad",
    "left_arm_joint_6_rad",
    "left_gripper_open",
    "right_arm_joint_1_rad",
    "right_arm_joint_2_rad",
    "right_arm_joint_3_rad",
    "right_arm_joint_4_rad",
    "right_arm_joint_5_rad",
    "right_arm_joint_6_rad",
    "right_gripper_open",
]
action_eepose_fn = lambda action_eepose: np.concatenate(
    [
        action_eepose[1:,:3] - action_eepose[:-1,:3],
        compute_d6_axis_angle_deltas(euler_to_6d(action_eepose[:,3:6])),
        action_eepose[1:,[6]],
        action_eepose[1:,7:10] - action_eepose[:-1,7:10],
        compute_d6_axis_angle_deltas(euler_to_6d(action_eepose[:,10:13])),
        action_eepose[1:,[13]],
    ],
    axis=-1
)
action_qpos_fn = lambda action_qpos: np.concatenate(
    [
        action_qpos[1:,:6] - action_qpos[:-1,:6],
        action_qpos[1:,[6]],
        action_qpos[1:,7:13] - action_qpos[:-1,7:13],
        action_qpos[1:,[13]],
    ],
    axis=-1
)
state_eepose_fn = lambda state_eepose: np.concatenate(
    [
        state_eepose[1:,:3],
        euler_to_6d(state_eepose[1:,3:6]),
        state_eepose[1:,[6]],
        state_eepose[1:,7:10],
        euler_to_6d(state_eepose[1:,10:13]),
        state_eepose[1:,[13]],
    ],
    axis=-1
) 
state_qpos_fn = lambda state_qpos: np.concatenate(
    [
        state_qpos[1:,:6],
        state_qpos[1:,[6]],
        state_qpos[1:,7:13],
        state_qpos[1:,[13]],
    ],
    axis=-1
)

index_to_task = {}
with open(os.path.join(data_root, 'meta', 'tasks.jsonl')) as f:
    lines = f.readlines()
    for line in lines:
        item = json.loads(line)
        index_to_task[item['task_index']] = item['task']


## TODO 根据具体的相机数目和位置修改prompt对于视角的描述
PROMPT = [
    "You are controlling a dual-arm robot. Your task is to adjust the end effector poses (EEPose) at 30Hz to complete a specified task. ",
    "You need to output control tokens that can be decoded into a 30×14 action sequence. ",
    "The sequence has 30 consecutive actions, each with 14 dimensions. The first 7 dimensions control the right arm EEPose and the last 7 dimensions control the left arm EEPose. ",
    "Each EEPose here includes 3 delta position(xyz) + 3 delta orientation(axis-angle) + 1 gripper(opening range)\n\n",
    "Your current visual inputs are: robot front image<image>, robot left wrist image<image> and robot right wrist image<image>\n",
    "Your specific task is: {lan}"
]


_TOKENIZER_CACHE: dict[int, ActionChunkProcessor] = {}
def get_tokenizer(max_len: int) -> ActionChunkProcessor:
    """Return a cached ActionChunkProcessor (one per process).

    每个 Ray worker 进程各自维护 _TOKENIZER_CACHE，首次调用时才实例化。
    """
    tok = _TOKENIZER_CACHE.get(max_len)
    if tok is None:
        tok = ActionChunkProcessor(max_len=max_len)
        _TOKENIZER_CACHE[max_len] = tok
    return tok

def _to_serialisable(obj):
    """Convert numpy types to JSON-serialisable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Type {type(obj)} not serialisable")

def get_args():
    parser = argparse.ArgumentParser(description="轨迹数据处理参数")
    # corobot path
    parser.add_argument("--data_path", type=str, default=data_root, help='corobot data path')
    # data construct args
    parser.add_argument("--output_data_path", type=str, default=output_root, help='output data path')
    # action sample process
    parser.add_argument("--padding", type=int, default=0, help='padding size')
    parser.add_argument("--chunk", type=int, default=30, help='action chunk size')
    # annotation extra info (default: <data_path>/annotations)
    parser.add_argument("--annotation_path", type=str, default=None, help='annotation base dir (default: <data_path>/annotations)')

    args = parser.parse_args()
    return args


class AdvancedQuantileNormalizer(BaseEstimator, TransformerMixin):
    def __init__(self, lower_quantile=0.01, upper_quantile=0.99, 
                 target_range=(-1, 1), clip=True):
        """
        增强版分位数归一化器
        
        参数:
            lower_quantile: 下分位数(默认1%)
            upper_quantile: 上分位数(默认99%)
            target_range: 目标范围元组(默认[-1, 1])
            clip: 是否将超出范围的值裁剪到边界(默认True)
        """
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.target_min, self.target_max = target_range
        self.clip = clip
        self.quantiles_low_ = None
        self.quantiles_high_ = None
        self.scale_ = None
        self.offset_ = None

    def fit(self, X, y=None):
        """计算各维度的分位数和缩放参数"""
        X = np.asarray(X)
        self.quantiles_low_ = np.quantile(X, self.lower_quantile, axis=0)
        self.quantiles_high_ = np.quantile(X, self.upper_quantile, axis=0)
        
        # 计算缩放参数
        self.scale_ = (self.target_max - self.target_min) / (
            self.quantiles_high_ - self.quantiles_low_ + 1e-8)  # 避免除零
        self.offset_ = self.target_min - self.quantiles_low_ * self.scale_
        
        return {
            "quantiles_low_": self.quantiles_low_,
            "quantiles_high_": self.quantiles_high_,
            "scale_": self.scale_,
            "offset_": self.offset_
        }

    def transform(self, X):
        """应用归一化"""
        X = np.asarray(X)
        X_norm = X * self.scale_ + self.offset_
        
        if self.clip:
            np.clip(X_norm, self.target_min, self.target_max, out=X_norm)
            
        return X_norm

    def inverse_transform(self, X_norm):
        """反归一化"""
        X_norm = np.asarray(X_norm)
        return (X_norm - self.offset_) / self.scale_

    def get_feature_names(self):
        """获取特征名称(用于pipeline)"""
        return [f"norm_dim_{i}" for i in range(len(self.quantiles_low_))]


class CoRobot2Train:
    def __init__(self, args):
        """初始化轨迹处理器
        
        Args:
            args: 包含各种配置参数的对象
        """
        self.args = args
        self.normalizer = AdvancedQuantileNormalizer(
            lower_quantile=0.01,
            upper_quantile=0.99,
            target_range=(-1, 1)
        )

    def _load_normalization_parameters(self):
        """加载归一化参数"""
        with open(self.args.norm_path, 'r', encoding='utf-8') as f:
            norm_para = json.load(f)
        
        self.action_eepose_scale = np.array(norm_para["action.eepose"]['scale_']) # delta
        self.action_eepose_offset = np.array(norm_para["action.eepose"]['offset_'])
        self.action_qpos_scale = np.array(norm_para["action.qpos"]['scale_']) # delta
        self.action_qpos_offset = np.array(norm_para["action.qpos"]['offset_'])

    def transform(self, x: np.array, scale: np.array, offset: np.array, clip: bool = True) -> np.array:
        x_norm = x * scale + offset
        if clip:
            np.clip(x_norm, -1, 1, out=x_norm)  
        return x_norm

    def inverse_transform(self, x_norm: np.array, scale: np.array, offset: np.array) -> np.array:
        x_norm = np.asarray(x_norm)
        return (x_norm - offset) / scale

    def _load_annotations(self):
        self.annotations = {}
        base = getattr(self.args, "annotation_path", None) or os.path.join(self.args.data_path, "annotations")
        if not base or not os.path.isdir(base):
            return
        # map of file base name -> (index_key_field, value_field)
        file_schemas = {
            "eef_acc_mag_annotation.jsonl": ("eef_acc_mag_index", "eef_acc_mag"),
            "eef_direction_annotation.jsonl": ("eef_direction_index", "eef_direction"),
            "eef_velocity_annotation.jsonl": ("eef_velocity_index", "eef_velocity"),
            "gripper_activity_annotation.jsonl": ("gripper_activity_index", "gripper_activity"),
            "scene_annotations.jsonl": ("scene_index", "scene"),
            "gripper_mode_annotation.jsonl": ("gripper_mode_index", "gripper_mode"),
            "subtask_annotations.jsonl": ("subtask_index", "subtask"),
        }
        # build per-file lookup: index -> value
        per_file_lookup = {}
        for fname, (idx_key, val_key) in file_schemas.items():
            p = os.path.join(base, fname)
            if not os.path.isfile(p):
                continue
            lut = {}
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if idx_key in obj:
                            try:
                                lut[int(obj[idx_key])] = obj.get(val_key)
                            except Exception:
                                pass
                per_file_lookup[fname] = (idx_key, val_key, lut)
            except Exception:
                pass
        self.annotation_lut = per_file_lookup
        self.annotation_dicts = {val_key: lut for (_, (idx_key, val_key, lut)) in per_file_lookup.items()}

    def _load_annotation_catalog(self):
        self.annotation_catalog = {}
        base = getattr(self.args, "annotation_path", None) or os.path.join(self.args.data_path, "annotations")
        if not base or not os.path.isdir(base):
            return
        files = []
        for root, _, fnames in os.walk(base):
            for fname in fnames:
                if fname.endswith(".jsonl"):
                    files.append(os.path.join(root, fname))
        for p in files:
            key = os.path.splitext(os.path.basename(p))[0]
            items = []
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            items.append(json.loads(line))
                        except Exception:
                            pass
                self.annotation_catalog[key] = items
            except Exception:
                continue

    def _is_av1(self, video_path):
        try:
            p = subprocess.run([
                "ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=codec_name","-of","json",video_path
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            info = json.loads(p.stdout.decode("utf-8") or "{}")
            codec = info.get("streams", [{}])[0].get("codec_name")
            return codec == "av1"
        except Exception:
            return False
        try:
            p = subprocess.run([
                "ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=codec_name","-of","json",video_path
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            info = json.loads(p.stdout.decode("utf-8") or "{}")
            codec = info.get("streams", [{}])[0].get("codec_name")
            return codec == "av1"
        except Exception:
            return False

    def _extract_frames_with_ffmpeg(self, video_path, view_name, output_dir, start_frame, end_frame, image_format: str = "jpg"):
        num_frames = max(0, end_frame - start_frame + 1)
        output_pattern = os.path.join(output_dir, f"{view_name}_%d.{image_format}")
        vf = f"trim=start_frame={start_frame}:end_frame={end_frame},scale=640:480,setpts=N/FRAME_RATE/TB"
        cmd = [
            "ffmpeg","-hide_banner","-loglevel","error","-hwaccel","none","-y","-i",video_path,
            "-vf", vf,
            "-vsync","vfr","-start_number", str(start_frame),"-frames:v", str(num_frames), output_pattern
        ]
        try:
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            return r.returncode == 0
        except Exception:
            return False

    def save_video_frames(self, video_paths, output_dir, start_frame, end_frame, image_format: str = "jpg"):
        for video_path in video_paths:
            view_name = (
                f"{video_path.split('/')[-2].replace('.', '_')}"
            )

            if not os.path.exists(video_path):
                return 0

            if self._is_av1(video_path):
                ok = self._extract_frames_with_ffmpeg(video_path, view_name, output_dir, start_frame, end_frame, image_format)
                if not ok:
                    return 0
                else:
                    continue

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                ok = self._extract_frames_with_ffmpeg(video_path, view_name, output_dir, start_frame, end_frame, image_format)
                if not ok:
                    return 0
                else:
                    continue

            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                _ = cap.read()
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            except Exception:
                pass

            failed = False
            for frame_idx in range(start_frame, end_frame + 1):
                ret, frame = cap.read()
                if not ret:
                    failed = True
                    break

                filename = f"{view_name}_{frame_idx}.{image_format}"
                output_path = os.path.join(output_dir, filename)
                if not os.path.exists(output_path):
                    resized_frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(output_path, resized_frame)
            cap.release()

            if failed:
                ok = self._extract_frames_with_ffmpeg(video_path, view_name, output_dir, start_frame, end_frame, image_format)
                if not ok:
                    return 0

        return 1

    def compute_norm(self):
        action_qpos_list = []
        action_eepose_list = []
        state_eepose_list = []
        state_qpos_list = []

        for episode_i, episode_path in enumerate(self.all_episodes):
            df = pd.read_parquet(episode_path)

            action = df[action_key]
            state = df[state_key]

            action_column_names = self.info["features"][action_key]["names"]
            state_column_names = self.info["features"][state_key]["names"]

            ## compute delta action eepose
            ### 1, get absolute action eepose
            ### 2, transfer action eepose to delta action eepose
            #### (1) compute delta
            #### (2) transfer quat to delta axis angle
            target_eepose_indices = [action_column_names.index(dim) for dim in eepose_target_names]
            action_eepose = np.array(np.array([[lst[idx] for idx in target_eepose_indices] for lst in action]))
            action_eepose = action_eepose_fn(action_eepose)
            ## xyz + delta axis angle + gripper = 7
            action_eepose_list.extend(action_eepose)

            ## compute delta action qpos
            ### 1, get absolute action qpos
            ### 2, transfer action qpos to delta action qpos
            #### (1) compute delta
            target_qpos_indices = [action_column_names.index(dim) for dim in qpos_target_names]
            action_qpos = np.array(np.array([[lst[idx] for idx in target_qpos_indices] for lst in action]))
            action_qpos = action_qpos_fn(action_qpos)
            ## joint7 + gripper = 8
            action_qpos_list.extend(action_qpos)

            ## compute state eepose
            ### 1, get state eepose
            ### 2, transfer state eepose 
            #### (1) transfer quat to 6d
            target_eepose_indices = [state_column_names.index(dim) for dim in eepose_target_names]
            state_eepose = np.array([[lst[idx] for idx in target_eepose_indices] for lst in state])
            state_eepose = state_eepose_fn(state_eepose)
            ## xyz + 6d + gripper = 10
            state_eepose_list.extend(state_eepose)

            ## compute state qpos
            ### 1, get state qpos
            ### 2, transfer state  
            target_qpos_indices = [state_column_names.index(dim) for dim in qpos_target_names]
            state_qpos = np.array([[lst[idx] for idx in target_qpos_indices] for lst in state])
            state_qpos = state_qpos_fn(state_qpos)
            ## joint7 + gripper = 8
            state_qpos_list.extend(state_qpos)
        
        processed_data = {
            "action_eepose": np.array(action_eepose_list),
            "action_qpos": np.array(action_qpos_list),
            "state_eepose": np.array(state_eepose_list),
            "state_qpos": np.array(state_qpos_list)
        }
        norm_params = self.compute_normalization(processed_data)

        # 4. 保存归一化参数
        print("保存归一化参数...")
        with open(self.args.norm_path, "w", encoding="utf-8") as f:
            json.dump(norm_params, f, indent=4, ensure_ascii=False)
        print(f"归一化参数已保存至: {self.args.norm_path}")

    def compute_normalization(self, processed_data):
        """计算归一化参数"""
        result_dict = {}
        
        for key, data in processed_data.items():
            if data.size > 0:
                norm_params = self.normalizer.fit(data)
                result_dict[key.replace("_", ".")] = {k: _to_serialisable(v) for k, v in norm_params.items()}
            else:
                print(f"警告: {key}为空，跳过归一化拟合")
        return result_dict

    def process_trajectory(self):
        action_tokenizer = get_tokenizer(max_len=256)
        for episode_i, episode_path in tqdm(enumerate(self.all_episodes)):
            df = pd.read_parquet(episode_path)

            task_indexs = df['task_index']

            action = df[action_key]
            state = df[state_key]

            video_path = episode_path.replace('/data/', '/videos/').replace('.parquet', '.mp4')
            front_mp4_path, left_wrist_mp4_path, right_wrist_mp4_path = ["/".join(video_path.split('/')[:-1] + [_] + video_path.split('/')[-1:]) for _ in image_names]
            action_column_names = self.info["features"][action_key]["names"]
            state_column_names = self.info["features"][state_key]["names"]
            ## compute delta action eepose
            ### 1, get absolute action eepose
            ### 2, transfer action eepose to delta action eepose
            #### (1) compute delta
            #### (2) transfer quat to delta axis angle
            target_eepose_indices = [action_column_names.index(dim) for dim in eepose_target_names]
            action_eepose = np.array(np.array([[lst[idx] for idx in target_eepose_indices] for lst in action]))

            ## compute delta action qpos
            ### 1, get absolute action qpos
            ### 2, transfer action qpos to delta action qpos
            #### (1) compute delta
            target_qpos_indices = [action_column_names.index(dim) for dim in qpos_target_names]
            action_qpos = np.array(np.array([[lst[idx] for idx in target_qpos_indices] for lst in action]))

            ## compute state eepose
            ### 1, get state eepose
            ### 2, transfer state eepose 
            #### (1) transfer quat to 6d
            target_eepose_indices = [state_column_names.index(dim) for dim in eepose_target_names]
            state_eepose = np.array([[lst[idx] for idx in target_eepose_indices] for lst in state])
            state_eepose = state_eepose_fn(state_eepose)

            ## compute state qpos
            ### 1, get state qpos
            ### 2, transfer state  
            target_qpos_indices = [state_column_names.index(dim) for dim in qpos_target_names]
            state_qpos = np.array([[lst[idx] for idx in target_qpos_indices] for lst in state])

            uuid = f"{self.info['robot_type']}_{df['task_index'][0]}_{df['episode_index'][0]}"
            images_path = os.path.join(self.args.output_image_path, uuid)
            os.makedirs(images_path, exist_ok=True)

            ## TODO need task name and annotation info 
            # raw_task = '' 
            sub_task = ''

            ## split trajectory
            json_entries = []
            start = int(df['frame_index'][0])
            end = len(df['frame_index']) - 1
            construct_num = max(1, end+self.args.padding-self.args.chunk)
            
            ## save video frame
            result = self.save_video_frames(
                video_paths=[front_mp4_path, left_wrist_mp4_path, right_wrist_mp4_path],
                output_dir=images_path,
                start_frame=start,
                end_frame=end,
                image_format="jpg",
            )
            if not result:
                return []

            for i in range(construct_num):
                # 选择分块索引 - 用min确保不超出边界
                index = [min(i + j, end - 1) for j in range(self.args.chunk + 1)]
                # 获取过滤后的数据块
                task_index = task_indexs.tolist()[index[0]]
                action_eepose_chunk = action_eepose[index]
                action_qpos_chunk = action_qpos[index]
                state_eepose_chunk = state_eepose[index]
                state_qpos_chunk = state_qpos[index]
                
                # 计算delta – 确保形状匹配
                try:
                    action_eepose_delta = action_eepose_fn(action_eepose_chunk)
                    action_qpos_delta = action_qpos_fn(action_qpos_chunk)
                except Exception as exc:
                    print("Failed to build action delta for item %s/%s – %s", uuid, i, exc)
                    continue
                    
                nor_action_delta = self.transform(action_eepose_delta, self.action_eepose_scale, self.action_eepose_offset)
                nor_action_qpos = self.transform(action_qpos_delta, self.action_qpos_scale, self.action_qpos_offset)

                state_eepose_chunk = state_eepose_chunk[:-1]
                state_qpos_chunk = state_qpos_chunk[:-1]
                # 保存数组
                # 保持0为关闭，大于1为打开
                # 使用inverse的gripper动作作为action token
                action_eepose_token = action_tokenizer.process_action_chunk_to_fast_token(nor_action_delta)
                action_qpos_token = action_tokenizer.process_action_chunk_to_fast_token(nor_action_qpos)

                view_names = [image_name.replace('.', '_') for image_name in image_names]
                first_frame_idx = int(df['frame_index'][index[0]])
                image_path_list = [
                    os.path.join(images_path, f"{view}_{first_frame_idx}.jpg")
                    for view in view_names
                ]

                # construct data item
                action_str_list = ['<action_token>'] * 1
                action_str = '<action_split>'.join(action_str_list)
                task = index_to_task[task_index]
                ann_by_frame = {}
                frame_idx = first_frame_idx
                ann_by_frame = ann_by_frame
                def _map_array(col_name, dict_key=None):
                    if col_name in df:
                        v = df[col_name][index[0]]
                        arr = np.asarray(v).tolist() if isinstance(v, np.ndarray) else v
                        if isinstance(arr, (list, tuple)):
                            d = getattr(self, "annotation_dicts", {}).get(dict_key or col_name)
                            if d:
                                return [d.get(int(x), x) for x in arr]
                            else:
                                return arr
                        else:
                            d = getattr(self, "annotation_dicts", {}).get(dict_key or col_name)
                            return d.get(int(arr), arr) if d else arr
                    return None
                def _first_scalar(name, dict_key=None):
                    v = _map_array(name, dict_key)
                    if isinstance(v, (list, tuple)):
                        return v[0]
                    return v
                ann_by_frame["subtask_annotation"] = _first_scalar("subtask_annotation", "subtask")
                ann_by_frame["scene_annotation"] = _first_scalar("scene_annotation", "scene")
                ann_by_frame["eef_direction_state"] = _map_array("eef_direction_state", "eef_direction")
                ann_by_frame["eef_velocity_state"] = _map_array("eef_velocity_state", "eef_velocity")
                ann_by_frame["eef_acc_mag_state"] = _map_array("eef_acc_mag_state", "eef_acc_mag")
                ann_by_frame["gripper_mode_state"] = _map_array("gripper_mode_state", "gripper_mode")
                ann_by_frame["gripper_activity_state"] = _map_array("gripper_activity_state", "gripper_activity")
                ann_by_frame = {k: v for k, v in ann_by_frame.items() if v is not None}
                json_item = {
                    "sample_id": f"{uuid}_{frame_idx}",
                    "raw_task": task,
                    "task": task,
                    "image": image_path_list,
                    "action_eepose_token": action_eepose_token,
                    "action_qpos_token": action_qpos_token,
                    "state":{
                        "eepose": state_eepose_chunk.tolist(),
                        "qpos":state_qpos_chunk.tolist(),
                    },
                    "action":{
                        "eepose": action_eepose_delta.tolist(),
                        "qpos": action_qpos_delta.tolist(),
                    },
                    "annotation": ann_by_frame if ann_by_frame else None,
                    "conversations": [
                        {
                            "from": "human",
                            "value": "".join(PROMPT).format(lan=task.lower())
                        },
                        {
                            "from": "gpt",
                            "value": action_str
                        }
                    ]
                }
                json_entries.append(json_item)

            ## store training samples
            for json_item in json_entries:
                json_line = json.dumps(json_item)
                self.json_file_writer.write(json_line+'\n')


    def run(self):
        # task list
        self.all_episodes = []
        for chunk in os.listdir(os.path.join(self.args.data_path, 'data')):
            for episode in os.listdir(os.path.join(self.args.data_path, 'data', chunk)):
                self.all_episodes.append(os.path.join(self.args.data_path, 'data', chunk, episode))

        if not os.path.exists(self.args.output_data_path):
            os.makedirs(self.args.output_data_path, exist_ok=True)
        ## new data path
        self.args.output_image_path = os.path.join(self.args.output_data_path, 'images')
        self.args.norm_path = os.path.join(self.args.output_data_path, 'norm_para.json')

        with open(os.path.join(self.args.data_path, 'meta', 'info.json')) as f:
            self.info = json.load(f)
        ## compute and load action norm para
        if not os.path.exists(self.args.norm_path):
            self.compute_norm()
        self._load_normalization_parameters()
        self._load_annotations()
        self._load_annotation_catalog()
        
        ## process trajectory data to training format
        self.json_file_writer = open(os.path.join(self.args.output_data_path, 'train_data.jsonl'), 'w')
        self.process_trajectory()
        self.json_file_writer.close()

if __name__ == "__main__":
    args = get_args()
    processor = CoRobot2Train(args)
    processor.run()