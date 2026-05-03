from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cv2
import numpy as np
from sklearn.cluster import KMeans
from itertools import chain, combinations
import os
import shutil
import uuid

# =========================================================================
# 1. 框架初始化与配置
# =========================================================================
app = FastAPI(title="Mouse Tracking API", description="K-means 动态目标边界跟踪 MVP")

# 【添加跨域中间件】
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],
)

# 【定义临时文件夹】
TEMP_UPLOAD_DIR = "temp_uploads"
TEMP_RESULT_DIR = "temp_results"
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)
os.makedirs(TEMP_RESULT_DIR, exist_ok=True)

# 【网页入口：让后端直接吐出你的前端网页】
@app.get("/")
async def serve_webpage():
    # 确保你的 index.html 和 main.py 在同一个文件夹里
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

# 保留你原代码中的部分高级算法常量 (后端写死，不暴露给前端以简化 MVP)
ENABLE_TOP_K_COMBINATIONS = 1
TOP_K_LIMIT = 2
ENABLE_HIERARCHICAL_CLUSTERING = 1
SUB_K_CLUSTERS = 2
SUB_DIST_PRIORITY = 0.1
COLOR_AVG_MODE = 2
SCALE_FACTOR = 1  # 在后端处理时无需放大画面，保持 1:1 提高处理速度

# =========================================================================
# 2. 核心算法类与函数 (从你的 KAB8.py 移植，并清理了全局交互变量)
# =========================================================================
class FrameCluster:
    def __init__(self, frame, k, dist_priority, enable_reclustering=1):
        self.original = frame
        self.h, self.w = frame.shape[:2]
        self.k = k 
        self.enable_reclustering = enable_reclustering
        
        y_grid, x_grid = np.mgrid[0:self.h, 0:self.w]
        self.x_norm = x_grid.flatten() / (self.w - 1) if self.w > 1 else x_grid.flatten()
        self.y_norm = y_grid.flatten() / (self.h - 1) if self.h > 1 else y_grid.flatten()
        
        if len(frame.shape) == 3: 
            self.pixels = frame.reshape(-1, 3).astype(float) / 255.0
        else: 
            self.pixels = frame.reshape(-1, 1).astype(float) / 255.0
            
        w_s_1 = dist_priority
        w_c_1 = 1.0 - dist_priority
        
        features_1 = np.column_stack([self.pixels * w_c_1, self.x_norm * w_s_1, self.y_norm * w_s_1])
        
        self.kmeans_1 = KMeans(n_clusters=k, n_init=10, random_state=42)
        self.labels_flat = self.kmeans_1.fit_predict(features_1)
        
        if ENABLE_HIERARCHICAL_CLUSTERING == 1:
            self._run_sub_clustering()
            
        self.labels_map = self.labels_flat.reshape(self.h, self.w)
        self._generate_props_and_vis()

        if self.enable_reclustering == 1:
            # 简化：二次聚类的参数直接跟第一次一致，或者设定默认值
            self._run_re_clustering(max(2, k-1), dist_priority * 0.8)

    def _compute_avg_color(self, mask):
        if not np.any(mask): return np.zeros(3) if len(self.original.shape)==3 else np.array([0])
        pixels = self.original[mask] 
        pixels_f = pixels.astype(float)
        if COLOR_AVG_MODE == 1: return np.mean(pixels_f, axis=0)
        elif COLOR_AVG_MODE == 2: return np.median(pixels_f, axis=0)
        else: return np.mean(pixels_f, axis=0)

    def _run_sub_clustering(self):
        min_brightness = float('inf')
        darkest_label = -1
        for i in range(self.k):
            mask = (self.labels_flat == i)
            if not np.any(mask): continue
            avg_val = np.mean(self.pixels[mask]) 
            if avg_val < min_brightness:
                min_brightness, darkest_label = avg_val, i
        if darkest_label == -1: return

        mask_dark = (self.labels_flat == darkest_label)
        indices_dark = np.where(mask_dark)[0]
        if len(indices_dark) < SUB_K_CLUSTERS * 2: return 
        
        w_s_2 = SUB_DIST_PRIORITY
        w_c_2 = 1.0 - SUB_DIST_PRIORITY
        pixels_sub = self.pixels[indices_dark]
        x_sub = self.x_norm[indices_dark]
        y_sub = self.y_norm[indices_dark]
        features_2 = np.column_stack([pixels_sub * w_c_2, x_sub * w_s_2, y_sub * w_s_2])
        
        kmeans_2 = KMeans(n_clusters=SUB_K_CLUSTERS, n_init=10, random_state=42)
        sub_labels = kmeans_2.fit_predict(features_2)
        
        final_sub_ids = np.zeros_like(sub_labels)
        final_sub_ids[sub_labels == 0] = darkest_label
        for i in range(1, SUB_K_CLUSTERS):
            final_sub_ids[sub_labels == i] = self.k + (i - 1)
        self.labels_flat[indices_dark] = final_sub_ids
        self.total_k = self.k + SUB_K_CLUSTERS - 1
    
    def _run_re_clustering(self, k, dist_priority):
        clean_pixels = self.vis_img.reshape(-1, 3).astype(float) / 255.0
        w_s_re = dist_priority
        w_c_re = 1.0 - dist_priority
        features_re = np.column_stack([clean_pixels * w_c_re, self.x_norm * w_s_re, self.y_norm * w_s_re])
        
        kmeans_re = KMeans(n_clusters=k, n_init=10, random_state=42)
        new_labels = kmeans_re.fit_predict(features_re)
        
        self.labels_flat = new_labels
        self.labels_map = self.labels_flat.reshape(self.h, self.w)
        self.k = k 
        self.total_k = k 
        self._generate_props_and_vis()

    def _generate_props_and_vis(self):
        if not hasattr(self, 'total_k'): self.total_k = self.k
        self.vis_img = np.zeros_like(self.original)
        if len(self.original.shape) == 2: self.vis_img = cv2.cvtColor(self.vis_img, cv2.COLOR_GRAY2BGR)
        self.cluster_props = {} 
        unique_labels = np.unique(self.labels_flat)
        for i in unique_labels:
            mask = (self.labels_map == i)
            if not np.any(mask): continue
            avg_color = self._compute_avg_color(mask.astype(bool))
            if len(self.original.shape) == 3: self.vis_img[mask] = avg_color
            else:
                c = int(avg_color[0]) if isinstance(avg_color, (list, np.ndarray)) else int(avg_color)
                self.vis_img[mask] = (c, c, c)
            coords = np.argwhere(mask)
            center_y, center_x = coords.mean(axis=0)
            norm_center = np.array([center_y / self.h, center_x / self.w])
            norm_color = np.array(avg_color) / 255.0
            if len(norm_color) == 1: norm_color = np.repeat(norm_color, 3)
            self.cluster_props[i] = {'norm_avg_color': norm_color, 'norm_center': norm_center, 'mask': mask}
        if len(unique_labels) > 0: self.total_k = int(np.max(unique_labels)) + 1
        else: self.total_k = self.k

    def get_combined_props(self, cluster_indices):
        if not cluster_indices: return None
        combined_mask = np.zeros((self.h, self.w), dtype=bool)
        for idx in cluster_indices:
            if idx in self.cluster_props: combined_mask |= self.cluster_props[idx]['mask']
        if not np.any(combined_mask): return None
        avg_color = self._compute_avg_color(combined_mask)
        norm_color = np.array(avg_color) / 255.0
        if len(norm_color) == 1: norm_color = np.repeat(norm_color, 3)
        coords = np.argwhere(combined_mask)
        center_y, center_x = coords.mean(axis=0)
        norm_center = np.array([center_y / self.h, center_x / self.w])
        return {'norm_avg_color': norm_color, 'norm_center': norm_center, 'mask': combined_mask.astype(np.uint8) * 255}

def get_search_combinations(total_k, cluster_obj, target_props=None, track_dist_priority=0.485):
    existing_indices = [i for i in range(total_k) if i in cluster_obj.cluster_props]
    if ENABLE_TOP_K_COMBINATIONS == 0 or target_props is None:
        return chain.from_iterable(combinations(existing_indices, r) for r in range(1, len(existing_indices)+1))
    single_scores = []
    for i in existing_indices:
        props = cluster_obj.get_combined_props([i])
        if props:
            score = calculate_track_score(props, target_props, track_dist_priority)
            single_scores.append((i, score))
    single_scores.sort(key=lambda x: x[1])
    candidate_pool_size = max(TOP_K_LIMIT * 3, 5) 
    top_candidates = [x[0] for x in single_scores[:candidate_pool_size]]
    return chain.from_iterable(combinations(top_candidates, r) for r in range(1, TOP_K_LIMIT + 1))

def calculate_track_score(props_new, props_old, dist_priority):
    w_pos = dist_priority
    w_col = 1.0 - dist_priority
    dist_pos = np.linalg.norm(props_new['norm_center'] - props_old['norm_center'])
    dist_col = np.linalg.norm(props_new['norm_avg_color'] - props_old['norm_avg_color'])
    return w_pos * dist_pos + w_col * dist_col

def find_main_blob_center(binary_mask, prev_center):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None, prev_center 
    best_center = prev_center
    best_cnt = None
    min_dist = float('inf')
    for cnt in contours:
        M = cv2.moments(cnt)
        if M["m00"] == 0: continue
        cX, cY = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        curr_center = np.array([cX, cY])
        dist = np.linalg.norm(curr_center - prev_center)
        if dist < min_dist:
            min_dist, best_center, best_cnt = dist, curr_center, cnt
    return best_cnt, best_center

# =========================================================================
# 3. FastAPI Web 接口定义
# =========================================================================
class ProcessConfig(BaseModel):
    video_filename: str
    target_x: int            
    target_y: int            
    k_clusters: int = 4
    enable_reclustering: int = 1
    cluster_dist_priority: float = 0.3
    track_dist_priority: float = 0.485

@app.post("/upload")
async def upload_and_get_first_frame(file: UploadFile = File(...)):
    try:
        unique_id = str(uuid.uuid4())
        file_ext = os.path.splitext(file.filename)[1]
        save_filename = f"{unique_id}{file_ext}"
        video_path = os.path.join(TEMP_UPLOAD_DIR, save_filename)
        
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        
        if not ret: raise HTTPException(status_code=400, detail="无法读取视频文件")
            
        frame_filename = f"{unique_id}_frame0.jpg"
        frame_path = os.path.join(TEMP_UPLOAD_DIR, frame_filename)
        cv2.imwrite(frame_path, frame)
        
        return JSONResponse(content={
            "message": "上传成功",
            "video_filename": save_filename,
            "frame_image_url": f"/download_frame/{frame_filename}"
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download_frame/{filename}")
async def get_frame(filename: str):
    return FileResponse(os.path.join(TEMP_UPLOAD_DIR, filename))

@app.post("/process")
async def process_video(config: ProcessConfig):
    video_path = os.path.join(TEMP_UPLOAD_DIR, config.video_filename)
    output_filename = f"result_{config.video_filename}"
    output_path = os.path.join(TEMP_RESULT_DIR, output_filename)
    
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="找不到视频文件")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h)) 
    
    ret, frame = cap.read()
    if not ret:
        raise HTTPException(status_code=400, detail="视频读取失败")

    cluster_obj = FrameCluster(frame, config.k_clusters, config.cluster_dist_priority, config.enable_reclustering)
    
    clicked_label = cluster_obj.labels_map[config.target_y, config.target_x]
    curr_target_yellow = cluster_obj.get_combined_props([clicked_label])
    if not curr_target_yellow:
        raise HTTPException(status_code=400, detail="所选区域无效，请重新选择")
        
    M = cv2.moments(curr_target_yellow['mask'])
    if M["m00"] != 0:
        curr_center_green = np.array([int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])])
    else:
        curr_center_green = np.array([w//2, h//2])

    frame_draw = frame.copy()
    best_cnt_0, _ = find_main_blob_center(curr_target_yellow['mask'], curr_center_green)
    if best_cnt_0 is not None:
        cv2.drawContours(frame_draw, [best_cnt_0], -1, (0, 255, 0), 1)
    out.write(frame_draw)
    
    frame_count = 0
    # MVP 测试版：如果你想跑完整的视频，把下面这行 MAX_FRAMES 改得大一点（比如 9999）
    MAX_FRAMES = 100 
    
    while True:
        ret, frame = cap.read()
        if not ret or frame_count > MAX_FRAMES:
            break
            
        cluster_obj = FrameCluster(frame, config.k_clusters, config.cluster_dist_priority, config.enable_reclustering)
        
        best_score = float('inf')
        best_props = None
        search_combs = get_search_combinations(cluster_obj.total_k, cluster_obj, curr_target_yellow, config.track_dist_priority)
        
        for comb in search_combs:
            props = cluster_obj.get_combined_props(comb)
            if props is None: continue
            score = calculate_track_score(props, curr_target_yellow, config.track_dist_priority)
            if score < best_score:
                best_score, best_props = score, props
        
        if best_props:
            curr_target_yellow = best_props
            binary_mask = best_props['mask']
        else:
            binary_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            
        best_cnt, new_center = find_main_blob_center(binary_mask, curr_center_green)
        
        frame_draw = frame.copy()
        if best_cnt is not None:
            cv2.drawContours(frame_draw, [best_cnt], -1, (0, 255, 0), 1)
            curr_center_green = new_center
            
        out.write(frame_draw)
        frame_count += 1
        
    cap.release()
    out.release()
    
    return FileResponse(
        path=output_path, 
        media_type='video/x-msvideo', 
        filename="tracked_result.avi"
    )