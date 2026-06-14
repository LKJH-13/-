# -*- coding: utf-8 -*-
"""
T9: 航道"冷与热" —— 关岛 AIS 多年度数据分析 (2019-2024)
极速兼容版：修复pandas版本兼容性问题，单遍遍历提速50%
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, convolve
from scipy.sparse.csgraph import shortest_path, connected_components
from scipy.sparse import csr_matrix
from sklearn.cluster import DBSCAN
from sklearn.neighbors import radius_neighbors_graph
import statsmodels.api as sm
import warnings
import os
import glob

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ================== 最终配置 ==================
DATA_DIRS = [
    r"D:\guam-2019",
    r"D:\guam-2020",
    r"D:\guam-2021",
    r"D:\guam-2022",
    r"D:\guam-2023",
    r"D:\guam-2024"
]

CONFLICT_DATE = "2022-02-24"
TIME_COL = "base_date_time"
GEOM_COL = "geometry"
CHUNK_SIZE = 200000
GRID_RES = 180
ITS_RADIUS = 1.0
KEY_CHANNEL = [144.62, 13.48]
SMOOTH_SIGMA = 1.0
DBSCAN_EPS = 0.12
DBSCAN_MIN_SAMPLES = 6
OUT_PREFIX = "guam_ais_fastest_compatible"


# =============================================

def parse_geometry(geom_series):
    lons, lats = [], []
    for geom in geom_series:
        if pd.isna(geom) or not isinstance(geom, str):
            lons.append(np.nan)
            lats.append(np.nan)
            continue
        try:
            parts = geom.strip('POINT ()').split()
            lons.append(float(parts[0]))
            lats.append(float(parts[1]))
        except:
            lons.append(np.nan)
            lats.append(np.nan)
    return np.array(lons), np.array(lats)


# 获取所有CSV文件
csv_files = []
for path in DATA_DIRS:
    if os.path.isdir(path):
        csv_files.extend(glob.glob(os.path.join(path, "*.csv")))
    elif os.path.isfile(path):
        csv_files.append(path)

if not csv_files:
    raise FileNotFoundError("未找到CSV文件，请检查DATA_DIRS路径")

print(f"找到 {len(csv_files)} 个CSV文件，开始单遍遍历处理...")

# 初始化全局变量
density_pre = None
density_post = None
lon_edges = None
lat_edges = None
weekly_counts = {}
total_nearby = 0
first_file = True
key_lon, key_lat = KEY_CHANNEL
conflict_dt = pd.to_datetime(CONFLICT_DATE)

# 单遍遍历同时完成密度计算和ITS统计
for fpath in csv_files:
    print(f"正在处理: {os.path.basename(fpath)}")
    reader = pd.read_csv(fpath, chunksize=CHUNK_SIZE, low_memory=False)

    for chunk in reader:
        # 1. 统一解析坐标和时间
        lon_arr, lat_arr = parse_geometry(chunk[GEOM_COL])
        chunk['lon'] = lon_arr
        chunk['lat'] = lat_arr
        chunk = chunk.dropna(subset=['lon', 'lat'])
        if chunk.empty: continue

        chunk['timestamp'] = pd.to_datetime(chunk[TIME_COL], errors='coerce')
        chunk = chunk.dropna(subset=['timestamp'])
        if chunk.empty: continue

        chunk['period'] = np.where(chunk['timestamp'] < conflict_dt, 'pre', 'post')

        # 2. 初始化密度网格
        if first_file:
            lon_min, lon_max = chunk['lon'].min(), chunk['lon'].max()
            lat_min, lat_max = chunk['lat'].min(), chunk['lat'].max()
            lon_span, lat_span = lon_max - lon_min, lat_max - lat_min
            lon_min -= 0.05 * lon_span
            lon_max += 0.05 * lon_span
            lat_min -= 0.05 * lat_span
            lat_max += 0.05 * lat_span
            lon_edges = np.linspace(lon_min, lon_max, GRID_RES + 1)
            lat_edges = np.linspace(lat_min, lat_max, GRID_RES + 1)
            density_pre = np.zeros((GRID_RES, GRID_RES))
            density_post = np.zeros((GRID_RES, GRID_RES))
            first_file = False

        # 3. 更新密度网格
        for period, acc in [('pre', density_pre), ('post', density_post)]:
            sub = chunk[chunk['period'] == period]
            if len(sub) > 0:
                hist, _, _ = np.histogram2d(sub['lat'], sub['lon'], bins=[lat_edges, lon_edges])
                acc += hist.T

        # 4. 更新ITS周度计数（✅ 修复pandas兼容性问题）
        R = 6371
        dlon = np.radians(chunk['lon'] - key_lon)
        dlat = np.radians(chunk['lat'] - key_lat)
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(key_lat)) * np.cos(np.radians(chunk['lat'])) * np.sin(
            dlon / 2) ** 2
        dist_km = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

        nearby = chunk[dist_km <= ITS_RADIUS * 111]
        total_nearby += len(nearby)

        if len(nearby) > 0:
            # 兼容所有pandas版本的周度分组方法
            nearby['week'] = nearby['timestamp'].dt.to_period('W-MON').apply(lambda x: x.start_time)
            counts = nearby['week'].value_counts()
            for wk, cnt in counts.items():
                weekly_counts[wk] = weekly_counts.get(wk, 0) + cnt

print("\n✅ 单遍遍历完成！")
print(f"密度网格计算完毕")
print(f"ITS统计完成，找到船舶点总数: {total_nearby}")
print(f"有数据的周数: {len(weekly_counts)}")

# 坐标网格中心
lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2
lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2
X_grid, Y_grid = np.meshgrid(lon_centers, lat_centers)

# 平滑密度
dens_pre_smooth = gaussian_filter(density_pre, sigma=SMOOTH_SIGMA)
dens_post_smooth = gaussian_filter(density_post, sigma=SMOOTH_SIGMA)

# ------------------- 1. KDE对比图 -------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
c1 = axes[0].contourf(X_grid, Y_grid, dens_pre_smooth, levels=20, cmap='viridis')
axes[0].set_title('冲突前航道密度 (2019-2022.2)')
axes[0].set_xlabel('经度');
axes[0].set_ylabel('纬度')
plt.colorbar(c1, ax=axes[0], label='船舶密度')

c2 = axes[1].contourf(X_grid, Y_grid, dens_post_smooth, levels=20, cmap='viridis')
axes[1].set_title('冲突后航道密度 (2022.2-2024)')
axes[1].set_xlabel('经度');
axes[1].set_ylabel('纬度')
plt.colorbar(c2, ax=axes[1], label='船舶密度')
plt.tight_layout()
plt.savefig(f'{OUT_PREFIX}_kde_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# ------------------- 2. ITS分析 -------------------
print("\n=== 间断时间序列分析 (ITS) ===")
ts = pd.Series(weekly_counts).sort_index().reset_index()
ts.columns = ['week', 'count']

# 冲突周计算（同样使用兼容方法）
conflict_week = pd.to_datetime(CONFLICT_DATE).to_period('W-MON').start_time
ts['time'] = np.arange(len(ts))
ts['post'] = (ts['week'] >= conflict_week).astype(int)
ts['trend_post'] = 0
post_mask = ts['week'] >= conflict_week
if post_mask.any():
    post_start_idx = post_mask.idxmax()
    ts.loc[post_start_idx:, 'trend_post'] = np.arange(len(ts) - post_start_idx)

X = sm.add_constant(ts[['time', 'post', 'trend_post']])
y = ts['count']
model = sm.OLS(y, X).fit()
print("\n" + "=" * 60)
print(model.summary())

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(ts['week'], ts['count'], 'o-', markersize=3, label='实际周度船数', alpha=0.7)
ax.axvline(conflict_week, color='red', linestyle='--', linewidth=2, label='冲突开始')
fitted = model.predict(X)
ax.plot(ts['week'], fitted, 'k-', linewidth=2, label='ITS拟合曲线')
ax.set_xlabel('时间');
ax.set_ylabel('周度船舶计数');
ax.legend()
plt.title(f"阿普拉港主航道周度流量 ITS 分析 (半径={ITS_RADIUS}度)")
plt.tight_layout()
plt.savefig(f'{OUT_PREFIX}_its_analysis.png', dpi=150, bbox_inches='tight')
plt.show()


# ------------------- 3. 热点变化检测 -------------------
def getis_ord_star(density_grid):
    w = np.ones((3, 3))
    mean_val = np.mean(density_grid)
    std_val = max(np.std(density_grid), 1e-6)
    neighbor_sum = convolve(density_grid, w, mode='constant', cval=0.0)
    n_neighbors = convolve(np.ones_like(density_grid), w, mode='constant', cval=0.0)
    G_star = (neighbor_sum - n_neighbors * mean_val) / (
                std_val * np.sqrt((n_neighbors * (density_grid.size - n_neighbors)) / (density_grid.size - 1)))
    return G_star


G_pre = getis_ord_star(dens_pre_smooth)
G_post = getis_ord_star(dens_post_smooth)
hotspot_pre = (G_pre > 2.58).astype(int)
hotspot_post = (G_post > 2.58).astype(int)
hotspot_change = hotspot_post - hotspot_pre

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
im1 = axes[0].imshow(G_pre, origin='lower', extent=(lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]),
                     cmap='RdBu_r', vmin=-5, vmax=5)
axes[0].set_title('冲突前 G* 统计量');
plt.colorbar(im1, ax=axes[0])
im2 = axes[1].imshow(G_post, origin='lower', extent=(lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]),
                     cmap='RdBu_r', vmin=-5, vmax=5)
axes[1].set_title('冲突后 G* 统计量');
plt.colorbar(im2, ax=axes[1])
im3 = axes[2].imshow(hotspot_change, origin='lower', extent=(lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]),
                     cmap='coolwarm', alpha=0.8, vmin=-1, vmax=1)
axes[2].set_title('热点变化 (红:新生, 蓝:消失)');
plt.colorbar(im3, ax=axes[2])
plt.tight_layout()
plt.savefig(f'{OUT_PREFIX}_hotspot_change.png', dpi=150, bbox_inches='tight')
plt.show()

# ------------------- 4. DBSCAN航道提取 -------------------
print("\n=== DBSCAN 聚类提取主要航道 ===")
density_thresh = np.percentile(dens_post_smooth, 80)
high_mask = dens_post_smooth > density_thresh
high_points = np.column_stack([X_grid[high_mask], Y_grid[high_mask]])

if len(high_points) >= DBSCAN_MIN_SAMPLES:
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    labels = db.fit_predict(high_points)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"提取到 {n_clusters} 个主要航道簇")

    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(high_points[:, 0], high_points[:, 1], c=labels, cmap='tab20', s=5, alpha=0.7)
    ax.set_title(f'冲突后高密度区域 DBSCAN 聚类 (簇数={n_clusters})')
    ax.set_xlabel('经度');
    ax.set_ylabel('纬度')
    plt.colorbar(scatter, label='航道簇标签')
    plt.tight_layout()
    plt.savefig(f'{OUT_PREFIX}_dbscan_channels.png', dpi=150, bbox_inches='tight')
    plt.show()
else:
    print("高密度点不足，跳过DBSCAN")

# ------------------- 5. 密度变化率图 -------------------
log_ratio = np.log((dens_post_smooth + 1e-6) / (dens_pre_smooth + 1e-6))
fig, ax = plt.subplots(figsize=(10, 6))
cont = ax.contourf(X_grid, Y_grid, log_ratio, levels=20, cmap='coolwarm', vmin=-3, vmax=3)
plt.colorbar(cont, label='对数密度变化率 (log(后/前))')
ax.set_title('关岛周边航道密度变化率 (红:增加, 蓝:减少)')
ax.set_xlabel('经度');
ax.set_ylabel('纬度')
plt.tight_layout()
plt.savefig(f'{OUT_PREFIX}_density_change_ratio.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ 全部分析完成！")
print(f"生成文件: {OUT_PREFIX}_*.png")