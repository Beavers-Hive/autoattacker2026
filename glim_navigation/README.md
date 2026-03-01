# GLIM Navigation

GLIMで作成した3D点群地図を2D占有格子地図に変換し、Web UIから目的地を選択して自動経路計画・ナビゲーションを行うシステム。

## セットアップ

```bash
# 依存パッケージ（Python 3.12 / ROS2 Jazzy）
/usr/bin/python3.12 -m pip install --break-system-packages flask numpy pillow scipy pyyaml
```

## 使い方

### コマンド一つで全工程（推奨）

```bash
./run.sh auto
```

地図がなければ録画モード → 地図変換 → ナビゲーション起動の順に自動実行。

**地図がスカスカになる場合**: 3D LiDAR は点がまばらなため、録画は **1〜2分以上** 行い、壁に沿って **ゆっくり1周以上** 走行してください。

### 個別ステップ

```bash
# 1. 地図録画（GLIMでSLAM）
./run.sh record

# 2. PCD → 2D地図変換（手動で指定する場合）
./run.sh convert --pcd /path/to/map.pcd

# 3. ナビゲーション開始
./run.sh navigate
```

### Web UI

ナビゲーション起動後、ブラウザで http://localhost:5000 を開く。

- **地図上クリック** → 目的地設定
- **Navigate** → 経路計画 + 自動走行開始
- **Plan Only** → 経路確認のみ（走行しない）
- **Save Point** → よく使う場所を保存
- 保存した場所の ▶ ボタンで直接ナビゲーション

### オプション

```
--config     GLIM設定ディレクトリ (default: /home/beaver/glim_test/config)
--map-dir    地図保存先 (default: ./maps)
--resolution 地図解像度 [m/pixel] (default: 0.05)
--port       Web UIポート (default: 5000)
--z-min      地図生成の高さ下限 (default: -0.3)
--z-max      地図生成の高さ上限 (default: 2.0)
```

## アーキテクチャ

```
[Livox MID-360] → [GLIM SLAM] → PCD地図
                                    ↓
                            [map_converter]
                                    ↓
                            2D占有格子地図
                                    ↓
[Web UI] ←→ [Flask Server] ←→ [A* Planner]
                ↕
         [ROS2 Navigator]
           ↕         ↕
        /odom     /cmd_vel
```
