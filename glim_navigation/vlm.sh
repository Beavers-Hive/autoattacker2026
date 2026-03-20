201~200~#!/usr/bin/env bash
set -euo pipefail

# ==============================
# CoRE2026 VLM 起動スクリプト
# ==============================
#
# 使い方:
#   ./vlm.sh blue   # 青を撃つ
#   ./vlm.sh red    # 赤を撃つ
#
# 注意:
#   - 仮想環境 (.venv) が必要
#   - detect_robot.py が同ディレクトリに存在すること
#
# ==============================

PROJECT_DIR="/home/beaver/core2026_vlm"

cd "$PROJECT_DIR"

# 引数チェック
if [ $# -ne 1 ]; then
  echo "Usage: $0 [red|blue]"
    exit 1
    fi

    COLOR="$1"

    if [[ "$COLOR" != "red" && "$COLOR" != "blue" ]]; then
      echo "Error: color must be 'red' or 'blue'"
        exit 1
        fi

        echo "=============================="
        echo " CoRE2026 VLM 起動"
        echo " 敵カラー: $COLOR"
        echo "=============================="

        # venv 有効化
        if [ ! -f ".venv/bin/activate" ]; then
          echo "ERROR: virtualenv not found: $PROJECT_DIR/.venv"
            exit 1
            fi

            source .venv/bin/activate

            # 実行
            exec uv run detect_robot.py "$COLOR"
