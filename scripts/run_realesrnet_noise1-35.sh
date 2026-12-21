#!/usr/bin/env bash
# Real-ESRNet (x2、L1 だけ) を noise1-35 の劣化で学習し、そのあと推論する。
# scripts/run_noise1-35_chain.sh (EDSR / Real-ESRGAN / HAT) とは別のスクリプト。チェーンとは何も共有しない
# (ログのフォルダも別、保存先の名前も別)。
#
#   1. 始める前の確認 (設定・初期重み・学習データ・val のリスト・推論の入力。1 つでも無ければ止まる)
#   2. 学習  : options/finetune_realesrnet_x2plus_noise1-35.yml (50000 iter)
#   3. 推論  : ../ex_input の画像 -> ../results/RealESRNet_noise1-35 (チェーンの RealESRGAN_noise1-35 と同じ並び)
#
# 学習が失敗したら (set -e)、推論には進まず、そこで止まる。
#
# 実行 (どこから実行しても、スクリプトの場所から Real-ESRGAN フォルダを見つけて移動する):
#   nohup bash Real-ESRGAN/scripts/run_realesrnet_noise1-35.sh > realesrnet_noise1-35_nohup.out 2>&1 &
#
# 先に手で済ませておくこと (このスクリプトはやらない):
#   - conda / venv の有効化。別の python を使うときは PYTHON=/path/to/python bash ... で渡す
#   - 同じ GPU を使う学習 (run_noise1-35_chain.sh など) が動いていないこと。同時に動かすと GPU のメモリが足りなくなる
#   - dataset/val/val400_meta.txt の作成 (README.md の「val を 400 枚に絞る」)
#
# 出力:
#   重み    : experiments/finetune_RealESRNetx2plus_noise1-35/models/net_g_latest.pth (5000 iter ごとに net_g_<iter>.pth も)
#   推論結果: ../results/RealESRNet_noise1-35/
#   ログ    : logs_noise1-35/run_realesrnet_noise1-35.log (全体)、realesrnet_train.log (学習)、realesrnet_infer.log (推論)

set -euo pipefail

PYTHON="${PYTHON:-python}"

# --- Real-ESRGAN フォルダを、このスクリプトの場所から見つけて移動する ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

# --- パス (Real-ESRGAN フォルダからの相対。ex_input と results は 1 つ上のフォルダにある) ---
OPT="options/finetune_realesrnet_x2plus_noise1-35.yml"
PRETRAIN="experiments/pretrained_models/RealESRNet_x2plus_from_x4.pth"
META_TRAIN="dataset/meta_info_high6.txt"
TRAIN_DIR="dataset/high6"
VAL_META="dataset/val/val400_meta.txt"
VAL_GT="dataset/val/gt"
VAL_LQ="dataset/val/lq_bicubic"
INPUT_DIR="../ex_input"
OUT_DIR="../results/RealESRNet_noise1-35"
WEIGHT="experiments/finetune_RealESRNetx2plus_noise1-35/models/net_g_latest.pth"

# --- ログ (チェーンの logs とは別のフォルダ。ファイル名もチェーンの step1_ ~ step6_ とは別) ---
LOG_DIR="logs_noise1-35"
RUN_LOG="$LOG_DIR/run_realesrnet_noise1-35.log"
TRAIN_LOG="$LOG_DIR/realesrnet_train.log"
INFER_LOG="$LOG_DIR/realesrnet_infer.log"
mkdir -p "$LOG_DIR"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"
}

die() {
    log "止めます: $*"
    exit 1
}

# 途中で kill されたとき、ログに残す (python は同じプロセスグループなので一緒に止まる)
trap 'log "中断されました (シグナルを受け取りました)"; exit 130' INT TERM

export PYTHONUNBUFFERED=1   # 出力をためこまず、すぐログに書く

log "========== Real-ESRNet noise1-35 の学習と推論を開始 =========="
log "実行場所: $(pwd)"

# --- 始める前の確認 (何時間も学習してから、入力が無くて推論だけ失敗するのを避ける) ---
[ -s "$OPT" ]        || die "設定ファイルがありません: $OPT"
[ -s "$PRETRAIN" ]   || die "初期重みがありません: $PRETRAIN (README.md の Real-ESRNet の手順で、scripts/convert_x4_to_x2.py で作る)"
[ -s "$META_TRAIN" ] || die "学習データの meta_info がありません: $META_TRAIN (scripts/generate_meta_info.py で作る)"
[ -d "$TRAIN_DIR" ] && [ -n "$(ls -A "$TRAIN_DIR" 2> /dev/null)" ] || die "学習画像のフォルダが無い、または空です: $TRAIN_DIR"
[ -s "$VAL_META" ]   || die "val のリストがありません: $VAL_META (README.md の「val を 400 枚に絞る」で作る)"
[ -d "$VAL_GT" ]     || die "val の GT フォルダがありません: $VAL_GT"
[ -d "$VAL_LQ" ]     || die "val の LQ フォルダがありません: $VAL_LQ (scripts/generate_val_lq.py で作る)"
[ -d "$INPUT_DIR" ] && [ -n "$(ls -A "$INPUT_DIR" 2> /dev/null)" ] || die "推論の入力フォルダが無い、または空です: $INPUT_DIR"
log "確認 OK (設定・初期重み・学習データ・val のリスト・推論の入力)"

# --- 1. 学習 (失敗したら set -e + pipefail でここで止まり、推論には進まない) ---
log "開始: 学習  (出力: $TRAIN_LOG)"
log "  コマンド: $PYTHON -u realesrgan/train.py -opt $OPT"
started=$SECONDS
if ! "$PYTHON" -u realesrgan/train.py -opt "$OPT" 2>&1 | tee "$TRAIN_LOG"; then
    log "学習が失敗しました ($((SECONDS - started)) 秒)。ログの最後の 5 行:"
    tail -n 5 "$TRAIN_LOG" | sed 's/^/    | /' | tee -a "$RUN_LOG"
    die "学習が失敗したので、推論には進みません"
fi
log "終了: 学習  成功 ($((SECONDS - started)) 秒)"

# --- 2. 推論 (学習が成功したときだけ来る) ---
[ -s "$WEIGHT" ] || die "学習のあとの重みがありません: $WEIGHT"
mkdir -p "$OUT_DIR"
log "開始: 推論  (出力: $INFER_LOG)"
log "  コマンド: $PYTHON -u inference_realesrgan.py -n RealESRGAN_x2plus -i $INPUT_DIR --outscale 2 --model_path $WEIGHT --output $OUT_DIR"
started=$SECONDS
if ! "$PYTHON" -u inference_realesrgan.py \
    -n RealESRGAN_x2plus -i "$INPUT_DIR" --outscale 2 \
    --model_path "$WEIGHT" \
    --output "$OUT_DIR" 2>&1 | tee "$INFER_LOG"; then
    log "推論が失敗しました。ログの最後の 5 行:"
    tail -n 5 "$INFER_LOG" | sed 's/^/    | /' | tee -a "$RUN_LOG"
    die "推論が失敗しました (重みは $WEIGHT にあります)"
fi
log "終了: 推論  成功 ($((SECONDS - started)) 秒)"

log "========== すべて成功しました =========="
log "重み    : $WEIGHT"
log "推論結果: $OUT_DIR"
log "ログ    : $LOG_DIR/"
