#!/usr/bin/env bash
# HAT-L (x2) を noise1-35 の劣化で学習し、そのあと推論する (単独で動く。run_noise1-35_chain.sh とは何も共有しない)。
#
#   1. 始める前の確認 (設定・初期重み・学習データ・val のリスト・推論の入力。1 つでも無ければ止まる)
#   2. 学習: HAT/options/train/train_HAT-L_SRx2_finetune_realesrgan_noise1-35.yml (100000 iter、設定は変えない)
#   3. 推論: ../ex_input の画像を --tile_size 128 で (チェーンの HAT の推論と同じ)
#
# 学習が失敗したら (set -e)、推論には進まず、そこで止まる。
#
# 実行 (conda / venv は自分で有効にしてから。どこから実行してもよい。HAT は Real-ESRGAN と同じ階層の HAT フォルダ):
#   nohup bash Real-ESRGAN/scripts/run_hat_noise1-35.sh > hat_noise1-35_nohup.out 2>&1 &
# 別の python を使うときは PYTHON=/path/to/python、HAT が別の場所なら HAT_DIR=/path/to/HAT を前に付けて渡す。
# 同じ GPU を使う学習 (run_noise1-35_chain.sh など) が動いていないときに起動すること。
#
# 出力:
#   重み    : HAT/experiments/train_HAT-L_SRx2_finetune_realesrgan_noise1-35/models/net_g_100000.pth (途中の net_g_<iter>.pth も)
#   推論結果: HAT/results/train_HAT-L_SRx2_finetune_realesrgan_noise1-35_net_g_100000/visualization/ex_input/
#   ログ    : Real-ESRGAN/logs_noise1-35/run_hat_noise1-35.log (全体)、hat_train.log (学習)、hat_infer.log (推論)

set -euo pipefail

PYTHON="${PYTHON:-python}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
HAT_DIR="${HAT_DIR:-$REPO_DIR/../HAT}"   # 別の場所にあるときは HAT_DIR=/path/to/HAT bash ... で渡す
HAT_DIR="$(cd "$HAT_DIR" 2> /dev/null && pwd)" || { echo "HAT フォルダが見つかりません: $HAT_DIR"; exit 1; }
INPUT_DIR="$(cd "$REPO_DIR/../ex_input" 2> /dev/null && pwd)" || { echo "推論の入力フォルダが見つかりません: $REPO_DIR/../ex_input"; exit 1; }

# --- ログ (チェーンの logs とは別のフォルダ。ファイル名もチェーンの step*_ とは別) ---
LOG_DIR="$REPO_DIR/logs_noise1-35"
RUN_LOG="$LOG_DIR/run_hat_noise1-35.log"
TRAIN_LOG="$LOG_DIR/hat_train.log"
INFER_LOG="$LOG_DIR/hat_infer.log"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$RUN_LOG"; }
die() { log "止めます: $*"; exit 1; }
trap 'log "中断されました (シグナルを受け取りました)"; exit 130' INT TERM

# --- 以下の相対パスは HAT フォルダからの相対 ---
cd "$HAT_DIR"
OPT="options/train/train_HAT-L_SRx2_finetune_realesrgan_noise1-35.yml"
PRETRAIN="experiments/pretrained_models/HAT-L_SRx2_ImageNet-pretrain.pth"
TRAIN_GT="datasets/GT"
VAL_META="datasets/val/val400_meta.txt"
VAL_GT="datasets/val/GT"
VAL_LQ="datasets/val/LR"
WEIGHT="experiments/train_HAT-L_SRx2_finetune_realesrgan_noise1-35/models/net_g_100000.pth"

export PYTHONUNBUFFERED=1

log "========== HAT noise1-35 の学習と推論を開始 =========="
log "実行場所: $(pwd)"

# --- 始める前の確認 ---
[ -s "$OPT" ]      || die "設定ファイルがありません: $HAT_DIR/$OPT"
[ -s "$PRETRAIN" ] || die "初期重みがありません: $HAT_DIR/$PRETRAIN"
[ -d "$TRAIN_GT" ] && [ -n "$(ls -A "$TRAIN_GT" 2> /dev/null)" ] || die "学習画像のフォルダが無い、または空です: $HAT_DIR/$TRAIN_GT"
[ -s "$VAL_META" ] || die "val のリストがありません: $HAT_DIR/$VAL_META (Real-ESRGAN の dataset/val/val400_meta.txt をコピーする)"
[ -d "$VAL_GT" ]   || die "val の GT フォルダがありません: $HAT_DIR/$VAL_GT"
[ -d "$VAL_LQ" ]   || die "val の LR フォルダがありません: $HAT_DIR/$VAL_LQ"
[ -n "$(ls -A "$INPUT_DIR" 2> /dev/null)" ] || die "推論の入力フォルダが空です: $INPUT_DIR"
log "確認 OK (設定・初期重み・学習データ・val のリスト・推論の入力)"

# --- 1. 学習 (失敗したら止まり、推論には進まない) ---
log "開始: 学習  (出力: $TRAIN_LOG)"
log "  コマンド: $PYTHON -u hat/train.py -opt $OPT"
started=$SECONDS
if ! "$PYTHON" -u hat/train.py -opt "$OPT" 2>&1 | tee "$TRAIN_LOG"; then
    log "学習が失敗しました ($((SECONDS - started)) 秒)。ログの最後の 5 行:"
    tail -n 5 "$TRAIN_LOG" | sed 's/^/    | /' | tee -a "$RUN_LOG"
    die "学習が失敗したので、推論には進みません"
fi
log "終了: 学習  成功 ($((SECONDS - started)) 秒)"

# --- 2. 推論 (学習が成功したときだけ来る) ---
[ -s "$WEIGHT" ] || die "学習のあとの重みがありません: $HAT_DIR/$WEIGHT"
log "開始: 推論  (出力: $INFER_LOG)"
log "  コマンド: $PYTHON -u hat/infer.py --weight $WEIGHT --input $INPUT_DIR --tile_size 128"
started=$SECONDS
if ! "$PYTHON" -u hat/infer.py --weight "$WEIGHT" --input "$INPUT_DIR" --tile_size 128 2>&1 | tee "$INFER_LOG"; then
    log "推論が失敗しました。ログの最後の 5 行:"
    tail -n 5 "$INFER_LOG" | sed 's/^/    | /' | tee -a "$RUN_LOG"
    die "推論が失敗しました (重みは $HAT_DIR/$WEIGHT にあります)"
fi
log "終了: 推論  成功 ($((SECONDS - started)) 秒)"

log "========== すべて成功しました =========="
log "重み    : $HAT_DIR/$WEIGHT"
log "推論結果: $HAT_DIR/results/train_HAT-L_SRx2_finetune_realesrgan_noise1-35_net_g_100000/visualization/ex_input/"
log "ログ    : $LOG_DIR/"
