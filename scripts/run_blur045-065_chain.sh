#!/usr/bin/env bash
# blur045-065 の学習と推論を、1 つずつ順番に自動で実行する (寝ている間に回す用)。
#
#   1. EDSR の学習 (20 エポック固定、早期終了なし、最後の重みを ONNX に書き出す)
#   2. EDSR の推論 (../ex_input の画像 -> ../results/exEDSR_blur045-065)
#   3. Real-ESRGAN (GAN 版) の学習
#   4. Real-ESRGAN の推論 (../ex_input の画像 -> ../results/RealESRGAN_blur045-065)
#
# 失敗したときの動き:
#   1 (EDSR の学習) か 3 (Real-ESRGAN の学習) が失敗したら、そこで止めて次には進まない。
#   2 (EDSR の推論) が失敗しても、止めずに、失敗したことをログに書いて 3 に進む。
#   4 (Real-ESRGAN の推論) が失敗したら、失敗したことをログに書いて終わる。
#   最後に、どのステップが成功・失敗したかのまとめをログに書く。
#   終了コードは、全部成功なら 0、1 つでも失敗があれば 1。
#
# 実行 (Real-ESRGAN の 1 つ上のフォルダから。どこから実行しても、スクリプトの場所から Real-ESRGAN を見つけて移動する):
#   nohup bash Real-ESRGAN/scripts/run_blur045-065_chain.sh > chain_nohup.out 2>&1 &
#
# 先に手で済ませておくこと (このスクリプトはやらない):
#   - dataset/val/val400_meta.txt の作成と確認 (Real-ESRGAN/README.md の「val を 400 枚に絞る」)。無いと 3 の前に止まる
#   - mild の EDSR の checkpoint_epoch*.pt の退避 (下の「EDSR の途中の重み」を参照)
#   - conda / venv の有効化。このスクリプトは自動ではやらない。
#     (サーバーのプロンプトに "(base)" と出ていた記録があるので、conda の base 環境と思われる。
#      別の環境が必要なら、実行する前に自分で `conda activate <環境名>` してから起動する。
#      python コマンドを変えたいときは `PYTHON=/path/to/python bash ...` で渡せる)
#
# EDSR の途中の重み (checkpoint_epoch*.pt) の保存先:
#   学習を実行したフォルダの直下。このスクリプトは Real-ESRGAN フォルダに移動して実行するので、
#   Real-ESRGAN/checkpoint_epoch10.pt と Real-ESRGAN/checkpoint_epoch20.pt (--save_every の既定 10 と、最終エポック 20)。
#   val で最良の重み (checkpoint_best.pt) は --log_dir の EDSR/edsr_logs_blur045-065/ に保存される。
#   Real-ESRGAN の途中の重みは experiments/finetune_RealESRGANx2plus_blur045-065/models/ に保存される。

set -u
set -o pipefail

PYTHON="${PYTHON:-python}"

# --- Real-ESRGAN フォルダを、このスクリプトの場所から見つけて移動する ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR" || { echo "Real-ESRGAN フォルダに移動できません: $REPO_DIR"; exit 1; }

# --- 入力と出力 (Real-ESRGAN フォルダからの相対パス。ex_input と results は 1 つ上のフォルダにある) ---
INPUT_DIR="../ex_input"
EDSR_OUT="../results/exEDSR_blur045-065"
GAN_OUT="../results/RealESRGAN_blur045-065"

EDSR_ONNX="./EDSR/edsr_scale2_blur045-065.onnx"
GAN_WEIGHT="experiments/finetune_RealESRGANx2plus_blur045-065/models/net_g_latest.pth"
VAL_META="dataset/val/val400_meta.txt"

# --- ログ ---
LOG_DIR="logs"
CHAIN_LOG="$LOG_DIR/run_blur045-065_chain.log"
mkdir -p "$LOG_DIR"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$CHAIN_LOG"
}

STEP_NAMES=("1 EDSR の学習" "2 EDSR の推論" "3 Real-ESRGAN の学習" "4 Real-ESRGAN の推論")
STEP_RESULT=("未実行" "未実行" "未実行" "未実行")
CHILD_PID=""

print_summary() {
    log "---------- まとめ ----------"
    for i in 0 1 2 3; do
        log "  ${STEP_NAMES[$i]}: ${STEP_RESULT[$i]}"
    done
}

# 途中で kill (止めたいとき) されたら、実行中の python も止めて、ログに残す
on_signal() {
    log "中断されました (シグナルを受け取りました)。実行中のコマンドを止めます"
    if [ -n "$CHILD_PID" ]; then
        kill -TERM "$CHILD_PID" 2> /dev/null
        wait "$CHILD_PID" 2> /dev/null
    fi
    for i in 0 1 2 3; do
        [ "${STEP_RESULT[$i]}" = "実行中" ] && STEP_RESULT[$i]="中断"
    done
    print_summary
    exit 130
}
trap on_signal INT TERM

ANY_FAILED=0

# fail_step <ステップ番号 0-3> <理由> <stop|continue>: 失敗として記録する。
#   stop: 全体を止める (まとめを書いて exit 1)。 continue: 記録して、呼び出し元に戻る (次のステップに進む)
fail_step() {
    ANY_FAILED=1
    if [ "$3" = "continue" ] && [ "$1" -eq 3 ]; then
        # 4 は最後のステップ。失敗したことを書いて、このまま終わる (まとめは呼び出し元が書く)
        STEP_RESULT[$1]="失敗 ($2)"
        log "ステップ ${STEP_NAMES[$1]} が失敗しました。これが最後のステップなので、ここで終わります: $2"
        return 0
    fi
    if [ "$3" = "continue" ]; then
        STEP_RESULT[$1]="失敗 ($2) ※止めずに次へ進んだ"
        log "ステップ ${STEP_NAMES[$1]} が失敗しました。止めずに次のステップに進みます: $2"
        return 0
    fi
    STEP_RESULT[$1]="失敗 ($2)"
    log "ステップ ${STEP_NAMES[$1]} が失敗したので、ここで止めます (次には進みません): $2"
    print_summary
    exit 1
}

# run_step <ステップ番号 0-3> <stop|continue> <ステップのログファイル> <コマンド...>
#   失敗したとき stop なら全体を止め、continue なら記録して戻る。成功なら 0、失敗して戻るときは 1 を返す。
run_step() {
    local idx="$1" on_fail="$2" step_log="$3"
    shift 3
    STEP_RESULT[$idx]="実行中"
    log "開始: ${STEP_NAMES[$idx]}  (出力: $step_log)"
    log "  コマンド: $*"
    local started=$SECONDS
    # バックグラウンドで動かして wait する (kill されたときに python も止められるようにするため)
    "$@" > "$step_log" 2>&1 &
    CHILD_PID=$!
    wait "$CHILD_PID"
    local code=$?
    CHILD_PID=""
    local elapsed=$((SECONDS - started))
    if [ "$code" -ne 0 ]; then
        log "終了: ${STEP_NAMES[$idx]}  失敗 (終了コード $code、${elapsed} 秒)。ログの最後の 5 行:"
        tail -n 5 "$step_log" | sed 's/^/    | /' | tee -a "$CHAIN_LOG"
        fail_step "$idx" "終了コード $code" "$on_fail"
        return 1
    fi
    STEP_RESULT[$idx]="成功"
    log "終了: ${STEP_NAMES[$idx]}  成功 (${elapsed} 秒)"
    return 0
}

export PYTHONUNBUFFERED=1   # python -u と同じ。出力をためこまず、すぐログに書く

log "========== blur045-065 の連続実行を開始 =========="
log "実行場所: $(pwd)"

# --- 始める前の確認 (何時間も学習したあとで、入力が無くて推論だけ失敗するのを避ける) ---
if [ ! -d "$INPUT_DIR" ]; then
    log "推論の入力フォルダが見つかりません: $INPUT_DIR ($(cd "$(dirname "$INPUT_DIR")" 2> /dev/null && pwd)/ex_input)。始める前に止めます"
    exit 1
fi
if [ -z "$(ls -A "$INPUT_DIR" 2> /dev/null)" ]; then
    log "推論の入力フォルダが空です: $INPUT_DIR。始める前に止めます"
    exit 1
fi
mkdir -p "../results"

# --- 1. EDSR の学習 ---
run_step 0 stop "$LOG_DIR/step1_edsr_train.log" \
    "$PYTHON" -u EDSR/edsr_fine_tuning_realesrgan.py \
    --deg_yml ./EDSR/degradation_lunar_blur045-065.yml \
    --weight_path ./EDSR/EDSR_x2.pt \
    --hr_dir ./dataset/high6 --scale 2 --batch_size 16 --epochs 20 --lr 1e-5 \
    --val_hr_dir ./dataset/val/gt --val_max_images 400 \
    --early_stop 0 --export_weights last \
    --log_dir ./EDSR/edsr_logs_blur045-065 \
    --output_path "$EDSR_ONNX"

# --- 2. EDSR の推論 ---
# 失敗しても止めない (失敗したことをログに書いて 3 に進む)
if [ ! -s "$EDSR_ONNX" ]; then
    fail_step 1 "1 の ONNX ファイルがありません: $EDSR_ONNX" continue
else
    run_step 1 continue "$LOG_DIR/step2_edsr_infer.log" \
        "$PYTHON" -u EDSR/infer_edsr.py \
        --weight_path "$EDSR_ONNX" \
        --input "$INPUT_DIR" \
        --savepath "$EDSR_OUT"
fi

# --- 3. Real-ESRGAN (GAN 版) の学習 ---
if [ ! -s "$VAL_META" ]; then
    fail_step 2 "val のリストがありません: $VAL_META (先に手で作ってください)" stop
fi
run_step 2 stop "$LOG_DIR/step3_realesrgan_train.log" \
    "$PYTHON" -u realesrgan/train.py \
    -opt options/finetune_realesrgan_x2plus_blur045-065.yml

# --- 4. Real-ESRGAN の推論 ---
# 失敗したら、失敗したことをログに書いて終わる (これが最後のステップ)
if [ ! -s "$GAN_WEIGHT" ]; then
    fail_step 3 "3 の重みファイルがありません: $GAN_WEIGHT" continue
else
    run_step 3 continue "$LOG_DIR/step4_realesrgan_infer.log" \
        "$PYTHON" -u inference_realesrgan.py \
        -n RealESRGAN_x2plus -i "$INPUT_DIR" --outscale 2 \
        --model_path "$GAN_WEIGHT" \
        --output "$GAN_OUT"
fi

if [ "$ANY_FAILED" -eq 0 ]; then
    log "========== すべて成功しました =========="
else
    log "========== 終わりました (失敗したステップがあります。下のまとめを見てください) =========="
fi
print_summary
exit "$ANY_FAILED"
