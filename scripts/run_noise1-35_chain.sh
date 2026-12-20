#!/usr/bin/env bash
# noise1-35 の学習と推論を、1 つずつ順番に自動で実行する (寝ている間に回す用)。
# blur045-065 から、縮小後に足すガウスノイズ noise_range2 だけを [1.5, 7] -> [1, 3.5] に変えた設定で学習する。
# (元になったスクリプト: scripts/run_blur045-065_chain.sh。保存先は全部 noise1-35 の名前で、blur045-065 とは別)
#
#   1. EDSR の学習 (20 エポック固定、早期終了なし、最後の重みを ONNX に書き出す)
#   2. EDSR の推論 (../ex_input の画像 -> ../results/exEDSR_noise1-35)
#   3. Real-ESRGAN (GAN 版) の学習
#   4. Real-ESRGAN の推論 (../ex_input の画像 -> ../results/RealESRGAN_noise1-35)
#   5. HAT の学習 (HAT-L x2、100000 iter。時間がかかる)
#   6. HAT の推論 (../ex_input の画像 -> ../HAT/results/<重みの名前>/visualization/ex_input/)
#
# 失敗したときの動き:
#   1 (EDSR の学習)、3 (Real-ESRGAN の学習)、5 (HAT の学習) が失敗したら、そこで止めて次には進まない。
#   2 (EDSR の推論)、4 (Real-ESRGAN の推論) が失敗しても、止めずに、失敗したことをログに書いて次に進む。
#   6 (HAT の推論) が失敗したら、失敗したことをログに書いて終わる。
#   最後に、どのステップが成功・失敗したかのまとめをログに書く。
#   終了コードは、全部成功なら 0、1 つでも失敗があれば 1。
#
# 実行 (どこから実行しても、スクリプトの場所から Real-ESRGAN を見つけて移動する。HAT は Real-ESRGAN と同じ階層の HAT フォルダ):
#   nohup bash Real-ESRGAN/scripts/run_noise1-35_chain.sh > chain_noise1-35_nohup.out 2>&1 &
#
# 先に手で済ませておくこと (このスクリプトはやらない):
#   - Real-ESRGAN: dataset/val/val400_meta.txt、HAT: datasets/val/val400_meta.txt の作成と確認
#     (Real-ESRGAN/README.md の「val を 400 枚に絞る」。HAT 側は Real-ESRGAN 側のをコピーする。無いと 3 / 5 の前に止まる)
#   - conda / venv の有効化。このスクリプトは自動ではやらない。Real-ESRGAN と HAT で環境が違うときは、
#     PYTHON (Real-ESRGAN / EDSR 用) と HAT_PYTHON (HAT 用) を渡す:
#       PYTHON=/path/to/python HAT_PYTHON=/path/to/hat/python bash ...
#   - 今動いている blur045-065 の学習が終わっていなくても、このスクリプトは同じ GPU を使うので、
#     GPU のメモリが足りなくなる。blur045-065 の学習を止めてから (または終わってから) 起動すること。
#
# EDSR の途中の重み (checkpoint_epoch*.pt) の保存先:
#   edsr_fine_tuning2.py は checkpoint_epoch<N>.pt を「実行したフォルダの直下」に固定の名前で保存する。
#   blur045-065 の同じ名前のファイル (Real-ESRGAN/checkpoint_epoch10.pt など) を上書きしないように、
#   このスクリプトは EDSR の学習だけ EDSR/edsr_logs_noise1-35/ に移動してから実行する (パスは絶対パスにしてある)。
#   途中の重み: EDSR/edsr_logs_noise1-35/checkpoint_epoch10.pt と checkpoint_epoch20.pt。
#   val で最良の重み (checkpoint_best.pt) も EDSR/edsr_logs_noise1-35/ に保存される。
#   Real-ESRGAN の重みは experiments/finetune_RealESRGANx2plus_noise1-35/models/、
#   HAT の重みは HAT/experiments/train_HAT-L_SRx2_finetune_realesrgan_noise1-35/models/ に保存される。

set -u
set -o pipefail

PYTHON="${PYTHON:-python}"

# --- Real-ESRGAN フォルダを、このスクリプトの場所から見つけて移動する ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR" || { echo "Real-ESRGAN フォルダに移動できません: $REPO_DIR"; exit 1; }

# --- 入力と出力 (Real-ESRGAN フォルダからの相対パス。ex_input と results は 1 つ上のフォルダにある) ---
INPUT_DIR="../ex_input"
EDSR_OUT="../results/exEDSR_noise1-35"
GAN_OUT="../results/RealESRGAN_noise1-35"

EDSR_LOG_DIR="$REPO_DIR/EDSR/edsr_logs_noise1-35"   # EDSR の学習はここに移動して実行する (checkpoint_epoch*.pt もここに出る)
EDSR_ONNX="./EDSR/edsr_scale2_noise1-35.onnx"
GAN_WEIGHT="experiments/finetune_RealESRGANx2plus_noise1-35/models/net_g_latest.pth"
VAL_META="dataset/val/val400_meta.txt"

# --- HAT (Real-ESRGAN と同じ階層の HAT フォルダ) ---
HAT_PYTHON="${HAT_PYTHON:-$PYTHON}"
HAT_DIR="$(cd "$REPO_DIR/../HAT" 2> /dev/null && pwd)"
HAT_OPT="options/train/train_HAT-L_SRx2_finetune_realesrgan_noise1-35.yml"
HAT_WEIGHT="experiments/train_HAT-L_SRx2_finetune_realesrgan_noise1-35/models/net_g_100000.pth"   # HAT フォルダからの相対パス
HAT_VAL_META="datasets/val/val400_meta.txt"                                                        # HAT フォルダからの相対パス
HAT_INPUT_DIR="$(cd "$INPUT_DIR" 2> /dev/null && pwd)"                                             # HAT は別フォルダで動くので絶対パスで渡す

# --- ログ ---
LOG_DIR="logs"
CHAIN_LOG="$LOG_DIR/run_noise1-35_chain.log"
mkdir -p "$LOG_DIR"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$CHAIN_LOG"
}

STEP_NAMES=("1 EDSR の学習" "2 EDSR の推論" "3 Real-ESRGAN の学習" "4 Real-ESRGAN の推論" "5 HAT の学習" "6 HAT の推論")
STEP_RESULT=("未実行" "未実行" "未実行" "未実行" "未実行" "未実行")
LAST_STEP=5
CHILD_PID=""

print_summary() {
    log "---------- まとめ ----------"
    for i in 0 1 2 3 4 5; do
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
    for i in 0 1 2 3 4 5; do
        [ "${STEP_RESULT[$i]}" = "実行中" ] && STEP_RESULT[$i]="中断"
    done
    print_summary
    exit 130
}
trap on_signal INT TERM

ANY_FAILED=0

# fail_step <ステップ番号 0-5> <理由> <stop|continue>: 失敗として記録する。
#   stop: 全体を止める (まとめを書いて exit 1)。 continue: 記録して、呼び出し元に戻る (次のステップに進む)
fail_step() {
    ANY_FAILED=1
    if [ "$3" = "continue" ] && [ "$1" -eq "$LAST_STEP" ]; then
        # 6 は最後のステップ。失敗したことを書いて、このまま終わる (まとめは呼び出し元が書く)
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

# run_step <ステップ番号 0-5> <stop|continue> <ステップのログファイル> <コマンド...>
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

log "========== noise1-35 の連続実行を開始 =========="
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
if [ -z "$HAT_DIR" ] || [ ! -d "$HAT_DIR" ]; then
    log "HAT フォルダが見つかりません (Real-ESRGAN と同じ階層の HAT を探しました)。始める前に止めます"
    exit 1
fi
if [ ! -s "$HAT_DIR/$HAT_OPT" ]; then
    log "HAT の yml がありません: $HAT_DIR/$HAT_OPT。始める前に止めます"
    exit 1
fi
if [ ! -s "$HAT_DIR/$HAT_VAL_META" ]; then
    log "HAT の val のリストがありません: $HAT_DIR/$HAT_VAL_META (Real-ESRGAN の dataset/val/val400_meta.txt をコピーしてください)。始める前に止めます"
    exit 1
fi
mkdir -p "../results" "$EDSR_LOG_DIR"

# --- 1. EDSR の学習 ---
# checkpoint_epoch*.pt が blur045-065 のものを上書きしないよう、EDSR_LOG_DIR に移動して実行する (パスは絶対パス)
run_step 0 stop "$LOG_DIR/step1_edsr_train.log" \
    bash -c 'cd "$1" && shift && exec "$@"' _ "$EDSR_LOG_DIR" \
    "$PYTHON" -u "$REPO_DIR/EDSR/edsr_fine_tuning_realesrgan.py" \
    --deg_yml "$REPO_DIR/EDSR/degradation_lunar_noise1-35.yml" \
    --weight_path "$REPO_DIR/EDSR/EDSR_x2.pt" \
    --hr_dir "$REPO_DIR/dataset/high6" --scale 2 --batch_size 16 --epochs 20 --lr 1e-5 \
    --val_hr_dir "$REPO_DIR/dataset/val/gt" --val_max_images 400 \
    --early_stop 0 --export_weights last \
    --log_dir "$EDSR_LOG_DIR" \
    --output_path "$REPO_DIR/EDSR/edsr_scale2_noise1-35.onnx"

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
    -opt options/finetune_realesrgan_x2plus_noise1-35.yml

# --- 4. Real-ESRGAN の推論 ---
# 失敗しても止めない (失敗したことをログに書いて 5 に進む)
if [ ! -s "$GAN_WEIGHT" ]; then
    fail_step 3 "3 の重みファイルがありません: $GAN_WEIGHT" continue
else
    run_step 3 continue "$LOG_DIR/step4_realesrgan_infer.log" \
        "$PYTHON" -u inference_realesrgan.py \
        -n RealESRGAN_x2plus -i "$INPUT_DIR" --outscale 2 \
        --model_path "$GAN_WEIGHT" \
        --output "$GAN_OUT"
fi

# --- 5. HAT の学習 (HAT フォルダに移動して実行する。ログは Real-ESRGAN の logs/ に書く) ---
HAT_LOG_ABS="$REPO_DIR/$LOG_DIR"
run_step 4 stop "$HAT_LOG_ABS/step5_hat_train.log" \
    bash -c 'cd "$1" && shift && exec "$@"' _ "$HAT_DIR" \
    "$HAT_PYTHON" -u hat/train.py -opt "$HAT_OPT"

# --- 6. HAT の推論 (これが最後のステップ。失敗したら、失敗したことをログに書いて終わる) ---
if [ ! -s "$HAT_DIR/$HAT_WEIGHT" ]; then
    fail_step 5 "5 の重みファイルがありません: $HAT_DIR/$HAT_WEIGHT" continue
else
    run_step 5 continue "$HAT_LOG_ABS/step6_hat_infer.log" \
        bash -c 'cd "$1" && shift && exec "$@"' _ "$HAT_DIR" \
        "$HAT_PYTHON" -u hat/infer.py \
        --weight "$HAT_WEIGHT" \
        --input "$HAT_INPUT_DIR" \
        --tile_size 128
fi

if [ "$ANY_FAILED" -eq 0 ]; then
    log "========== すべて成功しました =========="
else
    log "========== 終わりました (失敗したステップがあります。下のまとめを見てください) =========="
fi
print_summary
exit "$ANY_FAILED"
