# 評価スクリプトの使い方

超解像（SR）の結果を、クレーター・ボルダーの検出で GT と比べるためのスクリプトです。

## 流れ

1. `compare_checkpoints.py` で、重みごとに val 画像を超解像します。
2. `evaluate_checkpoints_mask.py` で、SR と GT の検出マスクの違いを数えます。
3. `evaluate_edge_sharpness.py` で、クレーターの縁のシャープさを GT と比べます。

```bash
python scripts/compare_checkpoints.py --official experiments/pretrained_models/RealESRGAN_x2plus.pth
python scripts/evaluate_checkpoints_mask.py --detector filter
python scripts/evaluate_edge_sharpness.py --detector filter
```

2 と 3 は、1 の出力（`<exp>/compare/<画像名>/<重み名>.png`）を読みます。

## フォルダの指定

何も付けなければ、既定のフォルダ（val）を使います。

| スクリプト | 引数 | 既定 | 中身 |
|---|---|---|---|
| `compare_checkpoints.py` | `--exp` | `experiments/finetune_RealESRGANx2plus1106` | 重み（`models/net_g_*.pth`）のある実験フォルダ |
| | `--lq_dir` | `dataset/val/lq` | 超解像する低解像度画像 |
| | `--gt_dir` | `dataset/val/gt` | GT（元の高解像度画像） |
| | `--output` | `<exp>/compare` | SR 画像の出力先 |
| 評価の 2 つ | `--compare_dir` | `<exp>/compare` | `compare_checkpoints.py` の `--output` と同じフォルダ。結果もここに保存されます |
| | `--gt_dir` | `dataset/val/gt` | GT |
| | `--lq_dir` | `dataset/val/lq` | 低解像度画像。`filter` のときは、ここと `--gt_dir` の xlsx を読みます |

評価の 2 つのスクリプトには、同じフォルダを指定してください。

## val・train に入っていない画像で評価する

フォルダの指定を変えるだけです。評価には **GT（元の高解像度画像）が必要**です。
以下は `dataset/test` に置く場合の例です。

1. **画像を置く**
   - 高解像度画像を `dataset/test/gt/` に入れます。名前には Product ID を入れます（例 `M1101052726LE_crop03.tif`）。
   - QuickMap の xlsx も `dataset/test/gt/`（または `dataset/test/lq/`）に入れます。

2. **低解像度画像を作る**：学習と同じ劣化をかけます。
   ```bash
   python scripts/generate_val_lq.py --gt dataset/test/gt --lq dataset/test/lq --crop
   ```
   - GT の大きさが倍率（x2 なら 2）で割り切れないと、その画像は飛ばされます。
     `--crop` を付けると、GT の右と下の端を削って割り切れる大きさにしてから使います（例 2000×1567 → 2000×1566）。
   - **`--crop` は GT のファイルを上書きします。** 元の画像を残したいときは、先にコピーしておいてください。
     TIFF の地理情報などのタグは、上書きすると消えます。

   低解像度画像がすでにあれば、GT と同じ名前で `dataset/test/lq/` に置けば、この手順は要りません。

3. **超解像する**
   ```bash
   python scripts/compare_checkpoints.py --lq_dir dataset/test/lq --gt_dir dataset/test/gt \
       --output experiments/finetune_RealESRGANx2plus1106/compare_test --num 1000 \
       --official experiments/pretrained_models/RealESRGAN_x2plus.pth
   ```
   - `--num` の既定は 5 で、5 枚だけをランダムに選びます。全部使うなら、枚数より大きい値を渡します。
   - `--output` を分けると、val の結果と混ざりません。

4. **評価する**
   ```bash
   python scripts/evaluate_checkpoints_mask.py --detector filter \
       --compare_dir experiments/finetune_RealESRGANx2plus1106/compare_test \
       --gt_dir dataset/test/gt --lq_dir dataset/test/lq
   python scripts/evaluate_edge_sharpness.py --detector filter \
       --compare_dir experiments/finetune_RealESRGANx2plus1106/compare_test \
       --gt_dir dataset/test/gt --lq_dir dataset/test/lq
   ```

## 検出器の選び方（`--detector`）

| 値 | 中身 | ファイル |
|---|---|---|
| `original`（既定） | 先行研究の検出（adaptive threshold ＋ Sobel のエッジ） | `crater_mask.py` の `OriginalCNN` |
| `filter` | 太陽の向きに合わせたフィルターでの検出（学習なし） | `lroc_filters.py`（`crater_mask.py` の `FilterDetector` から使う） |

`filter` は、光の進む向きに沿った明暗の順番で凹凸を見分けます。

- クレーター（へこみ）：暗い → 明るい
- ボルダー（出っぱり）：明るい → 影

検出結果はマスクに直してから比べます。クレーターは塗りつぶした円、ボルダーは正方形です。
`evaluate_edge_sharpness.py` では、クレーターの円周（縁）だけを使います。

### `filter` に必要なもの

- **メタデータ（QuickMap からエクスポートした xlsx）**
  - `--lq_dir` と `--gt_dir` の中の `*.xlsx` を、すべて自動で読みます。別の場所なら `--meta a.xlsx b.xlsx` で指定します。
  - 使う列は `Product ID`、`Resolution`、`Sub solar azimuth`、`Incidence Angle` です。`Sub solar azimuth` は 67 列版のエクスポートにしかありません。
- **画像名に Product ID を入れること**（例 `M1101052726LE_crop03.png`）
  - `M` ＋ 9〜10 桁 ＋ `L`/`R` の部分で xlsx と照合します。末尾の `E`/`C` は無視します。
  - 名前に ID がない画像や、xlsx に載っていない画像は、「メタデータが無いので飛ばします」と出して飛ばします。

### `filter` の引数

| 引数 | 既定 | 意味 |
|---|---|---|
| `--meta` | 自動 | 使う xlsx のパス（複数可） |
| `--geometry` | `raw` | `raw`：投影していない切り出し。`north_up`：北が上に投影した画像 |
| `--gt_px_scale` | 1.0 | GT の 1 画素が、xlsx の `Resolution` の何画素分か。GT を元の NAC から 2 倍縮小して作ったなら 2 |
| `--k_sigma` | 6.0 | 検出の閾値。応答のばらつき（MAD）の何倍以上を検出とするか。下げると検出が増える |
| `--rim_excl` | 1.6 | クレーター中心から「半径 × この値」以内のボルダー候補を消す。クレーター内の本物のボルダーも消える |

`--k_sigma` と `--rim_excl` は、合成画像で決めた暫定値です。

### 最初に確かめること

`diff_filter_<重み名>.png` を開き、強いクレーターの**暗い内壁が太陽側**にあるかを見ます。
逆なら、光の向きが 180° ずれています。`--geometry` を変えてみてください。

## 出力（`<exp>/compare/` の中）

`--detector filter` のときは、名前に `_filter` が付きます。`original` の結果は上書きしません。

| ファイル | 中身 |
|---|---|
| `mask_metrics[_filter].csv` | 画像 × 重みの数値（SR にだけある塊・GT にだけある塊の数と面積、IoU） |
| `mask_diff_curves[_filter].png` | iter ごとの線グラフ（下の段は `--baseline`（既定 official）との差） |
| `<画像名>/diff[_filter]_<重み名>.png` | 差分を重ねた画像（赤：SR にだけある、緑：GT にだけある） |
| `edge_sharpness[_filter].csv` | 縁のシャープさの比（SR / GT）の中央値など |
| `edge_sharpness_curves[_filter].png` | その線グラフ |

## best の重みだけを GT と比べて見る（`show_best_mask.py`）

学習ログの val PSNR が最高の重み 1 つだけについて、SR と GT の検出の違いを色で重ねます。
赤は SR にだけある塊、緑は GT にだけある塊です。左が GT、右が SR に重ねた画像です。

```bash
python scripts/show_best_mask.py --detector filter \
    --compare_dir experiments/finetune_RealESRGANx2plus1106/compare_test \
    --gt_dir dataset/test/gt --lq_dir dataset/test/lq
```

- best の iter は、`--exp`（既定 `experiments/finetune_RealESRGANx2plus1106`）の `train_*.log` から選びます。
- 重みを自分で選ぶときは `--weight 85k` のように渡します（`official` も可）。
- その重みの SR 画像が `--compare_dir` に必要です。`compare_checkpoints.py` で全部の重みを出していれば、そのまま使えます。
- 出力は `<compare_dir>/best_mask_filter/<画像名>_<重み名>.png` です（`original` なら `best_mask/`）。
- 色の濃さは `--alpha`（既定 0.35）で変えられます。

## 例

```bash
# 北が上に投影した画像で、閾値を下げて試す
python scripts/evaluate_checkpoints_mask.py --detector filter --geometry north_up --k_sigma 5

# xlsx を別の場所から読む
python scripts/evaluate_checkpoints_mask.py --detector filter --meta D:/lroc/meta/nac_a.xlsx D:/lroc/meta/nac_b.xlsx
```

## 既知の限界（`filter`）

- 入射角が小さい画像（例 18°）では影が短く、ボルダーの検出が弱くなります。50〜70° が望ましいです。
- 急な斜面では、斜面全体の明暗が凹凸の信号と混ざります。
- クレーターの半径は、3〜40 m のうち一番強く反応したスケールの値です。正確な直径ではありません。
- 本物の LROC 画像では、まだ検証していません。

---

# 重みの変換（`convert_x4_to_x2.py`）

公式の `RealESRNet_x4plus.pth`（x4 の Real-ESRNet）を、x2 用の RRDBNet（`scale: 2`）の初期重みに変換します。
x2 の Real-ESRNet は公式に配布されていません。Real-ESRGAN の x2 重みから始めると GAN の癖が残るので、これで代わりにします。
使い方は 2 通りです。サーバーで、`experiments/pretrained_models/RealESRNet_x4plus.pth` を置いてから実行します。

## 1. 形の確認（`--check_only`。保存しない）

x4 と x2 で、形が違うキーが `conv_first.weight` だけかを調べます。

```bash
python scripts/convert_x4_to_x2.py --check_only
```

| 出力 | 意味 |
|---|---|
| `形が違うキー: 1 個` と `conv_first.weight: x4 (64, 3, 3, 3) -> x2 (64, 12, 3, 3)` | 想定どおり。このまま変換に進める |
| `-> 形が違うのは conv_first.weight だけです` | 確認 OK |
| `形が違う層が conv_first.weight だけではありません。変換せずに止めます` | 想定外。内容を確認してから進める（変換は始まらない） |

x2 の形は、basicsr が入っていれば `RRDBNet(scale=2)` から、無ければ `--x2_ref`（既定 `RealESRGAN_x2plus.pth`）から取ります。

## 2. 変換

```bash
python scripts/convert_x4_to_x2.py
```

- `conv_first.weight`: x4 の入力チャンネル `c` の重みを、x2 の入力チャンネル `c*4+0〜3` に 4 つ複製して 4 で割ります（pixel_unshuffle の順）。
- ほかの層（`conv_first.bias` を含む）: そのままコピーします。
- 保存先は `experiments/pretrained_models/RealESRNet_x2plus_from_x4.pth` で、`params_ema` と `params` の両方に入ります。

| 引数 | 既定 | 中身 |
|---|---|---|
| `--x4` | `experiments/pretrained_models/RealESRNet_x4plus.pth` | 変換元 |
| `--x2_ref` | `experiments/pretrained_models/RealESRGAN_x2plus.pth` | 形の比較用（basicsr が無いときだけ使う） |
| `--output` | `experiments/pretrained_models/RealESRNet_x2plus_from_x4.pth` | 変換後の保存先 |
| `--check_only` | なし | 付けると形の確認だけして保存しない |

## 3. 変換後の確認と学習

```bash
# 変換した重みで推論して、真っ黒やノイズだらけでないか見る（画質は気にしない）
python inference_realesrgan.py -n RealESRGAN_x2plus -i ./inputs --outscale 2 \
  --model_path experiments/pretrained_models/RealESRNet_x2plus_from_x4.pth \
  --output ./result/check_x4_to_x2

# 学習（L1 だけ・mild 劣化）。yml の pretrain_network_g は上の変換後の重みに向けてある
python realesrgan/train.py -opt options/finetune_realesrnet_x2plus_mild.yml
```

学習の背景と注意は、トップの `README.md` の「Real-ESRNet 版」を見てください。

---

# 検証 PSNR の推移を並べて比べる（`plot_val_psnr.py`）

複数の実験の検証 PSNR を、1 枚のグラフに重ねます。例えば、Real-ESRGAN（GAN 版）と Real-ESRNet（L1 だけ）で、
x4 から変換した初期重みの ESRNet が GAN 版に追いついたかを見ます。
ログの読み方は `plot_training_log.py` と同じです（`experiments/<名前>/train_*.log` を読む）。

## 使い方

`--exp 凡例名 ログ（またはフォルダ）` を、比べる実験の数だけ（2 回以上）付けます。

```bash
python scripts/plot_val_psnr.py \
  --exp "Real-ESRGAN (GAN)" experiments/finetune_RealESRGANx2plus_mild \
  --exp "Real-ESRNet (L1)"  experiments/finetune_RealESRNetx2plus_mild \
  --output result/val_psnr_compare.png
```

| 引数 | 既定 | 中身 |
|---|---|---|
| `--exp` | （必須。2 回以上） | `凡例名 ログのパス [続きのログ ...]`。パスはフォルダでもファイルでもよい |
| `--output` | `result/val_psnr_compare.png` | グラフの保存先。CSV も同じ名前（`.csv`）で保存される |
| `--metric` | `psnr` | 描く評価値 |
| `--val_name` | 最初に見つかったもの | 検証データが複数あるとき、ログの `Validation <名前>` で選ぶ |
| `--title` | `Validation PSNR` | グラフのタイトル |

- **途中から再開してログが分かれているとき:** フォルダを渡せば、中の `train_*.log` を日時順に全部つなげます。ファイルで渡すときは古い順に並べます。同じ iter が重なったら、新しいログの値を使います。
- **出力:** 横軸が iter、縦軸が PSNR のグラフ（最高値に ★）と CSV（iter と各実験の値）。標準出力に、各実験の最初・最後・最高の値が出ます。

## 注意

- **val の LR がそろっている実験だけを比べてください。** mild の学習は `dataset/val/lq_bicubic`（bicubic 縮小）を使います。強い劣化の学習（`finetune_RealESRGANx2plus1106` など）は `dataset/val/lq` なので、PSNR の意味が違い、並べても比べられません。
- 学習中の PSNR は、「学習が進んだか」を見る目安です。bicubic は torch 版で、EDSR の学習中の val（cv2 版）とわずかに違います。モデル間の比較は評価ノートブックで行います。
- 学習が途中でも、ある分だけで描きます。
