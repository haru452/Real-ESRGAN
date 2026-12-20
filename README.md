# Real-ESRGAN（月面 NAC 画像向け改造版）

[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) をフォークして改造したもの

- 本家の README は [README_original.md](README_original.md) に移動しました（インストール方法・推論方法・モデル一覧などはそちらを参照）。
- 本家からの分岐点はコミット `a4abfb2`（2024-04-03）です。差分は `git diff a4abfb2 HEAD` で確認できます。


python Real-ESRGAN/inference_realesrgan.py -n RealESRGAN_x2plus -i ./inputs --outscale 2 --model_path ./Real-ESRGAN/experiments/finetune_RealESRGANx2plus1106/models/net_g_latest.pth --output ./result/RealESRGANx1106
これで実行したら、他のモデルと比べ安い

## どこに何があるか（フォルダごとの README の案内）

このリポジトリは、本家 Real-ESRGAN に月面画像用のコードを足したものです。説明は場所ごとに分かれています。迷ったら次の表から探してください。

| 知りたいこと | 見る場所 |
|---|---|
| 学習の流れ、Real-ESRGAN / Real-ESRNet の学習、mild・blur055・blur045-065 の劣化、グラフ、推論 | この `README.md` |
| EDSR の学習・検証・ONNX への書き出し・推論、各スクリプトの役割 | `EDSR/README.md` |
| EDSR の学習のこれまでの経緯・結果・次にやること | `EDSR/NOTES_edsr_degradation.md` |
| 劣化画像（LR）をどう作っているか、Real-ESRGAN と EDSR の劣化の比較 | `EDSR/NOTES_realesrgan_degradation.md` |
| 重みの比較（`compare_checkpoints.py`）、障害物検出と縁のシャープさの評価、x4 重みの x2 への変換（`convert_x4_to_x2.py`）、検証 PSNR のグラフ（`plot_val_psnr.py`） | `scripts/README.md` |
| 本家のインストール・推論・モデル一覧 | `README_original.md`（中国語版は `README_CN.md`） |
| 本家の学習方法・FAQ・モデル一覧など | `docs/`（`Training.md`、`FAQ.md`、`model_zoo.md` など） |
| 学習設定 | `options/`（`*.yml`）。劣化だけの設定は `EDSR/degradation_lunar_*.yml` |
| 公式の重みの置き場所 | `experiments/pretrained_models/`（学習用）、`weights/`（推論用）。どちらも中身は「ここに置く」という一言だけ |
| AI に作業を頼むときのルール | `AGENTS.md` |
| HAT の学習 | 別リポジトリ `HAT/` の `README.md`（EDSR・HAT と同じ劣化にそろえる設定もそちらの `options/train/`） |

---

## 本家からの変更点

### 1. データセット作成ノートブックを追加（`createDataset.ipynb`）

Google Colab 上で、QuickMap から保存した NAC 画像を学習用パッチに変換します。

1. Google Drive をマウントし、`/content/drive/My Drive/Research/data_input/*.tif` を更新日時の古い順に読み込む
2. `process_screenshot()` で余分な部分を切り落とす
   - 上 80px・下 120px を固定で削除（スマホのステータスバー・ナビゲーションバー分）
   - 周囲の黒い縁を自動でトリミング（明るさ 10 以下を「暗い」とみなす）
3. 1024×1024 のパッチに分割し、`/content/drive/My Drive/Research/B` に `.tif` で保存
   - 1024×1024 に満たない端の部分は保存しない
   - メモリ節約のため、1 枚ずつ処理して終わったら解放する
4. ノートブック末尾の「いらなくなったコードが下にある」以降は旧コード（未使用）

### 2. 劣化モデルから JPEG 圧縮を除去（`realesrgan/models/realesrgan_model.py`）

Real-ESRGAN は高解像度画像に「ぼかし → リサイズ → ノイズ → JPEG 圧縮」を 2 回かけて低解像度画像を合成します。
このうち **JPEG 圧縮（`DiffJPEG`）を 1 回目・2 回目とも無効化**しました（該当行をコメントアウト）。

- ぼかし・リサイズ・ノイズ・sinc フィルタはそのまま残っています
- ファイル全体に日本語の解説コメントを追加しています

### 3. マルチスケール画像の保存形式を TIFF に変更（`scripts/generate_multiscale_DF2K.py`）

縮小画像の出力を `.png` から `.tif` に変更しました。

### 4. `setup.py` のバージョン取得を固定値に変更

`get_version()` が `'0.3.0'` を直接返すようにしました（`version.py` の読み込みで失敗するのを回避するため）。

### 5. 学習設定（`options/`）

| ファイル | 状態 | 内容 |
|---|---|---|
| `finetune_realesrnet_x4plus.yml` | 新規 | x4 ESRNet（1 段階目）のファインチューニング。70k iter、50k で学習率半減、batch 4 |
| `finetune_realesrgan_x4plus.yml` | 変更 | x4 GAN のファインチューニング（公式の `RealESRNet_x4plus.pth` から開始）。データを `dataset/` に、seed 1、batch 4、150k iter（130k で学習率半減）、1k iter ごとに保存 |
| `finetune_realesrnet_x2plus.yml` | 新規 | x2 ESRNet。公式の `RealESRGAN_x2plus.pth` から開始（ESRNet x2 の重みは非公開のため）。100k iter、検証データあり |
| `finetune_realesrgan_x2plus.yml` | 新規 | x2 GAN のファインチューニング（公式の `RealESRGAN_x2plus.pth` と `RealESRGAN_x2plus_netD.pth` から開始）。150k iter（125k で学習率半減）、batch 4、検証データあり |
| `finetune_realesrgan_x2plus_mild.yml` | 新規 | 上の x2 GAN 設定のコピー。劣化を EDSR / HAT と同じ弱い劣化（`EDSR/degradation_lunar_mild.yml` と同じ値）にし、学習画像を `dataset/high6`、val の LR を bicubic、50k iter にしたもの。モデルは `realesrgan/models/realesrgan_mild_model.py`（元のモデルのコピーで、劣化と正解を USM なしの GT から作る）。使う前に `python scripts/generate_meta_info.py --input dataset/high6 --root dataset --meta_info dataset/meta_info_high6.txt` と `python scripts/generate_val_lq.py --mode bicubic --scale 2 --lq dataset/val/lq_bicubic` を実行する |
| `train_realesrgan_x4plus.yml` | 変更 | データを `dataset/` に変更 |
| `train_realesrgan_x2plus.yml` | 変更 | Colab の Drive 上データを使用、gt_size 128、batch 4、worker 2、133.2k iter |

### 6. 検証用の低解像度画像を作るスクリプトを追加（`scripts/generate_val_lq.py`）

`dataset/val/gt` の高解像度画像から、`dataset/val/lq` に低解像度画像を作ります。

- 劣化のかけ方は学習時と同じです（USM シャープ → ぼかし・リサイズ・ノイズを 2 回 → sinc フィルタ。JPEG 圧縮なし）。パラメータは `--opt` で指定した学習設定から読みます
- 乱数の種を固定しているので、何度実行しても同じ画像になります
- 出力のファイル名は高解像度画像と同じです（検証時に同じ名前どうしで組になるため）
- 8bit と 16bit の画像に対応しています。グレースケールは 3 チャンネルにそろえます
- 縦横が倍率で割り切れない画像はスキップします（検証時に大きさがずれるため）

```bash
# 学習と同じ劣化（倍率は設定ファイルの scale）
python scripts/generate_val_lq.py --opt options/finetune_realesrgan_x2plus.yml

# 単純な bicubic 縮小だけにしたい場合
python scripts/generate_val_lq.py --mode bicubic --scale 2
```

| オプション | 既定値 | 意味 |
|---|---|---|
| `--gt` | `dataset/val/gt` | 高解像度画像のフォルダ |
| `--lq` | `dataset/val/lq` | 出力先フォルダ |
| `--opt` | `options/finetune_realesrgan_x2plus.yml` | 劣化パラメータを読む学習設定 |
| `--scale` | 設定ファイルの `scale` | 縮小倍率 |
| `--mode` | `degrade` | `degrade`（学習と同じ劣化）か `bicubic`（縮小のみ） |
| `--seed` | `0` | 乱数の種 |

### 7. 学習ログをグラフにするスクリプトを追加（`scripts/plot_training_log.py`）

学習ログから PSNR・損失・学習率のグラフを画像で保存します。使い方は下の「学習の様子をグラフで見る」を参照。

### 8. 途中保存の重みを見比べるスクリプトを追加（`scripts/compare_checkpoints.py`）

途中保存の重みごとに val の画像を超解像して、並べた比較画像を作ります。使い方は下の「途中保存の重みを見比べる」を参照。

### 9. 重みごとの障害物検出の違いを調べるスクリプトを追加（`scripts/evaluate_checkpoints_mask.py`）

先行研究の障害物検出を SR 画像と GT 画像にかけ、マスクの違いを重みごとに線グラフにします。使い方は下の「重みごとの障害物検出の違いを線グラフにする」を参照。

### 10. 縁のシャープさを調べるスクリプトを追加（`scripts/evaluate_edge_sharpness.py`）

超解像で、なだらかな縁（degraded なクレーター）がくっきりした縁（fresh）に見えていないかを、GT と比べて調べます。使い方は下の「縁のシャープさで fresh に見えていないかを調べる」を参照。

---

## 使い方（学習の流れ）

フォルダ構成（Colab 版の `train_realesrgan_x2plus.yml` 以外）:

```
dataset/
├── (高解像度パッチ画像)
├── meta_infometa_info_imagesmultiscale.txt   # 学習画像の一覧
└── val/                                       # 検証用（x2 の設定ファイルだけが使う）
    ├── gt/   # 検証用の高解像度画像（自分で置く）
    └── lq/   # 検証用の低解像度画像（手順 3 で作る）
```

1. `createDataset.ipynb` を Colab で実行し、1024×1024 のパッチを作る
2. パッチを `dataset/` に置き、画像一覧（meta_info）を作る

   ```bash
   python scripts/generate_meta_info.py \
     --input dataset/high6 \
     --root dataset \
     --meta_info dataset/meta_infometa_info_imagesmultiscale.txt \
     --check
   ```

3. （検証する場合）検証用の画像を作る
   1. 学習に使っていないパッチを何枚か `dataset/val/gt/` に置く
   2. 低解像度画像を作る（`dataset/val/lq/` に同じ名前で保存される）

      ```bash
      python scripts/generate_val_lq.py --opt options/finetune_realesrgan_x2plus.yml
      ```

   - `--opt` には、これから使う学習設定を指定する（倍率と劣化の強さがそこから決まる）
   - 細かいオプションは上の「6. 検証用の低解像度画像を作るスクリプトを追加」を参照
   - x4 の設定ファイル（`finetune_realesrgan_x4plus.yml`）は検証の設定がコメントアウトされているので、そのままならこの手順は不要。検証したいときは、そのファイルの `val:` の 2 か所（`datasets` の中と末尾）のコメントを外し、`dataroot_gt` を `dataset/val/gt`、`dataroot_lq` を `dataset/val/lq` にする

4. 本家の事前学習済み重みを `experiments/pretrained_models/` に置く
   - x4: `RealESRNet_x4plus.pth`、`RealESRGAN_x4plus_netD.pth`
   - x2: `RealESRGAN_x2plus.pth`、`RealESRGAN_x2plus_netD.pth`
5. 公式の重みから GAN をファインチューニングする

   ```bash
   # x4
   python realesrgan/train.py -opt options/finetune_realesrgan_x4plus.yml

   # x2
   python realesrgan/train.py -opt options/finetune_realesrgan_x2plus.yml
   ```

6. できた重みで推論する（下の「推論（超解像の実行）」を参照）

学習した重みは `experiments/<設定ファイルの name>/models/` に保存されます。

- 途中経過: `net_g_<iter数>.pth`（例: `net_g_150000.pth`）
- 学習が最後まで終わったとき: `net_g_latest.pth`

---

## EDSR / HAT と同じ弱い劣化で学習する（`finetune_realesrgan_x2plus_mild.yml`）

卒論で CNN（EDSR）・GAN（Real-ESRGAN）・Transformer（HAT）を比べるため、劣化を 3 モデルでそろえた x2 の学習です。
上の `finetune_realesrgan_x2plus.yml` は Real-ESRGAN 既定の強い劣化なので、モデルの違いと劣化の違いを区別できません。

### 元の学習との違い

| | 元（`finetune_realesrgan_x2plus.yml`） | mild（`finetune_realesrgan_x2plus_mild.yml`） |
|---|---|---|
| 劣化 | 強い（ぼかし最大 3 を 2 回、ノイズ最大 30、ランダムな拡大縮小、sinc） | `EDSR/degradation_lunar_mild.yml` と同じ（ぼかし σ 1.0〜2.2 → ちょうど 1/2 に縮小 → ノイズ σ 1.5〜7、白黒） |
| 劣化と正解の元画像 | USM（輪郭強調）をかけた GT | USM なしの GT（EDSR と同じ） |
| 学習画像 | `meta_infometa_info_imagesmultiscale.txt` の一覧 | `dataset/high6`（EDSR と同じ） |
| 学習中の val の LR | `dataset/val/lq`（強い劣化） | `dataset/val/lq_bicubic`（bicubic 縮小） |
| 長さ | 150k iter（125k で学習率半分） | 50k iter（40k で学習率半分） |
| モデル | `realesrgan/models/realesrgan_model.py` | `realesrgan/models/realesrgan_mild_model.py`（元のコピー。劣化の元画像だけ変更） |

ネットワーク、損失（L1 + perceptual + GAN）、学習率、batch、gt_size は同じです。損失は各モデルの特徴なのでそろえません。

### 手順（サーバーで実行）

1. 学習画像の一覧を作る（EDSR と同じ `dataset/high6` を使う）

   ```bash
   python scripts/generate_meta_info.py \
     --input dataset/high6 \
     --root dataset \
     --meta_info dataset/meta_info_high6.txt
   ```

2. 学習中の val 用に、bicubic で縮小した LR を作る

   ```bash
   python scripts/generate_val_lq.py --mode bicubic --scale 2 \
     --gt dataset/val/gt --lq dataset/val/lq_bicubic
   ```

3. 公式の重み（`RealESRGAN_x2plus.pth`、`RealESRGAN_x2plus_netD.pth`）が `experiments/pretrained_models/` にあることを確認する
4. 学習する

   ```bash
   python realesrgan/train.py -opt options/finetune_realesrgan_x2plus_mild.yml
   ```

5. 重みは `experiments/finetune_RealESRGANx2plus_mild/models/` に保存される。推論は下の「推論（超解像の実行）」と同じで、`--model_path` をこのフォルダの重みにする

   ```bash
   python inference_realesrgan.py -n RealESRGAN_x2plus -i ./inputs --outscale 2 \
     --model_path experiments/finetune_RealESRGANx2plus_mild/models/net_g_latest.pth \
     --output ./result/RealESRGAN_mild
   ```

6. 評価ノートブックの出力フォルダを `./result/RealESRGAN_mild` に差し替えて、3 モデルの比較をやり直す

### 注意

- **学習の長さの目安:** EDSR（30 エポック、1 エポック = high6 の枚数 N パッチ）と見た画素数をそろえると、`total_iter ≒ 1.05 × N`。前回は val が 10k iter 付近で最高だったので 50k にしてある。変えるときは yml の `total_iter` と `milestones` を直す
- **正解の USM:** 正解画像も EDSR / HAT とそろえるため、`l1_gt_usm` と `percep_gt_usm` を `False` にしてある。公式どおり USM をかけた正解で学習したいときは `True` に戻す（劣化の元画像は `deg_from_usm` で切り替え）
- **学習中の val の値:** bicubic は torch 版で、EDSR の学習中の val（cv2 版）とわずかに違う。学習中の値は推移を見る目安にして、3 モデルの比較は評価ノートブックで行う
- **劣化を弱くした影響:** 評価の LR（bicubic）に近くなるので、3 モデルとも点数が上がりやすい。AI どうしの比較は公平になるが、Drizzle との比較では AI が実際より良く出やすい。卒論では限界として書く

### Real-ESRNet 版（L1 だけ。`finetune_realesrnet_x2plus_mild.yml`）

Real-ESRGAN が EDSR / HAT と違う結果になる原因が「GAN + perceptual 損失」かどうかを確かめるための学習です。
上の mild と**劣化・学習画像・val・batch・gt_size・学習率・学習の長さ・初期重みは同じ**で、違うのは**損失が L1 だけ**（判別器・perceptual・GAN なし）という点だけです。
モデルは `realesrgan/models/realesrnet_mild_model.py`（劣化は `realesrgan_mild_model.py` と同じ。JPEG なし、USM なし）です。

手順（サーバーで実行）:

1. 上の手順 1・2（`meta_info_high6.txt` と `lq_bicubic` の作成）を済ませておく。mild の GAN 版を学習した後ならすでにある
2. 初期重みを作る。x2 の Real-ESRNet 公式重みは配布されていないので、公式の `RealESRNet_x4plus.pth`（`experiments/pretrained_models/` に置く）を x2 用に変換する。GAN の癖を持ち込まないための選択

   ```bash
   python scripts/convert_x4_to_x2.py --check_only   # 形が違うのが conv_first.weight だけか確認（保存しない）
   python scripts/convert_x4_to_x2.py                # 変換して RealESRNet_x2plus_from_x4.pth を保存
   ```

   `conv_first` だけ入力が 3ch → 12ch（pixel_unshuffle）になるので、x4 の重みを 4 つ複製して 4 で割る。他の層はそのままコピー。形が違う層が `conv_first` 以外にもあると、スクリプトは止まる

   各コマンドの出力の見方と引数は `scripts/README.md` の「重みの変換」にあります

   変換後は、変換した重みで 1 枚推論して、真っ黒やノイズだらけでないか確認する（コマンドも同じ場所）
3. 学習する

   ```bash
   python realesrgan/train.py -opt options/finetune_realesrnet_x2plus_mild.yml
   ```

4. 重みは `experiments/finetune_RealESRNetx2plus_mild/models/` に保存される。推論は mild の GAN 版と同じで、`--model_path` をこのフォルダの重みにする

   ```bash
   python inference_realesrgan.py -n RealESRGAN_x2plus -i ./inputs --outscale 2 \
     --model_path experiments/finetune_RealESRNetx2plus_mild/models/net_g_latest.pth \
     --output ./result/RealESRNet_mild
   ```

注意: 初期重みは x4 の Real-ESRNet を変換したものなので、`conv_first` は元の x4 の重みと厳密には同じではありません（x2 に合わせた近似）。mild の GAN 版（x2plus 重みから開始）とは初期重みが違うので、考察ではこの点を書いてください。

---

## ぼかしを弱めた劣化で学習し直す（`blur055` / `blur045-065`）

mild の劣化は、GT にガウスぼかし（σ 1.0〜2.2、HR の画素単位）をかけてから 1/2 に縮小します。
LROC NAC のカメラ自体のぼけ（PSF）は、論文からの見積もりで σ 0.55 です。評価用の LR は GT を bicubic で縮小しただけでぼかしを足していないので、学習で足すぼけが大きすぎると、モデルがぼけを取りすぎて、クレーターが実際より新しく見えるおそれがあります。そこで、ぼかしだけを弱めた設定を用意しました。

### 設定ファイル

mild を元に、`blur_sigma` だけを変えています。ノイズ、カーネルの種類と確率・大きさ、2 段目のぼかしなし、初期重み、損失、学習回数は mild と同じです。

| 名前 | `blur_sigma`（HR の画素） | ねらい |
|---|---|---|
| mild（元） | `[1.0, 2.2]` | 元画像の測定値（σ 1.3〜1.8）を少し広げた範囲 |
| `blur055` | `[0.55, 0.55]`（basicsr を使うモデルは `[0.55, 0.5501]`） | カメラの PSF（σ 0.55）に固定 |
| `blur045-065` | `[0.45, 0.65]` | 0.55 を中心に ±0.1 の幅を持たせた版（学習のしやすさのため） |

- basicsr（Real-ESRGAN、Real-ESRNet、HAT）は `blur_sigma` の下限が上限より小さいことを要求します（`assert`）。そのため `blur055` は `[0.55, 0.5501]`（幅 0.0001）にしてあります。EDSR は自前のカーネル生成なので `[0.55, 0.55]` のまま動きます。
- 異方性（aniso）カーネルは、縦と横の σ が別々に、どちらも `blur_sigma` の範囲から選ばれます。範囲を固定すれば、縦横とも固定されます。
- 実験名と保存先は、モデルごとに別の名前にしてあります（mild、blur055、blur045-065 で重なりません）。

| モデル | `blur055` | `blur045-065` |
|---|---|---|
| EDSR（劣化の設定） | `EDSR/degradation_lunar_blur055.yml` | `EDSR/degradation_lunar_blur045-065.yml` |
| Real-ESRGAN（GAN 版） | `options/finetune_realesrgan_x2plus_blur055.yml` | `options/finetune_realesrgan_x2plus_blur045-065.yml` |
| Real-ESRNet（L1 だけ） | `options/finetune_realesrnet_x2plus_blur055.yml` | `options/finetune_realesrnet_x2plus_blur045-065.yml` |
| HAT（`HAT/` リポジトリ） | `options/train/train_HAT-L_SRx2_finetune_realesrgan_blur055.yml` | `options/train/train_HAT-L_SRx2_finetune_realesrgan_blur045-065.yml` |

### val を 400 枚に絞る（`blur045-065`。学習の前に 1 回）

```bash
# Real-ESRGAN フォルダで。EDSR の --val_max_images 400 と同じ関数 (edsr_val.py の list_images / pick_evenly) で選ぶので、必ず同じ 400 枚になる
python -c "import sys, os; sys.path.insert(0, 'EDSR'); from edsr_val import list_images, pick_evenly; ps = pick_evenly(list_images('dataset/val/gt'), 400); open('dataset/val/val400_meta.txt', 'w', newline='\n').write(''.join(os.path.basename(p) + '\\n' for p in ps)); print(len(ps), '枚')"

# 全部の名前が GT と LQ にあるか確かめる (何も出なければ OK。無いと、最初の検証 (5k iter) で止まるので、学習の前に必ず確認する)
for d in dataset/val/gt dataset/val/lq_bicubic; do while read f; do [ -e "$d/$f" ] || echo "無い: $d/$f"; done < dataset/val/val400_meta.txt; done

# HAT にもコピーして、同じように確かめる (HAT フォルダで)
cp ../Real-ESRGAN/dataset/val/val400_meta.txt datasets/val/
for d in datasets/val/GT datasets/val/LR; do while read f; do [ -e "$d/$f" ] || echo "無い: $d/$f"; done < datasets/val/val400_meta.txt; done
```

- 作ったリストは `dataset/val/val400_meta.txt`（Real-ESRGAN）と `datasets/val/val400_meta.txt`（HAT）です。各行は GT のファイル名だけで、LQ は `dataroot_lq` の同じ名前を探します。
- basicsr の `meta_info_file` は、名前が無くても最初は気づかず、**最初の検証で初めて止まります**。上の確認で、何も出ないことを学習の前に確かめてください。
- HAT の `datasets/val` は、README に全 1909 枚とあります。Real-ESRGAN 側の `dataset/val/gt`（EDSR が使う val）と同じ画像の集まりとは限りません。上の確認で「無い」が出たら、同じ 400 枚にはできないので、教えてください。

### 学習コマンド（サーバーで。`blur045-065` の例）

準備は mild と同じです（`meta_info_high6.txt` と `lq_bicubic` を作っておく。Real-ESRNet は初期重みの変換も先に済ませる）。

```bash
# EDSR（Real-ESRGAN フォルダで）
python EDSR/edsr_fine_tuning_realesrgan.py --deg_yml ./EDSR/degradation_lunar_blur045-065.yml --weight_path ./EDSR/EDSR_x2.pt --hr_dir ./dataset/high6 --scale 2 --batch_size 16 --epochs 30 --lr 1e-5 --val_hr_dir ./dataset/val/gt --val_max_images 400 --early_stop 0 --export_weights last --log_dir ./EDSR/edsr_logs_blur045-065 --output_path ./EDSR/edsr_scale2_blur045-065.onnx

# Real-ESRGAN（GAN 版。Real-ESRGAN フォルダで）
python realesrgan/train.py -opt options/finetune_realesrgan_x2plus_blur045-065.yml

# Real-ESRNet（Real-ESRGAN フォルダで）
python realesrgan/train.py -opt options/finetune_realesrnet_x2plus_blur045-065.yml

# HAT（HAT フォルダで）
python hat/train.py -opt options/train/train_HAT-L_SRx2_finetune_realesrgan_blur045-065.yml
```

- **`blur045-065` の val は 400 枚だけ使います**（`val_freq` と重みの保存 `save_checkpoint_freq` は変えていません）。前回の mild の学習で、val の PSNR が bicubic 拡大より低かったので、blur045-065 でその差が縮まるかを見るためです。val が多いと学習時間が長くなるので、4 モデルで同じ 400 枚にしました。EDSR の `--val_max_images 400` は、名前順に並べた全体から**等間隔**に 400 枚を選びます（ランダムではなく、毎回同じ）。Real-ESRGAN・Real-ESRNet・HAT は、その 400 枚のファイル名のリスト（`meta_info_file`）を yml に渡します。元の val フォルダは動かしません。リストは学習の前に、サーバーで 1 回作ります。
- EDSR のコマンドは、`EDSR/NOTES_edsr_degradation.md` の mild の学習と同じ引数で、`--deg_yml`、`--log_dir`、`--output_path` だけを変えたものです（`--val_hr_dir ./dataset/val/gt --val_max_images 400` も同じ）。ONNX には最後の重みが書き出され、途中の重みは `--save_every`（既定 10）ごとに `checkpoint_epoch<N>.pt` として実行したフォルダに保存されます。**mild の学習を同じフォルダで回していたら上書きされる**ので、先に別の場所へ移してください。
- **`blur055` は val を全枚使います**（yml は mild のまま）。EDSR は、上のコマンドの `blur045-065` を `blur055` に置き換え、`--val_max_images 400` を付けるかどうかを決めます。val の LR は mild と同じ bicubic です。PSNR のグラフは `scripts/plot_val_psnr.py` で並べられます（枚数が違うと PSNR は直接比べられません。bicubic との差なら比べられます）。
- 結果は `experiments/<yml の name>/` に保存されます。推論は、`--model_path`（EDSR は `--weight_path`）をその重みにするだけです。

---

## 学習の様子をグラフで見る

### 方法 1: 学習ログからグラフ画像を作る（`scripts/plot_training_log.py`）

学習ログ `experiments/<name>/train_*.log` を読み、PSNR などの評価値・損失・学習率のグラフを画像で保存します。
画面のないサーバーでも使えます。学習中に実行すれば、その時点までのグラフになります。

```bash
# x2（既定）
python scripts/plot_training_log.py

# x4
python scripts/plot_training_log.py experiments/finetune_RealESRGANx4plus_400k
```

実験フォルダの中に次の 2 つができます。

- `training_curves.png`: グラフ
  - PSNR は点と線で描き、一番良い点に ★ を付けます
  - 損失は揺れが大きいので、そのままの値（薄い線）と移動平均（濃い線）を重ねます
- `val_metrics.csv`: 検証ごとの評価値（iter と PSNR）

| オプション | 既定値 | 意味 |
|---|---|---|
| （最初の引数） | `experiments/finetune_RealESRGANx2plus` | 実験フォルダ、またはログファイル |
| `-o` | 実験フォルダ | 出力先フォルダ |
| `--smooth` | `20` | 損失の移動平均の幅（ログの行数。1 行 = 100 iter）。`1` で平均しない |

途中から再開してログが複数ある場合も、まとめて 1 本の線にします。

### 方法 2: TensorBoard

設定ファイルで `use_tb_logger: true` になっているので、`tb_logger/<name>/` に記録されています。

```bash
# サーバーで
tensorboard --logdir tb_logger --port 6006

# 手元のパソコンで（つないだまま、ブラウザで http://localhost:6006 を開く）
ssh -L 6006:localhost:6006 <ユーザー名>@<サーバー>
```

### グラフを見るときの注意

- PSNR は 1 万 iter ごとにしか記録されません（`val_freq`）
- GAN の学習では、見た目が良くなっても PSNR が下がることがあります。最終的には、途中保存の重みで実際に超解像した画像を見比べて選んでください
- `l_g_gan` と `l_d_*` は上下に揺れ続けるのが普通です。どれかが 0 付近に張り付いたら、学習がうまくいっていないサインです

---

## 途中保存の重みを見比べる（`scripts/compare_checkpoints.py`）

GAN の学習では PSNR が下がっても見た目が良くなることがあるので、重みごとに同じ画像を超解像して目で比べます。

`experiments/<name>/models/net_g_*.pth` を 1 つずつ読み込み、val の LQ 画像（既定は 5 枚）を超解像します。

```bash
# x2（既定）: 全部の重みで、ランダムな 5 枚
python scripts/compare_checkpoints.py

# 重みを絞る（おすすめ）
python scripts/compare_checkpoints.py --iters 10000 50000 100000 150000

# 多くの画像で平均を見る（50 枚。比較画像は最初の 5 枚だけ作る）
python scripts/compare_checkpoints.py --num 50 --grid_num 5

# 画像を指定し、中央 256px を拡大して見る
python scripts/compare_checkpoints.py --images 0001 0002 --crop 256

# 公式の重みも並べる
python scripts/compare_checkpoints.py --official weights/RealESRGAN_x2plus.pth
```

出力は `experiments/<name>/compare/` に保存されます。

- `compare_<画像名>.png`: LQ・各重みの出力・GT を並べた画像（タイトルに PSNR）
- `<画像名>/<重み名>.png`: 各重みの出力画像
- `psnr.csv`: 画像ごと・重みごとの PSNR（GT があるとき）。最後の `MEAN` の行が全画像の平均

| オプション | 既定値 | 意味 |
|---|---|---|
| `--exp` | `experiments/finetune_RealESRGANx2plus1106` | 実験フォルダ |
| `--lq_dir` / `--gt_dir` | `dataset/val/lq` / `dataset/val/gt` | val の画像フォルダ（GT が無ければ PSNR は出さない） |
| `--images` | （ランダム） | 使う画像名（拡張子なし） |
| `--num` / `--seed` | `5` / `0` | ランダムに選ぶ枚数と乱数の種（種が同じなら同じ画像）。平均を見るなら 20〜50 くらい |
| `--grid_num` | `5` | 並べた比較画像を作る枚数（先頭からこの枚数だけ。他の画像も出力と PSNR は保存される） |
| `--iters` | （全部） | 比較する iter |
| `--official` | なし | 公式の重みのパス |
| `--scale` | `2` | 倍率（x4 の実験なら `4`、`--exp` も変える） |
| `--cols` | `3` | 比較画像の列数 |
| `--crop` | `0` | 中央を切り出す大きさ（px）。`0` で全体 |
| `--tile` | `0` | タイルサイズ。GPU メモリ不足のとき `256` など |
| `--output` | `<exp>/compare` | 出力先 |

- `--iters` を省略すると 5k 刻みで全部（30 個）を処理するので、比較画像が大きくなります
- 処理中は、進み具合と残り時間の目安（`[超解像 12/60] ... 残り約 8分`）が 1 枚ごとに出ます。枚数が多いときの目安にしてください
- 重みは学習時の val と同じ `params_ema` を読み込みます

## 重みごとの障害物検出の違いを線グラフにする（`scripts/evaluate_checkpoints_mask.py`）

「途中保存の重みを見比べる」の出力を使い、先行研究の障害物検出（`evaluate.py`）を SR 画像と GT 画像にかけて、マスクの違いを重みごとに調べます。
検出の処理は `scripts/crater_mask.py` にまとめてあります。先に `compare_checkpoints.py` を実行しておいてください（流れは次のとおり）。

```bash
# 1. 重みごとに超解像する（compare/ に画像ができる）。公式の重みを並べると、差のグラフも作れる
#    以前の結果が残っていると混ざるので、compare/ は先に消すか、--output で別の場所にする
python scripts/compare_checkpoints.py --official weights/RealESRGAN_x2plus.pth

# 2. 障害物検出をかけて、GT のマスクとの違いを線グラフにする
python scripts/evaluate_checkpoints_mask.py
```

オプションを付ける例:

```bash
python scripts/evaluate_checkpoints_mask.py --ratio 0.5 --no-save-images
```

`experiments/<name>/compare/` に次が保存されます。

- `mask_diff_curves.png`: iter ごとの線グラフ。画像ごとの薄い線と、**全画像の平均（赤の太線）とばらつき（±1 標準偏差の帯）**。
  - 上の段: 値そのもの。公式の重みは平均の横の点線
  - 下の段: **公式の重みとの差**。画像ごとの違い（クレーターの数など）が消えて、重みの効果だけが見える。0 が「公式と同じ」。クレーターの数・面積は 0 より下、IoU は 0 より上なら、公式より GT に近い
  - 平均は、**全画像にそろっている iter だけ**で取る（iter の集合が違う画像が混ざると、警告を出す）
  - 違う塊（クレーター）の数（SR のみ + GT のみ）
  - 違う塊の面積（px）
  - GT のマスクとの IoU（高いほど GT に近い）
- `mask_metrics.csv`: 画像 × 重みの数値（`image` が `MEAN` の行が、重みごとの全画像の平均）
- `<画像名>/diff_<重み名>.png`: 差分を重ねた画像（赤: SR のみ、緑: GT のみ）

| オプション | 既定値 | 意味 |
|---|---|---|
| `--compare_dir` | `experiments/finetune_RealESRGANx2plus1106/compare` | `compare_checkpoints.py` の出力 |
| `--gt_dir` | `dataset/val/gt` | GT 画像のフォルダ |
| `--ratio` | `0.3` | 他方のマスクとの重なり割合がこれ以下の塊を「違う塊」とする（元のコードと同じ値） |
| `--baseline` | `official` | この重みとの差を下の段に描く。無ければ下の段は作らない |
| `--no-save-images` | なし | 差分を重ねた画像を保存しない |

- 検出は先行研究の方法（`evaluate.py`）をそのまま使っています。「違う塊」は、他方のマスクとの重なり割合が `--ratio` 以下の塊です
- 画像が少ないと線が揺れるので、`compare_checkpoints.py` の `--num` で枚数を増やして平均を見てください（20 枚以上がおすすめ）
- 処理中は、進み具合と残り時間の目安が出ます

---

## 縁のシャープさで fresh に見えていないかを調べる（`scripts/evaluate_edge_sharpness.py`）

GAN の超解像は高周波を足すので、degraded（縁がなだらか）なクレーターが fresh（縁がくっきり）に見えることがあります。
マスクの重なりでは測れないので、クレーターの縁の勾配の強さを GT と比べます。

```bash
# 先に compare_checkpoints.py を実行しておく（公式の重みも並べると、差のグラフも作れる）
python scripts/evaluate_edge_sharpness.py
python scripts/evaluate_edge_sharpness.py --tol 0.2 --min_area 50
```

**やり方**
1. GT から障害物検出でマスクを作り、縁のあたり（マスクを少し太らせた領域）を塊（クレーター）ごとに分ける
2. 塊ごとに、勾配の強さ（Sobel）の平均を GT と SR で測り、**比 = SR / GT** を出す
3. 画像ごとに、比の中央値と、くっきりした塊の割合・ぼやけた塊の割合を出す

**見方**
- 比が **1 より大きい**: SR のほうがくっきり（fresh 寄り）。1 より小さい: ぼやけている
- 「くっきりした塊の割合」が大きいほど、fresh に見える塊が多い（比が 1 + `--tol` を超えた塊の割合）
- 点線は基準: `official`（公式の重み）と `bicubic`（LQ を bicubic で拡大したもの。`dataset/val/lq` があるとき）
- GT で勾配が強い場所を選んで測るので、どの重みでも比が少し低めに出ます。重み同士の違いや、点線との差を見てください

出力は `experiments/<name>/compare/` に保存されます。

- `edge_sharpness_curves.png`: iter ごとの線グラフ（上の段: 値そのもの、下の段: 公式との差。画像ごとの薄い線と全画像の平均）
- `edge_sharpness.csv`: 画像 × 重みの数値（`MEAN` の行が全画像の平均）

| オプション | 既定値 | 意味 |
|---|---|---|
| `--compare_dir` | `experiments/finetune_RealESRGANx2plus1106/compare` | `compare_checkpoints.py` の出力 |
| `--gt_dir` / `--lq_dir` | `dataset/val/gt` / `dataset/val/lq` | GT と LQ のフォルダ（LQ が無ければ bicubic は並べない） |
| `--baseline` | `official` | この重みとの差を下の段に描く |
| `--tol` | `0.1` | 比が 1 ± tol を超えたら「くっきり／ぼやけた」と数える |
| `--min_area` | `30` | これより小さい塊は除く（px） |
| `--dilate` | `2` | マスクを太らせる半径（px） |

---

## 推論（超解像の実行）

`inference_realesrgan.py` を使います。

- 自分で学習した重みは `--model_path` で指定します
- `-n` には、学習したモデルと同じ構造の公式モデル名を指定します。ネットワークの形を決めるためで、x4 なら `RealESRGAN_x4plus`、x2 なら `RealESRGAN_x2plus` です

```bash
# x4 モデル（finetune_realesrgan_x4plus.yml で学習したもの）
python inference_realesrgan.py \
  -n RealESRGAN_x4plus \
  --model_path experiments/finetune_RealESRGANx4plus_400k/models/net_g_latest.pth \
  -i inputs \
  -o results \
  -s 4

# x2 モデル（finetune_realesrgan_x2plus.yml で学習したもの）
python inference_realesrgan.py \
  -n RealESRGAN_x2plus \
  --model_path experiments/finetune_RealESRGANx2plus/models/net_g_latest.pth \
  -i inputs \
  -o results \
  -s 2
```

| オプション | 既定値 | 意味 |
|---|---|---|
| `-i` | `inputs` | 入力画像、または画像の入ったフォルダ |
| `-o` | `results` | 出力先フォルダ |
| `-n` | `RealESRGAN_x4plus` | モデルの構造（上の説明を参照） |
| `--model_path` | なし | 学習した重みファイル。省略すると公式の重みを使う（ダウンロードされる） |
| `-s` | `4` | 最終的な拡大倍率。**x2 モデルでは `-s 2` を付ける**（付けないと 4 倍に引き伸ばされる） |
| `-t` | `0`（分割なし） | 画像を分割して処理する大きさ。GPU メモリ不足（CUDA out of memory）になったら `-t 512` などを付ける |
| `--fp32` | 付けない（fp16） | GPU がない環境（CPU）で動かすときは付ける |
| `--suffix` | `out` | 出力ファイル名の末尾（`a.tif` → `a_out.tif`）。`--suffix ""` で元と同じ名前 |
| `--ext` | `auto` | 出力形式。`auto` は入力と同じ（tif なら tif） |

補足:

- グレースケール画像や 16bit の tif もそのまま入力できます
- NAC の元画像のように大きな画像は、`-t 512` などを付けて分割処理すると安全です
- 学習途中の重み（`net_g_<iter数>.pth`）を指定して、途中のモデルの結果を見ることもできます
- 公式の重みでの結果と比べたいときは、`--model_path` を外して実行します

---

## ライセンス

本家と同じ BSD-3-Clause です（[LICENSE](LICENSE)）。
