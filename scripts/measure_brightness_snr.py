"""学習画像の明るさから、論文の SNR で見たノイズ σ の上限を見積もる。

LROC NAC の論文 (Robinson et al., 2010, Space Science Reviews) の表 2 に、SNR > 42 (mare、入射角 70°) とある。
SNR = 信号 / ノイズの標準偏差 とみなすと、ノイズ σ の上限は「平均の明るさ ÷ SNR」で見積もれる。
画像ごとに平均の明るさと中央値を出し、σ の上限を計算して、CSV に保存する。

注意: SNR は「42 より大きい」という下限なので、ここで出る σ は「これ以下」の上限。
      論文の SNR は特定の条件 (mare、入射角 70°) の値で、画像ごとの本当のノイズではない。
      SNR が dB で書かれている場合は、先に比に直す (dB = 20·log10 比。42 dB なら約 126)。

使い方:
    python scripts/measure_brightness_snr.py dataset/high6
    python scripts/measure_brightness_snr.py dataset/high6 --snr 42 --noise_range 1.5 7 --output result/brightness_snr.csv

出力:
    CSV (既定 result/brightness_snr.csv): 画像名、平均の明るさ、中央値、σ の上限
    標準出力: σ の上限の最小・最大・中央値と、--noise_range の中に入る画像の割合
"""
import argparse
import csv
import os

import cv2
import numpy as np

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def list_images(folder, recursive=True):
    paths = []
    if recursive:
        for root, _, files in os.walk(folder):
            paths += [os.path.join(root, f) for f in files if f.lower().endswith(IMG_EXTS)]
    else:
        paths = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)]
    return sorted(paths)


def read_gray(path):
    """白黒 (0〜255) で読む。16bit の画像は 8bit に変換される (学習のときの読み方と同じ)。"""
    data = np.fromfile(path, dtype=np.uint8)  # 日本語などのパスでも読めるようにする
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def main():
    p = argparse.ArgumentParser(description='画像の明るさと SNR から、ノイズ σ の上限を見積もる')
    p.add_argument('folder', help='画像のフォルダ (例: dataset/high6)。中のフォルダも探す')
    p.add_argument('--snr', type=float, default=42.0,
                   help='SNR の値 (比)。論文の表 2 の mare・入射角 70° は > 42。既定 42')
    p.add_argument('--noise_range', type=float, nargs=2, default=[1.5, 7.0], metavar=('LOW', 'HIGH'),
                   help='学習の noise_range2。この範囲に σ の上限が入る画像の割合を出す。既定 1.5 7')
    p.add_argument('--output', default='result/brightness_snr.csv', help='CSV の保存先')
    p.add_argument('--no_recursive', action='store_true', help='中のフォルダは探さない')
    args = p.parse_args()

    paths = list_images(args.folder, recursive=not args.no_recursive)
    if not paths:
        raise SystemExit(f'画像が見つかりません: {args.folder}')
    print(f'{len(paths)} 枚を読みます (SNR = {args.snr:g})')

    rows, failed = [], []
    for i, path in enumerate(paths, 1):
        img = read_gray(path)
        if img is None:
            failed.append(path)
            continue
        mean, median = float(img.mean()), float(np.median(img))
        rows.append((os.path.relpath(path, args.folder), mean, median, mean / args.snr))
        if i % 500 == 0:
            print(f'  {i}/{len(paths)}')
    if not rows:
        raise SystemExit('読めた画像がありません')

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', newline='', encoding='utf-8-sig') as f:  # utf-8-sig: Excel でも文字化けしない
        w = csv.writer(f)
        w.writerow(['画像名', '平均の明るさ', '中央値', 'σの上限'])
        for name, mean, median, sigma in rows:
            w.writerow([name, f'{mean:.3f}', f'{median:.1f}', f'{sigma:.4f}'])

    means = np.array([r[1] for r in rows])
    sigmas = np.array([r[3] for r in rows])
    lo, hi = args.noise_range
    inside = (sigmas >= lo) & (sigmas <= hi)
    below, above = sigmas < lo, sigmas > hi
    n = len(rows)
    print(f'\n保存しました: {args.output} ({n} 枚)')
    if failed:
        print(f'読めなかった画像: {len(failed)} 枚 (例: {failed[0]})')
    print('\n[平均の明るさ (0〜255)]')
    print(f'  最小 {means.min():.1f} / 中央値 {np.median(means):.1f} / 最大 {means.max():.1f}')
    print(f'[σ の上限 = 平均の明るさ ÷ {args.snr:g}]')
    print(f'  最小 {sigmas.min():.2f} / 中央値 {np.median(sigmas):.2f} / 最大 {sigmas.max():.2f}')
    print(f'[noise_range2 [{lo:g}, {hi:g}] との比較]')
    print(f'  範囲の中: {inside.sum()} 枚 ({100 * inside.mean():.1f}%)')
    print(f'  下限 {lo:g} より小さい (σ の上限が範囲より低い): {below.sum()} 枚 ({100 * below.mean():.1f}%)')
    print(f'  上限 {hi:g} より大きい: {above.sum()} 枚 ({100 * above.mean():.1f}%)')


if __name__ == '__main__':
    main()
