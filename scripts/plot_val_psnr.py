"""複数の実験の検証 PSNR の推移を、1 枚のグラフに重ねて描くスクリプト。

ログの読み方は plot_training_log.py と同じ (parse_logs を使う)。
途中から再開して train_*.log が複数ある実験は、つなげて 1 本の線にする (同じ iter は新しいログを優先)。

使い方 (--exp を 2 回以上。--exp <凡例名> <ログまたは実験フォルダ> [続きのログ ...]):
    python scripts/plot_val_psnr.py \\
        --exp "Real-ESRGAN (GAN)" experiments/finetune_RealESRGANx2plus_mild \\
        --exp "Real-ESRNet (L1)"  experiments/finetune_RealESRNetx2plus_mild \\
        --output result/val_psnr_compare.png

    # 再開してログが分かれているとき: ファイルを古い順に並べる (フォルダを渡せば、その中の train_*.log を日時順に全部読む)
    python scripts/plot_val_psnr.py --exp "A" a/train_1.log a/train_2.log --exp "B" b/

出力:
    --output のグラフ (PNG)、同じ名前の .csv (iter と各実験の値)、標準出力に各実験の最初・最後・最高の値
"""
import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use('Agg')  # 画面がなくても画像として保存できるようにする
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_training_log import find_logs, parse_logs  # noqa: E402

COLORS = ['#d1495b', '#3b6ea5', '#2a9d8f', '#e9a03b', '#7b5ea7', '#555555']


def load_series(paths, metric, val_name):
    """paths のログから {iter: 値} を返す。検証データが複数あるときは val_name で選ぶ (無指定なら最初のもの)。"""
    logs = []
    for p in paths:
        logs += find_logs(p)
    _, _, metrics = parse_logs(logs)
    cands = sorted(k for k in metrics if k[1].lower() == metric.lower())
    if not cands:
        found = sorted(metrics)
        raise SystemExit(f'{metric} の行が見つかりません: {paths}\n見つかった評価値: {found}')
    if val_name:
        cands = [k for k in cands if k[0] == val_name]
        if not cands:
            raise SystemExit(f'検証データ {val_name} が見つかりません: {paths}')
    if len(cands) > 1:
        print(f'注意: 検証データが複数あります {[c[0] for c in cands]}。{cands[0][0]} を使います (--val_name で指定)')
    return logs, cands[0][0], metrics[cands[0]]


def summarize(label, data):
    its = sorted(data)
    best = max(its, key=lambda i: data[i])
    return {
        'first': (its[0], data[its[0]]),
        'last': (its[-1], data[its[-1]]),
        'best': (best, data[best]),
        'n': len(its),
    }


def main():
    p = argparse.ArgumentParser(description='検証 PSNR の推移を複数の実験で重ねて描く')
    p.add_argument('--exp', nargs='+', action='append', metavar=('LABEL', 'LOG'), required=True,
                   help='凡例名 ログ (またはフォルダ) [続きのログ ...]。2 回以上指定する')
    p.add_argument('--output', default='result/val_psnr_compare.png', help='グラフの保存先 (CSV も同じ名前で保存)')
    p.add_argument('--metric', default='psnr', help='描く評価値 (既定 psnr)')
    p.add_argument('--val_name', default=None, help='検証データ名 (ログの "Validation <名前>")')
    p.add_argument('--title', default='Validation PSNR')
    args = p.parse_args()

    if len(args.exp) < 2:
        raise SystemExit('--exp は 2 回以上指定してください (比べる実験が 1 つだけです)')
    series = []  # (凡例名, {iter: 値})
    for item in args.exp:
        if len(item) < 2:
            raise SystemExit(f'--exp には 凡例名 とログのパスが要ります: {item}')
        label, paths = item[0], item[1:]
        logs, val_name, data = load_series(paths, args.metric, args.val_name)
        print(f'[{label}] ログ {len(logs)} 個、検証データ "{val_name}"、{len(data)} 点')
        for lg in logs:
            print(f'    {lg}')
        series.append((label, data))

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (label, data) in enumerate(series):
        x = sorted(data)
        y = [data[k] for k in x]
        c = COLORS[i % len(COLORS)]
        ax.plot(x, y, 'o-', color=c, label=label, markersize=4)
        s = summarize(label, data)
        ax.plot(*s['best'], '*', color=c, markersize=15, markeredgecolor='black')
    ax.set_xlabel('iter')
    ax.set_ylabel(args.metric.upper() + ' [dB]' if args.metric.lower() == 'psnr' else args.metric)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}k' if v else '0'))
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(args.title + '  (★ = best)')
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)

    csv_path = os.path.splitext(args.output)[0] + '.csv'
    iters = sorted({i for _, d in series for i in d})
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['iter'] + [label for label, _ in series])
        for it in iters:
            w.writerow([it] + [d.get(it, '') for _, d in series])

    print(f'\n保存しました: {args.output}\n保存しました: {csv_path}\n')
    print(f'{"実験":<28}{"最初":>22}{"最後":>22}{"最高":>22}')
    for label, data in series:
        s = summarize(label, data)
        cell = lambda t: f'{t[1]:.4f} @ {t[0]:,}'  # noqa: E731
        print(f'{label:<28}{cell(s["first"]):>22}{cell(s["last"]):>22}{cell(s["best"]):>22}')


if __name__ == '__main__':
    main()
