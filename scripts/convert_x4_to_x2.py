"""公式の RealESRNet_x4plus.pth を、x2 用 RRDBNet (scale=2) の初期重みに変換する。

x2 の RRDBNet は、入力を pixel_unshuffle(2) で 3ch -> 12ch にしてから conv_first に入れる。
そのため conv_first.weight だけ形が違う ([64, 3, 3, 3] -> [64, 12, 3, 3])。他の層は同じ形。

変換:
  conv_first.weight: x4 の入力チャンネル c の重みを、x2 の入力チャンネル c*4+0 ~ c*4+3 に 4 つ複製して 4 で割る。
                     (pixel_unshuffle の出力チャンネルは c*4 + (i*2 + j)。最初は「2x2 平均した入力に x4 の重みをかけた」動きに近い)
  それ以外 (conv_first.bias を含む): そのままコピー

使い方 (サーバーで):
  # 1. 形の確認だけ (x2 の参照重みと比べる。basicsr があれば RRDBNet とも比べる)
  python scripts/convert_x4_to_x2.py --check_only
  # 2. 変換 + 形の確認
  python scripts/convert_x4_to_x2.py
"""
import argparse
import torch

PRETRAINED = 'experiments/pretrained_models'


def get_state_dict(path):
    """params_ema があればそれ、なければ params を返す。"""
    ckpt = torch.load(path, map_location='cpu')
    for key in ('params_ema', 'params'):
        if key in ckpt:
            print(f'{path}: キー "{key}" を使う (トップのキー: {list(ckpt.keys())})')
            return ckpt[key]
    raise KeyError(f'{path} に params_ema / params がありません: {list(ckpt.keys())}')


def x2_reference_shapes(x2_ref):
    """x2 の RRDBNet のキーと形。basicsr があれば RRDBNet から、なければ参照重みから取る。"""
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
        print('x2 の形の参照: basicsr の RRDBNet(scale=2)')
        return {k: tuple(v.shape) for k, v in net.state_dict().items()}
    except ImportError:
        print(f'x2 の形の参照: {x2_ref} (basicsr が無いため)')
        return {k: tuple(v.shape) for k, v in get_state_dict(x2_ref).items()}


def diff_shapes(src, ref):
    """形が違うキー、片方にしかないキーを表示し、形が違うキーの一覧を返す。"""
    mismatch = [(k, tuple(src[k].shape), ref[k]) for k in src if k in ref and tuple(src[k].shape) != ref[k]]
    only_src = [k for k in src if k not in ref]
    only_ref = [k for k in ref if k not in src]
    print(f'\n形が違うキー: {len(mismatch)} 個')
    for k, a, b in mismatch:
        print(f'  {k}: x4 {a} -> x2 {b}')
    print(f'x4 にだけあるキー: {len(only_src)} 個 {only_src[:5]}')
    print(f'x2 にだけあるキー: {len(only_ref)} 個 {only_ref[:5]}')
    return mismatch, only_src, only_ref


def convert(src):
    out = {k: v.clone() for k, v in src.items()}
    w = src['conv_first.weight']  # [64, 3, 3, 3]
    # [64, 3, 3, 3] -> [64, 3, 4, 3, 3] (各チャンネルを 4 つに複製) -> [64, 12, 3, 3]。チャンネル順は c*4 + 0~3
    out['conv_first.weight'] = (w.unsqueeze(2).repeat(1, 1, 4, 1, 1) / 4).reshape(w.shape[0], w.shape[1] * 4, *w.shape[2:])
    return out


def main():
    p = argparse.ArgumentParser(description='RealESRNet_x4plus.pth を x2 用の初期重みに変換する')
    p.add_argument('--x4', default=f'{PRETRAINED}/RealESRNet_x4plus.pth', help='公式の x4 Real-ESRNet 重み')
    p.add_argument('--x2_ref', default=f'{PRETRAINED}/RealESRGAN_x2plus.pth', help='形の比較用 (basicsr が無いときだけ使う)')
    p.add_argument('--output', default=f'{PRETRAINED}/RealESRNet_x2plus_from_x4.pth', help='変換後の保存先')
    p.add_argument('--check_only', action='store_true', help='形の確認だけして、保存しない')
    args = p.parse_args()

    src = get_state_dict(args.x4)
    ref = x2_reference_shapes(args.x2_ref)
    mismatch, only_src, only_ref = diff_shapes(src, ref)

    names = [k for k, _, _ in mismatch]
    if names != ['conv_first.weight'] or only_src or only_ref:
        raise SystemExit('\n形が違う層が conv_first.weight だけではありません。変換せずに止めます (内容を確認してください)')
    print('\n-> 形が違うのは conv_first.weight だけです')
    if args.check_only:
        return

    new = convert(src)
    bad = [k for k in new if tuple(new[k].shape) != ref[k]]
    assert not bad, f'変換後も形が合わないキー: {bad}'
    # 確認: 4 つに複製して 4 で割ったので、4 チャンネル分を足すと元の x4 の重みに戻る
    back = new['conv_first.weight'].reshape(64, 3, 4, 3, 3).sum(dim=2)
    assert torch.allclose(back, src['conv_first.weight']), 'conv_first の変換が合っていません'

    torch.save({'params_ema': new, 'params': {k: v.clone() for k, v in new.items()}}, args.output)
    print(f'保存しました: {args.output} (params_ema と params の両方)')


if __name__ == '__main__':
    main()
