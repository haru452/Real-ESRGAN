import numpy as np
import random
import torch
from basicsr.data.degradations import random_add_gaussian_noise_pt, random_add_poisson_noise_pt
from basicsr.data.transforms import paired_random_crop
from basicsr.models.sr_model import SRModel
from basicsr.utils import USMSharp
from basicsr.utils.img_process_util import filter2D
from basicsr.utils.registry import MODEL_REGISTRY
from torch.nn import functional as F


@MODEL_REGISTRY.register()
class RealESRNetMildModel(SRModel):
    """Real-ESRNet (L1 損失だけ、GAN なし) を、mild 劣化で学習するためのモデル。

    劣化の作り方は realesrgan_mild_model.py (RealESRGANMildModel) と同じ:
    - 劣化の元画像は USM をかけない元の GT (L1 の正解も元の GT)
    - JPEG は入れない (RealESRGANMildModel でコメントアウトしているのと同じ)
    - 最後は 8bit に丸めてから gt_size で切り出す
    違いは損失だけ (SRModel なので yml の pixel_opt = L1 のみを使う)。
    """

    def __init__(self, opt):
        super(RealESRNetMildModel, self).__init__(opt)
        self.usm_sharpener = USMSharp().cuda()  # 検証用 (val 時の gt_usm 計算を元モデルと同じにするため)
        self.queue_size = opt.get('queue_size', 180)

    @torch.no_grad()
    def _dequeue_and_enqueue(self):
        """学習ペアのプール。バッチ内の劣化の多様性を増やす (元のモデルと同じ)。"""
        b, c, h, w = self.lq.size()
        if not hasattr(self, 'queue_lr'):
            assert self.queue_size % b == 0, f'queue size {self.queue_size} should be divisible by batch size {b}'
            self.queue_lr = torch.zeros(self.queue_size, c, h, w).cuda()
            _, c, h, w = self.gt.size()
            self.queue_gt = torch.zeros(self.queue_size, c, h, w).cuda()
            self.queue_ptr = 0
        if self.queue_ptr == self.queue_size:  # プールが満杯
            idx = torch.randperm(self.queue_size)
            self.queue_lr = self.queue_lr[idx]
            self.queue_gt = self.queue_gt[idx]
            lq_dequeue = self.queue_lr[0:b, :, :, :].clone()
            gt_dequeue = self.queue_gt[0:b, :, :, :].clone()
            self.queue_lr[0:b, :, :, :] = self.lq.clone()
            self.queue_gt[0:b, :, :, :] = self.gt.clone()

            self.lq = lq_dequeue
            self.gt = gt_dequeue
        else:
            self.queue_lr[self.queue_ptr:self.queue_ptr + b, :, :, :] = self.lq.clone()
            self.queue_gt[self.queue_ptr:self.queue_ptr + b, :, :, :] = self.gt.clone()
            self.queue_ptr = self.queue_ptr + b

    @staticmethod
    def _random_resize(out, prob, rng, size=None):
        """prob = [up, down, keep] に従って拡大・縮小・そのまま。size があればその大きさ基準で補間する。"""
        updown_type = random.choices(['up', 'down', 'keep'], prob)[0]
        if updown_type == 'up':
            scale = np.random.uniform(1, rng[1])
        elif updown_type == 'down':
            scale = np.random.uniform(rng[0], 1)
        else:
            scale = 1
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        if size is None:
            return F.interpolate(out, scale_factor=scale, mode=mode)
        return F.interpolate(out, size=(int(size[0] * scale), int(size[1] * scale)), mode=mode)

    @staticmethod
    def _random_noise(out, gaussian_prob, noise_range, poisson_range, gray_prob):
        if np.random.uniform() < gaussian_prob:
            return random_add_gaussian_noise_pt(out, sigma_range=noise_range, clip=True, rounds=False, gray_prob=gray_prob)
        return random_add_poisson_noise_pt(out, scale_range=poisson_range, gray_prob=gray_prob, clip=True, rounds=False)

    @torch.no_grad()
    def feed_data(self, data):
        """データを受け取り、2 段階の劣化 (mild 設定) で LQ を作る。"""
        if self.is_train and self.opt.get('high_order_degradation', True):
            # 元の GT をそのまま使う (USM なし)
            self.gt = data['gt'].to(self.device)
            self.kernel1 = data['kernel1'].to(self.device)
            self.kernel2 = data['kernel2'].to(self.device)
            self.sinc_kernel = data['sinc_kernel'].to(self.device)

            ori_h, ori_w = self.gt.size()[2:4]
            scale = self.opt['scale']

            # ----------------------- 1 回目の劣化 ----------------------- #
            out = filter2D(self.gt, self.kernel1)
            out = self._random_resize(out, self.opt['resize_prob'], self.opt['resize_range'])
            out = self._random_noise(out, self.opt['gaussian_noise_prob'], self.opt['noise_range'],
                                     self.opt['poisson_scale_range'], self.opt['gray_noise_prob'])
            out = torch.clamp(out, 0, 1)  # JPEG は入れない

            # ----------------------- 2 回目の劣化 ----------------------- #
            if np.random.uniform() < self.opt['second_blur_prob']:
                out = filter2D(out, self.kernel2)
            out = self._random_resize(out, self.opt['resize_prob2'], self.opt['resize_range2'],
                                      size=(ori_h / scale, ori_w / scale))
            out = self._random_noise(out, self.opt['gaussian_noise_prob2'], self.opt['noise_range2'],
                                     self.opt['poisson_scale_range2'], self.opt['gray_noise_prob2'])

            # 最後の sinc: 順序を 50% で入れ替える (元のモデルと同じ。JPEG は入れない)
            mode = random.choice(['area', 'bilinear', 'bicubic'])
            if np.random.uniform() < 0.5:
                out = F.interpolate(out, size=(ori_h // scale, ori_w // scale), mode=mode)
                out = filter2D(out, self.sinc_kernel)
                out = torch.clamp(out, 0, 1)
            else:
                out = torch.clamp(out, 0, 1)
                out = F.interpolate(out, size=(ori_h // scale, ori_w // scale), mode=mode)
                out = filter2D(out, self.sinc_kernel)

            # 8bit に丸める
            self.lq = torch.clamp((out * 255.0).round(), 0, 255) / 255.

            # gt_size で切り出す
            self.gt, self.lq = paired_random_crop(self.gt, self.lq, self.opt['gt_size'], scale)

            self._dequeue_and_enqueue()
            self.lq = self.lq.contiguous()
        else:
            # 検証時: 事前に作った LQ をそのまま使う
            self.lq = data['lq'].to(self.device)
            if 'gt' in data:
                self.gt = data['gt'].to(self.device)
                self.gt_usm = self.usm_sharpener(self.gt)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        # 検証中は劣化の合成を止める
        self.is_train = False
        super(RealESRNetMildModel, self).nondist_validation(dataloader, current_iter, tb_logger, save_img)
        self.is_train = True
