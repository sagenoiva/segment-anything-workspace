import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Tuple

from segment_anything import sam_model_registry, SamPredictor
from cls_head import ClsHead


# ============================================================
def build_model(checkpoint_path: str, num_classes: int, device: str = 'cuda'):
    sam = sam_model_registry['vit_h'](checkpoint=checkpoint_path)
    sam.to(device)
    for param in sam.parameters():
        param.requires_grad = False

    cls_head = ClsHead(num_classes=num_classes)
    cls_head.to(device)
    return sam, cls_head


# ============================================================
class Trainer:
    def __init__(
        self,
        sam: nn.Module,
        cls_head: nn.Module,
        predictor: SamPredictor,
        num_classes: int,
        device: str = 'cuda',
    ):
        self.sam = sam
        self.cls_head = cls_head
        self.predictor = predictor
        self.num_classes = num_classes
        self.device = device
        self.optimizer = torch.optim.Adam(cls_head.parameters(), lr=1e-3)

    def _forward_sample(self, img, pts_x, pts_y, gt_mask, cls_id):
        """pts_x, pts_y: list of coordinates, fixed 12 points"""
        cls_id = cls_id.to(self.device)
        gt_mask = gt_mask.to(self.device)

        img_np = img.numpy() if isinstance(img, torch.Tensor) else img

        # Encode image once
        with torch.no_grad():
            self.predictor.set_image(img_np)

        # Pre-compute gt_mask_256 once
        gt_mask_256 = F.interpolate(
            gt_mask.float().unsqueeze(0).unsqueeze(0),
            size=(256, 256),
            mode='nearest',
        ).squeeze(0).squeeze(0).bool()

        total_spatial_loss = 0.0
        total_cls_loss = 0.0
        n_pts = len(pts_x)

        points = list(zip(pts_x, pts_y))
        for pt in points:
            with torch.no_grad():
                point_coords = torch.tensor([pt[0], pt[1]], device=self.device).float().view(1, 1, 2)
                point_labels = torch.tensor([[1]], device=self.device)

                sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
                    points=(point_coords, point_labels),
                    boxes=None,
                    masks=None,
                )

                pred_masks, _, hyper_in = self.sam.mask_decoder(
                    image_embeddings=self.predictor.features,
                    image_pe=self.sam.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=False,
                )

            logits = self.cls_head(hyper_in)

            cls_loss = -torch.log(F.softmax(logits, dim=-1)[0, cls_id.item()])

            pred_mask_bin = (pred_masks.squeeze() > 0.0)

            pixel_gt = torch.full((256, 256), -100, dtype=torch.long, device=self.device)
            pixel_gt[gt_mask_256] = cls_id.item()
            pixel_gt[pred_mask_bin & (~gt_mask_256)] = self.num_classes

            pixel_logits = logits.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 256, 256)
            bg_logit = torch.zeros(1, 1, 256, 256, device=self.device)
            pixel_logits = torch.cat([pixel_logits, bg_logit], dim=1)

            spatial_loss = F.cross_entropy(pixel_logits, pixel_gt.unsqueeze(0), ignore_index=-100)

            total_spatial_loss += spatial_loss
            total_cls_loss += cls_loss

        return total_spatial_loss / n_pts, total_cls_loss / n_pts

    def train_one_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        import json, os
        self.sam.eval()
        self.cls_head.train()

        progress_file = os.path.join(os.path.dirname(__file__), 'train_progress.json')
        start_batch = 0
        start_sample = 0
        total_spatial_loss = 0.0
        total_cls_loss = 0.0

        if os.path.exists(progress_file):
            with open(progress_file, 'r') as f:
                prog = json.load(f)
                start_batch = prog.get('batch_idx', 0)
                start_sample = prog.get('total_samples', 0)
                total_spatial_loss = prog.get('spatial_loss_sum', 0.0)
                total_cls_loss = prog.get('cls_loss_sum', 0.0)
            print(f'  Resuming from batch {start_batch}, sample {start_sample}')

        total_len = len(dataloader)
        total_samples = start_sample
        pbar = tqdm(total=total_len, desc='Training', initial=start_batch)

        from itertools import islice
        it = islice(dataloader, start_batch, None)

        try:
            for batch_idx in range(start_batch, total_len):
                batch = next(it)
                images, pts_xs, pts_ys, gt_masks, class_ids = batch

                self.optimizer.zero_grad()

                for img, pts_x, pts_y, gt_mask, cls_id in zip(images, pts_xs, pts_ys, gt_masks, class_ids):
                    spatial_loss, cls_loss = self._forward_sample(img, pts_x, pts_y, gt_mask, cls_id)
                    loss = spatial_loss + cls_loss
                    loss.backward()
                    self.optimizer.step()
                    self.optimizer.zero_grad()

                    if total_samples % 50 == 0:
                        torch.cuda.empty_cache()

                    total_spatial_loss += spatial_loss.item()
                    total_cls_loss += cls_loss.item()
                    total_samples += 1

                pbar.set_postfix({
                    'spatial': f'{spatial_loss.item():.3f}',
                    'cls': f'{cls_loss.item():.3f}',
                })
                pbar.update(1)

                # Save progress every batch (atomic write)
                with open(progress_file + '.tmp', 'w') as f:
                    json.dump({
                        'batch_idx': batch_idx + 1,
                        'total_samples': total_samples,
                        'spatial_loss_sum': total_spatial_loss,
                        'cls_loss_sum': total_cls_loss,
                    }, f)
                os.replace(progress_file + '.tmp', progress_file)

        except StopIteration:
            pass
        finally:
            pbar.close()

        # Epoch done, clean up progress
        if os.path.exists(progress_file):
            os.remove(progress_file)

        avg_spatial_loss = total_spatial_loss / max(total_samples, 1)
        avg_cls_loss = total_cls_loss / max(total_samples, 1)
        print(f'  Spatial Loss: {avg_spatial_loss:.4f}  |  Cls Loss: {avg_cls_loss:.4f}')
        return avg_spatial_loss, avg_cls_loss
