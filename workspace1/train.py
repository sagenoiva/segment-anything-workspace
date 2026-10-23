import torch
from torch.utils.data import DataLoader

from segment_anything import SamPredictor
from trainer import build_model, Trainer
from dataset import SAMSegDataset


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = '../sam_vit_h_4b8939.pth'
    data_root = r'F:\桌面\SAMdata'
    num_epochs = 10
    batch_size = 4
    lr = 1e-3
    save_path = './cls_head_weights.pth'

    # ---- 数据集 ----
    train_dataset = SAMSegDataset(data_root, split='train')
    val_dataset = SAMSegDataset(data_root, split='val', categories=train_dataset.categories)

    num_classes = len(train_dataset.categories)
    print(f'Categories: {train_dataset.categories}  ({num_classes} classes, background excluded)')
    print(f'Train samples: {len(train_dataset)}  |  Val samples: {len(val_dataset)}')

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # ---- 模型 ----
    sam, cls_head = build_model(checkpoint, num_classes, device)
    predictor = SamPredictor(sam)

    trainer = Trainer(sam, cls_head, predictor, num_classes, device)
    trainer.optimizer = torch.optim.Adam(cls_head.parameters(), lr=lr)

    start_epoch = 0

    # ---- 恢复中断 ----
    try:
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        cls_head.load_state_dict(ckpt['cls_head'])
        trainer.optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch']
        print(f'Resumed from epoch {ckpt["epoch"]}, starting at epoch {start_epoch }')
    except FileNotFoundError:
        print('No checkpoint found, training from scratch.')

    # ---- 训练 ----
    try:
        for epoch in range(start_epoch, num_epochs):
            print(f'\n=== Epoch {epoch + 1}/{num_epochs} ===')
            trainer.train_one_epoch(train_loader)

            torch.save({
                'cls_head': cls_head.state_dict(),
                'optimizer': trainer.optimizer.state_dict(),
                'epoch': epoch,
            }, save_path)

    except KeyboardInterrupt:
        print(f'\nInterrupted at epoch {epoch + 1}, saving checkpoint...')
        torch.save({
            'cls_head': cls_head.state_dict(),
            'optimizer': trainer.optimizer.state_dict(),
            'epoch': epoch,
        }, save_path)
        print(f'Saved to {save_path}')

    print('Done.')


if __name__ == '__main__':
    main()
