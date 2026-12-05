"""
OPV2V validation loss of each saved epoch, detection part only
(box loss + class loss).

Why: we choose the best epoch of every run by this number, so baseline, MC
and VN models are all chosen in the same way. For VN models the
uncertainty part of the loss is left out, so the number can be compared
with the baseline. The loop is the same as the validation in
opencood/tools/train.py.

Usage: python opencood/tools/det_val_loss.py <run_dir> <first_epoch> <last_epoch> <out.csv>

Epochs already in <out.csv> are skipped, so it can be run again while
training goes on.

CSV columns: ckpt_epoch, det_loss (= reg + conf), reg_loss, conf_loss,
total_loss (for VN models this includes the uncertainty part).
"""
import os
import statistics
import sys

import torch
from torch.utils.data import DataLoader

from opencood.data_utils.datasets import build_dataset
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.tools import train_utils

OPV2V_VALIDATE_DIR = '/data/s3/aziya_master_workspace/opv2v_data/validate'


def done_epochs(out):
    """Epochs already in the CSV; a new CSV (header only) is made if missing."""
    if not os.path.exists(out):
        with open(out, 'w') as f:
            f.write('ckpt_epoch,det_loss,reg_loss,conf_loss,total_loss\n')
        return set()
    with open(out) as f:
        rows = f.read().split('\n')[1:]
    return {int(row.split(',')[0]) for row in rows if row}


def validate(model, criterion, loader, device):
    """Mean reg, conf and total loss over the validation set."""
    model.eval()
    reg, conf, total = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = train_utils.to_device(batch, device)
            output = model(batch['ego'])
            loss = criterion(output, batch['ego']['label_dict'])
            reg.append(criterion.loss_dict['reg_loss'].item())
            conf.append(criterion.loss_dict['conf_loss'].item())
            total.append(loss.item())
    return statistics.mean(reg), statistics.mean(conf), statistics.mean(total)


def main():
    run_dir, first, last, out = (sys.argv[1], int(sys.argv[2]),
                                 int(sys.argv[3]), sys.argv[4])
    hypes = load_yaml(os.path.join(run_dir, 'config.yaml'))
    # Always validate on OPV2V (config.yaml may have been switched to
    # V2V4Real for testing).
    hypes['dataset'] = 'opv2v'
    hypes['validate_dir'] = OPV2V_VALIDATE_DIR

    dataset = build_dataset(hypes, visualize=False, train=False)
    loader = DataLoader(dataset, batch_size=hypes['train_params']['batch_size'],
                        num_workers=8, collate_fn=dataset.collate_batch_train,
                        shuffle=False, pin_memory=False, drop_last=True)
    device = torch.device('cuda')
    model = train_utils.create_model(hypes).to(device)
    criterion = train_utils.create_loss(hypes)

    done = done_epochs(out)
    for epoch in range(first, last + 1):
        path = os.path.join(run_dir, 'net_epoch%d.pth' % epoch)
        if epoch in done or not os.path.exists(path):
            continue
        model.load_state_dict(torch.load(path, map_location='cpu'))
        reg, conf, total = validate(model, criterion, loader, device)
        line = '%d,%.6f,%.6f,%.6f,%.6f' % (epoch, reg + conf, reg, conf, total)
        with open(out, 'a') as f:
            f.write(line + '\n')
        print(line, flush=True)


if __name__ == '__main__':
    main()
