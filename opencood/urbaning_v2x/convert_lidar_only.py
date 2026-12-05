"""
Convert UrbanIng-V2X sequences to OpenCOOD format, LiDAR only.

This runs the official UrbanIng-V2X OpenCOOD converter with two changes:
- camera images are not written (our models only use the LiDAR), and
- the LiDAR intensity is scaled to 0-1 (see get_o3d_pcd_from_pcd_data).

Usage: python convert_lidar_only.py <raw_dir> <out_dir> [sequence ...]
With no sequence names, every unpacked sequence folder in <raw_dir>/dataset
is converted.
"""
import os
import sys

import cv2
import numpy as np
import open3d as o3d

# Skip the camera images. The converter calls cv2.imwrite, so replacing it
# here turns the image writing off.
cv2.imwrite = lambda *args, **kwargs: True
import urbaning.converters.opencood as oc  # noqa: E402


def get_o3d_pcd_from_pcd_data(pcd_data_original, gTl):
    """
    The converter's function, but with the intensity divided by 255.

    The raw intensity is 0-255 (uint8). The original converter writes it into
    the point colour without scaling, and open3d clips colours to [0, 1], so
    every point got intensity 1.0. Dividing by 255 gives the same 0-1 scale as
    OPV2V and V2V4Real.
    """
    lTg_lh = oc.R1 @ np.linalg.inv(gTl @ oc.R3)
    pcd_data = pcd_data_original.copy()
    pcd_data[:, :4] = pcd_data[:, :4].dot(lTg_lh.T)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcd_data[:, :3])
    intensity = pcd_data[:, 4:5] / 255.0
    pcd.colors = o3d.utility.Vector3dVector(np.tile(intensity, (1, 3)))
    return pcd


oc.get_o3d_pcd_from_pcd_data = get_o3d_pcd_from_pcd_data


def main():
    raw, out = sys.argv[1], sys.argv[2]
    dataset_dir = os.path.join(raw, 'dataset')
    sequences = sys.argv[3:] or sorted(
        s for s in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, s)))

    for seq in sequences:
        print('converting', seq, flush=True)
        oc.do_one_sequence([seq, dataset_dir, os.path.join(raw, 'labels'), out])
    print('CONVERT DONE', flush=True)


if __name__ == '__main__':
    main()
