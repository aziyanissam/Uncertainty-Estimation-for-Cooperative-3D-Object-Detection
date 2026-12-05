"""
Make V2V4Real-style label files from the UrbanIng-V2X OpenCOOD conversion.

The UrbanIng converter writes one key per class ("Car", "Truck",
"Pedestrian", ...). Our OpenCOOD loader (the same as for V2V4Real) expects
one key "vehicles" holding all ground-truth boxes, each with its "obj_type".
This script writes two label sets:

    test_with_2w : 4+-wheel vehicles and two-wheelers (like V2V4Real)
    test_no_2w   : 4+-wheel vehicles only

Box coordinates: the converter writes boxes in world coordinates (OPV2V
style). Our loader treats real data (isSim False, like V2V4Real) as boxes in
each vehicle's own LiDAR frame, so every box is moved from the world into that
vehicle's LiDAR frame here.

Only the two connected vehicles (folders 100000 and 200000) are kept; the
infrastructure folder (-1) is left out. Point clouds are not copied: each .pcd
is a symlink to the converter output, so both label sets share them.

Usage: python make_v2v4real_style_labels.py <converted_dir> <out_root>
Writes <out_root>/test_with_2w/<sequence>/<cav>/<frame>.{yaml,pcd}, and the
same for test_no_2w.
"""
import collections
import os
import sys

import numpy as np
import yaml
# same formulas as opencood.utils.transformation_utils
from urbaning.converters.utils import x_to_world, world_to_x

# official class names (urbaning/data/object_label.py)
FOUR_WHEEL = {"Car", "Van", "Truck", "Bus", "Trailer", "OtherVehicle"}
TWO_WHEEL = {"Cyclist", "Motorcycle", "EScooter"}
DROPPED = {"Pedestrian", "OtherPedestrians", "Animal", "Other"}
SETTINGS = {"test_with_2w": FOUR_WHEEL | TWO_WHEEL, "test_no_2w": FOUR_WHEEL}
KEEP_KEYS = ["ego_speed", "lidar_pose", "predicted_ego_pos", "true_ego_pos"]
CAVS = ["100000", "200000"]  # the two connected vehicles; the first is ego


def world_box_to_lidar(obj, lidar_pose):
    """Move one box from world coordinates into the LiDAR frame at lidar_pose."""
    # angle is [roll, yaw, pitch]
    box_to_world = x_to_world(list(obj["location"]) + list(obj["angle"]))
    box_to_lidar = np.linalg.inv(x_to_world(lidar_pose)) @ box_to_world
    x, y, z, roll, yaw, pitch = world_to_x(box_to_lidar)
    return {"angle": [roll, yaw, pitch], "center": [0, 0, 0],
            "extent": list(obj["extent"]), "location": [x, y, z]}


def class_boxes(label):
    """The per-class box dicts of one converter label file (no camera keys)."""
    classes = {k: v for k, v in label.items()
               if isinstance(v, dict) and not k.startswith("camera")}
    unknown = set(classes) - FOUR_WHEEL - TWO_WHEEL - DROPPED
    if unknown:
        raise ValueError(f"unknown class {unknown}")
    return classes


def main():
    # absolute paths, so the .pcd symlinks work from anywhere
    src, out_root = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    counts = {s: collections.Counter() for s in SETTINGS}
    all_classes = collections.Counter()
    n_frames = 0

    for seq in sorted(os.listdir(src)):
        for cav in CAVS:
            cav_dir = os.path.join(src, seq, cav)
            if not os.path.isdir(cav_dir):
                raise FileNotFoundError(cav_dir)
            for name in sorted(f for f in os.listdir(cav_dir) if f.endswith(".yaml")):
                with open(os.path.join(cav_dir, name)) as f:
                    label = yaml.safe_load(f)
                try:
                    classes = class_boxes(label)
                except ValueError as e:
                    raise ValueError(f"{e} in {seq}/{cav}/{name}") from None
                for c, objs in classes.items():
                    all_classes[c] += len(objs)
                if cav == CAVS[0]:
                    n_frames += 1  # one ego frame per timestamp

                for setting, keep in SETTINGS.items():
                    vehicles = {}
                    for c, objs in classes.items():
                        if c not in keep:
                            continue
                        for obj_id, obj in objs.items():
                            box = world_box_to_lidar(obj, label["lidar_pose"])
                            box["obj_type"] = c
                            vehicles[int(obj_id)] = box
                            counts[setting][c] += 1
                    new_label = {k: label[k] for k in KEEP_KEYS}
                    new_label["vehicles"] = vehicles

                    out_dir = os.path.join(out_root, setting, seq, cav)
                    os.makedirs(out_dir, exist_ok=True)
                    with open(os.path.join(out_dir, name), "w") as f:
                        yaml.safe_dump(new_label, f, sort_keys=False)
                    pcd_name = name.replace(".yaml", ".pcd")
                    pcd = os.path.join(out_dir, pcd_name)
                    if not os.path.lexists(pcd):
                        os.symlink(os.path.join(cav_dir, pcd_name), pcd)

    print(f"ego frames: {n_frames}")
    print("all classes (boxes over both vehicles):", dict(all_classes))
    for s, c in counts.items():
        print(f"{s}: {sum(c.values())} boxes", dict(c))


if __name__ == "__main__":
    main()
