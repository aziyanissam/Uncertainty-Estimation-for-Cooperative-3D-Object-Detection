# UrbanIng-V2X → V2V4Real-style OpenCOOD data

These scripts prepare UrbanIng-V2X (arXiv 2510.23478) as the second real test set. They were copied into this repo from
`urbaning_v2x/scripts/` on 2026-11-24. The code was tidied on 2026-12-05; the output is the same (checked on one full
sequence).

**Requirement:** a separate Python environment with the official UrbanIng-V2X devkit (`urbaning` package: converters,
download helpers) and `pyDataverse`. The scripts import `urbaning.*`, so they do not run in the `v2v4real` env.

| Step | Script | What it does |
|---|---|---|
| 1 | `download_all.py <download_dir>` | Downloads all sequences + labels from Harvard Dataverse (`doi:10.7910/DVN/A9LPY7`), skips the CARLA digital twin, checks MD5, can be restarted. |
| 2 | `unpack_convert_one.sh <sequence>` | Unpacks one sequence (7z) and runs step 3 on it; skips what is done. Set `URBANING_ROOT` and `URBANING_PY`. |
| 3 | `convert_lidar_only.py <raw_dir> <out_dir> [sequence ...]` | Official OpenCOOD converter, LiDAR only (camera images skipped). **Fix:** intensity divided by 255 (the original converter clipped every point to 1.0). |
| 4 | `make_v2v4real_style_labels.py <converted_dir> <out_root>` | Keeps only the two vehicles (100000, 200000; no infrastructure), moves boxes from world into each vehicle's LiDAR frame, writes one `vehicles` key with `obj_type`, as two label sets: `test_with_2w` and `test_no_2w`. The `.pcd` files are symlinks to the step-3 output. |

**Classes** (step 4):
- **Four-wheel (always GT):** Car, Van, Truck, Bus, Trailer, OtherVehicle.
- **Two-wheel (GT only in `test_with_2w`):** Cyclist, Motorcycle, EScooter.
- **Dropped:** Pedestrian, OtherPedestrians, Animal, Other.
- An unknown class stops the script.

**Example (thesis paths):**
```
python download_all.py /data/s3/aziya_master_workspace/urbaning_v2x/raw
for s in $(ls raw/dataset | grep 7z.001 | sed 's/.7z.001//'); do ./unpack_convert_one.sh $s; done
python make_v2v4real_style_labels.py urbaning_v2x/opencood/all urbaning_v2x/opencood
```
The output folders `test_with_2w/` and `test_no_2w/` are used with `opencood/tools/inference*.py` and `--extra_gt_dir`
(see the main README, "Test on UrbanIng-V2X").
