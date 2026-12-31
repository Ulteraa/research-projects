# Data

This repository holds no recordings. The demo (`python interior_slam.py demo`) makes its own small synthetic one.

## Folder of a recording

`interior_slam.py` reads the format of the TUM RGB-D benchmark:

```text
my_room/
├── rgb.txt                 lines "timestamp filename", for example "1305031102.175304 rgb/1305031102.175304.png"
├── depth.txt               the same for the depth images
├── rgb/                    colour images, PNG or JPG
└── depth/                  depth images, 16-bit PNG, 5000 units for one metre, 0 where nothing was measured
```

- Time stamps are in seconds. Lines that start with `#` are comments.
- Depth and colour images must have the same size and must show the same view, pixel by pixel (registered depth).
- A colour image is used if a depth image lies within 30 ms and a pose within 20 ms.
- The camera path has the lines `timestamp tx ty tz qx qy qz qw`, camera to world.

## Public recordings

The recordings of the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) (CC BY 4.0) have this format already. The recorded runs of the project used `rgbd_dataset_freiburg1_room` and `rgbd_dataset_freiburg1_desk`. Attribution and terms of the data stay with the benchmark.

The tests of the paper used 20 recordings:

- `freiburg1`: 360, desk, desk2, floor, plant, room, rpy, teddy, xyz
- `freiburg2`: rpy
- `freiburg3`: cabinet, large_cabinet, long_office_household, nostructure_texture_near_withloop, sitting_halfsphere, sitting_rpy, sitting_xyz, structure_texture_far, structure_texture_near, teddy

## Layout for the original scripts in `src/`

These scripts expect one workspace folder. The default is `/workspace/interior-slam`; set the environment variable `INTERIOR_SLAM_ROOT` to use another one.

```text
$INTERIOR_SLAM_ROOT/third_party/MASt3R-SLAM/datasets/tum/
├── rgbd_dataset_freiburg1_room/
└── rgbd_dataset_freiburg1_desk/

$INTERIOR_SLAM_ROOT/third_party/MASt3R-SLAM/logs/          camera paths written by MASt3R-SLAM
├── tum_fr1_room/rgbd_dataset_freiburg1_room.txt
└── tum_fr1_desk/rgbd_dataset_freiburg1_desk.txt

$INTERIOR_SLAM_ROOT/results/                               written by the scripts
```
