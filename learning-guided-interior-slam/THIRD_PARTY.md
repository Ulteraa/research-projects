# Third-Party Software and Data

This folder contains original code, experiment scripts and result files of the project. They have the MIT licence, see [LICENSE](LICENSE).

It does **not** vendor:

- MASt3R-SLAM source code or model weights;
- the recordings of the TUM RGB-D benchmark and of ICL-NUIM (images, depth maps, calibration files, trajectories);
- PyTorch, Open3D, OpenCV, SciPy, Trimesh, or other dependencies.

The validated MASt3R-SLAM commit is recorded in `configs/mast3r_slam_commit.txt`. Install and use third-party software according to its upstream license and documentation.

TUM RGB-D data and ICL-NUIM data must be obtained directly from the benchmarks and used according to their terms.

The figures show single images of TUM RGB-D recordings, and maps and plots that were made from these recordings (Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). These figures stay under CC BY 4.0.

The figure `figures/paper/newrooms.png` shows maps that were made from the recordings of ICL-NUIM (Handa, Whelan, McDonald and Davison, "A Benchmark for RGB-D Visual Odometry, 3D Reconstruction and SLAM", ICRA 2014, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). This figure stays under CC BY 3.0.

No license is granted here for third-party code, models, or datasets.
