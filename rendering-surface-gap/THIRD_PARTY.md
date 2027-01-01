# Third-party software and data

This folder contains original code, scripts and result files of the project. They have the MIT licence, see [LICENSE](LICENSE).

## Data

The pictures in `media/`, the camera files `results/raw/vp0/cameras.json` and `demo/jar/cameras.json`, and the figures with the scanned house were made from Scan 24 of the DTU MVS data set:

- R. Jensen, A. Dahl, G. Vogiatzis, E. Tola and H. Aanæs, "Large Scale Multi-view Stereopsis Evaluation", CVPR 2014.
- H. Aanæs, R. R. Jensen, G. Vogiatzis, E. Tola and A. B. Dahl, "Large-Scale Data for Multiple-View Stereopsis", IJCV 2016.

These files are not covered by the MIT licence. The data set itself is not part of this repository. Get it from [its authors](https://roboimagedata.compute.dtu.dk/?page_id=36) and use it according to their terms.

The painted jar in `demo/` was made for this project: its shape is a formula, and its paint is drawn by a program.

## Software

These systems were used for the DTU study. They are the work of their authors and are **not** part of this repository:

- PGSR (Chen et al.)
- MILo (Guédon et al.)
- TSGS (Li et al.)
- 3D Gaussian Splatting (Kerbl et al.), whose file formats `surface_gap.py` can read

NumPy, SciPy, OpenCV, Matplotlib, PyTorch, Open3D, Numba and Pillow are installed separately and have their own licences.

No licence is granted here for third-party code, models or data sets.
