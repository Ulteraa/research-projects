# Research Projects

Selected research prototypes and implementations in computer vision, 3D vision, generative modeling, and machine learning.

These projects emphasize hands-on system design and implementation. Each folder documents its validation status, requirements, usage, and limitations.

## Projects

### [The Rendering–Surface Gap in Gaussian Splatting](rendering-surface-gap)

An audited DTU Scan 24 study of why high-quality Gaussian-splatting renders do not necessarily imply accurate extracted surfaces. It compares published PGSR, MILo, and TSGS baselines with controlled RayOT, GaugeSplat, TraceSplat, VP0, and first-surface diagnostics, using separate image and geometry acceptance gates.

**Topics:** Gaussian Splatting · Novel-view synthesis · Surface reconstruction · DTU · Chamfer distance · Controlled negative results

**Status:** Reproducible result-level artifact with exact metric snapshot, raw evaluator reports, validation code, report source, and representative renders. A local TSGS reproduction is the strongest renderer in the single-scene study but fails its official geometry-reproduction target; MILo is the strongest measured third-party geometry control, and none of the trained project interventions passes both acceptance gates. No benchmark-wide or state-of-the-art claim is made.


### [CalibGraph — Robust Multi-Camera Calibration for Articulated Robots](calibgraph)

A CPU-only synthetic systems prototype for cameras mounted on moving robot
links. It combines classical hand–eye calibration, motion-observability
analysis, articulated multi-camera modeling, robust joint refinement, online
mount-drift monitoring, per-camera time synchronization, and held-out
robot-task validation.

**Topics:** Hand–eye calibration · Multi-camera robotics · SE(3) · Robust optimization · Observability · Time synchronization · Calibration health monitoring

**Status:** Reproducible synthetic prototype with 34 automated tests. Joint
Huber refinement reduced held-out grasp error from 2.19 mm to
0.88 mm under 8% outliers, while time-aware calibration reduced it
from 19.78 mm to 2.80 mm under camera–robot timestamp mismatch.
No real-robot validation is claimed.

### [Learning-Guided Interior SLAM](learning-guided-interior-slam)

Metric scale and a room model for the camera path of a learned SLAM system (MASt3R-SLAM), with an explicit refusal when the evidence is too weak. One command-line program finds the scale from a few RGB-D motions, fuses the surface, and states a room only if floor and walls were really seen. A demo runs without any download.

**Topics:** Dense SLAM · RGB-D odometry · Metric scale · TSDF fusion · Manhattan structure · Interior reconstruction · Uncertainty and abstention

**Status:** Working prototype, tested on public TUM RGB-D recordings. On Desk, the scale from the depth images lowers the surface RMSE from 4.405 to 2.106 cm without reference poses. On eight new recordings the scale rule answers 30 of 40 cases, with a median error of 1.9% and a maximum of 5.1%. On 57 maps of one office, a system that always answers is wrong in 87% of its answers; the strict gate answers 12 times and is always right. In two synthetic rooms that were not used before (ICL-NUIM), the gate answers on 50 of 132 maps and is always right. The surface comparison reuses the same depth images and is not a comparison with a laser scan.

### [Hybrid Exterior Reconstruction](exterior-hybrid-reconstruction)

A hybrid outdoor 3D reconstruction pipeline combining VGGT feed-forward predictions, classical bundle adjustment, dense depth reconstruction, and adaptive multiview consistency filtering.

**Topics:** Multi-view reconstruction · VGGT · COLMAP · Bundle adjustment · Dense point clouds · ETH3D

**Status:** Working ETH3D Courtyard prototype. Bundle adjustment improved camera-pose accuracy, while adaptive filtering improved dense-cloud precision at the cost of some completeness.

### [Hybrid Geometry-Aware Gaussian Splatting](hybrid-gs-sdf)

A joint training prototype combining the official 3D Gaussian Splatting pipeline with an image-conditioned signed distance function (SDF) branch. It explores auxiliary geometric supervision and zero-level-set consistency on Gaussian centers.

**Topics:** Gaussian Splatting · SDF · Novel-view synthesis · Multi-view learning · 3D scene representation

**Status:** Working research prototype with qualitative inspection. Controlled GS-only comparisons and ablation studies remain future work.


### [Offline RL Benchmarking and Stability Analysis with CQL](offline-rl-cql)

A reproducible offline reinforcement learning project on Minari Walker2d, covering CQL training, periodic rollout evaluation, checkpoint selection, hyperparameter sweeps, critic-count ablations, cloud GPU execution, and failure analysis.

**Topics:** Offline RL · CQL · Continuous control · MuJoCo · Minari · d3rlpy · PyTorch

**Status:** Working research prototype. The training and evaluation pipeline runs successfully; increasing critic count did not reliably improve performance, and no universal improvement over standard CQL is claimed.


### [Safe Offline-to-Online RL for Vision-Based Robotic Manipulation](safe-o2o-robomimic)

A RoboMimic research prototype that combines a visual behavior-cloning prior, conservative actor-critic updates, critic-ensemble disagreement, and multi-camera RoboSuite evaluation. The validated implementation covers the offline stage; online adaptation remains future work.

**Topics:** Robot learning · Offline RL · Behavior cloning · RoboMimic · RoboSuite · Multi-camera perception · Uncertainty

**Status:** Working Lift prototype: 68% success for the BC prior and 76% for the actor in 50 episodes each. Later checks with new trainings and more episodes did not confirm this gain. The Can extension achieved 0/20 BC success with both one and two cameras, and is documented as an honest negative result.

### [Reliable Camera–LiDAR BEV Fusion with Proposal-Level 3D Box Refinement](bevfusion-reliable-refinement)

A multimodal 3D detection research prototype extending MMDetection3D/BEVFusion with a reliability-aware camera–LiDAR fusion block and a proposal-level refinement head that samples local fused-BEV context to predict residual corrections for 3D box geometry and motion.

**Topics:** Multimodal 3D detection · BEVFusion · MMDetection3D · Camera–LiDAR fusion · nuScenes · 3D box refinement

**Status:** Working nuScenes-mini research prototype with implemented training, evaluation, and qualitative visualization paths. The reliability-aware fuser did not beat the baseline in the recorded six-epoch ablation, and final quantitative results for the proposal-refinement experiment remain incomplete; no general improvement claim is made.

### [YOLOv8+: Joint Pose Estimation and Instance Segmentation](yolov8plus-joint-pose-segmentation)

A modified Ultralytics YOLOv8 framework that introduces a unified `pose_segment` task, combining person detection, instance masks, and human keypoints in one shared-backbone forward pass. The project includes the framework overlay, joint loss and metrics, annotation tools, reproducible setup, training/inference entry points, and deployment-oriented export support.

**Topics:** Human analysis · Multi-task learning · Pose estimation · Instance segmentation · YOLOv8 · ONNX · TensorRT

**Status:** The [revised technical report](https://doi.org/10.5281/zenodo.25766422) documents qualitative COCO examples and CPU tests of the joint head and label converter. A controlled comparison with separate pose and segmentation models remains open.

### [Detectron2 TensorRT: Joint Pose Estimation and Instance Segmentation](detectron2-tensorrt-pose-segmentation)

A TensorRT 8.x conversion prototype for joint Detectron2 Mask R-CNN/Swin-T inference. It extends NVIDIA's box-and-mask graph-surgery path with a post-NMS keypoint ROIAlign branch, configurable keypoint heatmap output, joint decoding and visualization, pinned framework reconstruction, and evaluation support.

**Topics:** Human analysis · Detectron2 · Mask R-CNN · Swin Transformer · Pose estimation · Instance segmentation · ONNX · TensorRT

**Status:** The [revised technical report](https://doi.org/10.5281/zenodo.25766290) presents qualitative comparisons before and after conversion and tests the keypoint decoder on synthetic heatmaps. Measuring model accuracy and latency requires a trained checkpoint and a compatible GPU.

### [Interactive SAM Annotation Tool for COCO Segmentation](interactive-sam-annotation-tool)

A curated desktop annotation tool that combines Segment Anything box and positive/negative point prompts with manual polygons, saved-mask editing, resumable COCO export, validation, and dependency-light visualization.

**Topics:** Data annotation · Interactive segmentation · Segment Anything · COCO · Human-in-the-loop vision · Computer vision tooling

**Status:** The [revised technical report](https://doi.org/10.5281/zenodo.25766020) documents the annotation workflow and tests how COCO polygon export changes mask geometry. A synthetic mask with an interior hole retained 87.5% intersection over union after export and reconstruction.

## About

This repository is a portfolio of research-oriented implementations. Projects may range from completed systems to clearly labeled experimental prototypes. Performance claims are limited to the evidence documented within each project.
