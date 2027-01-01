# The Rendering–Surface Gap in Gaussian Splatting

**How far can a surface move before the images notice?**

Gaussian splatting can give convincing images of a wrong surface. This project measures how wrong the surface can be. It contains a law for the image change that a displaced surface causes, tests with splats whose true surface is known exactly, and a program that applies the results to your own cameras and models.

<p align="center">
  <img src="figures/moving_surface.webp" width="900" alt="Animation: the surface of a painted jar moves away from the truth; with constant colours the image becomes blurred, with view-dependent colours it stays sharp">
</p>
<p align="center"><sub>The surface of a painted jar moves outwards by up to 4 mm. At every step both jars carry the best possible colours for the 42 training cameras of DTU Scan 24. Constant colours show the error as blur. Spherical harmonics of degree 3, the usual setting, hide most of it.</sub></p>

[In short](#in-short) · [Quick start](#quick-start) · [Your own model](#your-own-model) · [Theory](#theory) · [Algorithms](#algorithms) · [Results](#results) · [Seven checks](#seven-checks) · [Repeat the report](#repeat-the-report) · [Limits](#limits) · [Report (PDF)](paper/rendering-surface-gap.pdf) · [Project page](https://ulteraa.github.io/projects/rendering-surface-gap.html)

## In short

| Question | Answer | Report |
|---|---|---|
| How does a displacement show in the images? | As the change of disparity times the image gradient. In the first test, one millimetre changes the images by 0.0105 (calculated) and 0.0106 (measured) of the full scale, with no free parameter. | 3.3, 5.1 |
| How much of it can view-dependent colours hide? | Nearly all of it while it is small: degree 1, 2 and 3 leave 15.7%, 2.5% and 0.3% of the signal. For the cameras of DTU Scan 24, a surface can be 0.43 mm (degree 0) to 2.69 mm (degree 3) wrong before the added error is as large as the error of a trained model. | 5.2 |
| Do trained splats use this freedom? | In part. Models that first learned on a wrong surface were repaired for the same time. Their training images are equally good, but a typical surface error of 1.9 mm is left with constant colours and 3.1 mm with degree 3. If everything learns from the start, the difference is small (0.71 and 0.82 mm). | 5.4 |
| Where do the splats of a good model lie? | In our tests too deep, by about one pixel. Splats that start on the true surface sink while the images improve, on a painted jar and on a painted bird. Whether published systems sink as well is open. | 6.2 |
| Is the true surface lost? | No. Plain stereo on the model's own renderings brings the centres from 1.62 mm to 0.38 mm (median of 38 models). | 6.3 |
| Does it protect the images to project a geometry step away from the image gradient? | No. In a finished model this gradient is almost zero, and the projection changed the step by about 0.1%. | 4.1, 7.3 |
| Why are the surface errors of our DTU study six to nine times larger than the published ones? | For two of the three systems one constant of the camera is a probable cause. PGSR and MILo take the middle of the image as the optical centre, but in the DTU images it lies 30 pixels beside it. In a simulation this mistake raises the surface error from 0.81 to 2.47 mm. It is not the only cause: TSGS has the right centre and a similar error. | 7.5 |

<details>
<summary><b>Words on this page</b></summary>

| Word | Meaning |
|---|---|
| Splat | A soft, coloured ellipsoid. A model consists of many thousands of them. |
| DTU Scan 24 | A model house from the public DTU data set: 49 calibrated photographs and a measured surface. |
| Training views, held-out views | 42 photographs from which a model learns, and seven that it never sees. These seven test it. |
| Degree | The colours of a splat may change with the viewing direction. They are spherical harmonics of degree 0 (one constant colour) to degree 3 (16 numbers for each colour channel). |
| PSNR | The error of an image in decibels: 20 dB is a typical error of 0.1, 30 dB of 0.03 and 40 dB of 0.01, where 1 is the full scale. Object PSNR counts only the pixels of the object. |
| SSIM, LPIPS | Two other measures for images. The best SSIM is 1, the best LPIPS is 0. |
| Accuracy, completeness, Chamfer distance | The mean distance from the reconstruction to the measured surface, the mean distance in the other direction, and the mean of both. |
| Probe, parent | A probe is one of the five changes that the DTU study tried. Its parent is the model from which it started. |

</details>

![Overview: a good image with a rough depth map, the parallax of a displaced point, and the share of the signal that colours of each degree leave](figures/paper/overview.png)

## Quick start

Python 3.10 or newer, NumPy, SciPy, OpenCV and Matplotlib. Tested with NumPy 1.26 and 2.2 and with OpenCV 4.11 and 5.0.

```bash
git clone https://github.com/Ulteraa/research-projects.git
cd research-projects/rendering-surface-gap
pip install -r requirements.txt
python surface_gap.py demo
```

The demo needs no download. It runs four commands on files of this folder: three recorded renderings, the cameras and one photograph of DTU Scan 24, two recorded trial steps, and a small splat model of the painted jar. This is the output, without the names of the files that it writes to `demo_out/`:

```text
1. FIRST OF ALL: do the renderings lie where the photographs are? Three recorded renderings of DTU Scan 24

$ python surface_gap.py shift --photos media/gt_000000.png \
      --renders media/milo_000000.png media/tracesplat_000000.png media/tsgs_000000.png

rendering                places   right    down  agree    PSNR  moved back
milo_000000                 235   +0.66   -4.30    70%   17.92       19.61
tracesplat_000000           236   +0.62   -4.28    69%   17.90       19.55
tsgs_000000                 254   +0.12   +0.07    92%   22.07       22.12
ANSWER: a rendering lies 4.4 pixels beside its photograph. Compare the cameras of the program with the
        calibration, above all the optical centre, before you judge the surface.


2. BEFORE THE TRAINING: how far could the surface move? The cameras of DTU Scan 24 and one image of the scan

$ python surface_gap.py width --cameras results/raw/vp0/cameras.json --image media/gt_000000.png \
      --white-background --hold-out 8 --psnr 29.1 40 --unit-mm 231.068

49 cameras, 42 for training; 42 see the point under at most 70 degrees; mean distance 608.6 mm
texture of 1 image: contrast 0.152, 2.376 pixels per mm
NOTE: the camera file has no optical centre, so the middle of the image is used. This is right for renderings of
      3D Gaussian Splatting and perhaps wrong for photographs and other programs; calibrated cameras avoid it.

degree  numbers  signal left    hidden at 29.1 dB      hidden at 40 dB costs 0.1 dB at 29.1
     0        1       100.0%              0.43 mm              0.10 mm              0.05 mm
     1        4        15.7%              1.09 mm              0.39 mm              0.24 mm
     2        9         2.5%              1.80 mm              0.72 mm              0.47 mm
     3       16         0.3%              2.69 mm              1.10 mm              0.74 mm


3. DURING THE TRAINING: can the two limits of the DTU study be met together? Its two recorded trial steps

$ python surface_gap.py steps --small 0.02347 0.001017 0.00545 --large 0.6932 0.3261 0.1761 \
      --max-loss 0.1 --min-gain 0.06573

gain of at least 0.06573: needs a step of 0.265 (power law) and 0.259 (straight line)
loss of at most 0.1: allows a step of 0.346 (power law) and 0.213 (straight line)
ANSWER: open. The two ways to interpolate disagree, so a third trial step between these values decides.
        next trial: 0.303


4. AFTER THE TRAINING: where do the model's own renderings place the surface? A model of the painted jar

$ python surface_gap.py read --ply demo/jar/point_cloud.ply --cameras demo/jar/cameras.json \
      --images demo/jar/renders --hold-out 8 --unit-mm 1

7138 splats, 7026 with an opacity above 0.05; 42 images
NOTE: the camera file has no optical centre, so the middle of the image is used. This is right for renderings of
      3D Gaussian Splatting and perhaps wrong for photographs and other programs; calibrated cameras avoid it.
read at 4316 splats that at least 10 cameras see; a pixel covers 1.59 mm on the object
colours of one point differ between the images by 0.104 on the layer, 0.044 at the best place, 0.237 at the worst
ANSWER: the images place the surface 1.8 mm (1.12 pixels) outside the layer of the splats
        (median; quartiles +1.44 and +2.09 mm)

TRUTH (known only for this jar): the layer lies 1.92 mm from the true surface, the points that were read 0.27 mm
```

<p align="center">
  <img src="figures/reading.webp" width="900" alt="Animation: a model of the jar from changing directions; its rendering, the layer of its splats about 1.9 mm too deep, and the surface that was read from its renderings">
</p>
<p align="center"><sub>The model of step 4. Its splats started on the true surface and then learned everything. The images are good, but the layer of the splats sank by about one pixel (blue). The place where the model's own renderings agree is the true surface (white).</sub></p>

## Your own model

### First of all: `shift`

A surface cannot be right if the cameras are wrong. `shift` measures whether the renderings lie where the photographs are.

```bash
# the folders that render.py of 3D Gaussian Splatting writes
python surface_gap.py shift --photos output/scene/test/ours_30000/gt --renders output/scene/test/ours_30000/renders
```

<p align="center">
  <img src="figures/blink.webp" width="860" alt="Blink test: the same windows in the photograph and in two renderings; one of them jumps by about 4 pixels">
</p>
<p align="center"><sub>Our images were not prepared for a program that takes the middle of the image as the optical centre. This is a mistake of our data preparation and not a fault of MILo.</sub></p>

- `right` and `down` tell where the rendering lies, in pixels, compared with the photograph. `moved back` is the PSNR after this shift is taken back.
- Look at several held-out views, also at the edge of the camera arc, because one view is not enough. For the optical centre of DTU the calculated shift is 12 pixels in view 0, but below one pixel in views 16, 24 and 32.
- The usual suspect is the optical centre. Some programs read only the field of view and take the middle of the image. Use a program that reads `cx` and `cy`, or crop the images so that the optical centre is the middle. `width` prints the right crop. For the calibration of DTU it writes:

```text
WARNING: the optical centre lies +23.2, +19.1 pixels from the middle of the image. In a program that reads
         only the field of view, every ray passes the object about 6.33 mm beside its true place. Check
         that your program uses cx and cy. Or crop the images to 1552 x 1160 pixels from pixel (47, 39),
         subtract this pixel from cx and cy, and enter the new size.
```

### Before the training: `width`

`width` needs the cameras and one or more photographs. It tells how far a surface can be displaced before images of a given quality exclude it.

```bash
python surface_gap.py width --cameras my_scene/sparse/0 --hold-out 8 \
       --image my_scene/images/0001.png my_scene/images/0040.png
```

- **Read the table like this.** `hidden at 30 dB` is the displacement whose best colours add an image error of 30 dB. If your training images reach only 30 dB, a surface error of this size does not stand out. `costs 0.1 dB` is much smaller: this displacement adds its own error to an image error of 30 dB and lowers the PSNR by only 0.1 dB.
- **What to do with it.** If the surface matters, use the lowest degree that the material needs. Wide viewing angles help. More cameras on the same arc hardly help the low degrees. For degree 3, clearly more than 16 cameras must see every point, because 16 harmonics can reproduce any colours of 16 cameras.
- **Object in front of a white background:** add `--white-background`, or use images with an alpha channel. `--unit-mm` prints millimetres if you know the scale.

### During the training: `steps`

Many methods move a finished surface towards other evidence, for example depth or triangulated points, and accept the result only if the images stay good and the geometry improves. Two short trial steps show whether both limits can be met at all:

```bash
python surface_gap.py steps --small SIZE LOSS GAIN --large SIZE LOSS GAIN --max-loss 0.1 --min-gain 0.07
```

`SIZE` is how far the step may move the surface, `LOSS` what the images lose and `GAIN` what the geometry wins. Any units are right if they agree with the limits. The answer is `yes`, `no` or `open`.

### After the training: `read`

`read` finds the surface in the images of a finished model. It moves every splat along its normal to the place where all images show the same colour.

```bash
# 3D Gaussian Splatting, trained with --eval
python surface_gap.py read --ply output/scene/point_cloud/iteration_30000/point_cloud.ply \
       --cameras output/scene/cameras.json --images output/scene/train/ours_30000/renders \
       --hold-out 8 --out surface.ply
```

- `surface.ply` contains points with normals. The column `offset` is the distance that each point moved.
- The images can be the renderings of the training views (`render.py` writes them) or the photographs. The report finds 0.38 mm with renderings and 0.34 mm with photographs.
- For photographs, give the calibrated cameras (a COLMAP model or `transforms.json`). `cameras.json` has no optical centre, and the program then takes the middle of the image. A wrong centre also spoils the reading.
- `--depths` takes depth maps of the model as `.npy` files. Without them, the nearest splats decide what is hidden.
- Use the points as the surface, but do not move the splats of the model to them. The model shows its good images only with the centres where they are.

### A mesh from the result: `mesh`

```bash
pip install open3d
python surface_gap.py mesh --points surface.ply --out mesh.ply
```

`mesh` runs a Poisson reconstruction through the points of `read` and removes the parts that are far from all points. For the model of the demo, the mesh lies 0.31 mm from the true surface. The same reconstruction through the layer of the splats lies 1.91 mm away.

<p align="center">
  <img src="figures/mesh.png" width="900" alt="Three steps: the rendering of the splat model, the points with normals that read finds, and the mesh">
</p>
<p align="center"><sub>The model of the demo. Where fewer than ten cameras look, there are no points and no mesh. <a href="demo/jar/surface.stl">Turn the mesh in the 3D viewer of GitHub</a>.</sub></p>

### From Python

```python
import surface_gap as sg

cameras = sg.split(sg.load_cameras("demo/jar/cameras.json"), 8)                     # the training cameras
centres, opacity = sg.load_splats("demo/jar/point_cloud.ply")
images = [sg.read_image(file)[0] for file in sg.match(cameras, "demo/jar/renders")]

solid = opacity > 0.05
r = sg.read_surface(centres[solid], opacity[solid], cameras, images)
points = (r["layer"] + r["offset"][:, None] * r["normal"])[r["valid"]]              # the surface, (4316, 3)
mesh, _ = sg.poisson(points, r["normal"][r["valid"]])                               # an Open3D mesh
```

### Input files

| Input | Formats |
|---|---|
| Cameras | `cameras.json` of 3D Gaussian Splatting, `transforms.json` of NeRF and Nerfstudio, a COLMAP model (`.bin` or `.txt`) |
| Splats | `point_cloud.ply` of 3D Gaussian Splatting; only the centres and the opacities are used |
| Images | PNG or JPEG, also in subfolders. They are paired with the cameras by name. Images without names that are numbered 0, 1, 2 …, as `render.py` writes them, are paired by order |

Lens distortion is not used, so undistort the images first; the program warns if the camera file has some. `--hold-out 8` leaves out every eighth view in the order of the names, as `--eval` does. The order inside `cameras.json` does not matter: 3D Gaussian Splatting writes the test views first, so the eighth entry of the file is not the eighth image.

### If the program does not answer

| Message | Meaning | What helps |
|---|---|---|
| `no place in the search range fits the images clearly better` | The images do not belong to these cameras, or are in another order. | Check `--hold-out` and the names of the images. |
| `fewer than 40 splats are seen by 10 cameras` | Too few views, or cameras of another scene. | Check `--cameras`, or lower `--least`. |
| `42 images for 49 cameras, and no name agrees` | The test views are missing in the folder. | `--hold-out 8` |
| `no image (or more than one) for 000001` | An image is missing or has another name. | Give every camera its image. |
| `If the images were cropped` | An image and its camera have different proportions. | Give the cameras of the cropped images. |
| `The cameras do not look at a common point` | The cameras stand in a room and look outwards. | Give `width` a point of a wall: `--point X Y Z` |
| `ANSWER: open` | The trial steps are too far apart, or the short one shows no loss or no gain. | Make a third trial step of the proposed size. |
| `no rendering has a common shift of up to 12 pixels` | The pairs are wrong, or the shift is larger. | Give both folders in the same order, or search farther: `--reach 40` |

`shift`, `steps` and `read` end with exit code 0 if the answer is good and with exit code 2 if it is bad, open or missing. If the files do not fit together, a message says why, and the exit code is 1. All options: `python surface_gap.py read --help`.

## Theory

The [report](paper/rendering-surface-gap.pdf) contains the proofs. This is the line of thought.

### The question

Let $`R(\theta)\in\mathbb{R}^N`$ be all pixel values of the training images for the parameters $`\theta`$ of a splat model. All models that the images cannot tell from $`\theta`$ form the set

```math
G_\varepsilon(\theta)=\Big\{\theta' : \tfrac{1}{\sqrt N}\,\lVert R(\theta')-R(\theta)\rVert\le\varepsilon\Big\}.
```

We call it the *render gauge*. Its *width* is the largest distance between two surfaces in it. An error $`\varepsilon`$ corresponds to a PSNR of $`-20\log_{10}\varepsilon`$, so 40 dB means $`\varepsilon=0.01`$. If the width does not shrink quickly with $`\varepsilon`$, better images do not promise a better surface.

### The parallax law

Move a surface with the paint $`t`$ by $`D`$ along its normal. The ray of camera $`i`$ through a point $`x`$ of the moved surface meets the true surface at $`x+D\,p_i`$, where $`p_i`$ is the slope of the ray, its sideways motion for one unit of depth. To keep its old image, camera $`i`$ needs at $`x`$ the colour $`t(x+D\,p_i)`$, and every camera needs another one. The best colours from a space $`F`$ of functions of the viewing direction leave the error

```math
e(x)=|D|\,\big(\nabla t^{\top}\,\Sigma_F\,\nabla t\big)^{1/2}+O(D^2),
\qquad
\Sigma_F=\frac1m\sum_{i=1}^{m}r_i\,r_i^{\top},
```

where $`m`$ cameras see the point, and $`r_i`$ is what a least-squares fit by $`F`$ leaves of the slope $`p_i`$. For constant colours and cameras at the distance $`Z`$ with the focal length $`f`$, this becomes

```math
e\;\approx\;|D|\cdot\frac{f\,\mathrm{sd}(b)}{Z^{2}}\cdot g ,
```

the change of disparity of classical stereo, times the image gradient $`g`$. Here $`\mathrm{sd}(b)`$ is the standard deviation of the sideways positions of the cameras.

### What view-dependent colours hide

Spherical harmonics of degree $`q`$ contain most of the linear term, so they remove most of the signal. On a flat surface the hidden displacement then grows like $`\varepsilon^{1/(q+1)}`$ instead of $`\varepsilon`$. For the cameras of Scan 24, ten times smaller image errors (from 30 to 50 dB) make it 12 times smaller for constant colours, but only 4.5 times smaller for degree 3.

For real cameras and a real texture there is a closed form, and no rendering is needed:

```math
e_q^{2}(D)=-\frac1m\sum_{i,j}N^{(q)}_{ij}\;\gamma\big(D\,|p_i-p_j|\big),\qquad N^{(q)}=I-P_q .
```

Here $`\gamma(h)`$ is the variogram of the texture, half the mean squared difference of two points at the distance $`h`$, and $`P_q`$ projects onto the $`(q+1)^2`$ harmonics at the $`m`$ viewing directions. This is what `width` computes.

### The trace in the colours

Colours that hide a displacement contain its size. If $`c_0`$ is the constant part and $`c_1`$ the linear part of the colours, then $`c_1=D\,\nabla c_0+O(D^2)`$, and a regression over a window $`W`$ reads it back:

```math
\hat D=\frac{\sum_{x\in W}c_1(x)\cdot\nabla c_0(x)}{\sum_{x\in W}\lVert\nabla c_0(x)\rVert^{2}} .
```

For free colours this works within 5% up to 3 mm. Trained splats keep only a weak trace: the sign is right, the size is too small. So it is an alarm and not a measurement, and the program does not use it.

### Moving a surface inside an image budget

The image loss is $`L_I=\lVert r\rVert^{2}/(2N)`$, where the residual $`r`$ is the difference between the renderings and the photographs. Let a geometry step $`\delta`$ have no part along the gradient of this loss. With the Jacobian $`J`$ of the renderings,

```math
L_I(\theta+\delta)-L_I(\theta)=\frac{\lVert J\delta\rVert^{2}}{2N}+\frac{r^{\top}\,\partial^{2}R[\delta,\delta]}{2N}+O(\lVert\delta\rVert^{3}) .
```

In a finished model the gradient is almost zero, so the projection removes almost nothing, and the image error grows in proportion to the step. What protects the images is a bound on $`\lVert J\delta\rVert`$, and this is simply the difference of two renderings, $`R(\theta+\delta)-R(\theta)`$.

For small steps the loss and the gain both grow with the length of the step. Two limits can therefore exclude each other, whatever the length of the training. `steps` tests this.

### Why the splats lie too deep

In our tests, splats sink by about one pixel while the images improve. There are two causes. The first is the order of blending. Within one layer, splats with nearer centres cover the others. A camera that looks at the slope $`p_i`$ then sees the paint shifted by $`s_i`$, away from the camera, which looks like a layer that lies farther outside. The layer that reproduces the photographs best therefore lies below the surface:

```math
D_0=-\,\frac{\sum_i v_i\,(p_i-\bar p)\cdot(s_i-\bar s)}{\sum_i v_i\,\lVert p_i-\bar p\rVert^{2}}\;\le\;0 ,
```

with the weights $`v_i`$ of the cameras and the weighted means $`\bar p`$ and $`\bar s`$. The second cause is the outline: splats fade out beyond their layer, so a right outline needs a smaller layer.

![Why a good layer sinks: near splats cover far ones, the paint looks raised, the best layer is lower, and soft edges add to it](figures/paper/sinking.png)

### What a wrong optical centre costs

If a program places the optical centre $`\Delta`$ pixels beside its true position, all rays turn by nearly the same angle, $`\lVert\Delta\rVert/f`$. At the distance $`Z`$, a ray passes the object beside its true place by

```math
\frac{Z\,\lVert\Delta\rVert}{f}\;=\;\frac{609\ \mathrm{mm}\cdot 30\ \mathrm{pixels}}{2892\ \mathrm{pixels}}\;\approx\;6\ \mathrm{mm}
```

for the cameras of Scan 24. Cameras that look in the same direction from the same distance ask for the same move. The scene is then moved and sheared a little, and all images still fit. Cameras around an object ask for moves in different directions. On the jar, the places that agree best with all 42 cameras lie 2.8 mm from the true surface, before any training. Most of this is one common move of the whole object: after a move by 5.3 mm, 0.8 mm are left.

## Algorithms

Everything is in one file, [`surface_gap.py`](surface_gap.py).

**`shift`**

1. Find up to 600 corners in the photograph (Shi and Tomasi).
2. Compare the window of 41 × 41 pixels around every corner with the rendering, up to 12 pixels to all sides (normalised cross-correlation). Keep the best place if its correlation is at least 0.6, and refine it with a parabola.
3. Take the median of all shifts. It counts if at least half of the places lie within 1.5 pixels of it.

**`width`**

1. Find the point that is nearest to all optical axes, and the mean direction from it to the cameras that see it. This direction is the normal. If the cameras stand all around, up to 24 normals are used and the medians are printed.
2. Compute the slopes $`p_i`$ of the cameras within 70° of the normal, and the harmonics at their directions.
3. Remove slow shading from the photographs and measure the variogram $`\gamma`$ for distances up to 80 pixels.
4. Evaluate $`e_q(D)`$ with the closed form, and find the displacement at which it reaches the given error.

**`steps`**

1. Describe the loss and the gain as functions of the step size in two ways: by the power law through the two trials, and by the straight line through zero and the larger trial.
2. For each way, compute the step that is needed for the gain and the step that the loss allows.
3. The answer is `yes` if both needed steps are smaller than both allowed steps, and `no` if both are larger. Else it is `open`, and the next trial lies between them.
4. If a trial step meets both limits itself, the answer is `yes` at once. It is `no` at once if no trial improves the geometry. If only the short trial shows no loss or no gain, no power law goes through the trials, and the answer is `open`.

**`read`**

1. Move every centre into the plane of its 24 neighbours. The normal of this plane points to the cameras.
2. Move the point along the normal, up to 3.6 pixels to both sides in steps of 0.15 pixels. A pixel is measured on the object, for every splat.
3. At every step, project it into all images that see it, and compute the variance of the colours with the weight $`\cos\alpha`$ of the viewing angle. An image counts if the angle is below about 80°, no nearer splat covers the point, and the outline of the object is at least two pixels away.
4. Average the variance over the neighbours on the surface (Gaussian, 4.2 pixels). Take the step with the smallest value and refine it with a parabola.
5. Refuse if the best place is hardly better than the worst one.

With renderings as images, the reading uses no photograph, no depth sensor, no learned part and no true surface. Models with more than 300,000 splats are read at 300,000 of them (`--most`).

**`mesh`**

1. Measure the distance of the points: the median distance to the sixth neighbour.
2. Run a screened Poisson reconstruction (Kazhdan and Hoppe) with octree cells of about half this distance.
3. The reconstruction closes every hole, so remove the parts that are farther from all points than 1.5 times this distance.

## Results

### Free colours on a wrong surface

![Image change that the best colours leave, for a painted curve, for the real cameras of Scan 24, and the share of the signal for small motions](figures/paper/law.png)
<sub>(a) Painted curve, 15 cameras, exact solution. The dashed line is the parallax law. (b) The 42 training cameras of DTU Scan 24 with the texture of a real image. (c) The share of the signal that each degree leaves.</sub>

| DTU Scan 24, 42 cameras at 609 mm | Degree 0 | Degree 1 | Degree 2 | Degree 3 |
|---|---:|---:|---:|---:|
| Signal left for small displacements | 100% | 15.7% | 2.5% | 0.3% |
| Hidden at 29.1 dB, the error of a trained model | 0.43 mm | 1.09 mm | 1.80 mm | 2.69 mm |
| Hidden at 40 dB | 0.10 mm | 0.39 mm | 0.72 mm | 1.10 mm |
| Costs 0.1 dB | 0.05 mm | 0.24 mm | 0.47 mm | 0.74 mm |
| Hidden at 29.1 dB, only 30 cameras within 40° | 0.59 mm | 1.48 mm | 2.41 mm | 3.71 mm |

The level of 29.1 dB is probably too low, because this model was trained with a [wrong optical centre](#one-wrong-constant-of-the-camera). At 32 and 35 dB, degree 3 still hides 2.0 and 1.5 mm. `width --psnr` computes the table for every level.

### The same question in space

![One wrong surface behind four pictures: the jar with a surface 4 mm outside and the best colours of degree 0 to 3](figures/paper/jar.png)
<sub>A jar with an exactly known surface, seen by the cameras of Scan 24. Top: the surface lies 4 mm outside and carries the best colours of degree 0 to 3. Bottom: the error of these pictures. Right: added error for the best paint (lines) and for trained splats (diamonds).</sub>

| Best paint, all 42 images of 200×150 pixels | Degree 0 | Degree 1 | Degree 2 | Degree 3 |
|---|---:|---:|---:|---:|
| Surface 2 mm wrong | 22.1 dB | 29.1 dB | 34.2 dB | 38.4 dB |
| Surface 4 mm wrong | 18.6 dB | 23.5 dB | 28.2 dB | 33.2 dB |

Trained splats use a part of this freedom. Held on a surface that is 2 mm wrong, view-dependent colours of degree 3 remove 33% of the added error; the best paint removes 92%.

### Trained splats in the plane

Splats start 4 mm too close to the cameras. First only colour, opacity and size learn, then everything.

| Median depth error | Degree 0 | Degree 1 | Degree 3 |
|---|---:|---:|---:|
| After 8,000 steps of repair (mean of three runs) | 1.9 mm | 2.4 mm | 3.1 mm |
| After 40,000 steps (two runs) | 1.0, 1.4 mm | 1.4, 1.8 mm | 2.4, 2.7 mm |

The training images of all these models are equally good (39.8 to 40.0 dB after 8,000 steps; the noise allows 40). When geometry is corrected late, set view-dependent colours of degree 3 to zero first. In space, the images between the training cameras then gained 0.8 to 1.7 dB in all five starts; for degree 1 the gain is not clear. The centres sink deeper after this, but the median depth of the model becomes better: for a surface that was 2 mm wrong, the centres end 1.32 instead of 0.73 mm from the truth and the median depth 0.78 instead of 0.96 mm.

### Sinking

| Mean offset of splats that start on the true surface | 1,000 steps | 3,000 steps | 6,000 steps |
|---|---:|---:|---:|
| Painted jar, constant colours | −1.4 mm | −1.6 mm | −1.7 mm |
| Painted bird, constant colours | −1.4 mm | −1.6 mm | −1.6 mm |
| Images of twice the size, jar and bird | | −1.0, −0.9 mm | |

One pixel covers 1.7 mm on the object, and 0.84 mm in the larger images. The jar is round. The bird has no axis, but hollow places, creases and thin parts.

![Offset of the layer: calculated and measured for equal splats, for two causes, and during the training](figures/paper/sinking_measured.png)
<sub>(a) Equal splats with the true paint: lines calculated, marks measured. (b) Splats that start on the true surface and learn for 3,000 steps. Without the outline and without an order of blending they stay where they are. (c) The offset during the training for two image sizes, for the jar (solid) and the bird (dashed).</sub>

### The images still know the surface

![Models held on a wrong surface, a finished model of the jar and one of the bird: rendering, true offset, offset read from the renderings, and what is left](figures/paper/reading.png)

| Distance to the true surface, median of 38 finished models | |
|---|---:|
| Centres of the splats | 1.62 mm |
| Median depth of the model | 0.80 mm |
| Layer of the splats, moved outwards by one pixel | 0.52 mm |
| Layer of the splats, moved by the best common shift (needs the truth) | 0.49 mm |
| **Read from the model's own renderings** | **0.38 mm** |
| Read from the photographs | 0.34 mm |

The bird gives the same picture: the reading brings its model with constant colours from 1.60 to 0.41 mm, and its model of degree 3 from 1.51 to 0.33 mm.

The reading has a limit: renderings know only what the colours express. For splats that are held 1, 2 and 4 mm outside the surface it finds 105%, 87% and 82% of the displacement with degree 3, but only about 40 to 46% with constant colours.

### One wrong constant of the camera

![The optical centre of DTU lies beside the middle of the image; rays of a program that assumes the middle miss the point; the shifted rendering; the same mistake on the jar; recorded and simulated errors](figures/paper/centre.png)
<sub>(A) The optical centre of DTU lies 30 pixels beside the middle. (B) Rays that should meet pass the point on different sides. (C) The archive: the rendering of MILo lies 4.2 pixels too high, the one of TSGS fits. (D, E) The same mistake on the jar gives errors of the recorded size.</sub>

The photographs of the jar were made with the optical centre of DTU. The splats started on the true surface and learned everything for 6,000 steps, once with the right centre and once with the middle of the image. Nothing else differs.

| | Assumed optical centre | Object PSNR, held-out views | Chamfer distance | After the best move of the whole object |
|---|---|---:|---:|---:|
| Jar, simulated, degree 3 | right | 32.8 dB | 0.81 mm | 0.70 mm |
| Jar, simulated, degree 3 | middle of the image | 22.3 dB | 2.47 mm | 1.06 mm |
| MILo, recorded | middle of the image | 20.8 dB | 2.43 mm | – |
| PGSR, recorded | middle of the image | 21.6 dB | 3.29 mm | – |
| TSGS, recorded | right | 27.6 dB | 2.75 mm | – |

The training does not complain: with the wrong centre it still fits its own images with 24.8 dB (35.0 dB with the right one). Most of the added error is one move of the whole object, which the last column takes out. The DTU evaluation does not align the surfaces, because all methods get the same cameras, so it counts this move as an error.

This is a probable cause and not a proof, because these systems were not trained again with prepared images. No outer view of PGSR is stored, so for this system it rests on its program, on its numbers and on one entry of the archive. It is also not the only cause: TSGS uses the right centre and is 2.75 mm off, so at least one more cause of this size exists.

### The DTU study, read again

The project began with five probes on DTU Scan 24. Four of them tried to move the surface of a splat model towards other evidence without harming the images, and none of these met both its image limits and its geometry limit. The fifth, *first surface*, changes only the rule that reads the depth. VP-0 has no row, because it failed limits of its own and gave no valid mesh score.

| Model | PSNR | SSIM | LPIPS | Object PSNR | Accuracy | Completeness | Chamfer | Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PGSR | 20.258 | 0.7210 | 0.2372 | 21.620 | 3.871 | 2.703 | 3.287 | published: 0.36 |
| + RayOT | 20.071 | 0.7054 | 0.2527 | 21.293 | 3.740 | 2.481 | 3.111 | gain 5.36%, fails the image limits |
| + GaugeSplat | 20.257 | 0.7209 | 0.2372 | 21.619 | 3.868 | 2.694 | 3.281 | gain 0.17%, fails the geometry limit |
| MILo | 20.565 | 0.7383 | 0.2158 | 20.787 | 2.724 | 2.137 | 2.431 | published: 0.43 |
| + TraceSplat | 20.546 | 0.7381 | 0.2158 | 20.777 | 2.721 | 2.131 | 2.426 | gain 0.19%, fails the geometry limit |
| TSGS | 23.480 | 0.9149 | 0.0987 | 27.574 | 3.001 | 2.504 | 2.752 | published: 0.39 |
| TSGS, first surface | 23.480 | 0.9149 | 0.0987 | 27.574 | 3.342 | 1.950 | 2.646 | gain 3.86%, same images |

<sub>Seven held-out views, one run each, distances in millimetres. PGSR, MILo and TSGS are the work of their authors.</sub>

> **Read this table with care.** All local Chamfer distances are 6 to 9 times larger than the published ones. The section above gives a probable cause for two of the three systems. Compare a probe only with its own parent, never with another system or with a published table, because the systems did not use the same camera model.

![Image change of the seven blocks of GaugeSplat, and the gain of the two probes against the allowed motion](figures/paper/recorded.png)
<sub>Both the image change (a) and the Chamfer gain (b) grow with the motion that a probe allows. GaugeSplat allowed 0.023 mm and RayOT 0.69 mm. The goal needed about 0.27 mm, and this step was never tried. Two trial steps would have shown it; <code>steps</code> repeats the calculation.</sub>

The exact values are in [results/metrics_snapshot.json](results/metrics_snapshot.json), rounded ones in [results/summary.md](results/summary.md), and their origin is in [PROVENANCE.md](PROVENANCE.md).

## Seven checks

They cost little compared with a training run (Section 8 of the report).

1. **Check the cameras first.** Compare the optical centre of the calibration with the one that the program uses, and measure the shift of the renderings in several held-out views, because one view is not enough: `shift`, and the warning of `width`.
2. **Know the width before the training.** How large a displacement can your images exclude? `width`
3. **Read the colours, with care.** A linear part of the colours that follows the gradient of the constant part is a warning that the surface is displaced. It is an alarm and not a measurement.
4. **Try two short steps before a long run.** They show whether the limits can be met together: `steps`
5. **Bound the change, not the angle.** Limit the difference of two renderings. Projecting gradients protects almost nothing in a finished model.
6. **Report the reading rule.** The same model gives several surfaces. Name the depth rule, and give accuracy and completeness separately.
7. **Do not take the centres for the surface.** In our tests they lie about one pixel too deep. Take the place where the renderings agree as the surface, and write the size of a pixel next to every geometric error: `read`, `mesh`

## Repeat the report

### What was checked

| Check | Result |
|---|---|
| `width` against the scripts of the report, 12 values for Scan 24 | all equal |
| `read` on the 38 finished models of the report, with depth maps | median 0.37 mm (report: 0.38); largest difference for one model 0.006 mm |
| `read` on the same models with the images only, without depth maps | median 0.36 mm |
| `read` on two models of the bird, with depth maps | 0.41 and 0.33 mm (report: 0.41 and 0.33) |
| `shift` on the recorded renderings | view 0: MILo 4.3 pixels too high, TSGS 0.1 pixels beside its place (report, with other windows: 4.2 and 0.1); view 24: PGSR in its place |
| `read` with images that belong to other cameras | refuses |
| Missing, renamed, doubled or cropped images, lens distortion, cameras that look outwards | a message or a warning instead of a wrong number |
| Four camera formats | the same pixels |

`surface_gap.py` is a separate program and shares no code with the scripts of the report. The first check and the last four are unit tests:

```bash
python -m unittest discover tests
```

The other three need the trained models. [`tests/compare_with_report.py`](tests/compare_with_report.py) runs them, and the value of every model is in [`reading_38_models.json`](results/reading_38_models.json) and [`reading_bird.json`](results/reading_bird.json).

### Scripts of the report

[`technical-report/`](technical-report) contains the script behind every test, with all result files. These need no other data; the numbers are the sections of the report:

```bash
cd technical-report
python r1_recorded.py ../results/raw                               # 7:   the recorded study, read again
python g1b_real_cameras.py ../results/raw ../media/gt_000000.png   # 5.2: the law for the cameras of Scan 24
python g1c_fewer_cameras.py ../results/raw                         # 5.2: fewer cameras
python g2_signature.py                                             # 5.3: the trace in the colours
python g5_extraction.py                                            # 5.6: depth rules
python r2_centre.py ../results/raw ../media                        # 7.5: the optical centre in the archive
```

In our last check all six gave exactly the stored results. Only `g2_signature.py` needs one more package, PyTorch. The tests with splats in space need the packages in [requirements-tests.txt](requirements-tests.txt) and three variables. This trains the model of the demo:

```bash
export DTU_CAMERAS=$PWD/../results/raw/vp0/cameras.json WORK3D=~/work3d JAR_CACHE=~/work3d/jar.npz
python g10_sink.py learn 200 3 3 6000
```

The [table of the scripts](technical-report/README.md) names the section that each one belongs to.

### Files

| File or folder | Content |
|---|---|
| [`surface_gap.py`](surface_gap.py) | the program described above |
| [`demo/`](demo) | the jar model as a standard splat file, its 42 renderings and cameras, its exact surface, and the mesh that `read` and `mesh` make from it |
| [`technical-report/`](technical-report) | the scripts of the report with their results, and the plan, which was written before the runs and continued between them |
| [`paper/`](paper) | the report and its LaTeX source |
| [`results/`](results), [`media/`](media) | recorded metrics, gates and pictures of the DTU study |
| [`figures/`](figures) | the figures of this page; `make_animations.py` draws the animations and the picture of the mesh |
| [`tests/`](tests) | unit tests, and the comparison with the models of the report |
| [`scripts/`](scripts) | programs of earlier experiments on DTU. Only `summarize_results.py`, which checks the recorded values, is used here. 38 of the 49 files refer to the package `rootsplat`, which is not public, so these are only for reading. |

## Limits

- The law assumes a smooth surface, no occlusion, and colours that are free at every point. Real splats can hide less, because each has one colour over its whole footprint, or more, because they can be half transparent.
- `width` answers for one point with average texture. Plain areas hide more, strong patterns less. It tells what the images can exclude, not that a model makes this error.
- Sinking and reading were measured on two painted objects with one trainer, small images and no densification. Whether published systems sink as well is open.
- `read` needs texture and about ten cameras at every place. At the sides of an object, where fewer cameras look, it gives no answer. It was tested on models of the two objects, not on models of real scenes.
- The DTU study has one scan and one run for each method, and all baselines are far from their published accuracy. It supports comparisons with the own parent only. The optical centre is a probable cause for PGSR and MILo, and not the only one. It was tested in a simulation and not by a new run.

## Licence, data and citation

The code has the [MIT licence](LICENSE): you may use and change it if you keep the copyright notice. The cameras, one image and the renderings of Scan 24 come from the [DTU MVS data set](https://roboimagedata.compute.dtu.dk/?page_id=36) (Jensen et al., CVPR 2014; Aanæs et al., IJCV 2016). PGSR, MILo and TSGS are not part of this repository. See [THIRD_PARTY.md](THIRD_PARTY.md).

If this work helps you, please cite:

```bibtex
@misc{taherkhani2027renderingsurfacegap,
  title        = {The Rendering--Surface Gap in {Gaussian} Splatting:
                  How Far Can a Surface Move Before the Images Notice?},
  author       = {Taherkhani, Fariborz},
  year         = {2027},
  howpublished = {\url{https://github.com/Ulteraa/research-projects/tree/main/rendering-surface-gap}}
}
```
