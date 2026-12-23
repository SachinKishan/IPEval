# Simulation tools

Reproduce any cloth data point from its JSON, from either the cloth twist or the cloth drape dataset: rebuild the mesh, rerun the simulation, and re-render frames, masks, labels and video.

```bash
python3 simulation_tools/simlab/reproduce.py <data_point>/<name>.json --out reproduced
```

The output in `reproduced/<name>/` has the same layout as the dataset. Pass several JSON files to reproduce a whole triplet; a wildcard like `t0047_*/*.json` works, and `render_config.json` files are skipped.

## Editor

A local web page for editing a data point's parameters and running it, so you don't have to edit JSON by hand.

```bash
python3 simulation_tools/simlab/editor.py <dataset_dir>
```

It opens at `http://127.0.0.1:8765` and only listens on your machine.

1. Pick a data point on the left.
2. Edit the cloth, material, twist, timing, solver options or camera in the form, or any field in the raw JSON.
3. Optionally tick **Apply scene edits to the whole triplet**. All three members then get the same scene edits, and each keeps its own solver settings.
4. Press **Run**. The page shows simulation progress, then each result's video and violation counts.

Edited inputs are saved to `editor_runs/<run name>/inputs/`, and results to `editor_runs/<run name>/output/`. Use `--work` for a different folder. The top bar shows whether PolyFEM, Unreal and ffmpeg were found.

## Changing the simulation

Drape data points have their own fields, described under [Drape scenes](#drape-scenes). The rest of this section is for twist data points.

Copy a data point folder, edit the JSON, and run `reproduce.py` on the copy. These top-level fields drive both PolyFEM and Unreal:

| field | controls |
|---|---|
| `cloth.size_m` | cloth width along x (the clamped edges are at ±x/2) and depth along y, in meters |
| `cloth.thickness_m` | cloth thickness |
| `cloth.cells` | mesh resolution, as cells along x and y |
| `material.E`, `material.nu`, `material.rho` | Young's modulus (Pa), Poisson's ratio, density (kg/m³) |
| `twist.omega_rad_s.x_max`, `x_min` | each clamp's spin about the x axis in rad/s; 0 holds it fixed, and the sign sets the direction |
| `max_time` | clip length in seconds |
| `timestep` | time between frames in seconds |

Solver-specific options live in `solver_settings`:
- **IPC:** PolyFEM's `contact` (such as `dhat` and `friction_coefficient`) and `solver` sections.
- **Unreal:** `commandlet_args`, for example `-Substeps`, `-Iterations`, `-CollisionRadius`, `-CollisionStiffness`.

Fields such as `relative_turns`, `contact`, `solve_collisions` and `gravity` are descriptive only and are not read. Cloth scenes always run without gravity.

The camera is in `render_config.json` in the same folder. To keep the cloth in frame after making it bigger, raise `camera.distance_m` or lower `camera.focal_px`.

The first Unreal run after building can take a few minutes to start.

## What runs

The `solver` field in the JSON decides which simulator runs.

| `solver` | simulator | needs |
|---|---|---|
| `ipc` | PolyFEM with IPC contact | `PolyFEM_bin` |
| `chaos_flesh_gauss_seidel` | Unreal 5.8 ChaosFlesh, with spring self-collision | Unreal project below |
| `chaos_flesh_xpbd` | Unreal 5.8 ChaosFlesh, with no self-collision | Unreal project below |

`chaos_collisions_on` and `chaos_collisions_off` use different solvers, so they differ in more than collision.

**Meshes are not stored separately.** Each JSON's `cloth` section gives `size_m`, `thickness_m` and `cells`, and `mesh_gen.py` rebuilds the mesh from them. The mesh of a finished run is also in its `sim/sim.json`.

**Camera:** read from the `render_config.json` next to the JSON. If it's missing, a default view is used.

## Files

| path | purpose |
|---|---|
| `simlab/reproduce.py` | The tool above |
| `simlab/drape.py` | Drape scenes: objects, tile, PolyFEM input, labels |
| `simlab/editor.py`, `editor.html` | Web editor for changing parameters and running |
| `simlab/mesh_gen.py` | Builds the cloth tet mesh |
| `simlab/penetration.py` | Finds crossing surface triangles and inverted tets |
| `simlab/raster.py` | Z-buffer renderer with per-pixel triangle ids |
| `simlab/meshio_formats.py` | Mesh and frame file formats |
| `unreal/TestCV/` | Unreal project source with the `TetSimLab` plugin and its `TetTwistSim` commandlet |

## Drape scenes

Drape data points have `"scene_type": "cloth_drape"`. A cloth falls onto a tile holding objects, and each object either collides with the cloth or lets it pass through. They always use IPC.

| field | controls |
|---|---|
| `cloth.size_m`, `thickness_m`, `cells` | cloth size, thickness, resolution |
| `cloth.drop_height_m` | starting height of the cloth |
| `tile.size_m` | width of the square tile |
| `objects[]` | `type` (`sphere` or `box`), `center`, `radius` or `half_extents`, `yaw_deg` for boxes, `color` |
| `objects[].collide` | `true` to collide with the cloth, `false` to let it pass through |
| `material`, `friction`, `gravity` | cloth material, contact friction, gravity vector |
| `max_time`, `timestep` | clip length and frame spacing |
| `solver_settings.contact.dhat` | IPC contact distance |

Objects with `collide: false` are left out of the simulation, because IPC contact applies to everything simulated. They are only drawn at render time.

`labels.csv` has an extra `penetrated_objects` column, listing which object ids the cloth crosses in each frame. Masks mark the cloth triangles along each crossing.

In the editor, drape data points show an objects table, where you can tick or untick each object's collide flag and change its position and size. Add or remove objects in the raw JSON.

## Setup

Tested on macOS (Apple silicon) only. `ffmpeg` must be on your `PATH`.

### Python

Tested with Python 3.12.

```bash
pip install -r simulation_tools/simlab/requirements.txt
```

### PolyFEM (for `ipc` data points)

Any recent build of [PolyFEM](https://github.com/polyfem/polyfem) works. PolyFEM's CMake downloads the [IPC Toolkit](https://github.com/ipc-sim/ipc-toolkit) for you. Build the default branch:

```bash
git clone https://github.com/polyfem/polyfem.git
```

```bash
cmake -S polyfem -B polyfem/build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build polyfem/build --target PolyFEM_bin -j 8
```

Then point `POLYFEM_BIN` at `polyfem/build/PolyFEM_bin`, or put it on your `PATH`.

A different PolyFEM version still keeps IPC's guarantees, so `ipc` runs stay free of intersections and inverted tets. The trajectories may differ slightly from the dataset's, because solver defaults and the IPC Toolkit version change over time. The datasets were made with IPC Toolkit `b40e9c0`, built through a [fork](https://github.com/SachinKishan/polyfem) of PolyFEM.

### Unreal (for `chaos_*` data points)

Install Unreal Engine 5.8, plus Xcode on macOS. The project uses the `ChaosFlesh` plugin, which ships with the engine. Simulation is headless and needs no Unreal assets.

Build once from the repository root, with `UE_ROOT` set to your engine folder:

```bash
"$UE_ROOT/Engine/Build/BatchFiles/Mac/Build.sh" TestCVEditor Mac Development -Project="$PWD/simulation_tools/unreal/TestCV/TestCV.uproject" -WaitMutex
```

### Environment

| variable | meaning | default |
|---|---|---|
| `POLYFEM_BIN` | Path to `PolyFEM_bin` | `PolyFEM_bin` on your `PATH` |
| `UE_ROOT` | Unreal install folder | `/Users/Shared/Epic Games/UE_5.8` |
| `UE_EDITOR` | Full path to the editor binary; overrides `UE_ROOT` | derived from `UE_ROOT` on macOS |
| `TESTCV_PROJECT` | Unreal project folder | `simulation_tools/unreal/TestCV` |

## What to expect from a rerun

Reruns are equivalent but not always bit-identical. IPC and the Gauss-Seidel solver vary from run to run, even with the same settings, and the variation grows with heavy contact. XPBD is effectively repeatable.

| scene | method | largest position difference | frame labels |
|---|---|---|---|
| `small_one_side_slow` | IPC | 0.001 mm | all 126 match |
| | Chaos collisions on | 0.37 mm | all 126 match |
| | Chaos collisions off | under 0.001 mm | all 126 match |
| `small_one_side_fast` | IPC | up to 68 mm | all 126 match |
| | Chaos collisions on | 16 mm | all 126 match |
| | Chaos collisions off | 0.0009 mm | all 126 match |

Only these two scenes were tested, so labels may differ in frames at the edge of a violation, especially in heavy-contact scenes. An IPC run can also fail with Newton's iteration limit; `reproduce.py` retries with a smaller timestep.

For the exact published data, use each data point's `sim/sim.json`.
