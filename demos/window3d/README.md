# polypp window: the screen as a window on a 3D room

The screen becomes a window on a 3D room. The webcam finds the eyes of the viewer,
and every image is ray traced for that position. No headset or glasses are needed.

![The same room seen from the left, from the centre and from the right](assets/three_positions.jpg)

*The same room for three positions of the eyes: left, centre and right.*

The application is a prototype for macOS 14 or later. The ray tracer and the checks are portable C++17.

## Build and run

```bash
cmake -S demos/window3d -B build_window3d -DPOLYPP_SDK_PREFIX=<path to the polypp SDK>
cmake --build build_window3d
open build_window3d/window3d.app
```

macOS asks for access to the camera. The images stay on this computer and are not saved.

1. Press **F** for full screen.
2. Put your eyes in front of the centre of the screen and press **C**.
3. Compare the distance in the panel with the real one. Press **+** or **-** to correct it.
4. Move your head slowly. The effect is stronger with one eye closed.

| Key | Action |
| :--- | :--- |
| `F`, `Esc` | Full screen on and off |
| `C` | Centre the view on the present position of the eyes |
| `+`, `-` | Increase or decrease the measured distance |
| `,`, `.` | Less or more prediction of the movement |
| `V` | Next camera |
| `M` | Move with the mouse; the wheel changes the distance |
| `A` | Automatic movement |
| Space, `H`, `Q` | Pause, hide the panel, quit |

## Where the polynomials are

- **Image.** The rings are quartic surfaces and the heart is a sextic surface. Each ray
  that comes near a surface gives one polynomial, and polypp returns its first root.
  Direct view, shadows and one reflection need about 1.2 million polynomials per image at 1280 x 720.
- **Eyes.** Each set of three points of the face gives a quartic for the position of the head.
  There are at most 20 per camera image, so this part takes a few microseconds.

## Measured results

Apple M3 Max, 12 threads, 30 December 2026, with a development build of the library.
Source: `window3d_check` and the application with `--test 300`.

| Image | Time per image | Polynomials per image |
| :--- | ---: | ---: |
| 1280 x 720 | 12.2 ms | 1.23 million |
| 1504 x 846 | 16.0 ms | 1.69 million |
| 1920 x 1080 | 25.1 ms | 2.76 million |

- polypp takes 45% of the thread time. The rest is shading and the preparation of the rays.
- The application keeps 60 images per second and changes the resolution to do so.
- With simulated faces and an error of 0.5 pixels on each point, the eye position has an error of
  1.0 mm sideways and 3.2 mm in distance (root mean square).

## Limits

- One viewer at a time.
- With both eyes open the brain still sees a flat screen: this is not a stereoscopic display.
- The camera takes about 30 images per second, so a quick movement shows some delay. The program predicts the movement to reduce it.
- The distance assumes a face of average size. Keys `+` and `-` correct it.
- There is no smoothing of the edges (antialiasing).

## Files

- `src/scene.hpp`: room, surfaces and ray tracer. Portable C++17.
- `src/head_pose.hpp`: position of the eyes and smoothing. Portable C++17.
- `src/main.mm`: window, camera and face points on macOS.
- `src/check.cpp`: checks that need no camera (`ctest --test-dir build_window3d`).
