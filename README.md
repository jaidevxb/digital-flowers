# 🌸 digital-flowers

Procedural, looping flower animations written in pure Python. Every frame is built from math (NumPy) and drawn as thousands of tiny glowing characters with pygame. There are no image files, textures or 3D engines. Each animation exports as a vertical **1080×1920-style (9:16) MP4**, ready for Reels, Shorts and TikTok.

![Preview of the animations](assets/preview.jpg)

## Animations

| Script | What you'll see |
| --- | --- |
| [`lily_bouquet.py`](python/lily_bouquet.py) | A slowly turning bouquet of pink Stargazer lilies, roses and leaves in pleated paper with a ribbon bow. A blue morpho butterfly circles it. In the intro, the butterfly's glowing dots fly in and form the bouquet. |
| [`tulip_bouquet.py`](python/tulip_bouquet.py) | Twelve pink tulips in a sunset scene. The plants fly in, the paper unrolls, the ribbon ties itself and the tulips open one by one while petals drift down. |
| [`glowing_lilies.py`](python/glowing_lilies.py) | Two lilies and a bud that glow like glass inside slowly drifting copper and rose smoke, with sparkles and glitter. |
| [`love_heart.py`](python/love_heart.py) | A spinning, puffy 3D heart made of "I love you" written in 28 languages. Every word spirals into place, then the heart rotates under a neon glow. |
| [`lotus_bloom.py`](python/lotus_bloom.py) | A moonlit lake where seven lotuses rise out of the water and open, with ripples, fireflies, drifting clouds and reflections. |

Each video is a **15-second clip**: a 3–4 second intro followed by a loop that repeats seamlessly. It renders at 30 fps and 1440×2560 by default.

## Quick start

You need Python 3. The commands below use the Windows `py` launcher; on macOS/Linux use `python3` instead.

```powershell
# 1. Install dependencies
py -m pip install -r requirements.txt

# 2. Watch an animation live
py python/lily_bouquet.py

# 3. Export it as an MP4 (saved to video/lily_bouquet.mp4)
py python/lily_bouquet.py --export social
```

Replace `lily_bouquet.py` with any script from the table above.

### Command-line options

| Option | Description |
| --- | --- |
| *(none)* | Opens a live preview window. |
| `--export social` | Renders the full clip without opening a window and saves `video/<name>.mp4`: H.264, `yuv420p`, CRF 14, faststart. Best for sharing. |
| `--export lossless` | Same as above, but saved as a lossless RGB file, `video/<name>_lossless.mp4`. Best for further editing. |
| `--scale N` | Canvas size relative to 1080×1920. The default is `4/3` (1440×2560); `2` gives 4K (2160×3840). Allowed range: 0.2–4. |

### Controls in the preview window

| Key | Action |
| --- | --- |
| `Space` | Pause / resume |
| `R` | Restart from the beginning (replays the intro) |
| `S` | Record a lossless video |
| `Shift` + `S` | Record a social video |
| `Esc` | Cancel the current recording, or quit |

You can resize the window freely, and the picture re-fits automatically.

## How it works

All five scripts follow the same pipeline:

1. **Build the scene once.** Flowers, leaves, paper, ribbons and other objects are generated as clouds of 3D points. Each point has a position, a surface direction (normal), a colour and a material. Everything comes from parametric curves and seeded randomness, so every run looks the same.
2. **Animate each frame.** Time drives the intro (flying in, unwrapping, blooming), then the loop: camera turn, swaying stems, "breathing" petals, drifting light, smoke or water.
3. **Project onto a character grid.** The screen is divided into small monospace cells. Points are rotated, projected with perspective and sorted into cells, and only the nearest surface in each cell is kept (a per-cell depth test).
4. **Shade.** The points in each cell are lit and averaged into a single colour. Depending on the script, lighting includes diffuse, rim and specular light, light passing through petals, dew sparkles and depth dimming.
5. **Draw with text.** The cell's brightness and material pick a character, such as tokens like `lily()` or `rose()` or ramps like `.:-=+*#%@`. The character is tinted with the cell's colour and drawn over a soft blurred glow, with a small caption in the corner.
6. **Export (optional).** Frames are streamed straight to ffmpeg through `imageio`, so a full clip never has to sit in memory.

Each script is heavily commented, so open any of them to follow these steps in detail. Settings such as speed, colours, flower count and timings are constants at the top of each file.

## Project structure

```text
digital-flowers/
├── python/
│   ├── lily_bouquet.py
│   ├── tulip_bouquet.py
│   ├── glowing_lilies.py
│   ├── love_heart.py
│   └── lotus_bloom.py
├── assets/
│   └── preview.jpg        # README preview
├── video/                 # exported MP4s (created on first export, git-ignored)
├── requirements.txt
└── README.md
```

## Requirements

- [NumPy](https://numpy.org/): all the geometry, lighting and per-cell maths
- [pygame-ce](https://pyga.me/): window, fonts and drawing
- [imageio[ffmpeg]](https://imageio.readthedocs.io/): MP4 export (only needed for `--export` or recording with `S`)

## Troubleshooting

**`lily_bouquet.py` freezes partway through (CPU drops to 0%).** This script spreads its work across a thread pool. On some machines, especially Windows, NumPy's bundled OpenBLAS can deadlock when several threads multiply matrices at the same time. Limiting OpenBLAS to one thread fixes it:

```powershell
# PowerShell
$env:OPENBLAS_NUM_THREADS = "1"; py python/lily_bouquet.py --export social
```

```bash
# macOS / Linux
OPENBLAS_NUM_THREADS=1 python3 python/lily_bouquet.py --export social
```

**`Video kaydı için: py -m pip install "imageio[ffmpeg]"`** means "install imageio with ffmpeg to record video". Run that command, then try again.

## Author

Made by **Jaidev B**

- LinkedIn: [linkedin.com/in/jaidevb](https://linkedin.com/in/jaidevb)
- GitHub: [@jaidevxb](https://github.com/jaidevxb)

If you like it, leave a ⭐ and share the videos.
