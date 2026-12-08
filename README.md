# gcframer

**GPU compositing framer: turns stills, image sequences and video clips into finished video.**

![A painting gains layers one at a time: camera move, firelight, animated fire, embers, caption and grain. Then the same shot renders live on the CPU and the GPU side by side: the GPU finishes all 144 frames in 1.3 s, the CPU takes 26.8 s, and the result card shows 19.9x faster](https://raw.githubusercontent.com/VishalRamKN/gcframer/main/docs/demo.webp)

<sub>Made by [examples/paintings/showcase.py](https://github.com/VishalRamKN/gcframer/blob/main/examples/paintings/showcase.py): the build-up, then a replay of real per-frame timings from both backends. Painting: Aert van der Neer, *The Farrier* (1650s), The Metropolitan Museum of Art, [Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) (CC0).</sub>

gcframer takes rendered or painted stills, image sequences or video clips, plus a timeline file (YAML or JSON), and produces a finished video. It handles camera moves (zoom, pan and offset), animated fire and smoke sprites, rising embers, light flicker, titles and captions, crossfades, wipes, colour washes, grading, film grain and a multi-track sound mix (music ducked under narration, sound effects, the clips' own sound). A [Blender add-on](#blender-add-on) turns a scene's shots, or the Video Sequence Editor's edit, into a gcframer timeline. The compositing runs in custom CUDA kernels through [CuPy](https://cupy.dev), and the video is encoded with NVENC. Without an NVIDIA GPU, it falls back to a numpy/OpenCV CPU path that gives the same picture.

It was built to composite a long-form narrated history series from Blender stills, where a CPU compositor took about an hour per episode.

## Speed

Measured on a laptop: Intel Core i5-12450H (12 threads) and an RTX 3050 Laptop GPU (4 GB, PCIe 4.0 x8), 1920×1080 frames at 24 fps.

| | CPU (numpy + OpenCV) | GPU (CUDA) | Speedup |
|---|---|---|---|
| Demo timeline, compositing | 184 ms/frame | **8.4 ms/frame** | 22× |
| Fire shot of the paintings example, compositing | 166 ms/frame | **7.7 ms/frame** | 22× |
| 1080p H.264 video as the plate, with a camera move and caption | 87 ms/frame | **7.1 ms/frame** | 12× |
| Demo timeline, full render to H.264 (x264 on the CPU, NVENC on the GPU) | 4.8 fps | **111 fps** | 23× |

*Compositing* means building each finished frame into host memory, without encoding (`gcframer bench`). At the full-render rate, an hour of 24 fps video takes about 13 minutes on the GPU and 5 hours on the CPU. On the GPU, frames are encoded straight from GPU memory; copying each frame to the host and piping it to ffmpeg instead (`--no-gpu-encode`) gives 75 fps.

## Install

```bash
pip install gcframer            # CPU only
pip install "gcframer[gpu]"     # + CuPy, the CUDA runtime/NVRTC wheels and PyNvVideoCodec (no CUDA toolkit install needed)
```

You also need `ffmpeg` 5.1 or newer on the PATH. NVENC is used when your ffmpeg build and driver support it. A recent NVIDIA driver is the only system requirement for the GPU path. The first GPU render after installing is slower: CuPy compiles the CUDA kernels once and caches them.

## Quick start

The examples live in the repository:

```bash
git clone https://github.com/VishalRamKN/gcframer && cd gcframer
python examples/make_demo_assets.py                    # procedural demo images (no downloads)
gcframer render examples/demo/timeline.yaml -o demo.mp4
gcframer sheet  examples/demo/timeline.yaml -o sheet.png   # start / middle / end of every shot
gcframer bench  examples/demo/timeline.yaml --backend cpu  # compare with --backend gpu

python examples/paintings/fetch.py                     # three public-domain paintings (8 MB)
gcframer render examples/paintings/timeline.yaml -o paintings.mp4
python examples/paintings/showcase.py -o showcase.mp4  # the README animation, with your own CPU vs GPU timings
```

From Python:

```python
from gcframer import Timeline, Renderer, get_backend

tl = Timeline.load("timeline.yaml")
r = Renderer(tl, get_backend("auto"))      # "gpu", "cpu" or "auto"
frame = r.frame(120)                        # (H, W, 3) uint8 RGB numpy array
gpu = r.frame_gpu(120)                      # the same frame as float32 0..1, still in GPU memory (CuPy)
```

A timeline doesn't have to be a file. `Timeline` takes the same structure as a Python dict, so code can build one directly; relative paths are resolved against `base`:

```python
shots = [{"id": f"s{i}", "duration": 5, "transition": 1.0,
          "move": {"zoom": [1.0, 1.15]},
          "layers": [{"type": "image", "src": f"stills/{i:03d}.png"}]} for i in range(12)]
tl = Timeline({"width": 1920, "height": 1080, "fps": 24, "audio": "narration.wav", "shots": shots}, base="project/")
```

`Renderer(..., overlay=fn)` calls `fn(shot, frame_index, rgb)` on every finished frame, for anything the layers don't cover. It runs on the host, so for text prefer the `text` layer, which is drawn once and blended on the GPU.

## Command line

| Command | What it does |
|---|---|
| `gcframer render TIMELINE -o out.mp4` | Render to H.264 (MP4) with AAC sound, mixed from the timeline's audio tracks |
| `gcframer sheet TIMELINE -o sheet.png` | Contact sheet: start, middle and end frame of every shot |
| `gcframer bench TIMELINE [--frames N]` | Compositing speed, without encoding |
| `gcframer check TIMELINE` | Parse the timeline and list missing, unreadable or unsupported (linear/HDR) files |

Options for `render` (and, where they apply, `sheet` and `bench`):

| Option | Meaning |
|---|---|
| `--backend auto\|cpu\|gpu` | Compositing backend (`auto`: the GPU when CuPy and an NVIDIA GPU are present) |
| `--codec auto\|nvenc\|x264` | Encoder (`auto`: NVENC when available, else x264) |
| `--quality N` | NVENC `cq` or x264 `crf` (default 18 / 16; lower is better and bigger) |
| `--no-gpu-encode` | With NVENC, copy frames to the host and encode through ffmpeg instead of straight from GPU memory |
| `--video-decode cpu\|nvdec` | Decoder for video layers |
| `--frames A:B` / `--shots ID,ID` | Render part of the timeline. The audio follows, in sync, joined across several shots |
| `--no-audio` | Leave out all sound |
| `-q` | No progress output |
| `--progress-json` | Progress as JSON lines (`{"done", "total", "fps"}`), for tools that drive gcframer |

## Timeline

```yaml
width: 1920
height: 1080
fps: 24
audio: narration.wav                 # optional: one file, or a list of tracks (see Audio below)
grade: {saturation: 1.06, grain: 0.012, grain_scale: 2}    # default for every shot

shots:
  - id: camp
    duration: 6                      # or start/end in seconds
    transition: 1.0                  # crossfade from the previous shot, centred on the cut
    fade_in: 0.5                     # also fade_out, fade_color
    move: {zoom: [1.05, 1.18], pan: [[0.2, 0.3], [-0.2, -0.1]], ease: 0.85}   # also offset: [[x0, y0], [x1, y1]]
    wash: {color: [1, 1, 1], amount: {keys: [[4, 0], [6, 0.8]]}}
    layers:
      - type: image                  # plate: cover-fitted, follows the move
        name: plate
        src: night.png               # or a glob for an image sequence: "render/shot12/*.png"
        lift: {k: 1.6, tint: [1.04, 1.0, 0.95]}
        flicker: {depth: 0.18, waves: [[0.07, 11, 0], [0.05, 17.3, 1]]}
        gain: {keys: [[0, 0.4], [1.5, 1.0]]}
      - type: sprite                 # animated sequence anchored on the plate, screen-blended
        frames: flame/*.png
        mask: flame_mask.png
        loop_start: 24
        loop_blend: 24
        anchor: [0.55, 0.93]         # fractions of the plate: moves with the camera
        pivot: [0.5, 0.96]           # the sprite's point that sits on the anchor
        height: 0.3                  # sprite height / plate height
        color: [1.95, 1.5, 1.2]
        glow: {downscale: 8, sigma: 9, strength: 0.38}
      - type: particles              # embers / sparks
        count: 170
        anchor: [0.55, 0.9]
        scale: 0.22
        density: 0.7
      - type: image                  # RGBA layer (people, foreground), composited over
        src: people.png
      - type: image                  # a video clip works like any image layer (ProRes 4444 / VP9 alpha kept)
        src: smoke.mov
        video_start: 2.0             # seconds into the clip at the shot's start
        speed: 0.5                   # playback speed (also for image sequences)
        loop: true                   # loop instead of holding the last frame
      - type: text                   # title or caption: drawn once, blended on the GPU
        text: "The first fire\nwas the first story"
        font: fonts/Serif.ttf        # optional; Pillow's built-in font otherwise
        size: 0.05                   # font size / frame height
        position: [0.5, 0.85]        # fractions of the frame (animatable)
        anchor: [0.5, 1.0]           # the point of the text block placed at position
        start: 1.0                   # seconds from the shot's start; also end
        fade: 0.5                    # or fade_in / fade_out
        stroke: {width: 0.0015, color: [0, 0, 0]}
        shadow: {offset: [0, 0.003], blur: 0.01, opacity: 0.6}
        backing: {opacity: 0.4, padding: [0.03, 0.015], softness: 0.02}
      - type: group                  # composite several layers, then crossfade or wipe them in as one
        opacity: {keys: [[2.5, 0], [3.5, 1]]}
        wipe: {axis: x, position: 0.5, softness: 0.24}
        layers: [...]
```

**Shot reference.** `id`, `duration` (or `start` / `end`), `transition` (crossfade seconds), `fade_in` / `fade_out` / `fade_color`, `background` (colour under the layers), `move` {`zoom`, `pan`, `offset`, `ease`}, `wash` {`color`, `amount`}, `grade` (overrides the timeline's), `audio` (the shot's own tracks) and `layers`. Top level: `width`, `height`, `fps`, `grade` {`saturation`, `grain`, `grain_scale`, `seed`}, `audio` and `shots`.

**Animated values.** Any numeric setting marked as animatable (`opacity`, `gain`, `height`, `anchor`, `density`, `color`, lift `k` and `tint`, wash `amount`, ...) can be a constant or `{keys: [[t, value], ...], ease: smooth|linear}`. Times are seconds from the shot's start.

**Layer reference**

| Layer | Key settings |
|---|---|
| `image` | `src` (image, glob for a sequence, or video file), `video_start`, `speed`, `loop`, `audio` (a video's own sound), `fit` cover/contain, `move` (overrides the shot's move), `interp` lanczos/cubic/linear, `border` reflect/replicate/constant, `lift`, `gain`, `flicker`, `opacity`, `sequence_fps` |
| `sprite` | `frames`, `mask`, `fps`, `offset`, `loop_start`, `loop_blend`, `anchor`, `pivot`, `height`, `gamma`, `color`, `clip`, `glow`, `interp`, `attach` |
| `particles` | `count`, `seed`, `density`, `anchor`, `scale`, `speed`, `rise`, `spread`, `wobble`, `twinkle`, `radius`, `min_radius`, `color`, `glow`, `attach` |
| `group` | `layers`, `opacity`, `wipe` {`axis`, `position`, `softness`, `wobble`, `fill`, `invert`} |
| `text` | `text` (`\n` for new lines), `font`, `size`, `position`, `anchor`, `align` left/center/right, `line_spacing`, `color`, `opacity`, `start`, `end`, `fade` / `fade_in` / `fade_out`, `stroke`, `shadow` {`offset`, `blur`, `gain`, `color`, `opacity`}, `backing` {`padding`, `softness`, `color`, `opacity`}, `graded` |

Sprites and particles attach to the first image layer of their list, or to the one named in `attach`.

**Video clips.** An image layer whose `src` is a video file (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`, `.mxf`) plays the clip from the shot's start at the clip's own frame rate, then holds its last frame unless `loop` is set. Clips with an alpha channel (ProRes 4444, VP9 WebM) are composited with their transparency. Set `audio: true` (or a volume, or `{volume, fade_in, fade_out}`) to keep the clip's own sound, in sync with its picture. Limit: clips with a variable frame rate, such as phone recordings, are timed by their average rate, so convert them to a constant rate first (`ffmpeg -i in.mp4 -fps_mode cfr -r 30 out.mp4`) if exact timing matters.

**Camera moves.** `zoom` scales the image from its fitted size, `pan` moves it within the room the zoom leaves (-1..1 per axis), and `offset` shifts it on screen by fractions of the frame width and height (y down), which also works at zoom 1; each goes from its start value to its end value over the shot, with `ease` from 0 (constant speed) to 1 (smooth start and stop). Outside an image with `border: constant` the layers below show through.

**Audio.** `audio` is one file, or a list of tracks mixed together (ffmpeg does the mixing before encoding):

```yaml
audio:
  - {src: narration.wav, voice: true}                 # narration or dialogue
  - {src: music.wav, volume: 0.6, loop: true, duck: true, fade_out: 2}   # dips while a voice track sounds
  - {src: wind.wav, start: 12.0, offset: 3.5, duration: 8, volume: [[0, 0], [2, 0.8]]}
shots:
  - id: fire
    audio: [{src: crackle.wav, start: 0.5, volume: 0.7}]   # a shot's own sounds: start is from the shot's start
```

A track takes `src`, `start` (seconds on the timeline), `offset` (seconds into the file), `duration`, `volume` (a gain, or `[[t, gain], ...]` keyed in seconds from the track's start), `fade` / `fade_in` / `fade_out`, `loop`, `voice` and `duck` (`true`, or `{threshold, ratio, attack, release}`). Tracks are added together without normalising, so keep the volumes low enough not to clip. The mix is padded or cut to the video's length.

Text sizes and offsets are fractions of the frame height. At the top level of a shot, text is composited after the grade, so grain and saturation don't touch it; set `graded: true` to put it under the grade, in list order. Inside a group, text is composited in place. Text crossfades and fades with its shot.

## Blender add-on

The add-on in [`blender/`](https://github.com/VishalRamKN/gcframer/tree/main/blender) turns a Blender scene into a gcframer timeline and renders it, from one of two sources: shots set up with timeline markers (Blender renders one still per shot, gcframer adds the motion and effects), or the Video Sequence Editor's edit. It needs Blender 4.2 or newer.

**Install.** gcframer runs as a separate program, so install it outside Blender (`pip install "gcframer[gpu]"`). Install the add-on from the release's `gcframer-blender-X.Y.Z.zip` (Edit > Preferences > Get Extensions > Install from Disk). If Blender doesn't find `gcframer` on the PATH, set its path in the add-on's preferences: the `gcframer` program, or a Python interpreter that has it (*Check gcframer* tests it). The add-on is GPL-3.0-or-later, like all Blender add-ons; gcframer itself stays MIT.

**Buttons** (Properties > Output > gcframer):

| Button | What it does |
|---|---|
| *Render Stills* (*Render Scene Strips* with the Sequencer source) | 16-bit PNG stills with the scene's view transform, into the output folder. *Keep Existing* skips stills already there, to resume |
| *Contact Sheet* | Start, middle and end of each shot, shown in an Image Editor (or a new window) |
| *Render Video* | Writes the timeline and runs gcframer in the background with a progress bar; Esc or the X button cancels, and the last good video is kept |
| *Write Timeline* | Saves `timeline.json` in the output folder, to edit or render by hand |

### Source: Markers

- **Shots are timeline markers.** A shot runs from its marker to the next one (the last to the scene's end frame) and is seen through the camera bound to its marker (Ctrl+B in the timeline), or the scene camera. Each marker carries its own camera move (push in, pull out, pan, rise, sink or custom zoom and pan), crossfade and caption, in the *Shots* list.
- **View layers become layers.** The first enabled view layer is the plate. Any other is rendered with a transparent background and composited over the fire and embers: put the people in one, with the rest of the set as a holdout, and they stand in front of the fire. A view layer's role can be set in *Layers and Grade*.
- **Empties place the effects.** Mark an empty as a fire and/or embers (Add > gcframer Fire, or Object Properties > gcframer Effect). The add-on projects it into every shot's still: the empty marks the base, its size sets the height, and it is skipped in shots where it is behind the camera. Fire also makes the plate's light flicker.

Example scene, built by a script:

```bash
python examples/make_demo_assets.py                          # the flame frames
blender -b --python examples/blender/campfire.py -- campfire.blend
blender -b campfire.blend --python-expr "import bpy; bpy.ops.gcframer.render_stills(); bpy.ops.gcframer.render_video()"   # with the add-on installed; or open it and use the buttons
```

### Source: Sequencer

The edit in the Video Sequence Editor becomes the timeline. The video is cut into shots wherever a picture strip starts or ends, and the strips visible over that range become the shot's layers, bottom channel first. The scene's frame range is rendered, and the test suite renders an edit both ways and compares the frames with Blender's own render.

| In the sequencer | In gcframer |
|---|---|
| Image, image sequence and movie strips | Image layers (movies play in real time from their trim point) |
| Strip transform: scale and position, keyframed or not | Camera moves (`zoom` and `offset`), with the easing estimated from the curve |
| Opacity, and its keyframes | Layer opacity (fades) |
| Cross and Gamma Cross effects | Crossfades, centred on the middle of the effect (Wipe: approximated by a crossfade) |
| Colour strips | The background, or a colour wash (a fade to black) |
| Text strips | Text layers: position, size, colour, outline, shadow, box and fades (Blender's own font unless the strip has one) |
| Sound strips, with volume keyframes | Audio tracks. Mark them *Voice* or *Duck* in the sequencer's sidebar (Strip > gcframer) to dip the music under the narration |
| Scene strips | A still of that scene (from the strip's camera, at its first frame), rendered by *Render Scene Strips* |
| Muted strips and channels, meta strips | Left out / opened up |

Not carried over, with a warning in the status bar and the console: rotation, crop, flips, blend modes other than alpha over and replace, saturation, strip modifiers, sound pan and speed, packed sounds (unpack them first) and other effects. The scene's frame rate is rounded to a whole number. In Blender 5 the sequencer can show a different scene from the Properties editor's; gcframer uses the Properties editor's scene.

## Blender workflow

gcframer composites finished 2D images. It doesn't replace Blender's compositor or a 3D camera move, so plan the split like this:

- **Export display-referred images.** Render to 8- or 16-bit PNG (or an image sequence of them) with the view transform you want, such as Standard (sRGB) or AgX, baked in. gcframer treats pixels as display-referred and outputs BT.709 video. Linear or HDR files (`.exr`, `.hdr`, float TIFF) are refused with an error rather than composited with the wrong colours.
- **Camera moves are 2D.** A gcframer zoom or pan scales and crops a flat image. If foreground objects must shift in perspective against the background, render that move in Blender. For a cheaper approximation, render the depth planes as separate RGBA layers and give each its own `move`, so nearer layers travel further.
- **No render passes.** gcframer doesn't read Z-depth, Mist, Cryptomatte or Light Groups (the add-on reads markers, cameras, view layers, empties and sequencer strips). Do pass-based work in Blender's compositor and export the result; use gcframer for what comes after: timing, camera moves on stills, fire, embers, text, grading and encoding.
- **Where it pays off.** Blender's GPU compositor speeds up node trees, but its Video Sequence Editor and encoding are slow at stacking 2D layers over hundreds of shots. That stage is what gcframer is for.

## How it works

- **Warp kernel.** Affine resampling with OpenCV's Lanczos4, cubic and linear weights, and its border modes. Camera moves are axis-aligned, so the warp runs as two 1-D passes (8 + 8 taps instead of 64). Premultiplication happens per tap, so RGBA edges stay clean. Images stay in GPU memory in their file's 8/16-bit type, which takes a quarter of the space of float, and an LRU cache drops the least recently used.
- **Fused per-pixel kernels.** Layer-over (clip, lift, gain, opacity, blend), grade (saturation and grain) and quantisation each run in one pass.
- **Bounded effects.** Sprites, glow and particles are computed only inside their on-screen box. The glow box is aligned to the downscale grid, so the result is identical to a full-frame computation.
- **Deterministic grain.** Grain comes from a counter-based hash, not RNG state, so the CPU and GPU produce the same noise and any frame can be rendered on its own.
- **Text drawn once.** Each text layer is rasterised once with Pillow into four masks (backing, shadow, stroke, fill). The shadow blur and soft backing are part of that step, so each frame is one kernel pass over the text's box (about 0.2 ms for a two-line caption with all four masks). Moving text is shifted with sub-pixel accuracy.
- **Video and sequences decoded ahead.** Video clips are decoded by ffmpeg in a background process, a few frames ahead of the renderer, so decoding overlaps with compositing (`--video-decode nvdec` uses the GPU's decoder instead). Image sequences are read by a small thread pool the same way. Frames are exact: a clip's frame *i* is shown from *i / fps*, with accurate seeks when the renderer jumps.
- **Hidden layers skipped.** Layers fully covered by an opaque layer above them aren't composited.
- **Sound mixed once.** All audio tracks are mixed by one ffmpeg filter graph (trims, delays, volume curves, fades, sidechain ducking) into a temporary WAV, cut to the rendered shots, then encoded to AAC with the video. A single plain soundtrack is used as it is.
- **Encoding from GPU memory.** With the GPU backend, each finished frame is converted to NV12 (BT.709) by a CUDA kernel and handed to NVENC through [PyNvVideoCodec](https://pypi.org/project/PyNvVideoCodec/) while the next frame composites; only the compressed stream leaves the GPU, and ffmpeg just writes the container and audio. Without it (CPU backend, `--no-gpu-encode`, or PyNvVideoCodec missing), frames are copied to pinned host buffers and piped to ffmpeg from a writer thread. Either way the output is BT.709, limited range, and tagged as such.

The CPU backend is the reference implementation. The test suite checks the GPU kernels against it: warps against OpenCV and against an exact float64 Lanczos, plus noise, splats, blur, and whole frames, which must reach PSNR above 45 dB.

## Development

```bash
pip install -e ".[gpu,dev]"
python examples/make_demo_assets.py
pytest -q                 # GPU tests are skipped when CuPy or a GPU is missing
GCFRAMER_BLENDER=/path/to/blender pytest -q tests/test_blender_addon.py   # the add-on, run inside Blender
```

The Blender tests run when `GCFRAMER_BLENDER` is set or `blender` is on the PATH. CI runs them on Blender 4.2 (the oldest supported), 4.5 LTS and the newest release, and the main tests on Python 3.10, 3.12 and 3.15. The runners have no NVIDIA GPU, so the GPU tests only run on a machine that has one. Changes are listed in [CHANGELOG.md](https://github.com/VishalRamKN/gcframer/blob/main/CHANGELOG.md).

## Licence

MIT. See [LICENSE](https://github.com/VishalRamKN/gcframer/blob/main/LICENSE).
