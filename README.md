# Soccer Live Minimap

Turns a soccer broadcast clip into a live top-down map of every player, the referee and the ball.

[![A corner kick filmed from the stands. Pitch lines are drawn over the real ones, and beside it a map shows red and blue dots moving as the players do.](demo/demo.webp)](demo/demo.mp4)

Left: the clip, with the pitch lines the program worked out drawn over the painted ones. If those two agree, the map can be trusted. Right: the map. The bright area is what the camera sees, so players outside it are missing. Click the picture for the full video.

This is real output on a clip filmed from the stands. The biggest limit: it needs a wide view with some pitch lines in it, from a camera that stays in one place.

## How it works

![Four pictures of the same moment: boxes around people, the white paint on its own, the fitted pitch lines over the video, and the map](docs/steps.jpg)

1. **Find people.** A ready-made neural network boxes every person and the ball.
2. **Find the paint.** Thin white marks with grass on both sides are kept. My own small network then guesses which part of the pitch they belong to.
3. **Fit the camera.** The program looks for one camera position for the whole shot, plus a direction and a zoom for every frame, that put the pitch lines on the paint. When no line is in view, the movement of the background carries it along.
4. **Draw the map.** The spot where someone's feet touch the grass becomes a place in meters. People are followed from frame to frame and sorted into teams by the color of their kit.

## Try it

You need Python 3.13, on a Mac or Linux. No graphics card needed.

```bash
git clone https://github.com/dsclapp6/soccer-live-minimap.git && cd soccer-live-minimap && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python minimap.py demo/corner.mp4
```

This writes `out/corner.mp4`, and `out/corner.csv` with every position in meters and its estimated error. Expect several minutes for the 15-second clip.

| To do this | Run |
|---|---|
| Use your own clip | `.venv/bin/python minimap.py your-clip.mp4` |
| Say how large the pitch is | add `--pitch 100x64` (length x width in meters) |
| Check the math on a simulated pitch | `.venv/bin/python selfcheck.py` |
| Check that the two teams' dots look different to everyone | `node colors_check.mjs` |
| Score it on labeled matches | `.venv/bin/python evaluate.py path/to/SNGS-116` |
| Score the camera fit alone, or clips cut short | add `--boxes`, or `--pieces` |
| Train the pitch network again | `pip install -r requirements-train.txt`, then `python train_pitchnet.py` |

A hollow dot means the position is uncertain by more than 1 m. Above 3 m it isn't drawn at all. When the view fits more than one camera position, or none, there is no map at all and the video says why. A hollow ball is probably in the air, so its spot on the map is off.

## Accuracy and limits

| Test | Compared with | Result |
|---|---|---|
| Simulated pitch, lines in view | The exact answer | 0.02 m typical error, camera only |
| Simulated pitch, no line in view | The exact answer | 0.02 m typical error, camera only |
| Simulated pitch, feet misplaced by 2 pixels | The exact answer | 0.22 m typical, 0.91 m for the worst 5% |
| Six real broadcast clips | Positions labeled by SoccerNet | 0.22 to 0.59 m typical error per clip |
| The whole program on 13 unseen broadcast clips | Positions labeled by SoccerNet | Nine mapped, 0.22 to 0.48 m typical error per clip; four got no map |

The six clips were also used to develop the program, and their player boxes came from the labels. The 13 unseen clips, the first 15 seconds of each, were scored once, with the finished program finding the players itself. On the nine it mapped, it found 82 to 98% of the people, and the worst 5% of positions were at least 0.5 to 2.3 m off, depending on the clip. The labels have errors of their own too.

- **It can refuse a whole match.** The four clips without a map are all from one stadium, with ordinary wide views and clear lines. A fifth clip from there worked. The cause is not found yet.
- **The ball is the weakest part.** It is drawn only when the evidence is good: in 19% of the frames of the video above. On the labeled clips, the detector alone finds it in a little over half of the frames.
- **The error it states is on the safe side.** On the nine unseen clips it mapped, 92% or more of the positions fall inside the range it claims.
- **Crowded spots confuse it.** When people overlap, someone can get the wrong color for a while. So can a goalkeeper, who sometimes shows up as a referee. Two similar kits, or a pitch half in deep shadow, make it worse.
- **Close-ups get no map.** Neither do cameras that move along the touchline.
- **It assumes a 105 by 68 m pitch.** Many grounds are a meter or two off that. A pitch of 100 by 64 m shifts positions by up to about 2 m, so unless you give the size with `--pitch`, the stated error includes 0.6 m for it.

## The story

The [build log](BUILD_LOG.md) tells how it came together, including a network that kept getting better in training and worse on television.

## Credits

**Built here:** the camera fit, the paint finder, the pitch network and its training pictures, the tracking, the team split, the drawing, and the tests.

**Built on:**
- [D-FINE](https://github.com/Peterande/D-FINE) small (Apache 2.0) finds people and the ball. `models/detector.onnx` is its published model, [converted](https://huggingface.co/ustc-community/dfine-small-obj2coco) to ONNX with the outputs cut down to those two.
- [ONNX Runtime](https://onnxruntime.ai) (MIT), [OpenCV](https://opencv.org) (Apache 2.0), [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD), [Pillow](https://python-pillow.github.io) (MIT-CMU). Training also uses [PyTorch](https://pytorch.org) (BSD).
- [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate) labels, for testing only. Nothing was trained on them and none are included.

**Footage:** `demo/corner.mp4` is [a clip of Samsunspor against Trabzonspor](https://commons.wikimedia.org/wiki/File:Samsunspor-Trabzonspor_ma%C3%A7%C4%B1_(4.1.25)_ikinci_gol.webm) by Wikimedia Commons user 𐰇𐱅𐰚𐰤, resized, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Everything in `demo/` and `docs/steps.jpg` is made from it and carries the same license. This project has no connection to the clubs.

The code is under the [MIT license](LICENSE).
