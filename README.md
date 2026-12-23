# Soccer Map

**Deprecated (December 2026).** I have stopped working on this. The website still shows the last version.

Finds the players and the ball in match footage from a high camera on the side of the pitch, and shows where they are on a map of the pitch, in meters.

**See it on a clip: [soccermap.darioushclapp.com](https://soccermap.darioushclapp.com).** The grass is painted in the color of the team that would reach each spot first. You can also lay the offside line and each team's shape on the footage, follow a player, and see who has the ball.

<a href="https://soccermap.darioushclapp.com"><img src="docs/page.jpg" alt="The website. On the left, match footage with the grass painted in the color of the team that would reach it first. On the right, the same on a map of the pitch, with a dot for each player." width="100%"></a>

## How it works

<p>
<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/how-it-works-phone-dark.webp">
  <source media="(max-width: 600px)" srcset="docs/how-it-works-phone-light.webp">
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.webp">
  <img src="docs/how-it-works-light.webp" width="100%" alt="The same moment four times. 1: a box around each person. 2: the white paint on its own, on black. 3: the fitted pitch lines drawn over the picture. 4: the map from above, with the grass the camera saw laid flat on it and a dot for each player.">
</picture>
</p>

1. **Find people and the ball.** A ready-made neural network (D-FINE) boxes every person and every ball-like thing.
2. **Find the paint.** Thin white marks with grass on both sides are kept. My own small network then guesses which part of the pitch they belong to.
3. **Fit the camera.** The program looks for one camera position for the whole shot, plus a direction and a zoom for every frame, that put the pitch lines on the paint. When no line is in view, the movement of the background carries it along.
4. **Follow everyone.** The spot where someone's feet touch the grass becomes a place in meters. People are followed from frame to frame and sorted into teams by the color of their kit.
5. **Finish with the whole clip known** ([`replay.py`](replay.py)). Short false tracks are dropped, a player lost for a while is picked up again as the same person, gaps are filled, and positions are smoothed using the frames before and after. A player is hidden only while out of the camera's view. Where the ball was not found, the detector looks again at twice the size where the ball should be. Its path is then fitted over the whole shot as pieces that either roll on the grass or fly under gravity, so the height of a ball in the air is estimated, and gaps of up to 1.5 seconds are bridged.

## Run it

You need Python 3.13, on a Mac or Linux. No graphics card needed.

```bash
git clone https://github.com/dsclapp6/soccer-live-minimap.git && cd soccer-live-minimap && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python minimap.py demo/corner.mp4
```

This writes `out/corner.mp4`, and `out/corner.csv` with every position in meters and its estimated error. Expect several minutes for the 15-second clip.

| To do this | Run |
|---|---|
| Use your own clip | `.venv/bin/python minimap.py your-clip.mp4` |
| Say how large the pitch is | add `--pitch 100x64` (length x width in meters) |
| Make the website's demo again | `pip install -r requirements-demo.txt`, then `.venv/bin/python make_demo.py` (downloads the clips from Wikimedia Commons) |
| Check the math on a simulated pitch | `.venv/bin/python selfcheck.py` |
| Score it on labeled matches | `.venv/bin/python evaluate.py path/to/SNGS-116` |
| Score the ball as the website shows it | add `--ball` |
| Score the camera fit alone, or clips cut short | add `--boxes`, or `--pieces` |
| Train the pitch network again | `pip install -r requirements-train.txt`, then `python train_pitchnet.py` |

`minimap.py` works frame by frame and leaves out the whole-clip finishing; `make_demo.py` adds it.

## The website

The page in [`web/`](web/) plays results worked out beforehand by `make_demo.py`: the same program, run on a clip from Wikimedia Commons. It runs no model in the browser. I tried eight match clips from Commons with a license that allows this. This one, open play from a high side camera, is wide, sharp and mapped from start to end. A corner filmed from the stands was on the page too, and I took it off: from that low angle the far touchline's spectators passed for players, the rings sat below the feet, and the ball was missing for the kick itself. The rest are close-ups, swing too fast or are filmed over the heads of a moving crowd. Each team is drawn in its own shirt color, read from the footage, and people who stay more than a meter off the pitch are left out. I checked 24 evenly spaced frames by eye and found two faults: a player named on the ball while it ran two steps ahead of him, and a label cut off at the edge of the picture, since fixed. Nothing on the page was corrected by hand. In tests in Chrome, WebKit (Safari's engine) and Firefox, at 1280 and 390 pixels wide, the clip played to the end with every screen refresh drawn, at 60 frames per second (120 in Firefox).

**Painting on the grass.** `ground.py` works out where the pitch lies in every frame, from the players' feet in the picture and on the map. The feet end up 0.8 pixels from that mapping (95% within 2.8) in a picture 960 pixels wide. The page then paints with WebGL, only where the footage is grass-colored, so players stay on top. "Reach first" means running at 7 m/s from where the player will be in 0.7 seconds at the current speed. It is a common simple model, and it doesn't know about fatigue, body direction or skill.

## Accuracy and limits

| Test | Compared with | Result |
|---|---|---|
| Players, 13 unseen broadcast clips | Positions labeled by SoccerNet | Nine mapped, 0.22 to 0.48 m typical error per clip; four got no map |
| Ball, the same 13 clips | The ball labeled by SoccerNet | Within 2 m in 28% of labeled frames; 40% on the nine clips with a map, 14 to 81% per clip |
| Simulated pitch, lines in view | The exact answer | 0.02 m typical error, camera only |
| Simulated pitch, no line in view | The exact answer | 0.02 m typical error, camera only |
| Simulated pitch, feet misplaced by 2 pixels | The exact answer | 0.22 m typical, 0.91 m for the worst 5% |
| Six broadcast clips used in development, player boxes given | Positions labeled by SoccerNet | 0.22 to 0.59 m typical error per clip |

The program scored the 13 unseen clips once, on the first 15 seconds of each, after it was finished. It found the players itself. On the nine it mapped, it found 82 to 98% of the people, and the worst 5% of positions were 0.5 to 2.3 m off, depending on the clip. The six development clips are an easier test: the program was adjusted on them, and their player boxes came from the labels. The labels have errors of their own too.

The ball counts as right in a frame when the spot where the line of sight to it meets the grass is within 2 m of the labeled one, which is how the labels give it. A frame where the program shows no ball counts as wrong, and so does every frame of a clip with no map.

- **The ball is still the weakest part.** On the unseen clips the ball is shown in 37% of labeled frames and is within 2 m in 28%. The detector misses it in about half of all frames, and between sightings the path is a guess. A flight through the air is allowed for, but on the website clip the program judged every stretch to be on the ground, so the height shown is always zero there.
- **Artificial turf confuses it.** Its bright streaks look like painted lines. The four clips without a map are all from one stadium with such turf. The [build log](BUILD_LOG.md) has the fix that failed.
- **Crowded spots confuse it.** When people overlap, someone can get the wrong color for a while, and the whole-clip finishing then keeps one team for the whole track, decided by vote. Two similar kits, or a pitch half in deep shadow, make it worse.
- **Close-ups get no map.** Neither do cameras that move along the touchline.
- **It assumes a 105 by 68 m pitch.** Many grounds are a meter or two off that. A pitch of 100 by 64 m shifts positions by up to about 2 m.

## The story

The [build log](BUILD_LOG.md) tells how it came together, including a network that kept getting better in training and worse on television.

## Credits

**Built here:** the camera fit, the paint finder, the pitch network and its training pictures, the tracking, the team split, the whole-clip finishing and the ball's path, the website, and the tests.

**Built on:**

- [D-FINE](https://github.com/Peterande/D-FINE) small (Apache 2.0) finds people and the ball. `models/detector.onnx` is its published model, [converted](https://huggingface.co/ustc-community/dfine-small-obj2coco) to ONNX with the outputs cut down to those two.
- [ONNX Runtime](https://onnxruntime.ai) (MIT), [OpenCV](https://opencv.org) (Apache 2.0), [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD), [Pillow](https://python-pillow.github.io) (MIT-CMU), [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) (BSD) for cutting the website's clips. Training also uses [PyTorch](https://pytorch.org) (BSD).
- [SoccerNet Game State Reconstruction](https://github.com/SoccerNet/sn-gamestate) labels, for testing only. Nothing was trained on them and none are included.
- The website's font is [Mona Sans](https://github.com/github/mona-sans) (SIL Open Font License).

**Footage:**

- `demo/corner.mp4` is [a clip of Samsunspor against Trabzonspor](https://commons.wikimedia.org/wiki/File:Samsunspor-Trabzonspor_ma%C3%A7%C4%B1_(4.1.25)_ikinci_gol.webm) by Wikimedia Commons user 𐰇𐱅𐰚𐰤, resized, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Everything in `demo/`, the `docs/how-it-works` pictures, `web/steps/` and `web/clips/corner.*` are made from it and carry the same license.
- `web/clips/attack.*` is made from [Tizenegyes.ogv](https://commons.wikimedia.org/wiki/File:Tizenegyes.ogv) by Elekes Andor, cut to its first 17 seconds and resized, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- This project has no connection to the teams or clubs.

The pictures are drawn by [`docs/figures.py`](docs/figures.py) from the program's own output.

The code is under the [MIT license](LICENSE).
