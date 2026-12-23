# Build log: Soccer Map

The story behind [Soccer Map](README.md): what I was after, how it ended up working, and what went wrong on the way.

## The idea

Soccer games on a console show a little map of the whole pitch, with a dot for every player. Television doesn't. I wanted to make that map from nothing but the broadcast picture.

Finding the players is the easy part. The hard part is knowing *where on the grass* each pixel is, while the camera keeps turning and zooming. Get that slightly wrong and every dot slides around the map.

## How it works

Most programs of this kind look for known spots on the pitch, such as box corners, and solve each frame alone. The map then jitters, and it breaks whenever too few spots are visible.

A main broadcast camera stands in one place. It only turns and zooms. So this program solves a whole shot at once: one camera position for the shot, plus a direction and a zoom for every frame. Three things pull on the answer:

1. **White paint.** The program predicts where every pitch line should appear and looks for paint near it. This does most of the work.
2. **A small neural network.** It looks at the white paint and guesses which part of the pitch each patch of the picture shows. It is only right to about a meter, so it is used to get started.
3. **Movement of the background.** How the still parts of the picture shift between two frames says how the camera turned. This carries the map through moments with no line in view.

![Four simulated frames: a drawn pitch seen by a simulated camera, including one zoomed in so far that no line is visible](docs/synthetic.jpg)

*Simulated frames from the self-check. The bottom left one shows no line at all, and the program still has to know where it is looking.*

## What went wrong

### A solver that looked finished and wasn't

The first solver stopped early. Its answer looked believable, but the lens distortion had never moved from its starting value. Solving the same equations exactly cut the typical miss from 3.6 to 1.3 pixels on a 60-frame test.

### Error bars that were far too confident

The program claimed to be right to 1 cm while its lines were visibly off the paint. Hundreds of paint points on one line share the same mistake, so they are not hundreds of separate measurements. Nearby points now count for much less, and any leftover miss is added to the stated error.

That was still not honest enough. On six labeled matches only 53% of the positions fell inside the range the program claimed, where about 90% should. The fit can't know about everything that is off in a real clip, starting with the pitch itself, which is never exactly 105 by 68 m. So I measured the gap on those six matches and widened the range to match: never less than 0.4 m, and one and a half times what the fit believes. Now 92% fall inside, and between 85% and 98% on each match.

### Green shirts on green grass

One team wore neon green. The shirt finder threw away "grass color", and the shirts went with it. Grass is now whatever color surrounds that particular player.

### The touchline that followed the advertising

Two clips were good in midfield and bad along the far edge. Stripes on advertising boards and dashed lines in the coaching area look like paint, and the fit had locked on to them. Now paint only counts with grass on both sides, and the touchlines join the fit last.

### A network I couldn't pass on

The first version used ready-made networks whose license would have forced its terms on this whole project. I swapped the player finder for one with a permissive license. I expected to lose some quality and gained a little instead: on 90 labeled frames it finds the ball in 56% of them, against 47% before, at the same rate of false alarms. For the pitch I trained my own, and it has never seen a real match: it learned only from pitches drawn by a program, about 1.5 million numbers in a 6 MB file.

### Better in training, worse on television

Halfway through training, the network kept improving on drawn pitches while one real clip went from 4 m off to 18 m off. Real grass is streakier than my drawn grass, and the network took the streaks for something. Removing the grass texture before the network sees it cut the average error over six clips from 6.4 m to 1.9 m, without any more training.

### A crowd full of white lines

One clip put the center circle in the stands. Green and white specks side by side in the crowd passed for paint with grass around it. The program now finds the outline of the pitch first and ignores everything outside it. The typical error on that clip fell from 11 m to 0.4 m.

### Sure of itself, and wrong

In the demo clip, the first three seconds had every pitch line in the wrong place, while the panel said it was right to 0.6 m. One blurred frame had broken the chain, and the fit before it never recovered. Now, frames whose lines match the paint much worse than the rest of the shot are fitted again, one step at a time, starting from the good ones. If that fails too, the map says it has lost the pitch and hides the positions.

### Several cameras that fit equally well

That fix covered the full demo clip. Cut to its first 100 frames, the same clip still got a map 16 m off, with a green "locked" and a claim of 0.6 m. The pitch network misreads that view by tens of meters, and in a short clip there are no better frames to correct it. The fit started from the wrong place and found a wrong camera that looked plausible.

The program now tries 64 places a camera could stand, follows up the twelve best, and scores each on how much of its drawn lines lie on paint and how much of the paint it explains. Cameras on the pitch or at grass level are ruled out. If two clearly different cameras fit about equally well, or no frame's lines fit in the end, there is no map, and the video says so.

### A self-check that missed a third of the faults

To test the self-check, one line of the program was broken at a time, 23 times over. It missed seven. Some faults were in the test's own ruler: a pitch drawn 2 m too narrow matched a simulated match drawn with the same wrong size. Two "no map" cases passed for the wrong reason. Two faults in following people never showed, because the simulated players were too far apart. Each has a check of its own now.

Writing one of them turned up a real fault. In the simulated match, a single false reading of the background motion, 90 pixels between two frames, dragged every frame before it off the lines. They were up to 3 m off, and the map still claimed 0.8 m. My first explanation, that the shared camera had moved, was wrong: the camera was fine. The fit had bent one half of the shot to agree with the false reading, and then counted those frames as held in place by it.

Up to eight frames per shot are first placed by the paint alone. The program now checks that each of them still matches the paint at least 60% as well at the end. Around those that don't, the positions are hidden.

### Good clips refused (still open)

The first version of that rule was too careful. It refused nine of 108 short pieces cut from the labeled matches, some of them eight seconds long, and even the simulated match. There were two causes.

Each camera was scored only on the frames it happened to fit. Two that shared no frame could not be compared, so the program called them different even when they were the same camera. Now all of them are scored on the same frames.

The places to follow up were also badly chosen. They were ranked by how much of the drawn lines lay on paint, and a camera zoomed in on one line does well at that. Most of the places were behind the goals, and saving the clip again was enough to lose the right one. They are now ranked by the full score.

Of the 108 pieces, half a second to 15 seconds long, 106 now get a map. The worst is 1.2 m off and the typical one about 0.4 m. The other two are the first one and two seconds of one match. The demo clip is harder. Cut into 73 pieces of half a second to seven seconds, 38 get no map, among them the first 100 frames. The other 35 get the right camera. Short clips of a view like that will often come back empty.

### A whole match refused (still open)

Thirteen labeled clips from three matches were kept aside for one scoring at the end. During development I had seen how often lines were fitted on some of them, but not how accurate the map was. Nothing was changed after the scoring.

| | Nine clips with a map |
|---|---|
| Typical error, per clip | 0.22 to 0.48 m |
| Error of the worst 5%, per clip | 0.5 to 2.3 m |
| Positions inside the stated range | 92 to 99.9% |
| People found | 82 to 98% |
| People given the right team | 82 to 100% |

The other four got no map, because "the lines here do not fit a soccer pitch". They are four of the five clips from one match, and they show ordinary wide views with clear lines. A person would have no trouble with them. All six development clips got one, so this stayed hidden until now. The cause is the next entry.

In one of the nine, the referee was never recognized as one, and people changed numbers 109 times in 15 seconds.

### Artificial turf looks like paint (still open)

The four refused clips were filmed in a stadium with artificial turf. Its brushed fibers show up as thin bright streaks, and the paint finder keeps thin bright things. In those clips 16 to 23% of the whole picture counted as paint. With the right camera, 80 to 90% of the drawn lines did lie on paint, but only 8 to 15% of the paint lay on a line. The program reads that as "not a soccer pitch". Often it did not even get that far, because the fit held on to a streak instead of a line. In one of the four it had found the right camera and still refused it.

Taking the turf's own texture out of the picture before the fit seemed to solve it. All four clips got a map, three of them 0.28 to 0.47 m off. Short pieces of clips from that match got a right map 90 times out of 140, up from 40.

Then I scored it on 14 new clips, chosen before any scoring. Eight are from that stadium.

| | Before | With the texture taken out |
|---|---|---|
| Clips with a map | 11 of 14 | 12 of 14 |
| One refused clip | no map | 1.1 m off, 71% inside the stated range |
| One clip that already worked | 0.24 m off, 99.9% inside | 0.59 m off, 81% inside |
| Another that already worked | 75% of the people found | 91% found |

These distances use the player boxes from the labels. With its own detections, the program as it stands was typically 0.28 to 0.62 m off on its 11 clips. The three it refused are all from that stadium.

In the first two of those clips mostly the center circle and the halfway line are in view. The camera came out 5 to 10 m too far back, and the map still claimed 0.8 m. Drawn over the picture, the arc of the penalty box misses the painted one. The cleaning also removes the faint far touchline, but putting the original paint back for the last steps changed nothing. A map that is wrong and sure of itself is worse than no map, so this is not in the program. The code is on the `turf-experiment` branch.

The same test showed two more things.

- **The program can already be wrong on this turf.** Four of the 140 short pieces, half a second to a second long, got a map 3 to 40 m off. All four had a weak match, so a stricter limit would have refused them.
- **Some labels are wrong.** In one refused clip and in two of the new ones, the drawn lines lie exactly on the painted ones for seconds at a time while the labels put the players 3 to 17 m away from where they stand. The errors in these tables include that.

What is left to solve is telling two cameras apart when only the center of the pitch is in view, or saying plainly that they can't be.

### A website that was hard to watch

The first website ran the whole method in the browser, on a few seconds of video at a time. It worked, and it was unpleasant to look at. Each frame was judged alone, so a player missed for one frame vanished and came back, a box around a fan by the touchline became a dot for a moment, and the ball was missing more often than not. A coach given the page and three questions (follow one defender, say who had the ball, say whether the back line held) could answer none of them.

So the page was rebuilt around results made beforehand, with the whole clip known. The new step, `replay.py`, does what a frame-by-frame program cannot. It drops tracks shorter than 0.8 seconds, joins a track that ends to one that starts nearby a little later, smooths each position with the frames on both sides, and fills gaps. A player is hidden only while the camera is not looking at where they should be, and fades out once. Each player keeps one team for the whole clip, decided by vote over every frame. On the corner clip this left 30 tracks, none of which blink.

The browser version and its models are gone. The page now plays a clip with its map, and every reading on it (who has the ball, a player's speed and distance, the back line) comes from those results.

### Following the ball

The detector finds the ball in a little over half of the labeled frames, and a third of its guesses are something else. I measured four ways to do better, on 88 labeled balls:

| Detector | Pieces per picture | Balls found, at one wrong guess per frame | Time per frame |
|---|---|---|---|
| D-FINE small (used before) | 2 | 56% | 117 ms |
| D-FINE small | 6 | 59% | 146 ms |
| D-FINE large | 6 | 59% | 309 ms |
| RF-DETR small | 6 | 61% | 1015 ms |

Larger ready-made models barely help. Training one on SoccerNet's ball labels might, but those labels are shared for research and testing, so nothing here is trained on them. I also tried a second look. With the whole clip known, the path says where the ball should be in a frame where it was not found, so the detector looked again at a 320-pixel square there, enlarged to twice the size. On the six development clips the share of frames with the ball within 2 m went from 55.8% to 56.6%, which is within the noise, so I took it out again. One development clip scores zero either way: the detector never sees its ball.

The path itself is fitted over the whole shot. It is made of pieces where the ball rolls along the grass and pieces where it flies under gravity, joined where a player touches it. A ball in the air then has an estimated height, which the page shows with a shadow, and short stretches where nobody sees it are bridged. On the website clips no stretch came out as a flight, so that part is untested on them. On the 13 unseen labeled clips the ball is within 2 m of the label in 28% of frames, or 40% on the nine with a map.

### Checking the page by eye

A tester went through the page frame by frame and found faults no number had shown. On the corner clip the light blue team was drawn in black, about ten people beyond the far touchline counted as players, and the rings sat well below the feet, so that clip came off the page. On open play the red shirts were called orange, the first second faded in from nothing, and the "on the ball" ring sat on grass a few steps from anyone.

Each fix went to the rule, not the label. Shirt color was an average over the whole shirt box, and white numbers, arms and grass at the edges pulled red toward orange. It is now the most common strong hue among the shirt pixels, and the team is drawn in that hue. On seven clips this named red, white, blue and yellow kits right. Green and white hoops came out white or grey, because their green is pale and, on one pitch, the same hue as the grass. People whose feet stay more than a meter beyond a line are left out, and someone who stays just outside a touchline is an assistant referee. A player is named on the ball only when the ball was seen in the last 0.4 seconds and they are at least a meter nearer it than anyone else. At 12 seconds, where the tester saw the ring on empty grass, the ball really is lying there after a foul, with a red player beside it.

### Teams in a very short clip (still open)

In the last second and a half of the demo clip only two red shirts are clearly in view. The program takes the dark clothes of the referee and others for the second team. Over the full clip the teams come out right. The self-check uses the full clip, so it does not cover this.

### Two dots for one player

The detector sometimes draws a second box around someone. Each box started its own dot, and the two kept trading places. The program also allowed for far too large a jump between frames, because it used the camera's full error, which hardly changes from one frame to the next. Dropping the second boxes and allowing only for the wobble of the feet cut the number of times a dot changed identity from 46 to 26 per clip on average.

### The same shirt in sun and in shade

One pitch lay half in shadow, and a red shirt in the shade looks nothing like a red shirt in the sun. Teams were split by raw color, so players changed sides when they crossed the edge of the shadow. The program now judges each shirt by the light on the grass at the player's feet.

Goalkeepers had a problem of their own. They wear a third color, so they were shown as referees. What gives a keeper away is standing at the end of the pitch their team defends, and the program was getting that end wrong, because someone seen for a moment counted as much as someone seen throughout. With both fixed, real referees are shown as referees 94% of the time, against 54% before.

### Things that look like a ball (still open)

The program followed a small round object beside the far touchline for most of the demo clip, and after that the painted penalty spot. Both are now ruled out, and weak guesses are ignored. The price is that the ball is often missing from the map.

## What I tried and dropped

- **A domed pitch.** Real pitches are slightly higher in the middle so that rain runs off. Adding 15 cm helped a little on two clips and made a third much worse.
- **Other pitch widths.** 67.3 m and 68.7 m were no better overall than the standard 68 m.

## What it taught me

A score on your own test pictures can improve while the real thing gets worse. The only way to notice was to keep a few real clips beside the drawn ones and measure both every time.

The numbers on the page run past eleven. I checked whether people were being counted twice: no team ever has more than eleven on screen at once. A player who walks out of the picture gets a new number on the way back in, and one red player probably changes number in a crowd at 0:10. The page now says both.

Following a player on the finished page showed a second gray dot where only one referee was in the picture. A second box low on Red 3 had missed the shirt, so the program took it for a referee and carried it along for almost four seconds. The two tracks were 2.5 m apart on the map, too far for the rule that joins doubles. `replay.py` now drops a "referee" who stays within 3 m of one player the whole time, and that track is gone from the clip.

## Painting on the grass

The map had the interesting part and the footage only had rings. To paint on the footage, the page has to know where the pitch lies in every frame. The players give that for free: each has a place in the picture and a place on the pitch, and at least 14 are in view at any time. The mapping they give is within a pixel of their feet. The first version painted on a transparent layer over the video, and it ran a frame ahead of the players when the camera moved, which left green ghosts beside them. The layer now draws the film frame and the paint together, so they can't come apart.

A test in Safari's engine caught the offside line jumping onto the goal line. When a player enters or leaves between two frames, their position is empty for a moment, and the page read it as 0 meters. Seven jumps in the clip came down to one, which is right: play moves into the other half and the other team's line is drawn.

The same visitor test showed that nobody could tell what the painted grass meant. The page now says it in one sentence under the buttons, for whichever view is on, and players are easier to click.
