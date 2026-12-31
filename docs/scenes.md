# Scenes

A scene is a short text file that takes the game from its menu to a set place, time and weather, takes pictures and
recordings, and can end the game. Nobody has to be at the controls. Scenes exist so that two test runs show the same thing.

```sh
linux/run.sh --scene scenes/downtown-noon.txt
# or directly
vesuvite run /path/to/game_scarlett_master.exe --scene scenes/downtown-noon.txt
```

Without `--scene` none of this is hooked or runs. The idea and much of the code come from PengVIn, an allied project (GPL-3.0).

## Your save

A scene never plays on your own save. The first scene run copies your newest save to `scene/pinned` in the title's data
folder, and every run plays on a throw-away copy of that. Your own files are only read. So:

- **Progress in a scene run is not saved**, also when the game stays open after the script.
- Scenes keep starting from the same save for months, whatever you play in between.
- `--scene-save fresh` replaces the pinned copy with your newest save.

## Headless

`--headless` runs a scene or flight without a window, so you can go on working:

```sh
linux/run.sh --headless --scene scenes/downtown-still.txt
```

- It works on a private copy of the shader cache, `~/.cache/vesuvite-headless/cache` (another place: `VSV_HEADLESS_CACHE`), made
  by the first run and brought up to date by each later one. Yours is only read. On btrfs or xfs the copy shares its data with
  the original and takes little room; on another file system the run is refused, since a full copy takes over 100 GB.
- It refuses to start while a game runs, and while another headless run does. Do not start the game during one: they would
  share the card.
- What a headless run compiles stays in its copy. The first run of a build whose shaders changed compiles them during the
  run: throw its times away and run it again.
- The title's temporary files, `faults.log` and `crashes.log` of the run lie beside the copy, in
  `~/.cache/vesuvite-headless/data/<title id>/`; your own ones stay as your last game left them.
- `pipeline_cache_dir` in your settings is not used, and the log says so: the run writes into its own copy alone.
- `DISPLAY` must be set, as in a normal desktop session. No window opens, but NVIDIA's driver finds its cache by it.

The terminal shows which copy is used, its date and its hash. A recording's header holds the same (`scene_save`), so two
recordings with the same `scene_save` and `scene_script` had the same start. Your layer settings are copied anew for each
run; changes made in the F10 menu during a scene are not kept.

## Steps

One step a line, run in order; `#` starts a comment.

| Step | What it does |
| --- | --- |
| `go NAME X Y Z [HEADING\|-]` | Teleports the player (metres, Z at the feet, heading in degrees) and waits until the place has loaded |
| `load` | Waits until the game has loaded what it needs here |
| `clock H:MM` | Sets the time of day; it runs on from there |
| `weather NAME` | Sets the weather, for example `am_sunny`, `am_rain`, `am_fog` (a wrong name lists them all) |
| `population on\|off` | `off`: no new pedestrians or traffic; those there stay |
| `empty [on\|off]` | As `population off`, and those there go, again every second until time stops |
| `player hide\|show` | Hides the player, whose idle movements differ from run to run |
| `face [front\|back]` | Turns the camera round to the player's front, nearly (170 degrees), at the usual distance, and holds it there through waits and pictures until `face back` or the next `go`. Give it a `wait 2` before a `shot` |
| `fire ground AHEAD [RIGHT]` | Lights a fire on the ground, so many metres ahead of the player and to their right (2 to 30 m away; a minus means behind or to the left). It burns for ten minutes |
| `fire car [WITHIN]` | Sets the nearest car within so many metres on fire (2 to 30, 15 if not given). Waits up to 30 s for one to come near; a car that does not catch fire in 5 s is named and the next one is tried |
| `room` | Says which room of an interior the player and the camera are in, has the game look again, and says it once more. In a room already: nothing is asked. Still in none: a `WARNING`; the run goes on |
| `room nearest [WITHIN]` | As `room`; if the player is still in none, takes them to the nearest place in a room (1 to 30 m, 20 if not given), looking back to where they stood |
| `dive [SECONDS]` | A swimming player goes under the surface: holds the title's own button (RB) until the title says they are under water, and so many seconds more (0 to 10, 1 if not given). Not under after 10 s ends the run. Whether they stay under then is not known: take the picture at once |
| `fire molotov AHEAD [RIGHT]` | A molotov's explosion there (2 to 30 m away). No fire after 5 s is a `WARNING`, said again at the end; the run goes on |
| `fire plant [WITHIN]` | Sets the nearest plant that stands as an object of its own on fire (2 to 30 m, 15 if not given). Only two models are known, and in its one run it found neither at three places where they had stood: use `fire molotov` for plants. None there, or it does not burn in 5 s: a `WARNING`, as above |
| `freeze [on\|off]` | Stops the game's time and the wind; frames are still drawn. After `empty` it first waits until nobody is near, 20 s at most |
| `wait SECONDS` | Waits; after a `go` or while frozen the camera is held behind the player, or where `face` put it |
| `shot NAME` | Writes the next frame shown to `NAME.png`, full size; our own panels are left out of it, the game's menus and prompts are not |
| `reset` | Asks the game for a frame reset, as a change of the resolution does: it makes its render targets and the alias pool anew. Waits until it is done, 60 s at most |
| `record start\|stop` | Starts or stops a `.veprof` recording, as F10 does |
| `exit` | Ends the game, as closing its window does |

After the last step without an `exit` the game stays open as the script left it.

A mistake in the file, a script function that is not where this build of the game has it, or another build stops the start
with a message, before the game runs. If something fails later (the player does not arrive, a picture is not written), the
game is ended with a message and exit code 1.

## What to know when comparing

- **Loading.** `go` and `load` wait until the ground is there and the game has unpacked at most 2 MB of textures and geometry
  in 5 seconds, or, where people and cars keep it loading, until the textures held on the card have stayed the same (1%) for
  10 seconds against the 10 before; 60 s at most. The terminal says which and how long it took. `WARNING: ... still streaming` means the limit was hit:
  what follows may show it. Set `weather` and `clock` before `go`: each change has the game load again.
- **Is the player where the scene says?** After each `go` the terminal and the log say where the game put the player and how far
  that is from the asked place, on the ground and in height. From 3 m on, either way, it is a `WARNING`, said once more at the
  end of the run: a room that is not open in this save has no floor, and the player stands in the yard above it. The run goes on.
  The line also names the interior there, whether it is loaded, and the room of the player and of the camera. "In the box of" an
  interior alone says little: the box reaches far round the building. The game draws a building's inside from the room the
  camera is in; a camera inside the walls but in no room sees a bare shell. The line says whether the place lies in a room by
  the game's own room volumes: if it does and the player is in none, `room` has the game look again; if it does not, the
  place is outside of every room to the game too.
- **The example scenes.** `scenes/downtown-reset.txt` resets the frame twice, with a picture before and after: for changes to
  the memory of render targets and the alias pool. `scenes/downtown-noon.txt` is a busy street as you would play it: place, light and time are the same
  in every run, people and cars are not. Compare averages. `scenes/downtown-still.txt` has nobody in it and time stopped: use
  it to compare the card's work or two pictures.
- **Is it empty, does it stand still?** At each `shot` and `record` of a held scene the terminal says how many people and cars
  the game lists near the player, and whether the game's clock or any of them moved since the freeze. A `WARNING` means the
  recording is of no use for a comparison. The `mark` is the same in two runs whose people and cars stand in the same places.
- **A still scene is not a whole frame.** With `freeze` or `empty` there is no streaming, no animation, no physics and no
  traffic or pedestrian work on the CPU. Such a recording says nothing about the CPU in real play.
- **What still differs in a still scene.** Everything that draws by its own clock and not the game's: the sub-pixel shift of
  the picture and what gathers over many frames (anti-aliasing, DLSS, ray-traced light), and possibly water, clouds, screens
  and signs. Where a car is parked can differ too. Two pictures are never the same byte for byte.
- **Fires.** `fire` waits until the title itself counts the fire, at most 5 s, and then turns the camera towards it, held
  as by `face` until `face` or the next `go`. A fire that is not lit (under water, no car near) ends the run. Take the
  picture after a `wait`, before a `freeze`: under a stopped clock nothing catches fire, so `fire` is refused there. The
  title decides how long a car burns and may blow it up; keep some metres away. After `empty` there may be no car left.
  Whether a fire on the ground sets a bush beside it on fire is the title's business: look at the picture.
  The fire on the ground is started by the title's own function behind START_SCRIPT_FIRE, not by that script function: it
  gives the fire to the handler of the current script, and faults in a script without one.
  What a fire does next depends on the ground: each of the title's 653 ground materials belongs to a fire group, dirt to one
  that does not burn. To see plants burn, light them, not the dirt beside them.
- A `shot` makes one slow frame. Take pictures outside a recording.

# The camera flight

`--flight` flies the game's camera along a fixed route and measures it, with nobody at the controls:

```sh
linux/run.sh --flight
# or directly
vesuvite run /path/to/game_scarlett_master.exe --flight
```

It starts like a scene, on the same pinned save. The built-in route has seven places of about 30 seconds each, at noon in
the sun: six streets at town speed and one fast road. It records a `.veprof`, writes a page of times beside it as `.txt`,
prints that page and ends the game. Allow about five minutes after loading, more if places load slowly.

`--flight=FILE` flies a route of your own; the format is explained at the top of `scenes/flights/streets.txt`.

At each place the camera cuts to the first view and waits: at least the route's 10 s, and until the game has asked for few
files for 3 s, at most 60 s. That is the **warm-up**. Then comes the way, always the same length: the **measured** part. After
the last place there are 5 s of **cool-down**. Every part is marked in the recording; only the measured ones are in the page.

Read the page again later with `vesuvite prof flight FILE.veprof` (`--json` for the numbers).

What the page shows for each place:

- average FPS, the 1% low (mean of the slowest 1% of frames) and the worst frame;
- CPU ms: from one frame shown to the last work sent for the next, the CPU's own waits included;
- card ms: with work of ours on the card. CPU and card overlap, so the two do not add up to the frame;
- new MB: textures and geometry loaded on the way, and loading: the seconds of the way with more than 1 MB of them. A `WARNING` names every place that began before it had loaded.
  Do not compare such a place with another run.

Two runs differ in people and cars, which the game places at random. The page draws no conclusions: compare two pages place
by place, with the same `save` and `route` in their heads.
