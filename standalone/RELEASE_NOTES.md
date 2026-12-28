## CurioMesh without Blender, now with lighter game models

The app makes lighter copies of models that already look right, builds game-ready assets with one button, and lets you stop, undo and go back at any time. It uses the same reducer as the CurioMesh 1.1 add-on.

![The CurioMesh app: an air compressor of 79,042 triangles on the left, its copy with 19,761 on the right](https://raw.githubusercontent.com/CurioCrafter/CurioMesh/standalone/docs/images/standalone_app.png)

### Which file do I download?

| Your computer | Download | Start |
|---|---|---|
| Windows 10 or 11 | `CurioMesh-1.1.0-windows-x64.zip` | `curiomesh-gui.exe` |
| Any Mac (Apple silicon or Intel) | `CurioMesh-1.1.0-macos-universal.zip` | right-click `curiomesh-gui`, Open |
| Linux (x64) | `CurioMesh-1.1.0-linux-x64.zip` | `./curiomesh-gui` |

Unpack the zip anywhere and start the app. Nothing to install. Each zip also holds `curiomesh`, the command line, and a short guide.

### What's new

- **Reduce for Games.** Lighter triangle copies with the model's own UVs, materials and textures. Ask for a number, a share or a viewing distance.
- **Make Game-Ready.** New quads, new UVs, baked normal and colour maps and lighter levels as .glb files, and a card that says whether they are ready.
- **Stop, Undo and History.** Stop keeps the best result so far. Ctrl+Z goes back through everything.
- **Quad size slider and LOD sets.** See smaller and bigger quads on the model at once, and save them as `_LOD0`, `_LOD1`, `_LOD2`.
- **AI agents can use the app.** Start it with `--agent` and an agent such as Claude Code can click its buttons, without taking your mouse. Off unless you start it that way.
- **Opens STL files.** Broken files are repaired or refused in plain words.
- **No bad faces where parts touch.** Of ten free test models, the two that had some now have none.
- **New UVs fill the page better**: a sailing ship went from 18% to 71%.

### Good to know

- The programs aren't code-signed, so Windows and macOS ask once before the first run. On Windows choose More info, then Run anyway.
- Tested on Windows. The Mac and Linux versions are built and tested automatically only.
- New UVs can take minutes on models with thousands of small pieces.
- Check a download against `SHA256SUMS.txt`.

Free and open source under GPL-3.0-or-later. Something wrong or missing? [Open an issue](https://github.com/CurioCrafter/CurioMesh/issues).
