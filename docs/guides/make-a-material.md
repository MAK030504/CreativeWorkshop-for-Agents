# Make a brick, tile, wood or plaster material

`material.generate.procedural` makes a material for a wall or floor in a game or 3D scene, without a photo. It repeats in every direction without a visible join.

```sh
bin/cw run image.analyze.palette old-wall.jpg -o wall.palette
bin/cw run material.generate.procedural wall.palette --rows 12 -o brick/
bin/cw run material.generate.procedural wall.palette --pattern wood --wear 0 -o floor/
```

On Windows, use `bin\cw.cmd` instead of `bin/cw`.

The colours can also be your own, in a text file whose name ends in `.palette`:

```json
{"colors": ["#a4503a", "#8f3f2e", "#b8694c", "#c9c0b2"]}
```

The last colour fills the joints. The others are shared out over the bricks, tiles or boards. Plaster blends all of them.

| File | Where it goes | Colour space |
| --- | --- | --- |
| `color.png` | Base colour | sRGB |
| `normal.png` | Normal map | Non-colour, linear |
| `height.png` | Displacement or bump | Non-colour, linear |
| `roughness.png` | Roughness | Non-colour, linear |

- Another wall of the same kind? Change `seed`.
- Do the bumps look like dents? Set `green` to `down`, which Unreal Engine wants.
- For real displacement, `depth` in the result says how deep the relief is from black to white. On a wall 2 metres wide, 0.015 is 3 centimetres.
- None of these is metal, so set metallic to 0.

To give a photo of a real surface depth instead, see [texture maps](texture-maps.md).
