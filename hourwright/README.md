# The Hourwright

An original villain figure: a bronze clockwork sorcerer with a glowing crystal
crown and a deep violet coat. His face is a clock dial, his moustache is the
clock's hands stopped at 8:20, and a winding key turns in his back.

![The Hourwright](preview.png)

## Files

| File | What it is |
| --- | --- |
| `out/hourwright.stl` | The whole figure as one watertight solid, for single-colour printing |
| `out/hourwright.3mf` | The same figure as five aligned bodies: crystal, brass, ink, bronze, violet |
| `build.py` | The parametric source for everything here |
| `viewer/` | The interactive web viewer and its model file |

## Printing

- Size: 88 x 88 x 160.6 mm. Solid volume is about 176 cm3 before infill.
- Print upright on the plinth, **with supports**. The arms, staff head, crystal
  ring, collar and winding key all overhang.
- The thinnest details, the fingertips and ring pins, are about 2 mm across.
  Scaling below roughly 120 mm tall will make them fragile.
- The 3MF names its bodies by colour but carries no filament settings, so assign
  a filament to each body in the slicer. Translucent violet suits the crystals.
- The moving parts only move in the viewer. The print is one fixed piece.

The meshes are checked as watertight and connected. They have not been sliced or
test printed yet.

## Rebuilding

```bash
pip install -r requirements.txt
python build.py --height 200 --viewer viewer/model.json
```

This also writes one STL per colour to `out/`.
