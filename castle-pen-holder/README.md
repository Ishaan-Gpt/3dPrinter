# Cragspire pen holder

An original castle pen holder. A stepped ramp climbs seven stone arches to a
gatehouse, and the battlemented keep, with its rose window, is the pen cup.

![Cragspire](preview.png)

## Files

| File | What it is |
| --- | --- |
| `out/cragspire.stl` | The print file: one watertight solid |
| `build.py` | The parametric source |
| `viewer/` | The interactive web viewer and its model file |

## Printing

- Size: 110 x 115 x 150 mm. The cup is 66 mm across and 94 mm deep.
- Print upright, **no supports**.
- Sliced in PrusaSlicer 2.7.2 without warnings: about **141 g of PLA and 14 hours**
  with a 0.4 mm nozzle, 0.2 mm layers, 2 perimeters and 12% gyroid infill at
  60 mm/s. Faster printers will take less.
- The thinnest part of the cup wall, behind the windows, is 1.3 mm.
- The spire tips are 1.5 mm across under the finials, so handle them with care
  when removing the print.

It has been sliced but not test printed yet.

## Rebuilding

```bash
pip install -r requirements.txt
python build.py --viewer viewer/model.json
```

Cup size, wall and rim height are the constants at the top of `build.py`.
