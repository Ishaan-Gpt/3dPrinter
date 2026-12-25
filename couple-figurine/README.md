# Saath couple figurine

An original wedding couple, hand in hand under a marigold arch. *Saath* means
"together". He wears a sherwani, stole and turban; she wears a lehenga, veil
and temple jewellery, and carries a lotus. The faces are invented, not portraits.

![Saath](preview.png)

## Files

| File | What it is |
| --- | --- |
| `out/saath.stl` | The whole figurine as one watertight solid, for painting |
| `out/saath.3mf` | The same figurine as 14 aligned, coloured parts |
| `build.py`, `sculpt.py` | The parametric source |
| `viewer/` | The interactive web viewer and its model file |

## Making it yours

```bash
pip install -r requirements.txt
python build.py --names "Asha & Rohan"
python build.py --headwear cap --no-beard
```

`--headwear` takes `turban`, `cap` or `hair`. Colours are the `COLOURS` table at
the top of `build.py`.

## Printing

- Size: 120 x 122 x 168 mm. He stands about 122 mm tall to the top of the turban.
- **Needs supports** under the arms, hems, veil, bell and arch.
- Best in resin, or from a full-colour print service using the 3MF. The smallest
  details (nose stud, eyelids, leaf tips) are 1 mm or less.
- On a filament printer: about **135 g of PLA and 23 hours**, estimated in
  PrusaSlicer 2.7.2 with a 0.4 mm nozzle, 0.12 mm layers, 12% infill and snug
  supports at 60 mm/s. Tree supports left gaps in the same test. Fine facial details will soften.

It has been sliced but not test printed yet.
