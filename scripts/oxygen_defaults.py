"""The project's oxygen parameters in one place (constants only), from the owner decisions of 2026-11-17.

See docs/oxygen_modeling_notes.md (second decisions table). The defaults of the greens package itself mirror upstream
and are not changed; the viewer panel and greens_fft.whole_tree take these values instead.
"""

import dataclasses

import greens

from oxygen_field import CapillaryParams

# Human optic nerve parameters: the package defaults with the human hemoglobin curve (P50 26.7 mmHg, Hill exponent 2.7),
# tissue D*alpha 6e-10 cm3 O2/cm/s/mmHg, and the maximum consumption 3.75e-4 cm3 O2/cm3/s with the Michaelis constant
# kept at 10.5 mmHg. The actual uptake of myelinated nerve is 2.5e-4 cm3 O2/cm3/s; the maximum is 1.5 times that
# because the Michaelis constant stays 10.5 mmHg.
NERVE_PARAMS = dataclasses.replace(greens.SoluteParams(), p50=26.7, fn=2.7, diff=6e-10, tissparam=(3.75e-4, 10.5, 0.0))
# Inlet (boundary) blood PO2 in mmHg, as in the Sigal group's lamina cribrosa models.
INLET_PO2 = 75.0
# Range of the maximum consumption in cm3 O2/cm3/s for sensitivity runs: actual uptake 1.5e-4 to 5e-4 times 1.5.
CONSUMPTION_RANGE = (2.25e-4, 7.5e-4)

# Lumped capillary territories at the outflow tips of the solved tree (docs/capillary_territories_spec.md): capillary
# flow 0.211 nl/min and diameter 6 um (Arciero group, retina), length density 300 mm/mm3 (range 160 for human white
# matter, Kubikova 2018, to 500 for retina), territories sized by the measured perfusion of sheep optic nerve (14
# ml/100 ml/min) as non-overlapping grown regions; the capillary length 0.5 mm only matters with sizing "anatomy" (a
# placeholder without source).
CAPILLARY_PARAMS = CapillaryParams()

# Nerve regions of the whole-tree solve (docs/nerve_regions_spec.md, owner decisions of 2026-11-22): consumption of
# the core, the gap and the sheath as multiples of the nerve rate (the nerve rate is NERVE_PARAMS, 2.5e-4 actual).
CORE_SCALE, GAP_SCALE, SHEATH_SCALE = 1.0, 1.0, 0.1
