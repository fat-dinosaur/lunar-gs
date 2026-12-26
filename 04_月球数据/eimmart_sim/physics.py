"""Legacy public physics names. Shared constants are identical in the two plans."""
from next_sim.physics import (Albedo, Surface, esu, gaussian_filter, map_coordinates,
                              np, radiance, scalar, world)
from .recipes import CFG, require as check

R = CFG["truth"]["R"]
