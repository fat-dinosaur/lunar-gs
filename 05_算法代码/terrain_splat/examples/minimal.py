"""From this directory, after installing the local wheel, run with Python 3."""
import numpy as np
from terrain_splat import common_gradient, update

# Teaching vectors, not experimental observations.
near=np.array([.005,-.04,.02,.0])
far=np.array([.01,-.01,-.05,-.02])
step=update(common_gradient(near,far))
np.testing.assert_allclose(step,[-.005,1./150,0.,0.])
print('Change in disparity, pixels:',step)
