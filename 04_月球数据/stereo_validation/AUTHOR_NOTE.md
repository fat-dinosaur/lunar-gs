# StereoLunar v2 EXR convention and precision

Draft for technical review. No message has been sent.

Could you clarify whether the released [StereoLunar v2](https://doi.org/10.5281/zenodo.21133765) EXRs store axial Z after LOS correction? The [ReadMe](https://zenodo.org/records/21133765/files/ReadMe.txt?download=1) describes range in meters and float32. The public [conversion script](https://github.com/clementinegrethen/StereoLunar/blob/ed6ea257475abb8a5235dff3a4d6167214b6f697/dataset-generation/process_dataset.py#L11-L56) multiplies depth by the absolute third LOS component. Its inputs and settings may differ from the release.

One reproducible example uses the original oblique/im_01418 and im_01419 NPZ and EXR files. The [byte manifest](ranges.json) lists a single oblique.zip interval containing both, with stop exclusive. Both EXR headers report channel Y, pixel type 1 (HALF). The decoder returns float32.

1. In each direction take the source grid u,v = 2,6,…,510. Use the published K and camera-to-world transforms T without scaling or cropping. Let q = inv(K) [u+s,v+s,1]ᵀ for s = 0 or 0.5 pixels.
2. For EXR value d, transform dq (axial) or dq/‖q‖ (range) by inv(T_target) T_source. Project with target K, subtract s and bilinearly sample target EXR. Compare to target Z or vector norm, respectively.
3. Require valid positive samples, both projections in front of the cameras and the target 2×2 footprint in bounds for all four cases. Retain possible occlusions.

| Source | Common pixels | Z, s=0 | Z, s=0.5 | Range, s=0 | Range, s=0.5 |
|---|---:|---:|---:|---:|---:|
| 01418 | 11,172 | 2.760 m | 1.594 m | 48.811 m | 49.971 m |
| 01419 | 16,241 | 2.334 m | 1.200 m | 47.596 m | 49.117 m |

These are median absolute depth discrepancies. In a fixed sample of 54 distinct stereo configurations from the three archives, axial Z gave smaller discrepancies in every configuration. The center offset was much less identifiable in nadir views. Could you confirm the intended pixel center relative to K, the EXR storage precision, and whether export settings differed across batches? This check concerns internal geometry only. It does not evaluate the models or establish terrain accuracy.

[Protocol](PLAN.md) · [Per-direction results](directions.csv) · [Geometry implementation](geometry.py)
