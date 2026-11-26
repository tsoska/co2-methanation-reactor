# Numerical verification / postprocessing

Tools use **native FV cell means**, actual cylindrical volume weights, and the original Robin flux. Their field differences indicate sensitivity to tested discretizations, not exact PDE error.

- `field_profiles.py`: reconstructed axial/radial comparisons, with explicit reconstruction caveats.
- `cylinder_robin_benchmark.py`: independent analytical Bessel-series diffusion/cooling benchmark.
- `stretched_radial_benchmark.py`: radial stretching verification.
- `radial_restriction.py`: conservative radial volume restriction.
- `axial_restriction.py`: conservative axial restriction and wall-area weighted flux comparison.
- `wall_heat_loss.py`: reconstructed production FV Robin heat flux.

Run through `python run_project.py analyze` for offline comparisons; only `study` produces the expected convergence NPZ+JSON structure. Source schema remains compatible with previous saved convergence studies.
