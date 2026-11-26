"""Run: uv run python -m unittest discover -s tests -p test_transient_scaffold.py"""
import unittest

from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient.solver import build_time_grid


class TestTransientScaffold(unittest.TestCase):
    def test_steady_default_is_unmodified(self):
        self.assertEqual(FullChemistry2DConfig().solver_type, "method_of_lines")

    def test_transient_flat_settings(self):
        config = FullChemistry2DConfig.from_flat(
            solver_type="transient_mol", algorithm_mode="normal",
            Nz=12, Nr=6, t_end_s=5.0, n_time_outputs=6,
        )
        self.assertEqual(config.solver_type, "transient_mol")
        self.assertEqual(config.t_end_s, 5.0)
        times = build_time_grid(config.transient_mol)
        self.assertEqual(times.shape, (6,))
        self.assertEqual(times[-1], 5.0)

    def test_dispatch_produces_physical_time_solution(self):
        # Build the actual 4x3 zero-reaction model once; mutating only
        # model.inputs.grid after construction leaves cached operators stale.
        config = FullChemistry2DConfig.from_flat(
            solver_type="transient_mol", algorithm_mode="normal",
            Nz=4, Nr=3, t_end_s=0.005, n_time_outputs=3,
            reaction_enabled=False,
        )
        model = FullChemistry2DReactorModel.from_reactor_params(
            MethanationReactorParams(), 2.0, 0.025, config_2d=config
        )
        from dataclasses import replace
        model.inputs = replace(model.inputs, heat_transfer=replace(
            model.inputs.heat_transfer, wall_temperature_K=model.inputs.inlet.temperature_K
        ))
        result = model.solve()
        self.assertEqual(result.temperature_K.shape,(3,4,3))
        self.assertEqual(result.numerical_method,"transient_mol_frozen_flow")

    def test_time_validation(self):
        config = FullChemistry2DConfig.from_flat(t_end_s=-1.0)
        with self.assertRaises(ValueError):
            build_time_grid(config.transient_mol)


if __name__ == "__main__":
    unittest.main()
