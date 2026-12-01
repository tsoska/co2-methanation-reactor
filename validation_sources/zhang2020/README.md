# Zhang2020 validation source (organized data pack)

This folder stores Zhang et al. (2020) benchmark data in a data-first structure for validation and reproducible comparisons.

## Folder layout

| Path | Content |
|---|---|
| `reference_data/inputs/` | Operating inputs and inlet-only gas properties used for setup. |
| `reference_data/geometry/` | Reactor geometry and material properties used as benchmark references. |
| `reference_data/outputs/` | Reported inlet/outlet gas properties from the paper table. |
| `reference_data/digitized_graphs/` | Digitized point values from paper figures plus axis/curve metadata. |
| `reference_data/conditions/` | Full extracted condition table (`zhang2020_conditions.yaml`). |
| `reference_data/kinetics/` | Kinetic model definitions and executable reference implementation. |

## Key data files

- `reference_data/inputs/zhang2020_operating_inputs.yaml`: pressure, temperature, feed ratio, GHSV, and model-domain notes.
- `reference_data/inputs/zhang2020_inlet_gas_properties.csv`: inlet row only (directly from the inlet/outlet table).
- `reference_data/geometry/zhang2020_reactor_geometry_and_materials.yaml`: tube, bed, catalyst, and coolant geometry/material properties.
- `reference_data/outputs/zhang2020_inlet_outlet_gas_properties.csv`: normalized inlet/outlet properties table.
- `reference_data/digitized_graphs/zhang2020_fig6_central_axis_temperature_values.csv`: clean value table (`subplot_model`, `curve`, `z_m`, `temperature_K`).
- `reference_data/digitized_graphs/axis_metadata.json`: figure-level axis definitions, units, and curve semantics.

## Notes on scope

- This pack keeps only benchmark data and metadata needed for model validation.
- Pixel/crop parsing details are not required for normal validation workflows and are not used in the clean value tables.
- Additional figures can be appended in the same format under `reference_data/digitized_graphs/`.

## Canonical usage

- Use files listed in `source_manifest.json` under `reference_data.inputs`, `reference_data.geometry`, `reference_data.outputs`, and `reference_data.digitized_graphs`.
