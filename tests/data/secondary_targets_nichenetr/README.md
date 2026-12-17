# Secondary targets vs nichenetr

Reference values for `test_secondary_targets_same_as_nichenetr` in `tests/model_construction_options_test.py`. The test
runs `construct_ligand_target_matrix(secondary_targets=True)` and checks that it gives the same ligand-target matrix as
nichenetr's `construct_ligand_target_matrix(secondary_targets = TRUE)` on the same network.

> **Note:** `generate_reference.R` is not run by the test suite. The test reads the CSV files in this folder, so R and
> nichenetr are not needed to run it. The script documents where the values come from and is only run by hand
> (`Rscript generate_reference.R`, from this directory), to regenerate them after changing the network or the settings.

| File                                           | Content                                                                       |
| ---------------------------------------------- | ----------------------------------------------------------------------------- |
| `generate_reference.R`                         | computes the matrices with nichenetr and writes the CSV files                 |
| `secondary_<algorithm>_cutoff<ltf_cutoff>.csv` | the ligand-target matrix (genes as rows, the ligands `L` and `L2` as columns) |

The network is small and written in the script and the test: the ligand-signaling and gene regulatory networks of the
`remove_direct_links` tests in `model_construction_options_test.py`, with an extra regulatory link `G1 -> G4`, so a
primary target (`G1`) regulates another gene and there are secondary targets. The matrices are computed for the
algorithms `PPR` and `direct`, each with `ltf_cutoff = 0` and `0.5`, with `damping_factor = 0.5` and
`remove_direct_links = "no"`.

Generated with nichenetr 2.2.1.1 (R 4.5.1).
