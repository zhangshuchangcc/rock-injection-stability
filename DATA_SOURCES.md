# Laboratory data for the injection-stability benchmarks

The following archives contain the experimental inputs and comparison models. Paths in the table are relative to `data/raw/`. Preserve the spelling and capitalization from the deposits, particularly the `data` and `Data` directories in B2.

| Benchmark | Deposit and attribution | Local layout |
| --- | --- | --- |
| B1, cyclic injection | Noël, Passelègue, Giorgetti and Violay, *Fault reactivation during fluid pressure oscillations: transition from stable to unstable slip*. [Zenodo record](https://doi.org/10.5281/zenodo.3515757) | Under `B1_Noel2019/`, place `Figure_2_repository.xlsx`, `Figure_3_repository.xlsx`, `Figure_4_repository.xlsx`, and `Figure_6_repository.xlsx`. The record also supplies `Figure_5_repository.xlsx` and `ReadMe_DataRepository_Noel-et-al.txt`. |
| B2, quartz–shale gouges | Marco Maria Scuderi, *Evolution of Hydromechanical Coupling from Quartz to Shale rich Faults and Implications for Slip stability*. [Zenodo record](https://doi.org/10.5281/zenodo.12625157) | Extract `Fig_3.zip`, `Fig_4.zip`, and `Fig_5.zip` into `B2_Giorgetti2025/extracted/`. Each ZIP already contains its figure directory. The benchmark reads `Fig_3/data/`, `Fig_4/Data/`, and `Fig_5/dilation_data/` there. |
| B3a, fault temperature | Lei Wang, *Experimental data of fluid injection-induced shear slip on fractured sandstone samples at varying temperatures*, version 1. [Mendeley Data record](https://doi.org/10.17632/5yrw39nsck.1) | Under `B3a_Wang2024_Temp/`, place `VelocitySteppingTests.xlsx`, `SampleSC1.xlsx` through `SampleSC3.xlsx`, and `SampleT1.xlsx` through `SampleT3.xlsx`. |
| B3b, fault roughness | Lei Wang, supplementary data for *Injection-induced seismicity controlled by fault roughness*, version 1. [Mendeley Data record](https://doi.org/10.17632/xcyvspjk3c.1) | Under `B3b_Wang2024_Rough/`, place `Smooth Fault.xlsx`, `Rough Fault #1.xlsx`, and `Rough Fault #2.xlsx`. |
| B4, sub-meter fault experiment | Ito, Aoki, Mukuhira and Yabe, *Preparatory Process in Advance of Runaway Fault Rupture through Fluid Injection observed in Laboratory Experiments using a Large Specimen of Sub-meter scale*. [Zenodo record](https://doi.org/10.5281/zenodo.8348064) | Place `ExperimentData.XLSX` in `B4a_Ito2024/`. Run the conversion below to obtain the B4 input arrays. |
| Rate-and-state reference | Rudnicki and Mercuri, *Effects of Oscillating Pore Pressure of Fluid Injection on Fault Slip Described by Rate and State Friction*. [Zenodo record](https://doi.org/10.5281/zenodo.18794560) | The reference archive contains `AC.m`, `SS.m`, `dydt_AC.m`, and `dydt_SS.m`. When consulting these original MATLAB scripts, use `Baseline_Mercuri2026/`. |

The six deposit records specify CC BY 4.0. Credit the deposit authors, cite the records, and describe any changes when redistributing measurements or derived arrays. Materials inside a deposit that carry a separate third-party notice retain their stated terms. [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)

## Reconstruct the B4 input arrays

After installing NumPy and openpyxl, run this from the repository root.

```sh
python scripts/prepare_b4.py
```

`--workbook PATH` and `--output PATH` override the defaults. The output is `results/experiments/b4_parsed_cache.npz`. The three worksheet names are `Experiment I`, `Experiment II`, and `Experiment III`. In the deposited workbook they contain 23,495, 56,220, and 100,000 observations, respectively. Row 8 holds the 42 sensor names. Samples start in row 17. Column A is time in seconds, B–AN are 39 strain channels in microstrain, and AO–AQ are injection, x-axis, and y-axis pressure in MPa. The conversion preserves the worksheet order, channel order, units, and recorded values. Prefixes `exp1_`, `exp2_`, and `exp3_` identify each experiment in the NumPy archive. The common sensor labels are stored under `ch_names`.
