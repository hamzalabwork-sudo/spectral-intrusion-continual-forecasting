<p align="center">
  <img src="docs/project-icon.svg" alt="Where Do Continual Forecasters Forget?" width="120">
</p>

<p align="center">
  <a href="docs/RESEARCH.md"><img src="https://img.shields.io/badge/Research-Guide-2463C5.svg" alt="Research Guide"></a>
  <a href="spectracl/"><img src="https://img.shields.io/badge/Source-Code-0B806F.svg" alt="Source Code"></a>
  <a href="experiments/"><img src="https://img.shields.io/badge/Run-Experiments-7247B5.svg" alt="Run Experiments"></a>
  <a href="results/"><img src="https://img.shields.io/badge/Study-Results-AC521E.svg" alt="Study Results"></a>
</p>

# Where Do Continual Forecasters Forget?

> **Aminu Bashir Suleiman, Haowei Ran, Hamza Ibrahim, Ahmad Tijjani Garba, Meijun Sun and Zheng Wang** · Manuscript under review
>
> After a forecaster learns a new regime, which parts of its earlier forecasts deteriorate? This study traces the increase in error to individual frequencies.
>
> - 🌊 **Spectral overlap** measures the frequencies that two regimes share. Greater overlap was associated with less forgetting in the controlled experiments.
> - 📈 **Spectral intrusion** occurs when oscillations from the new regime appear in forecasts for an earlier one.
> - 🔁 **Intrusion-aware frequency rehearsal (IFR)** gives more weight to replay errors at frequencies threatened by the new regime.

## 📦 What's included

- [x] [Continual training and evaluation](run_continual.py) with [forecasting models and replay methods](spectracl/)
- [x] [Experiment configurations](configs/) and [reproduction scripts](scripts/)
- [x] [Saved JSON results](results/) and [analysis code for the tables and figures](experiments/)

[Full research guide](docs/RESEARCH.md)

## 🚀 Quick start

<details>
<summary>Clone the repository</summary>

```bash
git clone https://github.com/hamzalabwork-sudo/spectral-intrusion-continual-forecasting.git
cd spectral-intrusion-continual-forecasting
```

</details>

To run the comparison below, use Python 3.10 and an NVIDIA GPU with CUDA 12. Follow the [dataset instructions](data/README.md) to place the six CSV files in `data/`.

```bash
python -m pip install -r requirements.txt
python run_continual.py --config configs/crossdomain/crossdomain_A.yaml --data data \
  --methods ifr ifr_uniform --epochs 20 --seeds 0 --out_dir results/demo
```

This run compares IFR and standard replay on cross-domain order A with one seed. The JSON output includes errors on every regime after each training stage.

To rebuild the exhibits from existing runs, use `bash scripts/make_outputs.sh`. Analyses of regime characteristics also need the CSV files.

## 📊 Findings

| Experiment | Reported result |
|---|---|
| Overlap and forgetting on linear, MLP and Mamba forecasters | Spearman correlations from −0.95 to −0.77 |
| Predicting where forgetting occurs on real data | Intrusion succeeded in 9 of 15 settings, overlap in 0 of 15 |
| Controlled intervention | IFR reduced forgetting by 42% |
| Real benchmarks | IFR improved on standard replay in all eight comparisons |

The study averages five seeds within datasets and ten across domains. Each pair of methods shares its data order and initialisation. GPU kernels can introduce small differences between runs.

## 📝 Citation

```bibtex
@unpublished{suleiman2026intrusion,
  title  = {Where Do Continual Forecasters Forget? Spectral Intrusion, Not Overlap, Explains Forgetting in Time-Series Forecasting},
  author = {Suleiman, Aminu Bashir and Ran, Haowei and Ibrahim, Hamza and Garba, Ahmad Tijjani and Sun, Meijun and Wang, Zheng},
  note   = {Manuscript under review},
  year   = {2026}
}
```

## 📜 License

The code uses the [MIT License](LICENSE). Each dataset retains its original license.

## 📬 Contact

For questions about the study or its implementation, [open an issue](https://github.com/hamzalabwork-sudo/spectral-intrusion-continual-forecasting/issues).
