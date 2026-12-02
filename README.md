# Does beneficial noise need to be learned?

Code, per-run results and manuscript sources for *"Does beneficial noise need to be learned? An equal-energy study of input
noise in audio-visual fusion"*, prepared for *Signal Processing*, special issue "Beneficial Noise Processing in Multimodal
Signal Processing".

Author: Ömer Faruk Sarıtaş, Department of Computer Engineering, Kayseri University (omer@kayseri.edu.tr, ORCID 0000-0003-2383-3059).

## What is here

| Path | Content |
|---|---|
| `kod/sipn/` | code; see `kod/sipn/README.md` |
| `result/` | one JSON per run (test metrics, training log, arguments, code hash), statistics and the number audit |
| `tex/` | manuscript and supplement: templates, rendered sources, bibliography, tables, figures, PDFs |
| `docs/` | plans and reports (in Turkish): `vpn_preregistration.md`, `PROTOCOL_LOCK.md` (pre-specified protocol of the exact-energy re-test with dated amendments), `vpn_resmi_onkayit.md`, audits and result notes |

## Numbers in the manuscript

Tables and figures are generated from `result/`. In the text, every **result** value is a placeholder in
`tex/main_template.tex` that `kod/sipn/build_paper.py` computes from the JSON files. Protocol constants (learning rates,
epochs, sample counts) and two values quoted from another paper are written directly in the template;
the script compares the main run settings with the `args` stored in the results (`result/sayi_denetimi.md`).
Edit the templates, not `main.tex` or `supplement.tex`.

## Rebuild the paper from the stored results

```bash
pip install -r requirements.txt
python -I kod/sipn/make_tables.py
python -I kod/sipn/make_figs.py
python -I kod/sipn/indrop_stats.py
python -I kod/sipn/new_meta.py
python -I kod/sipn/vpn_stats.py
python -I kod/sipn/build_paper.py
cd tex && pdflatex main && bibtex main && pdflatex main && pdflatex main && pdflatex supplement && pdflatex supplement
```

## Data (not included)

* AV-MNIST: the MultiBench copy (`avmnist.tar.gz`, linked from the MultiBench repository; no licence is stated there).
* CREMA-D: raw clips and the split lists distributed with OGM-GE; run `prep_cremad.py`.
* AVE: Hugging Face copy `UnFaZeD07/AVE-Dataset` (MIT licence according to its card); run `prep_ave.py`.
* VGGSound-30: Hugging Face copy `Loie/VGGSound` (CC BY 4.0 according to its card), streamed through `prep_vgg.py`
  (30 classes with the most clips; archive 08 of that copy is corrupt and is skipped).

The scripts expect `dataset/`, `result/` and `kod/sipn/` relative to the repository root.

## Run the experiments

```bash
bash kod/sipn/run_final.sh avmnist dataset/avmnist_indirme/avmnist 3      # main methods x 5 seeds
bash kod/sipn/run_controls.sh avmnist dataset/avmnist_indirme/avmnist 3   # fixed-rule controls and band test
bash kod/sipn/run_indrop.sh avmnist dataset/avmnist_indirme/avmnist 3     # modality removal in training
bash kod/sipn/run_vpn.sh                                                  # VPN experiment (three datasets)
```

Further scripts: `run_ave.sh`, `run_new.sh` and `run_new_all.sh` (random-spectrum noise), `run_vgg.sh`, `run_ogm.sh`,
`run_indrop_rsn.sh`. `GPU_FRAC=0.3` limits the memory of each process when several runs share one GPU.
Experiments ran on one NVIDIA L40S, Python 3.11, PyTorch 2.5.1.

## Notes

* OGM-GE and TEMPO are re-implementations (OGM-GE follows the authors' `main.py`); they are not the original code.
* The VPN experiment is an adaptation, not a reproduction, of Zhang et al. (arXiv:2306.07651).
* The code hash stored in the results is not identical across runs, because options were added while experiments were running.
* `result/ogmge_v1_tanh_ratio_minus1/` holds superseded OGM-GE runs; only `result/final_*` is reported.
* Result files contain the local output paths of the machine they were produced on.
* The code and the result files are released under the MIT licence (`LICENSE`). The datasets are not included and keep their own licences; the manuscript text and figures are not covered by this licence.

## Status of the 2-3 December 2026 additions

* Exact-energy re-test (seven methods, three datasets, ten seeds, 210 runs): complete; `result/confirm_v2_sonuc.md`, independent check in `result/audit/verify_confirm.md`.
* VPN in the authors' own training setting (160 runs): complete; `result/vpn_resmi_sonuc.md`.
* ASCN, Cross-Modal SAEEN, band/DC control runs (seeds 200-204) and VGBN: may be incomplete at the time of submission; see `docs/EXPERIMENT_STATUS.md`.
* Not run: VGGSound-30 confirmatory runs, AVROBUSTBENCH, waveform corruptions, alpha grid.

