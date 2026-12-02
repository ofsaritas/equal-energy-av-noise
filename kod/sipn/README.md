# Code

| File | Content |
|---|---|
| `train.py` | training and evaluation (`--method`, `--dataset avmnist\|cremad\|ave\|vgg`, `--in_drop`) |
| `train_vpn.py` | adaptation of variational pi-noise (VPN) and its controls (`vpn`, `vpneq`, `rand2`, `vpnmatch`) |
| `data.py`, `models*.py` | data loading, fusion networks, noise modules (`models_rsn.py`: random-spectrum noise) |
| `prep_cremad.py`, `prep_ave.py`, `prep_vgg.py` | dataset preparation |
| `spectrum.py` | share of signal and corruption energy per frequency band |
| `make_tables.py`, `make_figs.py` | tables and figures from `result/` |
| `indrop_stats.py`, `new_meta.py`, `vpn_stats.py` | paired statistics |
| `build_paper.py` | renders `tex/*_template.tex` with values computed from `result/` and checks run settings |
| `run_*.sh` | experiment scripts |

The following scripts belong to early exploratory rounds that are not reported in the paper:
`run_all.sh`, `run_attn.sh`, `run_cremad.sh`, `run_cremad_pt.sh`, `run_input_noise.sh`, `run_rest.sh`, `run_teshis.sh`,
`run_tur2.sh`, `best_ep.py`, `by_type.py`, `paired.py`, `summarize.py`, `teshis_ozet.py`.

Comments in the code are in Turkish. The code names `pini` and `sipn` do **not** denote implementations of a published
pi-noise method; they are learned feature noise with a KL prior (called `feat_kl`, `feat_kl4` in the paper).

## Added on 2-3 December 2026 (exact-energy re-test, VPN in the authors' setting, audits)

| File | Content |
|---|---|
| `../audit/exact_energy.py`, `../audit/test_exact_energy.py` | exact real-space-energy band noise (Parseval) and its unit tests |
| `../audit/energy_audit.py`, `data_audit.py`, `dc_spectrum.py`, `verify_refs.py`, `verify_confirm.py`, `abstract_words.py` (in `../audit/`) | energy audit of the approximate protocol, split/group audit, DC and spectrum measurement, bibliographic check (Crossref), independent check of the confirmatory runs |
| `train_v2.py` | SAEEN (`saeen_static`, `saeen_dynamic`, `saeen_shuffle`), ASCN (`ascn_lin`, `ascn_const`, `ascn_inv`), Cross-Modal SAEEN (`xm_full`, `xm_mod`, `xm_rev`) and exact-energy controls (`ex_rand`, `ex_rsn`, `ex_spec`, `ex_low`, `ex_high`, `ex_nolow`, `ex_lowac`, `ex_dc`); saves best-epoch weights |
| `train_vgbn.py` | VGBN (bilevel, one-step unroll) with controls; AV-MNIST only |
| `run_v2_all.sh`, `run_one_v2.sh`, `run_vg_all.sh`, `run_one_vg.sh` | job queues (`P=5 bash kod/sipn/run_v2_all.sh`, `TIER=2 ...`, `P=3 bash kod/sipn/run_vg_all.sh`); they skip existing results and retry after CUDA out-of-memory |
| `confirm_v2_stats.py`, `pilot_v2_stats.py` | statistics of the confirmatory runs (seeds 200-209; pre-specified in `docs/PROTOCOL_LOCK.md`) and the descriptive pilot |
| `train_vpn_img.py`, `run_vpn_resmi.sh`, `vpn_resmi_stats.py` | VPN re-implemented after the authors' public code and run in their training setting (Fashion-MNIST, CIFAR-10) |
| `ckpt_band_eval.py` | single-band test on stored checkpoints |

Not run: VGGSound-30 confirmatory runs, AVROBUSTBENCH, waveform corruptions, the alpha grid of SAEEN.
Checkpoints (about 12 GB) are not part of this repository. The `code_sha256_16` stored in the 2-3 December results is computed when a run ends.

