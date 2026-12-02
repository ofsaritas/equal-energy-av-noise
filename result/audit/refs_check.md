# Kaynak künyesi doğrulama (Crossref; 2 Aralık 2026)

Araç: `kod/audit/verify_refs.py`. **Yalnız künyenin (başlık/yıl/ilk yazar/DOI) Crossref kaydıyla uyumunu denetler; makalenin iddiasını doğrulamaz.** MATCH = başlık benzerliği ≥ 0.9 ve yıl/ilk yazar çelişmiyor. PARTIAL/NOT_FOUND/ERROR elle bakılmalı.

| anahtar | durum | bib yıl | Crossref yıl | başlık benzerliği | Crossref DOI | not |
|---|---|---|---|---|---|---|
| li2022pi | PARTIAL | 2022 | 2024 | 1.0 | 10.1109/tnnls.2022.3224577 | {"title": true, "year": false, "first_author": true} CR başlık: Positive-Incentive Noise |
| zhang2023vpn | PARTIAL | 2023 | 2025 | 1.0 | 10.1109/tpami.2025.3575295 | {"title": true, "year": false, "first_author": true} CR başlık: Variational Positive-Incentive Noise: How Noise Benefits Models |
| huang2025pini | MATCH | 2025 | 2025 | 1.0 | 10.1609/aaai.v39i16.33918 |  |
| zhu2026mung | MATCH | 2026 | 2026 | 1.0 | 10.1609/aaai.v40i34.40153 |  |
| zhu2026brmf | MATCH | 2026 | 2026 | 1.0 | 10.1109/tmm.2026.3668492 |  |
| zhao2026tempo | MATCH | 2026 | 2026 | 1.0 | 10.1109/taffc.2026.3657064 |  |
| xu2027cogload | MATCH | 2027 | 2027 | 1.0 | 10.1016/j.inffus.2026.104662 |  |
| wu2026gani | MATCH | 2026 | 2026 | 1.0 | 10.3389/fnins.2026.1890713 |  |
| wang2025raft | MATCH | 2025 | 2025 | 1.0 | 10.1016/j.array.2025.100445 |  |
| liu2026fedvpn | MATCH | 2026 | 2026 | 1.0 | 10.3390/electronics15122678 |  |
| tian2026nilm | MATCH | 2026 | 2026 | 1.0 | 10.1016/j.sigpro.2026.110649 |  |
| peng2022ogm | MATCH | 2022 | 2022 | 1.0 | 10.1109/cvpr52688.2022.00806 |  |
| ma2022missing | MATCH | 2022 | 2022 | 1.0 | 10.1109/cvpr52688.2022.01764 |  |
| cao2014crema | MATCH | 2014 | 2014 | 1.0 | 10.1109/taffc.2014.2336244 |  |
| vielzeuf2018centralnet | PARTIAL | 2018 | 2019 | 1.0 | 10.1007/978-3-030-11024-6_44 | {"title": true, "year": false, "first_author": true} CR başlık: CentralNet: A Multilayer Approach for Multimodal Fusion |
| bishop1995noise | MATCH | 1995 | 1995 | 1.0 | 10.1162/neco.1995.7.1.108 |  |
| srivastava2014dropout | PARTIAL | 2014 | 2025 | 0.847 | 10.9734/ajrcos/2025/v18i2569 | {"title": false, "year": false, "first_author": false} CR başlık: Dropout: An Effective Approach to Prevent Neural Networks from Overfit |
| neverova2016moddrop | MATCH | 2016 | 2016 | 1.0 | 10.1109/tpami.2015.2461544 |  |
| hendrycks2019benchmarking | PARTIAL | 2019 | 2024 | 0.61 | 10.52202/079017-1119 | {"title": false, "year": false, "first_author": false} CR başlık: Improving robustness to corruptions with multiplicative weight perturb |
| yin2019fourier | PARTIAL | 2019 | 2025 | 0.415 | 10.1109/iccv51701.2025.01743 | {"title": false, "year": false, "first_author": false} CR başlık: Semantic Watermarking Reinvented: Enhancing Robustness and Generation  |
| rusak2020simple | MATCH | 2020 | 2020 | 1.0 | 10.1007/978-3-030-58580-8_4 |  |
| tian2018ave | MATCH | 2018 | 2018 | 1.0 | 10.1007/978-3-030-01216-8_16 |  |
| wang2020gblend | MATCH | 2020 | 2020 | 1.0 | 10.1109/cvpr42600.2020.01271 |  |
| liang2021multibench | PARTIAL | 2021 | 2026 | 0.587 | 10.1186/s12864-026-12945-y | {"title": false, "year": false, "first_author": false} CR başlık: Spatially multimodal and multiscale network for representation learnin |
| madry2018pgd | PARTIAL | 2018 |  | 0.5 | 10.17918/00000565 | {"title": false, "year": null, "first_author": false} CR başlık: Adversarial attacks and robustness in deep learning models and applica |
| ganin2015grl | PARTIAL | 2015 |  | 0.784 | 10.32657/10356/158401 | {"title": false, "year": null, "first_author": false} CR başlık: Unsupervised domain adaptation for LiDAR segmentation |
| holm1979 | PARTIAL | 1979 | 1987 | 0.8 | 10.2307/2531823 | {"title": false, "year": false, "first_author": false} CR başlık: An Improved Sequentially Rejective Bonferroni Test Procedure |
| dror2018hitchhiker | MATCH | 2018 | 2018 | 0.994 | 10.18653/v1/p18-1128 |  |
| bouthillier2021variance | PARTIAL | 2021 | 2026 | 0.552 | 10.1515/9780691284309-010 | {"title": false, "year": false, "first_author": null} CR başlık: 7 Replication in machine learning |
| he2016resnet | MATCH | 2016 | 2016 | 1.0 | 10.1109/cvpr.2016.90 |  |
| vaswani2017attention | PARTIAL | 2017 | 2025 | 1.0 | 10.65215/r5bs2d54 | {"title": true, "year": false, "first_author": true} CR başlık: Attention Is All You Need |
| chen2020vggsound | MATCH | 2020 | 2020 | 1.0 | 10.1109/icassp40776.2020.9053174 |  |
| perez2019mfas | MATCH | 2019 | 2019 | 1.0 | 10.1109/cvpr.2019.00713 |  |

Özet: {'PARTIAL': 12, 'MATCH': 21}
