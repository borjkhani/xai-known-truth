# refs.bib check (39 entries) — 29 Dec 2026

Sources: Crossref (all 22 DOIs + Herrera, via verify_dois, with retraction/correction check), arXiv API, proceedings.neurips.cc / papers.nips.cc, proceedings.mlr.press, jmlr.org, EBA report PDF, Federal Register / NCLC copy of 87 FR 35864.
No entry is retracted or carries a correction notice in Crossref. All 22 DOIs resolve to the right paper.

| key | status | what to change |
|---|---|---|
| lundberg2017 | fix (minor) | booktitle = {Advances in Neural Information Processing Systems}, volume = {30}, pages = {4765--4774} |
| chen2020 | fix (format) | No published version exists (arXiv only, v1). Use @misc with eprint = {2006.16234}, archivePrefix = {arXiv} (journal = "arXiv preprint" is acceptable but non-standard) |
| aas2021 | fix (minor) | add doi = {10.1016/j.artint.2021.103502} (all other fields correct) |
| bussmann2021 | OK | (online 2020, issue 57(1) 2021) |
| giudici2021slx | OK | |
| giudici2025rga | fix | add number = {1}, pages = {67--93} (online 2024; issue 2025, vol 19) |
| babaei2025 | OK | Crossref title capitalisation: "A Rank Graduation Box for SAFE AI" (optional) |
| giudici2026safe | OK | 23:100821 confirmed |
| lessmann2015 | OK | |
| euaiact2024 | fix (minor) | official title includes date: "Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence ... (Artificial Intelligence Act)"; add url = {http://data.europa.eu/eli/reg/2024/1689/oj} |
| regb | OK (optional) | add howpublished/url = {https://www.ecfr.gov/current/title-12/part-1002/section-1002.9} |
| strumbelj2014 | OK | (online 2013, issue 2014) |
| lundberg2020 | OK | optionally add number = {1} |
| janzing2020 | OK | PMLR 108:2907–2916 confirmed |
| kumar2020 | OK | PMLR 119:5491–5500 confirmed |
| siddiqi2006 | OK | Do not add DOI 10.1002/9781119201731 — that is Wiley's 2012 online reissue |
| chen2016 | OK | |
| fisher2019 | OK | JMLR 20(177):1–81 confirmed |
| liu2021synthetic | OK | NeurIPS Datasets & Benchmarks 2021 confirmed (arXiv comment) |
| agarwal2022openxai | fix | Published at NeurIPS 2022 Datasets & Benchmarks. Full author list per NeurIPS page (8 authors; Dan Ley is on arXiv versions but not on the NeurIPS listing): Agarwal, Krishna, Saxena, Pawelczyk, Johnson, Puri, Zitnik, Lakkaraju. booktitle = {Advances in Neural Information Processing Systems}, volume = {35}, year 2022. Page numbers could not be confirmed online — leave out |
| sundararajan2020 | fix (minor) | add pages = {9269--9278} |
| covert2021 | fix (minor) | add number = {209}, pages = {1--90} |
| heskes2020 | fix (minor) | booktitle = {Advances in Neural Information Processing Systems}, volume = {33}, pages = {4778--4789} |
| hooker2021 | OK | |
| slack2020 | OK | |
| bracke2019 | OK | (SSRN DOI resolves to this paper) |
| bucker2022 | OK | (online 2021, issue 73(1) 2022) |
| cfpb2022 | fix (content) | Correct citation (87 FR 35864, 14 June 2022), BUT the circular was WITHDRAWN by the CFPB on 12 May 2025 (90 FR 20084, "Interpretive Rules, Policy Statements, and Advisory Opinions; Withdrawal"). Add note; check the sentence in main.tex does not present it as current guidance |
| eba2023 | OK | add month = {aug} (optional) |
| yeh2009 | OK | |
| calzarossa2025 | OK | 58(5):150 confirmed |
| arras2022 | OK | |
| nauta2023 | OK | |
| ballegeer2025 | OK | 326(3):630–640 confirmed |
| schechtman1987 | OK, UNCITED | (Crossref record itself has typos "Schezhtman", "Gin's"; .bib is correct) |
| schechtman1999 | OK, UNCITED | |
| ribeiro2016 | OK | |
| demsar2006 | OK, UNCITED | JMLR 7:1–30 (no DOI) |
| markowitz1952 | OK | |

Uncited in main.tex: schechtman1987, schechtman1999, demsar2006 (harmless with BibTeX; remove if desired). Every \cite key in main.tex exists in refs.bib.

## Corrected BibTeX (entries needing a fix)

```bibtex
@inproceedings{lundberg2017,
  author = {Lundberg, Scott M. and Lee, Su-In},
  title = {A unified approach to interpreting model predictions},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {30},
  pages = {4765--4774},
  year = {2017}
}
@misc{chen2020,
  author = {Chen, Hugh and Janizek, Joseph D. and Lundberg, Scott and Lee, Su-In},
  title = {True to the model or true to the data?},
  howpublished = {arXiv preprint arXiv:2006.16234},
  eprint = {2006.16234},
  archivePrefix = {arXiv},
  year = {2020}
}
@article{aas2021,
  author = {Aas, Kjersti and Jullum, Martin and L{\o}land, Anders},
  title = {Explaining individual predictions when features are dependent: More accurate approximations to {Shapley} values},
  journal = {Artificial Intelligence},
  volume = {298},
  pages = {103502},
  year = {2021},
  doi = {10.1016/j.artint.2021.103502}
}
@article{giudici2025rga,
  author = {Giudici, Paolo and Raffinetti, Emanuela},
  title = {{RGA}: a unified measure of predictive accuracy},
  journal = {Advances in Data Analysis and Classification},
  volume = {19},
  number = {1},
  pages = {67--93},
  year = {2025},
  doi = {10.1007/s11634-023-00574-2}
}
@misc{euaiact2024,
  author = {{European Parliament and Council of the European Union}},
  title = {Regulation ({EU}) 2024/1689 of the {European} {Parliament} and of the {Council} of 13 {June} 2024 laying down harmonised rules on artificial intelligence ({Artificial Intelligence Act})},
  howpublished = {Official Journal of the European Union, L series, 12 July 2024},
  url = {http://data.europa.eu/eli/reg/2024/1689/oj},
  year = {2024}
}
@inproceedings{agarwal2022openxai,
  author = {Agarwal, Chirag and Krishna, Satyapriya and Saxena, Eshika and Pawelczyk, Martin and Johnson, Nari and Puri, Isha and Zitnik, Marinka and Lakkaraju, Himabindu},
  title = {{OpenXAI}: Towards a transparent evaluation of model explanations},
  booktitle = {Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)},
  volume = {35},
  year = {2022}
}
@inproceedings{sundararajan2020,
  author = {Sundararajan, Mukund and Najmi, Amir},
  title = {The many {Shapley} values for model explanation},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {119},
  pages = {9269--9278},
  year = {2020}
}
@article{covert2021,
  author = {Covert, Ian and Lundberg, Scott and Lee, Su-In},
  title = {Explaining by removing: A unified framework for model explanation},
  journal = {Journal of Machine Learning Research},
  volume = {22},
  number = {209},
  pages = {1--90},
  year = {2021}
}
@inproceedings{heskes2020,
  author = {Heskes, Tom and Sijben, Evi and Bucur, Ioan Gabriel and Claassen, Tom},
  title = {Causal {Shapley} values: Exploiting causal knowledge to explain individual predictions of complex models},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {33},
  pages = {4778--4789},
  year = {2020}
}
@misc{cfpb2022,
  author = {{Consumer Financial Protection Bureau}},
  title = {Consumer Financial Protection Circular 2022-03: Adverse action notification requirements in connection with credit decisions based on complex algorithms},
  howpublished = {87 Fed. Reg. 35864 (June 14, 2022)},
  note = {Withdrawn May 12, 2025, 90 Fed. Reg. 20084},
  year = {2022}
}
```

## New entry (verified in Crossref: title, sole author, Information Fusion 121, 103133, 2025; no notices)

```bibtex
@article{herrera2025,
  author  = {Herrera, Francisco},
  title   = {Reflections and attentiveness on {eXplainable} {Artificial} {Intelligence} ({XAI}). {The} journey ahead from criticisms to human--{AI} collaboration},
  journal = {Information Fusion},
  volume  = {121},
  pages   = {103133},
  year    = {2025},
  doi     = {10.1016/j.inffus.2025.103133}
}
```
