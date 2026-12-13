# Primary-source audit for the camera-ready comparison table

Audited 2026-09-09. This note uses only the systems' papers, official paper pages, and official source repositories. “Corpus” below means the repositories on which the system was evaluated, not a larger repository pool used only for sampling or descriptive analysis. The papers use materially different output types, models, baselines, metrics, and judging protocols; their reported numbers are therefore **author-reported and not directly comparable**.

## Camera-ready table values

| System | Evaluation corpus | Evaluated language count | Maintenance/update evaluation | Cross-repository links validated against ground truth? |
|---|---:|---:|---|---|
| RepoAgent | 9 repositories | 1 (Python) | **Qualitative demonstration only** in the original paper (ChatDev update example and Git-hook workflow); no dedicated quantitative update benchmark is reported there | **No reported validation.** Its reference-recall study samples objects within each single repository |
| CodeWiki | 7 repositories | 7 | **No.** The reported benchmark evaluates initial holistic documentation; the paper does not report an incremental-update experiment | **No reported validation.** Cross-module references are intra-repository, and each benchmark item is one repository |
| RepoDoc | 24 repositories | 8 | **Yes.** RQ4 evaluates real commits on the Python subset, with 20 commit scenarios per repository and Update Recall/time/token metrics | **No reported validation.** The paper evaluates per-repository knowledge graphs and within-repository impact propagation, not links between repositories |
| DocAgent | 9 repositories (366 code components) | 1 (Python) | **No.** “Incremental context building” describes dependency-ordered generation, not maintenance across code revisions | **No reported validation.** Its graph-grounded truthfulness check verifies entities inside the target repository |

Recommended compact wording for the paper: use `qual. demo`, `no`, `yes`, and `no` in the maintenance column; use `no` for all four systems in the cross-repository-ground-truth column. Add a table note that these are protocol descriptors rather than score comparisons.

## Evidence by system

### RepoAgent

- The paper explicitly selects **nine Python repositories** for documentation generation. Its quantitative reference-recall experiment samples 20 objects from each of those nine repositories. [Paper (arXiv HTML), Sec. 3.1 and 3.4](https://arxiv.org/html/2402.16667)
- The implementation filters out non-Python files and applies Python AST analysis, so the evaluated language count is **one**. [Paper (arXiv HTML), Sec. 2.1](https://arxiv.org/html/2402.16667)
- The update stage is implemented and demonstrated: the paper shows a ChatDev update and describes a pre-commit hook. However, its reported quantitative experiments concern human preference, reference recall, format alignment, and parameter identification; the paper does **not** report a dedicated quantitative update-quality benchmark. This should be labeled “qualitative demonstration,” not simply “yes,” if the table is about evaluated maintenance. [Paper (arXiv HTML), Sec. 2.3 and 3.2–3.4](https://arxiv.org/html/2402.16667)
- The reference-recall evaluation concerns caller/callee relationships among code objects within each repository. No experiment constructs or scores dependencies between separate repositories. [Paper (arXiv HTML), Sec. 3.4](https://arxiv.org/html/2402.16667)
- Official source repository: [OpenBMB/RepoAgent](https://github.com/OpenBMB/RepoAgent)

### CodeWiki

- CodeWikiBench contains **seven open-source repositories**, one for each evaluated language: Python, JavaScript, TypeScript, C, C++, C#, and Java. [Paper PDF, Sec. 5.3 and Table 1](https://arxiv.org/pdf/2510.24428)
- The experiment evaluates documentation quality, cross-language generalization, and scalability/reliability on those seven repository snapshots. It does not report a code-revision or incremental-maintenance experiment. [Paper PDF, Sec. 5.1–5.4](https://arxiv.org/pdf/2510.24428)
- The system creates cross-module references through a global registry, but the described registry and benchmark operate inside one repository at a time. No ground-truth evaluation of links across independently versioned repositories is reported. [Paper PDF, Sec. 3.2 and 5.3](https://arxiv.org/pdf/2510.24428)
- The current arXiv v6 title is **“CodeWiki: Evaluating AI's Ability to Generate Holistic Documentation for Large-Scale Codebases.”** Earlier metadata used “Automated Repository-Level Documentation at Scale”; the camera-ready bibliography should use the current title unless intentionally citing a pinned older version. [Current arXiv record](https://arxiv.org/abs/2510.24428)
- Official source repository: [FSoft-AI4Code/CodeWiki](https://github.com/FSoft-AI4Code/CodeWiki)

### RepoDoc

- RepoDocBench comprises **24 open-source repositories across eight languages**: Python, JavaScript, TypeScript, Java, C#, C, C++, and PHP. [Paper PDF, Sec. 4.1.1](https://arxiv.org/pdf/2604.26523)
- Maintenance is quantitatively evaluated in RQ4 on the Python repositories. For each repository, the authors choose **20 real commits** spanning API additions/modifications, feature implementations, bug fixes, and refactoring, then compare base, full-regeneration, and incremental-update documentation using time, tokens, and Update Recall. [Paper PDF, Sec. 4.5](https://arxiv.org/pdf/2604.26523)
- RepoDoc's “cross-references” and semantic impact propagation are described within a repository knowledge graph. The experimental unit remains a repository, and the paper does not define or score ground-truth dependency links between repositories. [Paper PDF, Sec. 3 and 4](https://arxiv.org/pdf/2604.26523)
- Official source repository: [SYSUSELab/RepoDoc](https://github.com/SYSUSELab/RepoDoc)

### DocAgent

- The evaluation selects **nine repositories** from a pool of 164 top-starred Python repositories and evaluates **366 code components** (120 functions, 178 methods, and 68 classes). The 164-repository pool is a sampling/descriptive pool, not the system-evaluation corpus. [ACL paper PDF, Appendix C–D](https://aclanthology.org/2025.acl-demo.44.pdf)
- The paper states that the current implementation focuses on Python, hence **one evaluated language**. [ACL paper PDF, Sec. 6](https://aclanthology.org/2025.acl-demo.44.pdf)
- The experiments assess completeness, helpfulness, truthfulness, and the effect of topological generation order. They do not apply code changes or evaluate documentation maintenance. “Incremental context building” means that documentation generated for dependencies becomes context for later nodes. [ACL paper PDF, Sec. 2 and 4](https://aclanthology.org/2025.acl-demo.44.pdf)
- The truthfulness ground truth is the dependency graph of code entities and locations **within the target repository**. This is not cross-repository link ground truth. [ACL paper PDF, Sec. 3.3](https://aclanthology.org/2025.acl-demo.44.pdf)
- Official source repository: [facebookresearch/DocAgent](https://github.com/facebookresearch/DocAgent)

## BibTeX-ready metadata

RepoAgent (arXiv record, submitted 2024-02-26):

```bibtex
@misc{luo2024repoagent,
  title         = {RepoAgent: An LLM-Powered Open-Source Framework for Repository-level Code Documentation Generation},
  author        = {Qinyu Luo and Yining Ye and Shihao Liang and Zhong Zhang and Yujia Qin and Yaxi Lu and Yesai Wu and Xin Cong and Yankai Lin and Yingli Zhang and Xiaoyin Che and Zhiyuan Liu and Maosong Sun},
  year          = {2024},
  eprint        = {2402.16667},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2402.16667},
  url           = {https://arxiv.org/abs/2402.16667}
}
```

CodeWiki (current arXiv v6; submitted 2025, revised and accepted at ACL 2026):

```bibtex
@misc{hoang2025codewiki,
  title         = {CodeWiki: Evaluating AI's Ability to Generate Holistic Documentation for Large-Scale Codebases},
  author        = {Anh Nguyen Hoang and Minh Le-Anh and Bach Le and Nghi D. Q. Bui},
  year          = {2025},
  eprint        = {2510.24428},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  doi           = {10.48550/arXiv.2510.24428},
  url           = {https://arxiv.org/abs/2510.24428},
  note          = {Accepted at ACL 2026; arXiv v6 revised 4 April 2026}
}
```

RepoDoc (arXiv record, submitted 2026-04-29):

```bibtex
@misc{xu2026repodoc,
  title         = {RepoDoc: A Knowledge Graph-Based Framework to Automatic Documentation Generation and Incremental Updates},
  author        = {Dong Xu and Mingwei Liu and Xiwen Wang and Jianfeng Zhong and Zibin Zheng},
  year          = {2026},
  eprint        = {2604.26523},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SE},
  doi           = {10.48550/arXiv.2604.26523},
  url           = {https://arxiv.org/abs/2604.26523}
}
```

DocAgent (published ACL 2025 metadata; arXiv ID also supplied for preprint-style bibliographies):

```bibtex
@inproceedings{yang-etal-2025-docagent,
  title     = {{D}oc{A}gent: A Multi-Agent System for Automated Code Documentation Generation},
  author    = {Dayu Yang and Antoine Simoulin and Xin Qian and Xiaoyi Liu and Yuwei Cao and Zhaopu Teng and Grey Yang},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)},
  year      = {2025},
  month     = jul,
  pages     = {460--471},
  publisher = {Association for Computational Linguistics},
  address   = {Vienna, Austria},
  doi       = {10.18653/v1/2025.acl-demo.44},
  url       = {https://aclanthology.org/2025.acl-demo.44/}
}
```

Corresponding arXiv metadata for DocAgent: `arXiv:2504.08725 [cs.SE]`, submitted 2025-04-11 and last revised 2025-05-23. [arXiv record](https://arxiv.org/abs/2504.08725)

