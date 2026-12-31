# Asset Licenses, Data Governance, and Redistribution Policy

We distinguish annotation licenses from the terms governing the underlying images and videos. The ShapeBalancer source code in this repository is released under the [Apache License 2.0](LICENSE). Third-party model weights, raw datasets, evaluation assets, and vendor runtimes are **not** redistributed in this repository; researchers must obtain them independently under their original licenses and access terms.

---

## 1. Itemized Asset & License Registry

| Asset | Type & Role in Paper | Source / Version | Applicable License / Terms | Redistributed Here? | Known Scope / Unverified Limits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ShapeBalancer Code** (`src/`, `integrations/`, `tools/`, `tests/`) | Core scheduler, cost model, MPC controller, video packer, CPU audits | This repository | Apache License 2.0 (see `LICENSE`) | Yes | Third-party dependencies remain under their respective licenses |
| **Sanitized Result JSONs/CSVs** (`results/`) | Aggregated throughput, latency, drift, and audit summaries supporting Tables III--XV | This repository | Apache License 2.0 (derived numeric summaries only; no raw pixels, captions, or PII) | Yes | Aggregate metrics only; raw media excluded |
| **JourneyDB 200k subset** | Image resolution/aspect-ratio bucket metadata (E1, E2, E4, E5, P0) | JourneyDB release (200k natural-aspect-ratio subset) | JourneyDB research license / dataset terms of use | No (only 12-bucket aggregate target shares in Supp. Table XII & code) | Underlying generated-image terms governed by upstream JourneyDB release agreement; not re-audited per image |
| **MS-COCO val2014 (captions & reference images)** | Short-horizon image quality evaluation only (E6: FID-30k & CLIP-T, Main Table VII) | COCO Consortium (`val2014`, 30k prompts) | **Annotations / captions**: CC BY 4.0; **Underlying images**: Flickr Terms of Use (per COCO Consortium terms) | No | Underlying Flickr image rights are separate from CC BY 4.0 annotations; used locally for evaluation only |
| **OpenVid-1M (OpenVid20k balanced subset)** | Video packed-training benchmark & short-horizon FVD/VBench (E3, E6, Main Tables IV & VII) | OpenVid-1M release (20k balanced subset; manifest IDs mapped locally) | OpenVid-1M dataset card / research terms; upstream video clips remain subject to their original source platform terms | No (16-ID worked example uses sanitized synthetic/anonymized IDs only) | Upstream per-clip copyright/terms are governed by original video hosts as noted in OpenVid-1M data card |
| **PixArt-Sigma XL/2** | Pretrained image diffusion backbone (E2, E4, E5, E6, P0) | Official PixArt-Sigma XL/2-1024 release | CreativeML Open RAIL++-M License | No | Users must download official weights independently |
| **OpenSora-STDiT-v3 & OpenSora-VAE-v1.2** | Pretrained video diffusion backbone & VAE (E3, E6) | Official Open-Sora v1.2 release | Apache License 2.0 | No | Users must download official weights independently |
| **CLIP ViT-L/14 & VBench / FVD evaluators** | Evaluation metrics only (E6, Main Table VII, Supp. Fig. 6) | Official OpenAI CLIP / VBench / TorchFidelity releases | MIT / Apache 2.0 (per respective upstream repos) | No | Installed independently per `THIRD_PARTY_DEPENDENCIES.md` |

---

## 2. Privacy, Sanitization, and Takedown Governance

- **No raw media or personal identifiers in release artifacts**: All bundled files in `results/`, `configs/`, and `tests/` contain only numeric statistics, bucket shape specifications (`H x W x T`), anonymized numeric sample IDs, and deterministic unit-test fixtures. No images, video frames, text prompts, faces, user IDs, or host credentials are included.
- **Local access control**: Raw datasets (JourneyDB, MS-COCO val2014, OpenVid20k) were stored on restricted institutional training servers accessible only to the authors for experimental execution and were not mirrored publicly.
- **Takedown & compliance**: Because no raw media or captions are redistributed in this repository, any upstream dataset takedown request applies at the source dataset provider; upon notification, the corresponding authors will remove affected local cached files and update any affected manifest IDs.
- **Ethical & bias audit scope**: A demographic bias or content-safety audit of the upstream pretrained models (PixArt-Sigma, Open-Sora) or datasets was not performed as part of this systems-scheduling study and is explicitly marked as out of scope.
