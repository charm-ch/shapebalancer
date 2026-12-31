# Third-party assets not bundled

The following assets are not included because they are large, licensed, or both. They must be obtained independently under their original terms before a full reproduction.

| Asset | Used by | Required placement/use |
|---|---|---|
| Modified OpenVid20k video set | E3 and E6-video | place media beneath the local `clips/` directory referenced by the supplied relative manifest |
| JourneyDB 200k natural-aspect-ratio subset | E2, E4, E5, E6-image | prepare the paper's stated subset and its metadata/feature inputs locally |
| PixArt-Sigma pretrained weights | E1, E2, E4, E5, E6-image | configure the local pretrained-weight path; do not commit weights to this repository |
| OpenSora STDiT pretrained weights | E3 and E6-video | configure the local pretrained-weight/checkpoint paths; do not commit them to this repository |
| FVD/VBench evaluation assets | E6-video | install locally following the original tools' license and setup requirements |

This table lists public third-party datasets, pretrained checkpoints, and evaluation packages that are not redistributed in this repository and must be obtained independently under their original licenses.
