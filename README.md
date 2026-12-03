# DSC 180A (Q1): Steering Diffusion Models

Po-Hua Chen · Mentors: Yusu Wang, Qingsong Wang · UC San Diego, Fall 2026

This repository contains work related to diffusion models that I completed in the first quarter (Q1), including how models generate images, how to guide models to generate images of specific classes, and how to evaluate the generated results.

| Folder | What it is |
|---|---|
| [`1_edm_cfg/`](1_edm_cfg/) | EDM on CIFAR-10, classifier-free guidance, and FID. Also a CFG model I trained on MNIST and a full EDM training run on DSMLP. |
| [`2_narfm_replication/`](2_narfm_replication/) | Replication of Table 2 of the NA-RFM paper on CIFAR-10. My accuracy is within 1.4 points of the paper. |
| [`report/`](report/) | Checkpoint report (the final report will be added here). |

Each folder has its own README that explains how to set up and reproduce every figure and table.
Experiments ran on Google Colab, DSMLP, and my own computer (Windows, RTX 4070 Ti SUPER).
