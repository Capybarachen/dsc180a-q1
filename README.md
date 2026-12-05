# DSC 180A (Q1): Steering Diffusion Models
 
Po-Hua Chen · DSC 180A Section D32 · Mentors: Yusu Wang, Qingsong Wang · UC San Diego, Fall 2026
 
This repository contains work related to diffusion models that I completed in the first quarter (Q1), including how models generate images, how to guide models to generate images of specific classes, and how to evaluate the generated results.
 
| Folder | What it is |
|---|---|
| [`1_edm_cfg/`](1_edm_cfg/) | EDM on CIFAR-10, classifier-free guidance, and FID. Also a CFG model I trained on MNIST and a full EDM training run on DSMLP. |
| [`2_narfm_replication/`](2_narfm_replication/) | Replication of Table 2 of the NA-RFM paper on CIFAR-10. My accuracy is within 1.4 points of the paper. |
| [`3_blur_exploration/`](3_blur_exploration/) | My exploration beyond the course notebooks: checking the team's blur scorer, and my rewrite of grounded self-attention + NA-RFM for background blur in Stable Diffusion. |
| [`report/`](report/) | [Final report](report/Po-Hua%20Chen%20DSC180A%20Q1%20final%20report%20.pdf) and checkpoint report (PDF). |
 
Each folder has its own README with setup instructions and details on how the results were produced. Some
experiments require additional code, model weights, or data.
Experiments ran on Google Colab, DSMLP, and my own computer (Windows, RTX 4070 Ti SUPER).
 
