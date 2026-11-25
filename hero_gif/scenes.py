# Copyright (C) 2026 * Ltd. All rights reserved.
# author: Sanghyun Jo <shjo.april@gmail.com>

"""Texts, panels and numbers of the hero GIF, read by build_gif.py. The numbers are those of the ICCV 2025 paper."""

SCENES = {
 "title": "COIN",
 "badge": "ICCV 2025",
 "subtitle": "Confidence Score-Guided Distillation for Annotation-Free Cell Segmentation",
 "tabs": ["1 · Problem", "2 · Propagation", "3 · Scoring", "4 · Self-distillation", "5 · Results"],
 "problem": {
  "head": "Existing unsupervised models produce no error-free instance",
  "panels": [
   ["hero_gif/panels/image.jpg", "Input image", "image"],
   ["hero_gif/panels/ssa_vs_gt.png", "SSA (Baseline)", "SSA"],
   ["hero_gif/panels/psm_vs_gt.png", "PSM (Baseline)", "PSM"]
  ],
  "curves": [None, "ssa", "psm"],
  "messages": [
   "One histopathology image contains hundreds of cells to segment, here without any annotation",
   "Existing UCIS models fail to capture the cell boundaries accurately and miss cells",
   "No predicted instance matches its ground truth exactly: the absence of error-free instances"
  ],
  "note": "ICCV paper Fig. 1 · MoNuSeg training image · UCIS: unsupervised cell instance segmentation · IoU of each ground-truth cell with its best-matching prediction"
 },
 "propagation": {
  "head": "Step 1 · Pixel-level cell propagation: detect all cells first",
  "panels": [
   ["hero_gif/panels/image.jpg", "Input image", "image"],
   ["hero_gif/panels/initial_mask.png", "Initial mask (SSA)", "SSA"],
   ["hero_gif/panels/propagated_mask.png", "Propagated mask (Step 1)", "Step 1"]
  ],
  "caption": "Effect of Step 1 on MoNuSeg: initial mask → propagation with USS features and optimal transport",
  "cards": [
   ["FN", "0.536", "0.157", "false negatives, pixel-level"],
   ["IoU", "0.305", "0.543", "pixel-level"],
   ["AJI (Top 5%)", "0.734", "0.985", "instance-level, top 5% of the instances"]
  ],
  "messages": [
   "The initial mask of an existing UCIS model relies on partial cell features and misses complete cells",
   "USS features propagate the mask to all cells, and optimal transport separates cell from tissue"
  ],
  "note": "ICCV paper Fig. 2 and Table 5 · MoNuSeg training image · USS: unsupervised semantic segmentation · the propagated mask ensures the presence of error-free instances"
 },
 "scoring": {
  "head": "Step 2 · Instance-level confidence scoring: keep the instances that SAM confirms",
  "panels": [
   ["hero_gif/panels/propagated_mask.png", "Propagated mask", "Step 1"],
   ["hero_gif/panels/scored_mask.jpg", "Our scored mask", "score"],
   ["hero_gif/panels/pseudo_mask.png", "Initial pseudo mask", "pseudo mask"]
  ],
  "samples": [
   [["0918", "IoU 0.918: accepted"], ["0096", "IoU 0.096: left out of training"]],
   [["0902", "IoU 0.902: accepted"], ["0087", "IoU 0.087: left out of training"]],
   [["0931", "IoU 0.931: accepted"], ["0060", "IoU 0.060: left out of training"]]
  ],
  "crops": [["point", "point prompt"], ["instance", "propagated instance"], ["sam", "SAM-refined mask"]],
  "messages": [
   "The centre point of each propagated instance prompts SAM, and the two masks are compared",
   "When SAM returns a different mask, the instance gets a low confidence score",
   "Every instance of the propagated mask is scored in this way, without any annotation",
   "Every instance of the propagated mask is scored in this way, without any annotation",
   "Confidence score of an instance: IoU between the propagated instance and its SAM-refined mask",
   "Instances above the non-parametric threshold (mean + std of the scores) become pseudo labels"
  ],
  "note": "ICCV paper Fig. 2 and Fig. 5 · MoNuSeg training image · SAM: Segment Anything Model, used without any annotation · sample scores computed for this image"
 },
 "distillation": {
  "head": "Step 3 · Recursive self-distillation: the confident instances expand",
  "panels": [
   ["hero_gif/panels/ssa_vs_gt.png", "SSA (Baseline)", "SSA"],
   ["hero_gif/panels/step12_vs_gt.png", "SSA + COIN (Step 1 & 2)", "Step 1 & 2"],
   ["hero_gif/panels/coin_vs_gt.png", "SSA + COIN (Step 1 & 2 & 3)", "Step 1 & 2 & 3"]
  ],
  "curves": [["ssa", "SSA"], ["step12", "Ours (Step 1 & 2)"], ["coin", "Ours (Step 1 & 2 & 3)"]],
  "cards": [
   ["2%", "63%", "confident cells (IoU ≥ 0.8)", "SSA", "SSA + COIN"],
   ["5%", "64%", "confident cells (IoU ≥ 0.8)", "PSM", "PSM + COIN"]
  ],
  "messages": [
   "Before: no instance of the baseline is error-free",
   "After Step 1 and Step 2, error-free instances (IoU = 1) are present among the accepted ones",
   "Training on the accepted instances and scoring again, round after round, expands the confident cells"
  ],
  "note": "ICCV paper Fig. 1 · MoNuSeg training image · green: prediction, yellow: ground-truth boundary · the percentages are for this image"
 },
 "results": {
  "head": "Annotation-free cell instance segmentation · examples from the MoNuSeg test set",
  "examples": ["TCGA-2Z-A9J9-01A-01-TS1", "TCGA-CU-A0YN-01A-02-BSB"],
  "columns": [["image.jpg", "Input image", ""], ["gt.png", "Ground truth", ""], ["textdiff.png", "TextDiff", "driven"],
              ["sppnet.png", "SPPNet", "driven"], ["ssa.png", "SSA", "free"], ["coin.png", "SSA + COIN (Ours)", "free"]],
  "groups": {"driven": "annotation-driven", "free": "annotation-free"},
  "cards": [
   ["0.259 → 0.580", "AJI · SSA → SSA + COIN", "MoNuSeg test set"],
   ["0.471 → 0.579", "AJI · PSM → PSM + COIN", "MoNuSeg test set"],
   ["0.273 → 0.568", "AJI · SSA → SSA + COIN", "TNBC test set"],
   ["6 datasets", "SSA + COIN improves SSA", "in AJI, PQ, IoU and Dice"]
  ],
  "line": "No image-related annotations · surpasses semi- and weakly-supervised approaches on MoNuSeg and TNBC",
  "note": "ICCV paper Tables 2 and 3, supplement Fig. 18 · crops of two MoNuSeg test images · AJI: Aggregated Jaccard Index"
 }
}
