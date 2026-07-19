"""Reusable pipeline components.

Modules:
    clay_backbone -- load the frozen Clay encoder and extract embeddings
    datasets      -- EuroSAT loading and train/test splitting
    fewshot       -- linear probe and nearest-centroid classifiers over embeddings
    baseline      -- small CNN trained from scratch for comparison
    diagnostics   -- pipeline health checks (input, embeddings, class separation)
    plotting      -- label-efficiency curve
"""
