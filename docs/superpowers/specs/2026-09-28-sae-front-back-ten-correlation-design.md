# SAE Front/Back Ten Correlation Design

## Goal

Compare how well two disjoint subsets of the leading 20 SAE features reproduce the spatial pattern of the temporal-mean hidden vector: ranks 1-10 and ranks 11-20.

## Data flow

The script reads the first 20 ranked feature IDs from the existing 2020 uncentered-rms feature-map CSV. Each cache batch is encoded once. Two reconstructions are decoded independently, each including the trained decoder bias: one using ranks 1-10 and one using ranks 11-20. The original hidden-vector mean is accumulated once and shared by both comparisons.

For each reconstruction, the script computes a flattened global Pearson correlation and 512 Pearson correlations across the 1024 hidden coordinates, one per spatial token. The token results are reshaped to the 32 by 16 patch grid and optionally expanded to the model grid.

## Outputs

The PNG contains two world-map panels with identical correlation limits from -1 to 1 and one shared colorbar. The NPZ preserves the existing top-10 fields and adds explicit front-10 and back-10 reconstruction means, feature IDs, global correlations, and tokenwise correlations.

## Validation

Focused tests verify that both reconstructions are accumulated from a single encoded activation tensor, that each feature group matches independently masked decoding, that the legacy top-10 fields remain present, and that the two-panel PNG is produced.
