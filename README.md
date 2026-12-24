# SSF-TNN

This repository contains Python training code and processed inputs for Cora, DBLP and AMiner. Each dataset directory includes training, validation and test files under `data/`, precomputed 32-dimensional embeddings under `embeddings_32/` and meta-path edge lists under `metapath/`. Raw source archives are excluded.

## Run the Cora configuration

From the repository root, run these commands in a Python 3 environment.

    python -m pip install -r requirements.txt
    python main.py

The default configuration runs five training sessions of 200 epochs and evaluates RMSE and MAE. It uses the supplied bsp_tr, bsp_va and bsp_te files. Their equivalence to the original case5 split has not been verified. Dependency versions and training results have not been validated for this package.

For DBLP or AMiner, change both input paths, entity and relation counts and meta-path lists in main.py to match the dataset.

## Optional preprocessing

embeddingGeneration.py requires the DeepWalk CLI and defaults to DBLP with 64 dimensions. It is independent of the default training run, which uses the supplied 32-dimensional embeddings.
