# Predicting Neutral Mutations in Plant Genomes

Code repository for:

**He W, Cao X, Xin B. Predicting neutral mutations in plant genomes by integrating population genetic statistics and convolutional neural networks. *G3: Genes|Genomes|Genetics*.**

## Overview

This pipeline predicts neutral mutations in plant genomes by extracting 11 population-genetic summary statistics from simulated or empirical VCF data, then classifying them with a three-branch multi-scale 2D convolutional neural network (CNN). The output is a three-class label: **neutral / weak selection / strong selection**.

## Repository structure

```
.
├── simulation/
│   ├── mkdiscoal.sh                          # discoal simulation (neutral / weak / strong)
│   └── ms2vcf.py                             # convert discoal ms output to VCF
├── features/
│   ├── feature_extraction_gradient_clil_3.py # extract 11 statistics into feature matrices
│   └── data_preprocess_gradient_3.py         # stratified 7:1.5:1.5 train/val/test split
├── model/
│   ├── cnn_model_gradient_3.py               # train + evaluate the 3-class CNN
│   └── predict_gradient_cli_3.py             # predict new VCFs and write a CSV
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Installation

```bash
pip install -r requirements.txt
```

The simulation step additionally requires the [discoal](https://github.com/kr-colab/discoal) binary, placed at `./discoal/discoal` (see `simulation/mkdiscoal.sh`).

## Pipeline

1. **Simulate** three-class training data (2000 replicates per class):

   ```bash
   bash simulation/mkdiscoal.sh
   ```

2. **Extract features** (11 statistics per window):

   ```bash
   python features/feature_extraction_gradient_clil_3.py \
       --neutral-dir neutral_vcf \
       --weak-dir weak_vcf \
       --strong-dir strong_vcf \
       --out-feat all_features_gradient.npy \
       --out-label all_labels_gradient.npy
   ```

3. **Split** into train/val/test (7:1.5:1.5):

   ```bash
   python features/data_preprocess_gradient_3.py
   ```

4. **Train** the CNN (saves `best_gradient_classifier.keras`):

   ```bash
   python model/cnn_model_gradient_3.py
   ```

5. **Predict** on new VCFs:

   ```bash
   python model/predict_gradient_cli_3.py \
       --vcf-dir path/to/vcf \
       --model-path best_gradient_classifier.keras \
       --out-csv predict_result_gradient.csv
   ```

## Citation

```bibtex
@article{he2026neutral,
  title   = {Predicting neutral mutations in plant genomes by integrating population genetic statistics and convolutional neural networks},
  author  = {He, Wujun and Cao, Xujie and Xin, Beibei},
  journal = {G3: Genes|Genomes|Genetics},
  year    = {2026},
  doi     = {}
}
```

## Authors

Wujun He, Xujie Cao, Beibei Xin — China Agricultural University.

## License

MIT. See [LICENSE](LICENSE).
