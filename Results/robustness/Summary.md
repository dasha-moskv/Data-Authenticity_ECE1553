# Robustness Summary

Test results for nine-class image classification and binary AI-versus-real detection on clean images and 11 modified conditions. Each row shows one condition from [basic_cnn](basic_cnn/test/summary.csv) or [ViT](vit/test/summary.csv). 
## Table 1: basic_cnn

| Condition | Test loss | Nine-class accuracy | Binary accuracy | AI recall | Real recall | Nine-class change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.4680 | 81.90% | 91.61% | 97.60% | 85.62% | 0.00 |
| JPEG Q=90 | 0.7892 | 74.99% | 87.85% | 89.42% | 86.27% | -6.91 |
| JPEG Q=70 | 1.7602 | 68.16% | 78.39% | 70.45% | 86.33% | -13.74 |
| JPEG Q=50 | 2.5381 | 64.50% | 74.34% | 61.24% | 87.44% | -17.40 |
| JPEG Q=30 | 3.4393 | 60.52% | 69.52% | 50.71% | 88.32% | -21.38 |
| Resize 0.75x | 2.2100 | 45.43% | 66.18% | 98.12% | 34.24% | -36.47 |
| Resize 0.5x | 5.8114 | 22.19% | 51.92% | 98.09% | 5.75% | -59.71 |
| Resize 0.25x | 7.0991 | 15.67% | 53.36% | 99.31% | 7.41% | -66.23 |
| Noise sigma=5 | 0.7869 | 76.65% | 85.97% | 78.80% | 93.14% | -5.25 |
| Noise sigma=15 | 0.9463 | 72.56% | 82.56% | 71.91% | 93.20% | -9.34 |
| Noise sigma=30 | 1.8544 | 63.64% | 81.88% | 71.24% | 92.52% | -18.26 |
| Combined (0.5x + Q70 + s5) | 1.3902 | 65.57% | 80.30% | 69.10% | 91.50% | -16.33 |

## Table 2: ViT

| Condition | Test loss | Nine-class accuracy | Binary accuracy | AI recall | Real recall | Nine-class change (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0.9616 | 61.93% | 74.93% | 94.11% | 55.75% | 0.00 |
| JPEG Q=90 | 0.9675 | 61.44% | 74.84% | 93.66% | 56.02% | -0.49 |
| JPEG Q=70 | 1.0046 | 60.34% | 74.89% | 93.75% | 56.02% | -1.59 |
| JPEG Q=50 | 1.0397 | 59.30% | 74.60% | 93.52% | 55.67% | -2.63 |
| JPEG Q=30 | 1.0936 | 57.56% | 73.77% | 93.10% | 54.44% | -4.38 |
| Resize 0.75x | 1.4706 | 46.78% | 67.93% | 95.69% | 40.16% | -15.16 |
| Resize 0.5x | 2.7887 | 26.04% | 55.97% | 96.45% | 15.49% | -35.89 |
| Resize 0.25x | 4.4773 | 10.35% | 49.93% | 98.84% | 1.03% | -51.58 |
| Noise sigma=5 | 1.0917 | 60.67% | 76.11% | 90.51% | 61.71% | -1.26 |
| Noise sigma=15 | 1.4404 | 58.60% | 75.18% | 80.76% | 69.60% | -3.33 |
| Noise sigma=30 | 1.7906 | 56.36% | 73.16% | 72.35% | 73.96% | -5.57 |
| Combined (0.5x + Q70 + s5) | 2.6388 | 31.03% | 60.31% | 91.29% | 29.32% | -30.90 |
