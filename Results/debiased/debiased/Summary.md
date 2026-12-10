# Debiased Pipeline Test Summary

Test results for the debiased pipeline from [test_by_generator.csv](test_by_generator.csv). 

## Table 1: basic_cnn

| Generator | Test accuracy | AI recall | Real recall |
| --- | ---: | ---: | ---: |
| ADM | 54.75% | 24.30% | 85.20% |
| BigGAN | 56.05% | 27.80% | 84.30% |
| Midjorney | 59.85% | 35.20% | 84.50% |
| VQDM | 55.40% | 27.50% | 83.30% |
| glide | 66.20% | 48.60% | 83.80% |
| stable_diffusion_v_1_4 | 90.85% | 95.30% | 86.40% |
| stable_diffusion_v_1_5 | 89.50% | 96.50% | 82.50% |
| wukong | 87.05% | 89.20% | 84.90% |
| seen (mean) | 90.85% | 95.30% | 86.40% |
| unseen (mean) | 66.97% | 49.87% | 84.07% |
| all | 69.96% | 55.55% | 84.36% |

## Table 2: ViT

| Generator | Test accuracy | AI recall | Real recall |
| --- | ---: | ---: | ---: |
| ADM | 50.65% | 11.80% | 89.50% |
| BigGAN | 50.10% | 11.80% | 88.40% |
| Midjorney | 55.90% | 23.30% | 88.50% |
| VQDM | 55.00% | 21.20% | 88.80% |
| glide | 52.85% | 19.40% | 86.30% |
| stable_diffusion_v_1_4 | 83.20% | 76.10%** | 90.30% |
| stable_diffusion_v_1_5 | 80.80% | 73.70% | 87.90% |
| wukong | 80.40% | 74.20% | 86.60% |
| seen (mean) | 83.20% | 76.10% | 90.30% |
| unseen (mean) | 60.81% | 33.63% | 88.00% |
| all | 63.61% | 38.94% | 88.29% |
