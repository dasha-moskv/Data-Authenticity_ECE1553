# Original Pipeline Test Summary

Test results for the original pipeline from [test_by_generator.csv](test_by_generator.csv). 

## Table 1: basic_cnn

| Generator | Test accuracy | AI recall | Real recall |
| --- | ---: | ---: | ---: |
| ADM | 48.85% | 9.70% | 88.00% |
| BigGAN | 47.15% | 7.90% | 86.40% |
| Midjorney | 52.85% | 18.90% | 86.80% |
| VQDM | 50.05% | 12.20% | 87.90% |
| glide | 50.80% | 15.60% | 86.00% |
| stable_diffusion_v_1_4 | 88.30% | 90.20% | 86.40% |
| stable_diffusion_v_1_5 | 89.20% | 90.50% | 87.90% |
| wukong | 89.10% | 90.60% | 87.60% |
| seen (mean) | 88.30% | 90.20% | 86.40% |
| unseen (mean) | 61.14% | 35.06% | 87.23% |
| all | 64.54% | 41.95% | 87.12% |

## Table 2: ViT

| Generator | Test accuracy | AI recall | Real recall |
| --- | ---: | ---: | ---: |
| ADM | 48.40% | 10.40% | 86.40% |
| BigGAN | 47.55% | 8.70% | 86.40% |
| Midjorney | 50.85% | 14.30% | 87.40% |
| VQDM | 50.60% | 12.40% | 88.80% |
| glide | 51.75% | 15.30% | 88.20% |
| stable_diffusion_v_1_4 | 88.40% | 86.80% | 90.00% |
| stable_diffusion_v_1_5 | 86.35% | 85.20% | 87.50% |
| wukong | 87.55% | 86.80% | 88.30% |
| seen (mean) | 88.40% | 86.80% | 90.00% |
| unseen (mean) | 60.44% | 33.30% | 87.57% |
| all | 63.93% | 39.99% | 87.88% |
