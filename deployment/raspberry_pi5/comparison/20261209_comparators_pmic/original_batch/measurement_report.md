# Power and energy consumption of the comparison models on Raspberry Pi 5

For each model, we ran one independent measurement with the exported FP32 weights from each of five training seeds (1111, 2222, 3333, 4444, and 5555). Each row reports the arithmetic mean ± sample standard deviation across the five measurements.

| Model | Mean power under load (W) | End-to-end energy per image (mJ) | Synchronous end-to-end latency per image (ms) |
|---|---:|---:|---:|
| MobileNetV2 | 5.179 ± 0.501 | 116.547 ± 6.947 | 22.741 ± 3.262 |
| ResNet18 | 6.864 ± 0.333 | 356.119 ± 5.185 | 51.971 ± 2.395 |
| MobileNetV3-Large | 4.937 ± 0.538 | 111.602 ± 5.011 | 22.799 ± 2.474 |
| EfficientNet-B0 | 5.527 ± 0.440 | 231.007 ± 15.781 | 42.198 ± 6.358 |
| RepViT-M0.9 | 6.077 ± 0.296 | 224.267 ± 3.868 | 36.980 ± 2.109 |
| GhostNet | 4.434 ± 0.423 | 100.990 ± 3.431 | 22.978 ± 2.760 |
| MobileNetV4-Small | 5.025 ± 0.063 | 70.495 ± 3.986 | 14.026 ± 0.685 |
| FastViT-T8 | 5.739 ± 0.609 | 192.564 ± 9.484 | 33.725 ± 2.037 |
| MobileViT-XXS | 4.931 ± 0.419 | 152.899 ± 8.269 | 31.282 ± 4.188 |
| Ju-LiteMobileAtt | 5.079 ± 0.464 | 126.500 ± 8.202 | 25.178 ± 3.819 |

## Measurement protocol

Each run processed the same 2,325 images in a fixed order. The measurement window covered image loading through classification output. Model loading, warm-up, separate timing of the forward pass, and writing results to disk took place outside this window. We recorded voltage and current on 12 onboard power management integrated circuit (PMIC) rails at approximately 4 Hz. At each sample, we calculated V × I for each rail and summed the results. We integrated power over time using the recorded timestamps and exact window boundaries, then divided total energy by 2,325 to obtain energy per image. Mean power equals total energy divided by run duration. The latency shown in the table equals run duration divided by the image count. Energy includes baseline consumption on the measured rails during processing. We did not measure total USB-C input power or upstream losses. The CSV files also report net energy after subtracting the baseline measured during the 30-second idle period of each run.

We verified all 50 runs by checking the path, label, and predicted class of each image against the FP32 reference outputs. For each seed, the new device run reproduced the corresponding historical FP32 classifications on the device. The longest interval between consecutive samples within the measurement windows was 0.302 seconds. No throttling or undervoltage flags were set at the start or end of any run.
