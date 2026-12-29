# Ablation report

## Validation (used for every choice)

| Stage | Search | Seeds | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | CIDEr gain | over |
|---|---|---|---|---|---|---|---|---|---|
| 0. Classic baseline, 30k images | beam5 | 3 | 0.6917 ± 0.0057 | 0.2794 ± 0.0039 | 0.2297 ± 0.0016 | 0.5090 ± 0.0028 | 0.8225 ± 0.0101 |  |  |
| 0. Classic baseline, 30k images | greedy | 3 | 0.6828 ± 0.0019 | 0.2485 ± 0.0021 | 0.2238 ± 0.0017 | 0.4987 ± 0.0019 | 0.7725 ± 0.0087 |  |  |
| 0.1 30k: ConvNeXt-B backbone | beam5 | 1 | 0.7499 | 0.3343 | 0.2614 | 0.5495 | 1.0570 | +0.2345 | s0_classic |
| 0.1 30k: ConvNeXt-B backbone | greedy | 1 | 0.7373 | 0.3032 | 0.2568 | 0.5385 | 0.9944 | +0.2219 | s0_classic |
| 0.2 30k: training recipe | beam5 | 3 | 0.7589 ± 0.0020 | 0.3472 ± 0.0007 | 0.2633 ± 0.0011 | 0.5569 ± 0.0012 | 1.0709 ± 0.0084 | +0.0139 | k1_backbone_30k |
| 0.2 30k: training recipe | greedy | 3 | 0.7448 ± 0.0007 | 0.3083 ± 0.0010 | 0.2559 ± 0.0012 | 0.5417 ± 0.0019 | 1.0005 ± 0.0079 | +0.0061 | k1_backbone_30k |
| 0.3 30k: two-layer attention LSTM | beam5 | 1 | 0.7648 | 0.3589 | 0.2703 | 0.5631 | 1.1177 | +0.0468 | k2_recipe_30k |
| 0.3 30k: two-layer attention LSTM | greedy | 1 | 0.7528 | 0.3236 | 0.2652 | 0.5518 | 1.0535 | +0.0530 | k2_recipe_30k |
| 0.3 30k: two-layer attention LSTM | tuned | 1 | 0.7620 | 0.3575 | 0.2734 | 0.5636 | 1.1247 |  |  |
| 0.5 30k: scheduled sampling | beam5 | 1 | 0.7686 | 0.3636 | 0.2701 | 0.5665 | 1.1202 | +0.0025 | k3_two_layer_30k |
| 0.5 30k: scheduled sampling | greedy | 1 | 0.7609 | 0.3261 | 0.2623 | 0.5510 | 1.0479 | -0.0056 | k3_two_layer_30k |
| 0.5 30k: scheduled sampling | tuned | 1 | 0.7667 | 0.3617 | 0.2754 | 0.5686 | 1.1355 | +0.0108 | k3_two_layer_30k |
| 1. Full training split | beam5 | 1 | 0.7068 | 0.3043 | 0.2408 | 0.5220 | 0.9008 | +0.0783 | s0_classic |
| 1. Full training split | greedy | 1 | 0.7022 | 0.2723 | 0.2354 | 0.5132 | 0.8587 | +0.0862 | s0_classic |
| 1.1 Improved model, all images | beam5 | 1 | 0.7805 | 0.3775 | 0.2864 | 0.5780 | 1.2052 | +0.3044 | s1_full_data |
| 1.1 Improved model, all images | greedy | 1 | 0.7758 | 0.3554 | 0.2853 | 0.5750 | 1.1862 | +0.3275 | s1_full_data |
| 1.1 Improved model, all images | tuned | 1 | 0.7793 | 0.3741 | 0.2892 | 0.5782 | 1.2203 |  |  |
| 1.2 Improved model + SCST, all images | beam5 | 1 | 0.8139 | 0.3911 | 0.2933 | 0.5923 | 1.3219 | +0.1167 | f1_strong_full |
| 1.2 Improved model + SCST, all images | greedy | 1 | 0.8101 | 0.3881 | 0.2933 | 0.5916 | 1.3221 | +0.1359 | f1_strong_full |
| 1.2 Improved model + SCST, all images | tuned | 1 | 0.8114 | 0.3888 | 0.2940 | 0.5920 | 1.3238 | +0.1035 | f1_strong_full |
| M. ConvNeXt-B, GRU, Bahdanau attention | beam5 | 1 | 0.7597 | 0.3439 | 0.2651 | 0.5547 | 1.0788 | +0.0079 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, Bahdanau attention | greedy | 1 | 0.7424 | 0.3086 | 0.2583 | 0.5402 | 1.0085 | +0.0080 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, Luong attention | beam5 | 1 | 0.7575 | 0.3436 | 0.2652 | 0.5555 | 1.0792 | +0.0083 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, Luong attention | greedy | 1 | 0.7399 | 0.3038 | 0.2593 | 0.5406 | 1.0145 | +0.0140 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, no attention | beam5 | 1 | 0.7384 | 0.3265 | 0.2541 | 0.5416 | 0.9944 | -0.0765 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, no attention | greedy | 1 | 0.7264 | 0.2917 | 0.2473 | 0.5278 | 0.9317 | -0.0688 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, Luong attention | beam5 | 1 | 0.7617 | 0.3451 | 0.2666 | 0.5579 | 1.0898 | +0.0189 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, Luong attention | greedy | 1 | 0.7411 | 0.3104 | 0.2603 | 0.5431 | 1.0208 | +0.0203 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, no attention | beam5 | 1 | 0.7347 | 0.3206 | 0.2489 | 0.5379 | 0.9683 | -0.1026 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, no attention | greedy | 1 | 0.7262 | 0.2870 | 0.2433 | 0.5257 | 0.9036 | -0.0969 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Bahdanau attention | beam5 | 1 | 0.7570 | 0.3453 | 0.2613 | 0.5545 | 1.0585 | -0.0124 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Bahdanau attention | greedy | 1 | 0.7451 | 0.3089 | 0.2549 | 0.5414 | 0.9894 | -0.0111 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Luong attention | beam5 | 1 | 0.7542 | 0.3391 | 0.2605 | 0.5515 | 1.0533 | -0.0176 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Luong attention | greedy | 1 | 0.7396 | 0.3021 | 0.2551 | 0.5381 | 0.9911 | -0.0094 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, no attention | beam5 | 1 | 0.7321 | 0.3165 | 0.2474 | 0.5345 | 0.9553 | -0.1156 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, no attention | greedy | 1 | 0.7226 | 0.2844 | 0.2414 | 0.5225 | 0.8935 | -0.1070 | k2_recipe_30k |
| M. ConvNeXt-L, LSTM, Bahdanau attention | beam5 | 1 | 0.7599 | 0.3451 | 0.2641 | 0.5572 | 1.0753 | +0.0044 | k2_recipe_30k |
| M. ConvNeXt-L, LSTM, Bahdanau attention | greedy | 1 | 0.7424 | 0.3060 | 0.2585 | 0.5430 | 1.0005 | +0.0000 | k2_recipe_30k |
| M. EfficientNetV2-L, LSTM, Bahdanau attention | beam5 | 1 | 0.7112 | 0.2982 | 0.2402 | 0.5223 | 0.9143 | -0.1566 | k2_recipe_30k |
| M. EfficientNetV2-L, LSTM, Bahdanau attention | greedy | 1 | 0.7113 | 0.2702 | 0.2354 | 0.5141 | 0.8666 | -0.1339 | k2_recipe_30k |
| M. InceptionV3, LSTM, Bahdanau attention | beam5 | 1 | 0.6932 | 0.2768 | 0.2286 | 0.5067 | 0.8240 | -0.2469 | k2_recipe_30k |
| M. InceptionV3, LSTM, Bahdanau attention | greedy | 1 | 0.6869 | 0.2476 | 0.2219 | 0.4972 | 0.7684 | -0.2321 | k2_recipe_30k |
| M. InceptionV3, LSTM, Luong attention | beam5 | 1 | 0.7017 | 0.2831 | 0.2340 | 0.5126 | 0.8606 | -0.2103 | k2_recipe_30k |
| M. InceptionV3, LSTM, Luong attention | greedy | 1 | 0.6834 | 0.2477 | 0.2279 | 0.4993 | 0.7943 | -0.2062 | k2_recipe_30k |
| M. InceptionV3, LSTM, no attention | beam5 | 1 | 0.6893 | 0.2771 | 0.2256 | 0.5055 | 0.8150 | -0.2559 | k2_recipe_30k |
| M. InceptionV3, LSTM, no attention | greedy | 1 | 0.6819 | 0.2416 | 0.2196 | 0.4922 | 0.7512 | -0.2493 | k2_recipe_30k |
| M. ResNet50, LSTM, Bahdanau attention | beam5 | 1 | 0.6963 | 0.2817 | 0.2293 | 0.5122 | 0.8260 | -0.2449 | k2_recipe_30k |
| M. ResNet50, LSTM, Bahdanau attention | greedy | 1 | 0.6825 | 0.2484 | 0.2229 | 0.4989 | 0.7642 | -0.2363 | k2_recipe_30k |
| M. ResNet50, LSTM, Luong attention | beam5 | 1 | 0.6970 | 0.2808 | 0.2307 | 0.5102 | 0.8400 | -0.2309 | k2_recipe_30k |
| M. ResNet50, LSTM, Luong attention | greedy | 1 | 0.6788 | 0.2458 | 0.2249 | 0.4974 | 0.7799 | -0.2206 | k2_recipe_30k |
| M. ResNet50, LSTM, no attention | beam5 | 1 | 0.6878 | 0.2742 | 0.2242 | 0.5036 | 0.7945 | -0.2764 | k2_recipe_30k |
| M. ResNet50, LSTM, no attention | greedy | 1 | 0.6756 | 0.2399 | 0.2192 | 0.4938 | 0.7414 | -0.2591 | k2_recipe_30k |

Measured on the 5000 images of the Karpathy val split with pycocoevalcap. Gain compares each row with the named experiment, using the same search.


### What the search adds

| Model | Greedy | Beam search 5 | Tuned beam search |
|---|---|---|---|
| 0. Classic baseline, 30k images | 0.7725 / 0.2485 | 0.8225 / 0.2794 |  |
| 0.1 30k: ConvNeXt-B backbone | 0.9944 / 0.3032 | 1.0570 / 0.3343 |  |
| 0.2 30k: training recipe | 1.0005 / 0.3083 | 1.0709 / 0.3472 |  |
| 0.3 30k: two-layer attention LSTM | 1.0535 / 0.3236 | 1.1177 / 0.3589 | 1.1247 / 0.3575 |
| 0.5 30k: scheduled sampling | 1.0479 / 0.3261 | 1.1202 / 0.3636 | 1.1355 / 0.3617 |
| 1. Full training split | 0.8587 / 0.2723 | 0.9008 / 0.3043 |  |
| 1.1 Improved model, all images | 1.1862 / 0.3554 | 1.2052 / 0.3775 | 1.2203 / 0.3741 |
| 1.2 Improved model + SCST, all images | 1.3221 / 0.3881 | 1.3219 / 0.3911 | 1.3238 / 0.3888 |
| M. ConvNeXt-B, GRU, Bahdanau attention | 1.0085 / 0.3086 | 1.0788 / 0.3439 |  |
| M. ConvNeXt-B, GRU, Luong attention | 1.0145 / 0.3038 | 1.0792 / 0.3436 |  |
| M. ConvNeXt-B, GRU, no attention | 0.9317 / 0.2917 | 0.9944 / 0.3265 |  |
| M. ConvNeXt-B, LSTM, Luong attention | 1.0208 / 0.3104 | 1.0898 / 0.3451 |  |
| M. ConvNeXt-B, LSTM, no attention | 0.9036 / 0.2870 | 0.9683 / 0.3206 |  |
| M. ConvNeXt-B, SimpleRNN, Bahdanau attention | 0.9894 / 0.3089 | 1.0585 / 0.3453 |  |
| M. ConvNeXt-B, SimpleRNN, Luong attention | 0.9911 / 0.3021 | 1.0533 / 0.3391 |  |
| M. ConvNeXt-B, SimpleRNN, no attention | 0.8935 / 0.2844 | 0.9553 / 0.3165 |  |
| M. ConvNeXt-L, LSTM, Bahdanau attention | 1.0005 / 0.3060 | 1.0753 / 0.3451 |  |
| M. EfficientNetV2-L, LSTM, Bahdanau attention | 0.8666 / 0.2702 | 0.9143 / 0.2982 |  |
| M. InceptionV3, LSTM, Bahdanau attention | 0.7684 / 0.2476 | 0.8240 / 0.2768 |  |
| M. InceptionV3, LSTM, Luong attention | 0.7943 / 0.2477 | 0.8606 / 0.2831 |  |
| M. InceptionV3, LSTM, no attention | 0.7512 / 0.2416 | 0.8150 / 0.2771 |  |
| M. ResNet50, LSTM, Bahdanau attention | 0.7642 / 0.2484 | 0.8260 / 0.2817 |  |
| M. ResNet50, LSTM, Luong attention | 0.7799 / 0.2458 | 0.8400 / 0.2808 |  |
| M. ResNet50, LSTM, no attention | 0.7414 / 0.2399 | 0.7945 / 0.2742 |  |

Each cell shows CIDEr / BLEU-4.


## Test (used at the end)

| Stage | Search | Seeds | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | CIDEr gain | over |
|---|---|---|---|---|---|---|---|---|---|
| 0. Classic baseline, 30k images | beam5 | 3 | 0.6948 ± 0.0037 | 0.2851 ± 0.0015 | 0.2306 ± 0.0006 | 0.5113 ± 0.0022 | 0.8372 ± 0.0049 |  |  |
| 0. Classic baseline, 30k images | greedy | 3 | 0.6831 ± 0.0016 | 0.2519 ± 0.0004 | 0.2247 ± 0.0007 | 0.4993 ± 0.0010 | 0.7803 ± 0.0043 |  |  |
| 0.1 30k: ConvNeXt-B backbone | beam5 | 1 | 0.7504 | 0.3341 | 0.2626 | 0.5484 | 1.0690 | +0.2318 | s0_classic |
| 0.1 30k: ConvNeXt-B backbone | greedy | 1 | 0.7371 | 0.3025 | 0.2580 | 0.5382 | 1.0042 | +0.2239 | s0_classic |
| 0.2 30k: training recipe | beam5 | 3 | 0.7585 ± 0.0013 | 0.3461 ± 0.0013 | 0.2628 ± 0.0012 | 0.5564 ± 0.0018 | 1.0795 ± 0.0079 | +0.0105 | k1_backbone_30k |
| 0.2 30k: training recipe | greedy | 3 | 0.7450 ± 0.0021 | 0.3094 ± 0.0016 | 0.2570 ± 0.0013 | 0.5434 ± 0.0011 | 1.0112 ± 0.0082 | +0.0070 | k1_backbone_30k |
| 0.3 30k: two-layer attention LSTM | beam5 | 1 | 0.7677 | 0.3601 | 0.2718 | 0.5656 | 1.1323 | +0.0528 | k2_recipe_30k |
| 0.3 30k: two-layer attention LSTM | greedy | 1 | 0.7544 | 0.3267 | 0.2662 | 0.5525 | 1.0759 | +0.0647 | k2_recipe_30k |
| 0.3 30k: two-layer attention LSTM | tuned | 1 | 0.7656 | 0.3579 | 0.2745 | 0.5655 | 1.1410 |  |  |
| 0.5 30k: scheduled sampling | beam5 | 1 | 0.7654 | 0.3581 | 0.2693 | 0.5648 | 1.1188 | -0.0135 | k3_two_layer_30k |
| 0.5 30k: scheduled sampling | greedy | 1 | 0.7629 | 0.3314 | 0.2654 | 0.5564 | 1.0766 | +0.0007 | k3_two_layer_30k |
| 0.5 30k: scheduled sampling | tuned | 1 | 0.7622 | 0.3527 | 0.2736 | 0.5652 | 1.1255 | -0.0155 | k3_two_layer_30k |
| 1. Full training split | beam5 | 1 | 0.7068 | 0.3081 | 0.2409 | 0.5220 | 0.9215 | +0.0843 | s0_classic |
| 1. Full training split | greedy | 1 | 0.7026 | 0.2806 | 0.2358 | 0.5151 | 0.8751 | +0.0948 | s0_classic |
| 1.1 Improved model, all images | beam5 | 1 | 0.7773 | 0.3770 | 0.2862 | 0.5777 | 1.2180 | +0.2965 | s1_full_data |
| 1.1 Improved model, all images | greedy | 1 | 0.7725 | 0.3540 | 0.2832 | 0.5737 | 1.1902 | +0.3151 | s1_full_data |
| 1.1 Improved model, all images | tuned | 1 | 0.7780 | 0.3715 | 0.2891 | 0.5799 | 1.2247 |  |  |
| 1.2 Improved model + SCST, all images | beam5 | 1 | 0.8138 | 0.3941 | 0.2935 | 0.5937 | 1.3321 | +0.1141 | f1_strong_full |
| 1.2 Improved model + SCST, all images | greedy | 1 | 0.8114 | 0.3919 | 0.2934 | 0.5930 | 1.3304 | +0.1402 | f1_strong_full |
| 1.2 Improved model + SCST, all images | tuned | 1 | 0.8121 | 0.3922 | 0.2940 | 0.5932 | 1.3327 | +0.1080 | f1_strong_full |
| M. ConvNeXt-B, GRU, Bahdanau attention | beam5 | 1 | 0.7596 | 0.3434 | 0.2650 | 0.5573 | 1.0959 | +0.0164 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, Bahdanau attention | greedy | 1 | 0.7453 | 0.3092 | 0.2598 | 0.5440 | 1.0283 | +0.0171 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, Luong attention | beam5 | 1 | 0.7583 | 0.3397 | 0.2655 | 0.5536 | 1.0842 | +0.0047 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, Luong attention | greedy | 1 | 0.7398 | 0.3060 | 0.2605 | 0.5417 | 1.0306 | +0.0194 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, no attention | beam5 | 1 | 0.7379 | 0.3263 | 0.2544 | 0.5419 | 1.0016 | -0.0779 | k2_recipe_30k |
| M. ConvNeXt-B, GRU, no attention | greedy | 1 | 0.7189 | 0.2851 | 0.2457 | 0.5256 | 0.9254 | -0.0858 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, Luong attention | beam5 | 1 | 0.7584 | 0.3440 | 0.2667 | 0.5573 | 1.0946 | +0.0151 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, Luong attention | greedy | 1 | 0.7406 | 0.3084 | 0.2614 | 0.5427 | 1.0369 | +0.0257 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, no attention | beam5 | 1 | 0.7317 | 0.3242 | 0.2485 | 0.5377 | 0.9792 | -0.1003 | k2_recipe_30k |
| M. ConvNeXt-B, LSTM, no attention | greedy | 1 | 0.7245 | 0.2850 | 0.2434 | 0.5271 | 0.9100 | -0.1012 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Bahdanau attention | beam5 | 1 | 0.7554 | 0.3430 | 0.2608 | 0.5548 | 1.0673 | -0.0122 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Bahdanau attention | greedy | 1 | 0.7442 | 0.3060 | 0.2548 | 0.5402 | 0.9973 | -0.0139 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Luong attention | beam5 | 1 | 0.7539 | 0.3394 | 0.2627 | 0.5526 | 1.0697 | -0.0098 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, Luong attention | greedy | 1 | 0.7381 | 0.3061 | 0.2566 | 0.5388 | 1.0054 | -0.0058 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, no attention | beam5 | 1 | 0.7303 | 0.3157 | 0.2486 | 0.5367 | 0.9702 | -0.1093 | k2_recipe_30k |
| M. ConvNeXt-B, SimpleRNN, no attention | greedy | 1 | 0.7185 | 0.2807 | 0.2407 | 0.5214 | 0.8877 | -0.1235 | k2_recipe_30k |
| M. ConvNeXt-L, LSTM, Bahdanau attention | beam5 | 1 | 0.7585 | 0.3431 | 0.2648 | 0.5564 | 1.0859 | +0.0064 | k2_recipe_30k |
| M. ConvNeXt-L, LSTM, Bahdanau attention | greedy | 1 | 0.7421 | 0.3080 | 0.2595 | 0.5428 | 1.0215 | +0.0103 | k2_recipe_30k |
| M. EfficientNetV2-L, LSTM, Bahdanau attention | beam5 | 1 | 0.7166 | 0.3055 | 0.2421 | 0.5257 | 0.9454 | -0.1341 | k2_recipe_30k |
| M. EfficientNetV2-L, LSTM, Bahdanau attention | greedy | 1 | 0.7112 | 0.2738 | 0.2354 | 0.5141 | 0.8794 | -0.1318 | k2_recipe_30k |
| M. InceptionV3, LSTM, Bahdanau attention | beam5 | 1 | 0.6973 | 0.2842 | 0.2297 | 0.5109 | 0.8446 | -0.2349 | k2_recipe_30k |
| M. InceptionV3, LSTM, Bahdanau attention | greedy | 1 | 0.6857 | 0.2511 | 0.2233 | 0.4978 | 0.7820 | -0.2292 | k2_recipe_30k |
| M. InceptionV3, LSTM, Luong attention | beam5 | 1 | 0.6990 | 0.2823 | 0.2325 | 0.5104 | 0.8643 | -0.2152 | k2_recipe_30k |
| M. InceptionV3, LSTM, Luong attention | greedy | 1 | 0.6802 | 0.2491 | 0.2271 | 0.4988 | 0.8022 | -0.2090 | k2_recipe_30k |
| M. InceptionV3, LSTM, no attention | beam5 | 1 | 0.6905 | 0.2838 | 0.2270 | 0.5078 | 0.8322 | -0.2473 | k2_recipe_30k |
| M. InceptionV3, LSTM, no attention | greedy | 1 | 0.6806 | 0.2436 | 0.2183 | 0.4940 | 0.7565 | -0.2547 | k2_recipe_30k |
| M. ResNet50, LSTM, Bahdanau attention | beam5 | 1 | 0.6984 | 0.2873 | 0.2307 | 0.5132 | 0.8438 | -0.2357 | k2_recipe_30k |
| M. ResNet50, LSTM, Bahdanau attention | greedy | 1 | 0.6850 | 0.2531 | 0.2240 | 0.5003 | 0.7751 | -0.2361 | k2_recipe_30k |
| M. ResNet50, LSTM, Luong attention | beam5 | 1 | 0.6995 | 0.2860 | 0.2328 | 0.5123 | 0.8615 | -0.2180 | k2_recipe_30k |
| M. ResNet50, LSTM, Luong attention | greedy | 1 | 0.6792 | 0.2526 | 0.2271 | 0.4994 | 0.7957 | -0.2155 | k2_recipe_30k |
| M. ResNet50, LSTM, no attention | beam5 | 1 | 0.6926 | 0.2872 | 0.2277 | 0.5098 | 0.8259 | -0.2536 | k2_recipe_30k |
| M. ResNet50, LSTM, no attention | greedy | 1 | 0.6805 | 0.2492 | 0.2207 | 0.4971 | 0.7587 | -0.2525 | k2_recipe_30k |

Measured on the 5000 images of the Karpathy test split with pycocoevalcap. Gain compares each row with the named experiment, using the same search.


### What the search adds

| Model | Greedy | Beam search 5 | Tuned beam search |
|---|---|---|---|
| 0. Classic baseline, 30k images | 0.7803 / 0.2519 | 0.8372 / 0.2851 |  |
| 0.1 30k: ConvNeXt-B backbone | 1.0042 / 0.3025 | 1.0690 / 0.3341 |  |
| 0.2 30k: training recipe | 1.0112 / 0.3094 | 1.0795 / 0.3461 |  |
| 0.3 30k: two-layer attention LSTM | 1.0759 / 0.3267 | 1.1323 / 0.3601 | 1.1410 / 0.3579 |
| 0.5 30k: scheduled sampling | 1.0766 / 0.3314 | 1.1188 / 0.3581 | 1.1255 / 0.3527 |
| 1. Full training split | 0.8751 / 0.2806 | 0.9215 / 0.3081 |  |
| 1.1 Improved model, all images | 1.1902 / 0.3540 | 1.2180 / 0.3770 | 1.2247 / 0.3715 |
| 1.2 Improved model + SCST, all images | 1.3304 / 0.3919 | 1.3321 / 0.3941 | 1.3327 / 0.3922 |
| M. ConvNeXt-B, GRU, Bahdanau attention | 1.0283 / 0.3092 | 1.0959 / 0.3434 |  |
| M. ConvNeXt-B, GRU, Luong attention | 1.0306 / 0.3060 | 1.0842 / 0.3397 |  |
| M. ConvNeXt-B, GRU, no attention | 0.9254 / 0.2851 | 1.0016 / 0.3263 |  |
| M. ConvNeXt-B, LSTM, Luong attention | 1.0369 / 0.3084 | 1.0946 / 0.3440 |  |
| M. ConvNeXt-B, LSTM, no attention | 0.9100 / 0.2850 | 0.9792 / 0.3242 |  |
| M. ConvNeXt-B, SimpleRNN, Bahdanau attention | 0.9973 / 0.3060 | 1.0673 / 0.3430 |  |
| M. ConvNeXt-B, SimpleRNN, Luong attention | 1.0054 / 0.3061 | 1.0697 / 0.3394 |  |
| M. ConvNeXt-B, SimpleRNN, no attention | 0.8877 / 0.2807 | 0.9702 / 0.3157 |  |
| M. ConvNeXt-L, LSTM, Bahdanau attention | 1.0215 / 0.3080 | 1.0859 / 0.3431 |  |
| M. EfficientNetV2-L, LSTM, Bahdanau attention | 0.8794 / 0.2738 | 0.9454 / 0.3055 |  |
| M. InceptionV3, LSTM, Bahdanau attention | 0.7820 / 0.2511 | 0.8446 / 0.2842 |  |
| M. InceptionV3, LSTM, Luong attention | 0.8022 / 0.2491 | 0.8643 / 0.2823 |  |
| M. InceptionV3, LSTM, no attention | 0.7565 / 0.2436 | 0.8322 / 0.2838 |  |
| M. ResNet50, LSTM, Bahdanau attention | 0.7751 / 0.2531 | 0.8438 / 0.2873 |  |
| M. ResNet50, LSTM, Luong attention | 0.7957 / 0.2526 | 0.8615 / 0.2860 |  |
| M. ResNet50, LSTM, no attention | 0.7587 / 0.2492 | 0.8259 / 0.2872 |  |

Each cell shows CIDEr / BLEU-4.

