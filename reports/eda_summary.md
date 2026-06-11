# Crop and Weed Detection Dataset EDA Summary

- **Total Images**: 1300
- **Total Bounding Boxes**: 2072

## Split Distribution:
| split   |   count |
|:--------|--------:|
| train   |     909 |
| test    |     196 |
| valid   |     195 |

## Class Instance Counts:
| class_name   |   count |
|:-------------|--------:|
| crop         |    1212 |
| weed         |     860 |

## Bounding Box Statistics:
|       |       width |      height |          area |   aspect_ratio |
|:------|------------:|------------:|--------------:|---------------:|
| count | 2072        | 2072        | 2072          |    2072        |
| mean  |    0.509267 |    0.461111 |    0.312068   |       1.14609  |
| std   |    0.311523 |    0.282158 |    0.278068   |       0.390113 |
| min   |    0.041016 |    0.037109 |    0.00176242 |       0.230936 |
| 25%   |    0.181153 |    0.191406 |    0.0297603  |       0.912037 |
| 50%   |    0.554688 |    0.470703 |    0.268774   |       1.07866  |
| 75%   |    0.783203 |    0.675781 |    0.528594   |       1.33958  |
| max   |    0.998047 |    0.998047 |    0.9883     |       3.97344  |
