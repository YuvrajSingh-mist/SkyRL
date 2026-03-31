# Evaluation Results

**Dataset:** alphaXiv/page-labels (val split, 27100 samples)
**Models:** filter-2b, filter-4b, filter-2b-awq-int4, filter-4b-awq-int4

## Model: filter-2b

### Overall

| Loss | Avg Abs Dist |
|------|------|
| 2.8043 | 0.824 |

### Threshold 4

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 65.9% | 0.666 | 0.981 | 0.794 |

### Threshold 5

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 61.4% | 0.707 | 0.969 | 0.818 |

### Threshold 6

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 47.4% | 0.835 | 0.884 | 0.859 |

### Threshold 7

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 28.9% | 0.929 | 0.600 | 0.729 |

### Threshold 8

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 14.2% | 0.967 | 0.306 | 0.465 |

### Threshold 9

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 3.7% | 0.974 | 0.081 | 0.149 |

## Model: filter-4b

### Overall

| Loss | Avg Abs Dist |
|------|------|
| 1.1390 | 0.667 |

### Threshold 4

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 62.8% | 0.703 | 0.986 | 0.821 |

### Threshold 5

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 62.0% | 0.711 | 0.985 | 0.826 |

### Threshold 6

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 45.0% | 0.878 | 0.884 | 0.881 |

### Threshold 7

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 21.7% | 0.984 | 0.476 | 0.642 |

### Threshold 8

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 12.3% | 0.990 | 0.272 | 0.427 |

### Threshold 9

| %Pred1 | Precision | Recall | F1 |
|--------|-----------|--------|------|
| 3.2% | 0.993 | 0.071 | 0.132 |

