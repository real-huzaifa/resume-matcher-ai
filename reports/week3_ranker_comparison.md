# Week 3: keyword baseline vs hybrid matcher

### All 12 jobs, 120 pairs

| Ranker | Precision@5 | NDCG@10 | NDCG@5 | Hard negatives in top 3 |
|---|---|---|---|---|
| Baseline (keyword overlap) | 0.806 | 0.930 | 0.867 | 8.3% |
| Text similarity only (TF-IDF) | 0.783 | 0.909 | 0.830 | 13.3% |
| Normalized skill overlap only | 0.854 | 0.973 | 0.933 | 3.1% |
| Hybrid without related-skill credit | 0.917 | 0.975 | 0.950 | 0.0% |
| **Hybrid matcher** | **0.917** | **0.976** | **0.953** | **0.0%** |

### Holdout only (8 jobs)

| Ranker | Precision@5 | NDCG@10 | NDCG@5 | Hard negatives in top 3 |
|---|---|---|---|---|
| Baseline (keyword overlap) | 0.810 | 0.928 | 0.871 | 12.5% |
| Text similarity only (TF-IDF) | 0.775 | 0.928 | 0.850 | 10.0% |
| Normalized skill overlap only | 0.852 | 0.979 | 0.940 | 4.6% |
| Hybrid without related-skill credit | 0.925 | 0.986 | 0.966 | 0.0% |
| **Hybrid matcher** | **0.925** | **0.986** | **0.969** | **0.0%** |

### Dev (4 jobs)

| Ranker | Precision@5 | NDCG@10 | NDCG@5 | Hard negatives in top 3 |
|---|---|---|---|---|
| Baseline (keyword overlap) | 0.800 | 0.935 | 0.858 | 0.0% |
| Text similarity only (TF-IDF) | 0.800 | 0.871 | 0.792 | 20.0% |
| Normalized skill overlap only | 0.858 | 0.962 | 0.920 | 0.0% |
| Hybrid without related-skill credit | 0.900 | 0.952 | 0.919 | 0.0% |
| **Hybrid matcher** | **0.900** | **0.955** | **0.921** | **0.0%** |

### Per job

| Job | Family | Baseline P@5 | Hybrid P@5 | Baseline NDCG@10 | Hybrid NDCG@10 |
|---|---|---|---|---|---|
| Junior Machine Learning Engineer | AI/ML | 0.73 | 0.80 | 0.927 | 0.991 |
| Node.js Backend Engineer | Backend | 0.80 | 0.80 | 0.983 | 0.990 |
| Senior Frontend Engineer | Frontend | 0.80 | 1.00 | 0.919 | 0.967 |
| Junior Data Analyst | Data | 0.87 | 1.00 | 0.911 | 0.871 |
| NLP Engineer | AI/ML | 0.85 | 1.00 | 0.966 | 0.997 |
| Senior Machine Learning Engineer | AI/ML | 0.80 | 0.80 | 0.929 | 0.989 |
| Junior Python Backend Developer | Backend | 0.76 | 1.00 | 0.966 | 0.964 |
| Senior Python Backend Engineer | Backend | 1.00 | 1.00 | 0.980 | 0.995 |
| Junior React Developer | Frontend | 0.70 | 0.80 | 0.789 | 0.964 |
| Vue.js Frontend Engineer | Frontend | 0.80 | 0.80 | 0.843 | 0.985 |
| Data Engineer | Data | 0.70 | 1.00 | 0.971 | 0.997 |
| Senior Data Analyst | Data | 0.87 | 1.00 | 0.979 | 0.999 |
