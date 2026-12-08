# Evaluation on ml-latest-small

100,004 ratings from 671 users on 9,066 movies, 1995-01-09 to 2016-10-16 (data fingerprint `bf992c3c646f2f49`). Each user's latest 20% of ratings were held out (20,256 ratings); a recommendation counts as a hit if the user rated it 4 stars or more. 658 users had at least one such movie and are scored. Hyperparameters were chosen on a validation split of the training data only.

![NDCG by model](ndcg.png)

| Model | NDCG@10 | 95% interval | Hit@10 | Recall@10 | Precision@10 | MRR | vs popularity | vs EASE |
|---|---:|---|---:|---:|---:|---:|---|---|
| Hybrid (CF + content) | **0.109** | 0.097 to 0.122 | 0.454 | 0.117 | 0.083 | 0.212 | +0.043 (+0.034 to +0.053) | +0.001 (-0.001 to +0.002) |
| EASE (linear autoencoder) | **0.108** | 0.097 to 0.121 | 0.454 | 0.115 | 0.082 | 0.214 | +0.043 (+0.033 to +0.052) | reference |
| Matrix factorization (ALS) | **0.101** | 0.089 to 0.112 | 0.445 | 0.110 | 0.077 | 0.199 | +0.035 (+0.025 to +0.045) | -0.008 (-0.014 to -0.001) |
| Item-to-item | **0.097** | 0.085 to 0.109 | 0.412 | 0.102 | 0.073 | 0.194 | +0.031 (+0.020 to +0.042) | -0.012 (-0.019 to -0.005) |
| Most popular | **0.066** | 0.056 to 0.075 | 0.302 | 0.070 | 0.050 | 0.135 | reference | -0.043 (-0.052 to -0.033) |
| Content (genres + tags) | **0.012** | 0.009 to 0.016 | 0.088 | 0.014 | 0.011 | 0.027 | -0.053 (-0.064 to -0.043) | -0.096 (-0.109 to -0.085) |

The difference columns are paired over the same users (mean difference in NDCG and its 95% bootstrap interval); an interval that includes zero means the two models cannot be told apart on this data.

Beyond accuracy:

![Accuracy versus novelty](tradeoff.png)

| Model | Catalogue coverage | Novelty (bits) | Genre diversity | Mean ratings of a recommended movie | Rarely rated liked movies found (of 1,753) |
|---|---:|---:|---:|---:|---:|
| Hybrid (CF + content) | 5.2% | 2.17 | 0.79 | 166 | 0.11% |
| EASE (linear autoencoder) | 5.5% | 2.19 | 0.79 | 164 | 0.00% |
| Matrix factorization (ALS) | 7.8% | 2.45 | 0.78 | 143 | 0.00% |
| Item-to-item | 5.3% | 2.30 | 0.80 | 151 | 0.00% |
| Most popular | 1.4% | 1.57 | 0.79 | 230 | 0.00% |
| Content (genres + tags) | 37.1% | 6.89 | 0.24 | 15 | 0.57% |

NDCG@10 by how many ratings the user had in training:

| Model | under 30 ratings (163 users) | 30 to 99 (275 users) | 100 or more (220 users) |
|---|---:|---:|---:|
| Hybrid (CF + content) | 0.109 | 0.093 | 0.129 |
| EASE (linear autoencoder) | 0.109 | 0.093 | 0.128 |
| Matrix factorization (ALS) | 0.100 | 0.087 | 0.119 |
| Item-to-item | 0.082 | 0.084 | 0.123 |
| Most popular | 0.062 | 0.049 | 0.090 |
| Content (genres + tags) | 0.006 | 0.007 | 0.023 |

Discovery: re-ranking EASE away from blockbusters (`score - delta x popularity`, both standardised):

| delta | NDCG@10 | Hit@10 | Novelty (bits) | Coverage | Mean ratings of a recommended movie |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.108 | 0.454 | 2.19 | 5.5% | 164 |
| 0.25 | 0.109 | 0.460 | 2.24 | 6.0% | 159 |
| 0.5 | 0.109 | 0.456 | 2.31 | 6.9% | 155 |
| 1 | 0.106 | 0.450 | 2.67 | 10.0% | 141 |
| 2 | 0.062 | 0.255 | 5.38 | 17.0% | 75 |

Chosen settings: content {'min_tag_movies': 2}; itemknn {'k': 400, 'shrink': 10.0}; als {'factors': 32, 'alpha': 0.5, 'reg': 5.0}; ease {'lam': 1000.0}; hybrid {'beta': 8.0, 'gamma': 0.5}.

Popularity scores 0.066: any model below that is worse than recommending the same best-sellers to everyone. Runtime 142 s.
