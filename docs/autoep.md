# AutoEP comparison

[Back to RULER](../README.md)

We thank the AutoEP authors for sharing their [code on GitHub](https://github.com/YiZheZhang12/AutoEP).
Integrating the full AutoEP workflow into our framework was challenging,
so we compare RULER directly with the 30-run averages reported in the
[AutoEP paper](#reference). Each study measured runtime on its own hardware.
**AutoEP-Rep.** in the [main results](../README.md#results) refers to our
implementation of the published method.

[![Comparison with published AutoEP results](autoep.png)](autoep.png)

## TSP: GA + 2-opt

We report results on the same five TSPLIB instances as AutoEP.

| Run | Instances processed | Evaluations per candidate per round |
| --- | --- | ---: |
| RULER-8 | All 63 in benchmark order, reporting the five shared instances | 120 |
| RULER-16 | Only the five shared instances, in table order | 240 |

## CVRP: PSO

AutoEP reports CVRP results by problem size. We match those sizes with
11 CVRPLIB instances, then average the five group means with equal weight.

- **RULER-8** runs eight rounds of PSO with budgeted ILS.
- **RULER-8 with 2opt** uses AutoEP's PSO implementation and particle updates.
  For each size, we report the configuration with the lowest group mean gap,
  breaking ties by runtime.
- **RULER-8+ILS** adds an independent 5,000-iteration ILS run after RULER-8.
  We keep the better feasible solution and count the time for both stages.

| Size group | CVRPLIB instances |
| ---: | :-- |
| 20 | P-n21-k2, E-n22-k4 |
| 50 | B-n50-k7, E-n51-k5 |
| 100 | M-n101-k10, X-n101-k25 |
| 200 | M-n200-k17, X-n200-k36 |
| 500 | X-n491-k59, X-n502-k39, X-n513-k21 |

The recorded model ID for both TSP runs and the CVRP RULER-8 run is
`qwen3-8b-local`. The [quick start](../README.md#quick-start) uses Qwen3-4B-AWQ.

## Reference

Zhenxing Xu, Yizhe Zhang, Weidong Bao, Hao Wang, Ming Chen, Haoran Ye,
Wenzheng Jiang, Hui Yan, and Ji Wang.
[AutoEP: LLMs-Driven Automation of Hyperparameter Evolution for Metaheuristic Algorithms](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e2c33c1753e1f1924f5560b11fc4444f-Abstract-Conference.html).
*International Conference on Learning Representations (ICLR)*, 2026.
