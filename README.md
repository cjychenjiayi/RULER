<p align="center">
  <img src="docs/ruler.svg" width="242" alt="RULER">
</p>

<h2 align="center">Reasoning from Trials to Transferable Rules<br>for Finite-Budget Online Algorithm Configuration</h2>

<p align="center">
  <strong>Jiayi Chen</strong> &nbsp;·&nbsp; <strong>Zhuo Li</strong> &nbsp;·&nbsp; <strong>Guangxu Zhu</strong><br>
  The Chinese University of Hong Kong, Shenzhen<br>
  Shenzhen Research Institute of Big Data, Shenzhen, China
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/experiments.md">Experiments</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/autoep.md">AutoEP comparison</a>
</p>

**RULER** (Rule-guided Updating through Local Experimental Reasoning) turns
configuration trials into transferable tuning rules for finite-budget online
algorithm configuration.

**From trials to rules.** We represent reusable tuning knowledge as contextual,
falsifiable edit–response rules that specify when a parameter edit may apply,
what solver response it should produce, and what evidence supports or
contradicts that expectation.

**From rules to experiments.** On a new instance, RULER reassesses retrieved
rules against the current solver state. An LLM plans targeted trials to test
rule predictions, refine promising edits, distinguish competing explanations,
or explore alternatives.

[![RULER: rule induction, contextual assessment and experiment planning](docs/overview.png)](docs/overview.png)

## Quick start

Use Python 3.11 and an NVIDIA GPU. Download [Qwen3-4B-AWQ](https://huggingface.co/Qwen/Qwen3-4B-AWQ)
and replace `/path/to/Qwen3-4B-AWQ` below with its local directory.
Open two terminals in the repository root.

**Terminal 1: Start the model server.**

```bash
python3.11 -m venv .venv-service
.venv-service/bin/python -m pip install -r requirements/service.txt
.venv-service/bin/python serve.py --weights /path/to/Qwen3-4B-AWQ --gpu 0
```

**Terminal 2: Run and verify a TSP GA example once the server is ready.**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONHASHSEED=0
python run.py tsp_ga --limit 4 --output runs/example
python verify.py runs/example
```

`verify.py` recomputes tour lengths and reports the mean reference gap.
The [trial records and model responses](docs/experiments.md#output-files)
are in `runs/example/`.

**Run all four problem–solver settings.**

```bash
python run.py all --output runs/main
python verify.py runs/main/*
```

## Results

RULER achieves the lowest mean reference gap in all four settings, with an
average **10.7%** relative gap reduction over the strongest baseline in each
setting. The table reports reference gap (%) and end-to-end runtime (s).

[![Mean reference gap and runtime for the four solver settings](docs/results.png)](docs/results.png)

<details>
<summary>Follow-up results with the updated RULER implementation</summary>

| Mean reference gap (%) | TSP GA + 2-opt | TSP SA | CVRP PSO + ILS | CVRP SA + ILS | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper | 0.620 | 4.027 | 1.951 | **1.546** | 2.036 |
| Updated RULER (seed 0) | **0.619** | **3.719** | **1.572** | 1.552 | **1.865** |

</details>

### AutoEP comparison

We compare RULER with the results reported by
[Xu et al. (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e2c33c1753e1f1924f5560b11fc4444f-Abstract-Conference.html)
on the same five TSP instances and on [size-matched CVRPLIB instances](docs/autoep.md).
We thank the AutoEP authors for sharing their [code on GitHub](https://github.com/YiZheZhang12/AutoEP).

[![Comparison with published AutoEP results](docs/autoep.png)](docs/autoep.png)
