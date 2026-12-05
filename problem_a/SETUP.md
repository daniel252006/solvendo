# Problem A — The Reconciler: Setup & Usage

## Runtime Requirements
- **Python 3.10+** on Linux (standard library only — **zero external packages** and **no internet access** required).
- The trained two-stage gradient-boosted model is compiled directly into pure Python (`src/model_scorer.py`), so `./run.sh` executes out of the box on any clean Linux environment.

## Running the Reconciler
```bash
chmod +x run.sh
./run.sh register_a.csv register_b.csv matches.csv