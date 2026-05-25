# PT-MERGE

Code for merging monolingual HPLT language models and evaluating the merged models on multilingual benchmarks.

## Setup

```bash
pip install -r requirements.txt
echo "hf_..." > token  # HF token needed for model downloads
```

## 1. Merging

Generate mergekit YAML configs (if needed):
```bash
bash merging/gen_configs.sh
```
Run individual merges manually (alternative methods, N-way spectrum, etc.):
```bash
bash run_all_merges.sh
```

## 2. Lighteval evals

Single model:
```bash
bash infer.sh -m <model_path> -t all -l all
```

SLURM array over a list of local models (one path per line in a job list):
```bash
bash submit_evals.sh   # edit HF_MODELS / LOCAL_CHECKPOINT_ROOTS inside first
```

Results land in `results/`.

## 3. MultiBLiMP

Download data first:
```bash
python multiblimp/download_data.py
```

Run on SLURM:
```bash
bash run_mb.sh                  # array job over model langs
```
Results in `multiblimp/results/`.

## 4. Analysis

Weight-space and CKA similarity between monolingual models:
```bash
python analysis/model_similarity.py --pairs multiblimp/pairs.txt
python analysis/model_similarity.py --pairs multiblimp/pairs.txt --cka 
```

Output: `analysis/similarity_results.json`

