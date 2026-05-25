# PT-MERGE

Code for merging monolingual HPLT language models and evaluating the merged models on multilingual benchmarks.

## Setup

```bash
uv sync               # install deps via uv (see pyproject.toml)
# or: pip install -r requirements.txt
# for merging: pip install -r merge-requirements.txt
echo "hf_..." > token  # HF token needed for model downloads
```

## 1. Merging

Generate mergekit YAML configs (if needed):
```bash
bash merging/gen_configs.sh
```

Run all merges as a SLURM array (bilateral lang-pair merges):
```bash
bash batch_merge.sh
```

Or run individual merges manually (alternative methods, N-way spectrum, etc.):
```bash
bash run_all_merges.sh
```

Merged models are saved to `models/merged-<langs>-checkpoints/`.

Upload to HF after merging:
```bash
python upload_models.py --model merged-10-checkpoints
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

HF models with specific revisions:
```bash
bash infer_hf_array.sh
```

Results land in `results/`.

## 3. MultiBLiMP

Download data first:
```bash
python multiblimp/download_data.py
```

Run evals (HF models by default, `--local` for local checkpoints):
```bash
python multiblimp/run_mb.py --model_langs eng fra
python multiblimp/run_mb.py --local --matrix         # all bilateral pairs
python multiblimp/run_mb.py --local --spectrum        # N-way spectrum
```

Or via SLURM:
```bash
bash meta_run_mb.sh --merged    # local merged models
bash meta_run_mb.sh --hplt      # HF monolingual models
bash run_mb.sh                  # array job over model langs
```

Results in `multiblimp/results/`.

## 4. Analysis

Weight-space and CKA similarity between monolingual models:
```bash
python analysis/model_similarity.py --pairs multiblimp/pairs.txt
python analysis/model_similarity.py --pairs multiblimp/pairs.txt --cka --cka_numerals
```

Output: `analysis/similarity_results.json`

