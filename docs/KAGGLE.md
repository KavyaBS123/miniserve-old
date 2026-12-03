# Running the GPU parts on Kaggle (free T4)

The Mac/CI suite skips everything that needs CUDA + Triton. These steps run it.

## One-time setup
1. kaggle.com, then Settings: verify your phone number (needed for GPU and internet).
2. Create a Notebook. In the right panel, Settings: **Accelerator: GPU T4 x2** (we use one
   GPU) and **Internet: On**.

## Getting the code onto Kaggle
Pick one:
- **GitHub:** push this repo, then in a cell run `!git clone https://github.com/<you>/miniserve /kaggle/working/miniserve`
- **Zip upload (no GitHub needed):** on your machine run `make kaggle-zip`, upload
  `dist/miniserve.zip` as a private Kaggle Dataset, attach it to the notebook, then:
  `!cp -r /kaggle/input/<dataset>/miniserve /kaggle/working/miniserve`
  (`/kaggle/input` is read-only, so the copy is required.)

## Run
```
!cd /kaggle/working/miniserve && bash scripts/kaggle_gpu_check.sh
```
This runs the Triton kernel tests, the full CPU suite, and the fp16 HF parity test for
Qwen2.5-0.5B and 1.5B (20 prompts, 64 greedy tokens). The log and JUnit XML go to
`bench/results/gpu_check_<time>_<git hash>.*`. Download that folder from the notebook's
Output panel and commit it, so every claim in PROGRESS.md points to a file.

## Benchmarks (M6)

After the GPU check passes, in the same notebook:
```
!cd /kaggle/working/miniserve && QUICK=1 bash scripts/kaggle_bench.sh   # ~20 min smoke test
!cd /kaggle/working/miniserve && bash scripts/kaggle_bench.sh           # full run, ~3-4 h
```
Order: MiniServe (main config, 3 ablations, spec off/k=2/4/6, spec_check, profile) first,
then it installs the pinned vLLM (`bench/requirements-vllm.txt`), which replaces torch,
and runs vLLM with and without CUDA graphs. Finally it writes the plots
(`docs/figures/`) and the tables in `docs/RESULTS.md`.

For long runs, use **Save Version -> Save & Run All (Commit)** so the run continues after
you close the tab (sessions are limited to about 12 h). Then download `bench/results/`,
`docs/figures/` and `docs/RESULTS.md` from the Output tab, copy them into the repo and commit.
