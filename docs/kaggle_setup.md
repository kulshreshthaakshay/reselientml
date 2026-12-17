# Kaggle dual-GPU verification

1. Upload the repository as a private notebook input without run directories, virtual environments or caches. Open [the quickstart](../notebooks/kaggle_quickstart.ipynb), choose GPU T4 x2 and set the source folder in its first code cell.
2. Check that PyTorch sees two CUDA devices and supports NCCL. Keep the notebook's CUDA-enabled PyTorch. The notebook copies the project into a writable folder, installs it editable without replacing dependencies and checks PyYAML and NumPy.
3. Enable internet for the small corpus, or use a previously downloaded byte-identical Tiny Shakespeare input. The notebook uses /kaggle/working as its current directory.
4. Run the quick profile with explicit FP16 and two workers. Each invocation uses a subprocess, avoiding process-group state in the notebook kernel. Check both rank files, peak allocated bytes, the resolved NCCL backend and validation results.
5. Run the scheduled crash and NaN trials. Check the command ledger, the exit logs, the new generation, CHECKPOINT_RESTORED and the next successful update. Inspect retained checksums and replayed sample IDs. If pytest is installed, run the GPU tests from the project directory with `python -m pytest -m gpu -q -rs`.
6. For a longer study, calibrate the standard profile with two ranks and target 480 seconds. Review the written configuration and leave room for overhead. Hardware-specific throughput and exact GPU replay require measurement.
7. Export the zip before the temporary session and local storage disappear. Respect session and accelerator limits. This is a notebook experiment only.
