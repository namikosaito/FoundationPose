# FoundationPose model weights

Save the two pretrained model directories here, preserving the directory layout:

- `2023-10-28-18-33-37/config.yml`
- `2023-10-28-18-33-37/model_best.pth` (pose refiner)
- `2024-01-11-20-02-45/config.yml`
- `2024-01-11-20-02-45/model_best.pth` (pose scorer)

The repository's model loaders use `FOUNDATIONPOSE_WEIGHTS_DIR` when set. If unset, they use the legacy `weights/` directory when it exists, otherwise this `weights_local/` directory.

Official download instructions are in `../readme.md` under “Data prepare”. Do not commit the `.pth` checkpoint files.
