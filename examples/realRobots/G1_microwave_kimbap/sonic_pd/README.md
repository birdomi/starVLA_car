# SONIC PD loss pilot

The experiment uses the 0901 Revo2 export and the Kimbap Cosmos checkpoint with the separate `joint` head. It learns a correction to each 100-tick chunk of body positions and relative root rotations. The original VLA and both SONIC networks are frozen. The sole objective is the Huber loss between SONIC PD target angles and the recorded 29 body position commands over the first 55 ticks. The remaining 45 ticks supply the encoder's lookahead. Recorded sensor and command histories condition the decoder during training. The FSQ uses the deployed quantization in the forward pass and a straight-through gradient.

Run from the repository root with the StarVLA environment. Use the 1762-input encoder and 994-input decoder from the SONIC release paired with the Kimbap checkpoint. The checkpoint's run folder should include its config and dataset statistics.

```bash
D=examples/realRobots/G1_microwave_kimbap
PYTHONPATH=. python "$D/sonic_pd/frozen_sonic.py" \
  --encoder "$SONIC_DIR/model_encoder.onnx" --decoder "$SONIC_DIR/model_decoder.onnx" \
  --output "$OUT/sonic_g1_weights.pt"

PYTHONPATH=. python "$D/sonic_pd/train.py" \
  --checkpoint "$KIMBAP_CHECKPOINT" --base-model "$COSMOS_EDGE_DIR" \
  --dataset "$DATA_0901" --sonic-weights "$OUT/sonic_g1_weights.pt" --output "$OUT"
```

The exporter uses the Python `onnx` package. The training defaults are 64 train windows, 16 validation windows, and 250 updates on one GPU. The output directory holds held-out PD metrics, the feature cache, and the learned readout checkpoint with its base-checkpoint reference.

The hand conversion can be inspected separately with original cameras, converted commands and measured joints. The 0901 code marks mode 3 as unavailable. The renderer uses OpenCV, FFmpeg and Noto Sans CJK fonts.

```bash
python "$D/legacy_revo2/render_comparison.py" kimbap --data-root "$DATA_ROOT" --output "$VIZ_OUT"
python "$D/legacy_revo2/render_comparison.py" 0901 --data-root "$DATA_ROOT" --output "$VIZ_OUT"
```
