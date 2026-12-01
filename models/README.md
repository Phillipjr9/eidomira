# Model files

No model weights are redistributed with this repository, and `*.onnx` is
gitignored. Nothing here is required for the default `diagnostic` backend.

Place files here only when running `STUDIO_BACKEND=inswapper` outside Docker:

| File | Required | Notes |
| --- | --- | --- |
| `inswapper_128.onnx` | yes, for real swaps | Licensed InSwapper weights. Non-commercial unless separately licensed by the rights holder. |
| `face_parser.onnx` | no | 19-class face parser enabling occluder-preserving compositing (`app/compositor.py`). Without it, swapping runs with plain paste-back. |

The bundled Docker setup mounts `./licensed-models` at `/models` and points
`STUDIO_MODEL_PATH` / `STUDIO_PARSER_MODEL_PATH` there instead, so keep your
licensed weights in `licensed-models/` for the containerized path:

```bash
mkdir -p licensed-models
cp /path/to/inswapper_128.onnx licensed-models/
docker compose up --build
```

InsightFace's `buffalo_l` detection/recognition pack is not stored here either;
`FaceAnalysis` downloads it on first use, so the GPU worker needs outbound
network access at startup or a pre-baked image.
