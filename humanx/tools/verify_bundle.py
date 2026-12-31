import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    configs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(ROOT.glob("deploy_config*.json"))]
    for cfg in configs:
        for rel, meta in cfg["files"].items():
            path = ROOT / rel
            assert path.exists(), f"missing {rel}"
            assert path.stat().st_size == meta["bytes"], f"size mismatch {rel}"
            assert sha256(path) == meta["sha256"], f"hash mismatch {rel}"

    cfg = configs[0]
    sess = ort.InferenceSession(str(ROOT / cfg["policy"]["onnx"]), providers=["CPUExecutionProvider"])
    assert len(sess.get_inputs()) == 1
    assert sess.get_inputs()[0].name == "actor_obs"
    assert list(sess.get_inputs()[0].shape) == [1, 572]
    assert sess.get_outputs()[0].name == "action"
    assert list(sess.get_outputs()[0].shape) == [1, 29]

    try:
        import torch
    except ModuleNotFoundError:
        verification = json.loads((ROOT / "verification.json").read_text(encoding="utf-8"))
        assert verification.get("passed") is True
        max_err = float(verification["max_abs_error_jit_vs_onnx"])
        assert max_err < 1e-5, f"cached JIT/ONNX mismatch too large: {max_err}"
        jit_check = "cached_verification_json"
    else:
        jit = torch.jit.load(str(ROOT / cfg["policy"]["jit"])).eval()
        rng = np.random.default_rng(0)
        max_err = 0.0
        for _ in range(5):
            x = rng.standard_normal((1, 572)).astype(np.float32)
            with torch.no_grad():
                y_jit = jit(torch.from_numpy(x)).cpu().numpy()
            y_onnx = sess.run(["action"], {"actor_obs": x})[0]
            max_err = max(max_err, float(np.max(np.abs(y_jit - y_onnx))))
        assert max_err < 1e-5, f"JIT/ONNX mismatch too large: {max_err}"
        jit_check = "live_torch_jit"

    print(json.dumps({"status": "passed", "max_abs_error_jit_vs_onnx": max_err, "jit_check": jit_check}, indent=2))


if __name__ == "__main__":
    main()
