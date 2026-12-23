"""Write the policy as the same kind of ONNX file the Pi runtime already loads.

Contract (checked against upstream's BEST_WALK_ONNX_2.onnx): input "obs" [batch, 101]
float32, output "continuous_actions" [batch, 14] = tanh(mean action), observation
normalization baked in, opset 11, IR version 6, so onnxruntime 1.18 on the Pi loads it.

The graph is built node by node with onnx.helper rather than torch.onnx.export, so
it doesn't change when PyTorch's exporter does.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

OPSET = 11
IR_VERSION = 6


def export_onnx(actor, obs_norm, path: Path) -> Path:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    linears = [m for m in actor.net if hasattr(m, "weight")]
    act = actor.act_size
    mean = obs_norm.mean.astype(np.float32)
    std = obs_norm.std.astype(np.float32)
    inits = [numpy_helper.from_array(mean[None], "obs_mean"),
             numpy_helper.from_array(std[None], "obs_std")]
    nodes = [helper.make_node("Sub", ["obs", "obs_mean"], ["x_c"]),
             helper.make_node("Div", ["x_c", "obs_std"], ["h0"])]
    x = "h0"
    for i, lin in enumerate(linears):
        w = lin.weight.detach().cpu().numpy().astype(np.float32)
        b = lin.bias.detach().cpu().numpy().astype(np.float32)
        last = i == len(linears) - 1
        if last:  # keep only the mean half of the output
            w, b = w[:act], b[:act]
        inits += [numpy_helper.from_array(w.T.copy(), f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        nodes += [helper.make_node("MatMul", [x, f"w{i}"], [f"mm{i}"]),
                  helper.make_node("Add", [f"mm{i}", f"b{i}"], [f"z{i}"])]
        if last:
            nodes.append(helper.make_node("Tanh", [f"z{i}"], ["continuous_actions"]))
        else:  # swish
            nodes += [helper.make_node("Sigmoid", [f"z{i}"], [f"s{i}"]),
                      helper.make_node("Mul", [f"z{i}", f"s{i}"], [f"h{i + 1}"])]
            x = f"h{i + 1}"
    graph = helper.make_graph(
        nodes, "duck_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", mean.shape[0]])],
        [helper.make_tensor_value_info("continuous_actions", TensorProto.FLOAT, ["batch", act])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              producer_name="rl-duck duckgym")
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model)
    path = Path(path)
    tmp = path.with_suffix(".onnx.tmp")
    onnx.save(model, str(tmp))
    tmp.replace(path)
    return path


def check_onnx(path: Path, actor=None, obs_norm=None, n: int = 256) -> float:
    """Check the contract, and that ONNX matches the PyTorch policy. Returns max abs error."""
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(path))
    assert model.ir_version <= 10, f"IR version {model.ir_version} is too new for the Pi"
    assert model.opset_import[0].version == OPSET
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (inp,), (out,) = sess.get_inputs(), sess.get_outputs()
    assert inp.name == "obs" and inp.shape[-1] == 101, inp
    assert out.name == "continuous_actions" and out.shape[-1] == 14, out
    single = sess.run(None, {"obs": np.zeros((1, 101), np.float32)})[0]
    assert single.shape == (1, 14)
    if actor is None:
        return 0.0
    import torch

    rng = np.random.default_rng(0)
    obs = (obs_norm.mean + obs_norm.std * rng.standard_normal((n, 101))).astype(np.float32)
    got = sess.run(None, {"obs": obs})[0]
    m, s = obs_norm.torch()
    with torch.no_grad():
        loc, _ = actor((torch.from_numpy(obs) - m) / s)
        want = torch.tanh(loc).numpy()
    return float(np.abs(got - want).max())
