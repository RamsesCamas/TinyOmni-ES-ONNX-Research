"""Pasos 2.1 y 2.2: embed_tokens.onnx e image_encoder.onnx.

- embed_tokens.onnx: el embed_tokens_q4 de onnx-community sin cambios. El paso 1.1 probó que los embeddings
  de TinyOmni son idénticos a los de la base; solo cambia el nombre del archivo de datos.
- image_encoder.onnx: preproceso + vision_encoder_q4 de onnx-community (el ViT también es idéntico, paso 1.1).
  Preproceso: entrada RGB uint8 [1,448,448,3] (NHWC) → (x−127.5)/127.5 (el rescale+normalize fusionado de
  Qwen2VLImageProcessorFast con media y desviación de 0.5) → parches en el orden del procesador, con el frame
  duplicado (temporal_patch_size=2) → pixel_values [784,1536]. image_grid_thw es una constante [[1,28,28]].
  Arreglo sin efecto numérico: se quitan de graph.input los initializers que onnx-community declaró también
  como entradas, y se deduplican los initializers repetidos conservando el último, que es el que usa ORT.
  ORT advertía de ambos.

Verificación (escribe reports/24_image_embed.md):
- pixel_values del grafo contra los de Qwen2VLImageProcessorFast en las 10 imágenes de work/preguntar_cmp.
- image_features ONNX q4 contra get_image_features de PyTorch fp32.
- embed_tokens ONNX q4 contra el nn.Embedding de PyTorch.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OC_ONNX, PKG_ONNX, REPORTS, WORK  # noqa: E402

OPSET = [helper.make_opsetid("", 21), helper.make_opsetid("com.microsoft", 1)]


def preproc_graph() -> onnx.ModelProto:
    c = lambda name, arr: numpy_helper.from_array(np.asarray(arr), name)  # noqa: E731
    inits = [
        c("pp_mean", np.array(127.5, np.float32)), c("pp_std", np.array(127.5, np.float32)),
        c("pp_shape9", np.array([1, 2, 3, 14, 2, 16, 14, 2, 16], np.int64)),
        c("pp_shape_out", np.array([784, 1536], np.int64)),
        c("pp_axes1", np.array([1], np.int64)),
    ]
    nodes = [
        helper.make_node("Cast", ["image"], ["pp_f"], to=TensorProto.FLOAT),
        helper.make_node("Sub", ["pp_f", "pp_mean"], ["pp_c"]),
        helper.make_node("Div", ["pp_c", "pp_std"], ["pp_n"]),
        helper.make_node("Transpose", ["pp_n"], ["pp_chw"], perm=[0, 3, 1, 2]),  # [1,3,448,448]
        helper.make_node("Unsqueeze", ["pp_chw", "pp_axes1"], ["pp_t1"]),  # [1,1,3,448,448]
        helper.make_node("Concat", ["pp_t1", "pp_t1"], ["pp_t2"], axis=1),  # [1,2,3,448,448]
        # (grid_t·B=1, tps=2, C=3, gh/m=14, m=2, p=16, gw/m=14, m=2, p=16)
        helper.make_node("Reshape", ["pp_t2", "pp_shape9"], ["pp_r9"]),
        # → (grid_t, gh/m, gw/m, m_h, m_w, C, tps, p_h, p_w): mismo orden que permute(0,1,4,7,5,8,3,2,6,9) de HF
        helper.make_node("Transpose", ["pp_r9"], ["pp_p9"], perm=[0, 3, 6, 4, 7, 2, 1, 5, 8]),
        helper.make_node("Reshape", ["pp_p9", "pp_shape_out"], ["pixel_values"]),
        helper.make_node("Constant", [], ["image_grid_thw"],
                         value=numpy_helper.from_array(np.array([[1, 28, 28]], np.int64))),
    ]
    g = helper.make_graph(nodes, "tinyomni_image_preproc",
                          [helper.make_tensor_value_info("image", TensorProto.UINT8, [1, 448, 448, 3])],
                          [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [784, 1536]),
                           helper.make_tensor_value_info("image_grid_thw", TensorProto.INT64, [1, 3])],
                          inits)
    return helper.make_model(g, opset_imports=OPSET, ir_version=10)


def clean_vision(m: onnx.ModelProto) -> tuple[onnx.ModelProto, list[str]]:
    notes = []
    g = m.graph
    last = {}
    for i in g.initializer:
        last[i.name] = i
    dups = len(g.initializer) - len(last)
    if dups:
        seen = {}
        for i in g.initializer:
            seen.setdefault(i.name, []).append(numpy_helper.to_array(i))
        same = all(all(np.array_equal(v[0], x) for x in v[1:]) for v in seen.values() if len(v) > 1)
        keep = list(last.values())
        del g.initializer[:]
        g.initializer.extend(keep)
        notes.append(f"initializers duplicados eliminados: {dups} (contenido idéntico entre copias: {same})")
    init_names = set(last)
    ins = [x for x in g.input if x.name not in init_names]
    removed = len(g.input) - len(ins)
    del g.input[:]
    g.input.extend(ins)
    notes.append(f"entradas que eran initializers, quitadas de graph.input: {removed}")
    return m, notes


def main():
    log = ["# 2.1–2.2 embed_tokens.onnx e image_encoder.onnx", ""]
    PKG_ONNX.mkdir(parents=True, exist_ok=True)

    # --- embed_tokens ---
    emb = onnx.load(str(OC_ONNX / "embed_tokens_q4.onnx"))
    for f in PKG_ONNX.glob("embed_tokens.onnx*"):
        f.unlink()
    onnx.save_model(emb, str(PKG_ONNX / "embed_tokens.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="embed_tokens.onnx_data", size_threshold=1024)

    # --- image_encoder ---
    vis = onnx.load(str(OC_ONNX / "vision_encoder_q4.onnx"))
    vis, notes = clean_vision(vis)
    log += [f"- vision_encoder_q4: {n}" for n in notes]
    pre = preproc_graph()
    merged = onnx.compose.merge_models(pre, vis, io_map=[("pixel_values", "pixel_values"),
                                                         ("image_grid_thw", "image_grid_thw")])
    for f in PKG_ONNX.glob("image_encoder.onnx*"):
        f.unlink()
    onnx.save_model(merged, str(PKG_ONNX / "image_encoder.onnx"), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="image_encoder.onnx_data", size_threshold=1024)

    so = ort.SessionOptions()
    s_img = ort.InferenceSession(str(PKG_ONNX / "image_encoder.onnx"), so, providers=["CPUExecutionProvider"])
    s_emb = ort.InferenceSession(str(PKG_ONNX / "embed_tokens.onnx"), so, providers=["CPUExecutionProvider"])
    s_pre = ort.InferenceSession(pre.SerializeToString(), providers=["CPUExecutionProvider"])
    log.append(f"- image_encoder E/S: {[(i.name, i.shape, i.type) for i in s_img.get_inputs()]} → "
               f"{[(o.name, o.shape, o.type) for o in s_img.get_outputs()]}")

    # --- verificación contra PyTorch ---
    from tinyomni_torch_ref import TorchRef
    ref = TorchRef(llm_dtype=torch.float32)
    pngs = sorted((WORK / "preguntar_cmp").glob("*.png"))
    pv_max, f_max, f_cos = 0.0, 0.0, 1.0
    for p in pngs:
        img = Image.open(p).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)[None]
        enc = ref.proc.image_processor(images=[img], return_tensors="pt")
        hf_pv = enc["pixel_values"].numpy()
        assert enc["image_grid_thw"].tolist() == [[1, 28, 28]]
        my_pv = s_pre.run(["pixel_values"], {"image": arr})[0]
        pv_max = max(pv_max, float(np.abs(hf_pv - my_pv).max()))
        with torch.no_grad():
            tf = torch.cat(ref.model.model.get_image_features(enc["pixel_values"].to("cuda"),
                                                              enc["image_grid_thw"].to("cuda"),
                                                              return_dict=True).pooler_output, 0).float().cpu().numpy()
        of = s_img.run(None, {"image": arr})[0]
        f_max = max(f_max, float(np.abs(tf - of).max()))
        cos = (tf * of).sum(-1) / (np.linalg.norm(tf, axis=-1) * np.linalg.norm(of, axis=-1))
        f_cos = min(f_cos, float(cos.min()))
    log += [f"- pixel_values (grafo) contra Qwen2VLImageProcessorFast, {len(pngs)} imágenes: max abs Δ = {pv_max:.3e}",
            f"- image_features q4 contra PyTorch fp32: max abs Δ = {f_max:.4f}; coseno mínimo por token = {f_cos:.5f}"]

    rng = np.random.default_rng(0)
    ids = rng.integers(0, 248320, size=(1, 512), dtype=np.int64)
    oe = s_emb.run(None, {"input_ids": ids})[0]
    with torch.no_grad():
        te = ref.model.model.get_input_embeddings()(torch.from_numpy(ids).cuda()).float().cpu().numpy()
    cos = (te * oe).sum(-1) / (np.linalg.norm(te, axis=-1) * np.linalg.norm(oe, axis=-1))
    log.append(f"- embed_tokens q4 contra PyTorch, 512 ids al azar: max abs Δ = {np.abs(te - oe).max():.4f}; "
               f"coseno mínimo = {cos.min():.5f}")
    for f in sorted(PKG_ONNX.glob("*")):
        log.append(f"  - {f.name}: {f.stat().st_size / 1e6:.1f} MB")
    print("\n".join(log))
    (REPORTS / "24_image_embed.md").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
