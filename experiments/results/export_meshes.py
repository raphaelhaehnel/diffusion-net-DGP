"""Export test meshes with ground truth and predictions for the web results viewer.

Runs the saved models of the training scripts (both xyz and hks) on the test set
and writes one JSON file per task, holding each mesh as gzip + base64 binary:

    float32 scale | int16 verts[nv*3] | uint16/uint32 faces[nf*3] | labels...

Usage (from experiments/results):
    python export_meshes.py human   OUT_DIR
    python export_meshes.py rna     OUT_DIR [--n 12] [--nodrop]   (--nodrop: models trained with --no_dropout)
    python export_meshes.py shrec11 OUT_DIR   (needs the models and *_test_predictions.json
                                               saved by classification_shrec11.py)
"""
import argparse, base64, gzip, json, os, sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.append(os.path.join(EXP, "..", "src"))
import diffusion_net  # noqa: E402
import potpourri3d as pp3d  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["human", "rna", "shrec11"])
parser.add_argument("out_dir")
parser.add_argument("--n", type=int, default=12, help="RNA: how many test meshes to export (spread over accuracy)")
parser.add_argument("--nodrop", action="store_true", help="RNA: use the models trained with --no_dropout (*_nodrop_4x128.pth)")
parser.add_argument("--variant", default="simplified", help="SHREC11 dataset type")
args = parser.parse_args()
device = torch.device("cuda:0")


def pack(verts, faces, label_arrays):
    """verts [V,3] float, faces [F,3] int, label_arrays: list of int arrays -> (b64 string, header)"""
    verts = np.asarray(verts, dtype=np.float32)
    scale = float(np.abs(verts).max()) or 1.0
    q = np.round(verts / scale * 32767).astype("<i2")
    fdt = "<u2" if len(verts) < 65536 else "<u4"
    parts = [np.array([scale], "<f4").tobytes(), q.tobytes(), np.asarray(faces).astype(fdt).tobytes()]
    ldt = "u1" if max(int(np.max(a)) for a in label_arrays) < 256 else "<u2"
    for a in label_arrays:
        parts.append(np.asarray(a).astype(ldt).tobytes())
    blob = gzip.compress(b"".join(parts), 9)
    return base64.b64encode(blob).decode("ascii"), {"nv": len(verts), "nf": len(faces),
                                                     "fbytes": 2 if fdt == "<u2" else 4,
                                                     "lbytes": 1 if ldt == "u1" else 2}


def seg_model(c_in, n_class, outputs_at):
    return diffusion_net.layers.DiffusionNet(
        C_in=c_in, C_out=n_class, C_width=128, N_block=4,
        last_activation=lambda x: torch.nn.functional.log_softmax(x, dim=-1),
        outputs_at=outputs_at, dropout=True).to(device)


def predict_seg(dataset, model, feats, with_faces):
    model.eval()
    out = []
    with torch.no_grad():
        for data in DataLoader(dataset, batch_size=None):
            verts, faces, frames, mass, L, evals, evecs, gradX, gradY, labels = [d.to(device) for d in data]
            x = verts if feats == "xyz" else diffusion_net.geometry.compute_hks_autoscale(evals, evecs, 16)
            kw = dict(L=L, evals=evals, evecs=evecs, gradX=gradX, gradY=gradY)
            if with_faces:
                kw["faces"] = faces
            out.append(torch.max(model(x, mass, **kw), dim=1).indices.cpu().numpy())
    return out


def export_seg(task):
    if task == "human":
        sys.path.append(os.path.join(EXP, "human_segmentation_original"))
        from human_segmentation_original_dataset import HumanSegOrigDataset as DS
        base = os.path.join(EXP, "human_segmentation_original")
        ds = DS(os.path.join(base, "data/sig17_seg_benchmark"), train=False, k_eig=128,
                use_cache=True, op_cache_dir=os.path.join(base, "data", "op_cache"))
        n_class, at, with_faces, model_name = 8, "faces", True, "human_seg_{}_4x128.pth"
        names = ["shrec {}".format(i) for i in range(1, 21) if i not in (16, 18)]
    else:
        sys.path.append(os.path.join(EXP, "rna_mesh_segmentation"))
        from rna_mesh_dataset import RNAMeshDataset as DS
        base = os.path.join(EXP, "rna_mesh_segmentation")
        root = os.path.join(base, "data/RNA-Surface-Segmentation-Dataset")
        ds = DS(root, train=False, k_eig=128, use_cache=True, op_cache_dir=os.path.join(base, "data", "op_cache"))
        n_class, at, with_faces = 260, "vertices", False
        model_name = "rna_mesh_seg_{}_nodrop_4x128.pth" if args.nodrop else "rna_mesh_seg_{}_4x128.pth"
        names = [l.strip()[:-4] for l in open(os.path.join(root, "test.txt"))]

    preds = {}
    for feats in ("xyz", "hks"):
        model = seg_model({"xyz": 3, "hks": 16}[feats], n_class, at)
        path = os.path.join(base, "data/saved_models", model_name.format(feats))
        model.load_state_dict(torch.load(path))
        preds[feats] = predict_seg(ds, model, feats, with_faces)
        del model
        torch.cuda.empty_cache()

    gts = [diffusion_net.utils.toNP(l).astype(np.int64) for l in ds.labels_list]
    acc = {f: [float(np.mean(p == g)) for p, g in zip(preds[f], gts)] for f in preds}
    for f in acc:
        print(f, "mean per-mesh accuracy", np.mean(acc[f]))

    idx = list(range(len(gts)))
    if task == "rna" and args.n < len(idx):
        order = np.argsort(acc["hks"])  # spread the subset over the hks accuracy range
        idx = sorted(int(order[round(k)]) for k in np.linspace(0, len(order) - 1, args.n))

    meshes = []
    for i in idx:
        verts = diffusion_net.utils.toNP(ds.verts_list[i])
        faces = diffusion_net.utils.toNP(ds.faces_list[i])
        b64, head = pack(verts, faces, [gts[i], preds["xyz"][i], preds["hks"][i]])
        meshes.append(dict(name=names[i], data=b64, labels_on=at, layers=["gt", "xyz", "hks"],
                           acc_xyz=round(acc["xyz"][i], 4), acc_hks=round(acc["hks"][i], 4), **head))
    return {"task": task, "n_class": n_class, "n_test": len(gts), "meshes": meshes}


def export_shrec():
    base = os.path.join(EXP, "classification_shrec11")
    sets = {}
    class_names = None
    for feats in ("xyz", "hks"):
        p = os.path.join(base, "data/saved_models", "shrec11_{}_{}_4x64_test_predictions.json".format(args.variant, feats))
        rec = json.load(open(p))
        class_names = rec["class_names"]
        items = []
        for e in rec["entries"]:
            verts, faces = pp3d.read_mesh(os.path.join(base, e["path"]))
            verts = diffusion_net.utils.toNP(diffusion_net.geometry.normalize_positions(torch.tensor(verts).float()))
            b64, head = pack(verts, faces, [np.zeros(1, np.int64)])
            items.append(dict(name=os.path.basename(e["path"])[:-4], data=b64, label=e["label"], pred=e["pred"],
                              layers=[], **head))
        sets[feats] = {"test_accuracy": rec["test_accuracy"], "meshes": items}
        print(feats, len(items), "meshes, accuracy", rec["test_accuracy"])
    return {"task": "shrec11", "variant": args.variant, "class_names": class_names, "sets": sets}


out = export_shrec() if args.task == "shrec11" else export_seg(args.task)
os.makedirs(args.out_dir, exist_ok=True)
path = os.path.join(args.out_dir, "meshes_{}.json".format(args.task))
json.dump(out, open(path, "w"), separators=(",", ":"))
print("wrote", path, os.path.getsize(path) // 1024, "KB")
