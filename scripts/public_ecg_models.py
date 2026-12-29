"""Inference-only adapters for the two 71-output models in HHI's output.zip.

Source: https://datacloud.hhi.fraunhofer.de/s/gLkjQL94d7FXBbS
Use output/{xresnet,inception}_all/checkpoints/best_model.ckpt as <name>_all.ckpt.
Label order and residual blocks follow hhi-aml/xai4ecg (354e2249).
Full 10 s raw millivolt inputs are a local evaluation choice.
"""
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from prepare_paper_models import ANALYSIS, DATA_DIR, OUT_DIR

PUBLIC = {
    "HHI-XR": ("xresnet_all", "469d01ab57ec121f26815c8900283156317b69f1e19fc7d278fc27dffa2afdf9"),
    "HHI-Inc": ("inception_all", "8affb1ed43c06824244379b117c7b6ba4022262e49c2a0ae6b62b487c38adb9e"),
}


class FrozenECG:
    def __init__(self, name):
        stem, digest = PUBLIC[name]
        path = ANALYSIS / (stem + ".ckpt")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checkpoint: {stem}")
        # Only allow the two library symbols present in Lightning's hyperparameter metadata.
        with torch.serialization.safe_globals([F.binary_cross_entropy_with_logits,
                                                (torch.optim.AdamW, "torch.optim.adamw.AdamW")]):
            ck = torch.load(path, map_location="cpu", weights_only=True)
        self.weights = ck["state_dict"]
        self.encoder = self.xresnet if name == "HHI-XR" else self.inception
        params = sum(v.numel() for k, v in self.weights.items() if k.endswith((".weight", ".bias"))
                     and ".convpath." not in k)
        self.info = dict(stem=stem, sha256=digest, epoch=ck["epoch"], params=params,
                         lightning=ck["pytorch-lightning_version"],
                         stored_val=float(next(iter(ck["callbacks"].values()))["best_model_score"]))

    def bn(self, x, key, eps=1e-5):
        w = self.weights
        return F.batch_norm(x, w[key+".running_mean"], w[key+".running_var"],
                            w[key+".weight"], w[key+".bias"], training=False, eps=eps)

    def xresnet(self, x):
        def layer(x, name, stride=1, relu=True):
            key = "model.0.features." + name
            weight = self.weights[key+".0.weight"]
            x = F.conv1d(x, weight, self.weights[key+".0.bias"], stride, weight.shape[-1]//2)
            x = self.bn(x, key+".1")
            return F.relu(x) if relu else x

        x = F.max_pool1d(layer(layer(layer(x, "0", 2), "1"), "2"), 3, 2, 1)
        for stage, depth in enumerate((3, 4, 6, 3), 4):
            for i in range(depth):
                key = f"{stage}.{i}."
                stride = 2 if i == 0 and stage > 4 else 1
                residual = F.avg_pool1d(x, 2, ceil_mode=True) if stride == 2 else x
                if stage == 4 and i == 0:
                    residual = layer(x, key+"idpath.0", relu=False)
                z = layer(x, key+"convs.0")
                z = layer(z, key+"convs.1", stride)
                x = F.relu(layer(z, key+"convs.2", relu=False) + residual)
        return self.bn(torch.cat((x.amax(-1), x.mean(-1)), 1), "model.0.bn")

    def inception(self, x):
        def conv(x, name, stride=1, valid=False):
            key = "model.0." + name
            w = self.weights[key+".conv.weight"]
            z = F.conv1d(x, w, stride=stride, padding=0 if valid else w.shape[-1]//2)
            return F.relu(self.bn(z, key+".bn", eps=0.001))

        x = conv(x, "Conv2d_1a_3x3", 2, True)
        x = conv(conv(x, "Conv2d_2a_3x3", valid=True), "Conv2d_2b_3x3")
        x = conv(F.max_pool1d(x, 3, 2), "Conv2d_3b_1x1")
        x = F.max_pool1d(conv(x, "Conv2d_4a_3x3", valid=True), 3, 2)

        for block in ("5b", "5c", "5d", "6a", "6b", "6c", "6d", "6e", "7a", "7b", "7c"):
            prefix = "Mixed_" + block + ".branch"

            def chain(key, depth=0, reduce=False):
                y = x
                suffixes = [""] if depth == 0 else [f"_{i+1}" for i in range(depth)]
                for suffix in suffixes:
                    down = reduce and suffix == suffixes[-1]
                    y = conv(y, prefix+key+suffix, 2 if down else 1, down)
                return y

            if block == "6a":
                branches = [chain("3x3", reduce=True), chain("3x3dbl", 3, True)]
            elif block == "7a":
                branches = [chain("3x3", 2, True), chain("7x7x3", 4, True)]
            elif block[0] == "5":
                branches = [chain("1x1"), chain("5x5", 2), chain("3x3dbl", 3)]
            elif block[0] == "6":
                branches = [chain("1x1"), chain("7x7", 3), chain("7x7dbl", 5)]
            else:
                branches = [chain("1x1")]
                for key, depth in [("3x3", 1), ("3x3dbl", 2)]:
                    y = chain(key, depth)
                    branches.extend(conv(y, prefix+key+f"_{depth+1}{part}") for part in "ab")
            if block.endswith("a"):
                branches.append(F.max_pool1d(x, 3, 2))
            else:
                branches.append(conv(F.avg_pool1d(x, 3, 1, 1), prefix+"_pool"))
            x = torch.cat(branches, 1)
        return x.mean(-1)

    def __call__(self, x):
        w = self.weights
        scores = F.linear(self.encoder(x), w["model.1.1.1.weight"], w["model.1.1.1.bias"])
        return torch.sigmoid(scores)


@torch.inference_mode()
def main():
    meta = np.load(DATA_DIR / "labels.npz")
    assert meta["labels71"].tolist() == sorted(meta["labels71"].tolist())
    signals = np.load(DATA_DIR / "signals_100hz_mv.npy", mmap_mode="r")
    external = np.load(OUT_DIR / "ext_chapman_sig100.npy", mmap_mode="r")
    summary = {}
    for name in PUBLIC:
        model = FrozenECG(name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.weights = {k: v.to(device) for k, v in model.weights.items()}
        summary[name] = model.info
        for group, data, ids in [("dev", signals, np.flatnonzero(meta["folds"] == 9)),
                                 ("ptb", signals, np.flatnonzero(meta["folds"] == 10)),
                                 ("external", external, np.arange(len(external)))]:
            probs = np.vstack([model(torch.from_numpy(data[ids[i:i+64]]).to(device)).cpu().numpy()
                               for i in range(0, len(ids), 64)])
            if group == "dev":
                y = meta["y_all71"][ids]
                ok = np.ptp(y, axis=0) > 0
                summary[name]["local_val"] = float(roc_auc_score(y[:, ok], probs[:, ok]))
            else:
                np.save(ANALYSIS / f"{name}_{group}.npy", probs)
            print(name, group, probs.shape, model.info, flush=True)
    (ANALYSIS / "public_models.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
