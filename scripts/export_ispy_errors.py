"""Inference only. Cache cropped pilot arrays privately for error analysis."""
import os

from ispy_scratch import Cases, TRIAL, OUT, SHAPE, evaluate, read, torch, np, digest, save_json


def main():
    for key in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ[key] = str(TRIAL / key)
    os.environ["nnUNet_compile"] = "false"
    from nnunetv2.run.run_training import get_trainer_from_args
    torch.set_num_threads(4)
    trainer = get_trainer_from_args("Dataset902_BreastDCE", "3d_fullres", 0,
                                    plans_identifier="nnUNetResEncUNetMPlans")
    trainer.initialize()
    data = Cases(trainer)
    data.verify(trainer.do_split()[0])
    state = torch.load(OUT / "latest.pt", map_location="cpu", mmap=True, weights_only=True)
    if state["config"]["split"] != data.split or state["history"] != read(OUT / "validation.json"):
        raise ValueError("Unexpected split or history")
    del state
    weights = OUT / "best.pt"
    trainer.network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    dest = OUT / "errors"
    dest.mkdir(exist_ok=True)
    keys = data.split["test"]
    stamp = dict(weights=digest(weights), keys=keys, threshold=.5)
    if (dest / "run.json").exists() and read(dest / "run.json") != stamp:
        raise ValueError("Cache mismatch")
    save_json(dest / "run.json", stamp)
    todo = [key for key in keys if not (dest / (key+".npz")).exists()]

    def cache(i, prob, ref):
        key = todo[i]
        image = data.load_case(key)[0][1]
        temp = dest / "partial.npz"
        np.savez_compressed(temp, image=image.astype(np.float16), ref=ref, pred=prob > .5)
        temp.replace(dest / (key+".npz"))
        print(i+1, "of", len(todo), flush=True)

    if todo:
        evaluate(trainer, todo, SHAPE, dataset=data, on_case=cache)


if __name__ == "__main__":
    main()
