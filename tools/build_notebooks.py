"""Generate the Kaggle notebooks in `notebooks/` from the package source, so they can never drift apart.

Each notebook writes the package to disk in visible cells, so importing that one file is enough.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
MODULES = ["__init__", "__main__", "config", "text", "dataset", "images", "backend", "encoders", "decoder", "losses", "search",
           "tf_engine", "torch_engine", "records", "cider", "checkpoint", "train", "tuning", "gpus", "bench", "metrics", "heatmaps",
           "failures", "report", "export", "cli"]
# Kaggle attaches these inputs when the file is imported: shtvkumar/karpathy-splits and awsaf49/coco-2017-dataset
DATA_SOURCES = [{"sourceType": "datasetVersion", "sourceId": 1706129}, {"sourceType": "datasetVersion", "sourceId": 1462296}]

md = lambda s: nbf.v4.new_markdown_cell(textwrap.dedent(s).strip())
code = lambda s: nbf.v4.new_code_cell(textwrap.dedent(s).strip())


def source_cells() -> list:
    assert set(MODULES) == {p.stem for p in (ROOT / "captioning").glob("*.py")}, "MODULES is out of date"
    cells = [md("""
        ## The code
        These cells write the `captioning` package and its experiment settings to disk. Just run them.
        """),
             code("""
        import os
        os.makedirs("captioning", exist_ok=True)
        os.makedirs("configs", exist_ok=True)
        """)]
    for name in MODULES:
        cells.append(nbf.v4.new_code_cell(f"%%writefile captioning/{name}.py\n" + (ROOT / f"captioning/{name}.py").read_text().rstrip()))
    configs = {p.name: p.read_text() for p in sorted((ROOT / "configs").glob("*.yaml"))}
    body = "\n".join(f"configs[{n!r}] = '''\\\n{t}'''" for n, t in configs.items())
    cells.append(nbf.v4.new_code_cell(f"configs = {{}}\n{body}\nfor name, text in configs.items():\n"
                                      "    open(f'configs/{name}', 'w').write(text)\nprint(len(configs), 'configs')"))
    cells.append(nbf.v4.new_code_cell("%%writefile configs/queue.txt\n" + (ROOT / "configs" / "queue.txt").read_text().rstrip()))
    return cells


HELPERS = '''
import glob, json, os, subprocess, sys, time
from pathlib import Path

PHOTO_FOLDERS = {"train2017", "val2017", "test2017", "train2014", "val2014", "test2014"}

START = globals().get("START", time.time())
NOISE = ("oneDNN", "cuda_", "computation_placer", "All log messages", "Picked up", "I0000", "E0000", "W0000", "PTBTokenizer tokenized")

def minutes():
    return (time.time() - START) / 60

def sh(command):
    r = subprocess.run(command, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

def start(command, **environment):
    """Start `python -m captioning <command>` and return the process."""
    return subprocess.Popen([sys.executable, "-u", "-m", "captioning", *command.split()], text=True, errors="replace",
                            env={**os.environ, **environment}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

def follow(process, label=""):
    """Show a process's output until it ends."""
    for line in process.stdout:
        if line.strip() and not any(n in line for n in NOISE):
            print(label + line, end="", flush=True)
    return process.wait()

def captioning(command, **environment):
    print(f"\\n[{minutes():.0f} min] captioning {command}", flush=True)
    return follow(start(command, **environment))

def locate(name, root="/kaggle/input"):
    """Path of an attached file or folder. The big photo folders are never listed, because that is slow."""
    for folder, folders, files in os.walk(root):
        if name in folders or name in files:
            return Path(folder) / name
        folders[:] = [f for f in folders if f not in PHOTO_FOLDERS]

def dataset(slug, name):
    """The same for a public Kaggle dataset. It must be attached, because "Save & Run All" cannot fetch inputs."""
    if found := locate(name):
        return found
    raise FileNotFoundError(f"Click Add Input and paste this address: https://www.kaggle.com/datasets/{slug}")

def prepare_photos(folder, train_images="all"):
    """Make the fixed Karpathy split and shrink the COCO photos to 384 px TFRecords."""
    split = dataset("shtvkumar/karpathy-splits", "dataset_coco.json")
    photos = dataset("awsaf49/coco-2017-dataset", "train2017").parent
    where = {"CAPTIONING_DATA": str(folder), "CUDA_VISIBLE_DEVICES": ""}
    assert captioning(f"prepare --karpathy {split}", **where) == 0
    assert captioning(f"images --source {photos} --train-images {train_images}", **where) == 0
'''


BEST_MODEL = '''
def show_best_model():
    """The best finished model on validation in detail: typical mistakes and attention maps."""
    from IPython.display import Image, display
    scored = {}
    for path in RUNS.glob("*/metrics/val_*.json"):
        m = json.loads(path.read_text())
        scored[path.parent.parent.name, m["search_name"]] = m["scores"]["CIDEr"]
    if not scored:
        return
    (best, search), value = max(scored.items(), key=lambda s: s[1])
    print(f"best model: {best} with {search}, validation CIDEr {value:.4f}")
    captioning(f"failures {best} --search {search}")
    captioning(f"heatmaps {best} --search {search} --count 6")
    for path in sorted((RUNS / best / "heatmaps").glob("*.png")):
        display(Image(str(path), width=900))
'''


def train_notebook() -> list:
    return [
        md("""
        # Image captioning on COCO: training

        CNN features + LSTM with attention, in TensorFlow/Keras. This notebook trains every experiment in `configs/queue.txt`,
        writes captions, scores the validation split with the official COCO metrics, and exports the models for the web app.
        It runs on either accelerator and finds out by itself which one it has:

        | Accelerator | How it is used |
        |---|---|
        | **GPU T4 x2** | Two experiments at the same time, one per GPU. Both GPUs extract image features together. |
        | **TPU v5e-8** | One experiment at a time on all 8 chips. |

        **Settings:** Accelerator = *GPU T4 x2* or *TPU v5e-8*, Internet = *on*. Then **Save Version → Save & Run All**.

        **Input:** the public datasets `shtvkumar/karpathy-splits` and `awsaf49/coco-2017-dataset`. The notebook makes the fixed Karpathy
        split and 384 px photos from them, which takes about 10 minutes. To save that time in every session, run `caption_prepare` once
        and attach its output instead.

        **More than one session:** training stops cleanly before the session ends. Add this notebook's own output as an input
        and run it again. Finished experiments are skipped and the others continue after their last epoch.
        """),
        code("""
        MODE = "train"            # "test" only checks the hardware and measures its speed (about 10 minutes)
        SESSION_HOURS = 11.6      # Kaggle ends GPU sessions after 12 hours and TPU sessions after 9
        """),
        nbf.v4.new_code_cell(HELPERS.strip()),
        code("""
        TPU = os.environ.get("ISTPUVM") == "1" or bool(glob.glob("/dev/vfio/[0-9]*") + glob.glob("/dev/accel*"))
        GPUS = [] if TPU else sh("nvidia-smi --query-gpu=name --format=csv,noheader").splitlines()
        assert TPU or any("Tesla" in g or "NVIDIA" in g for g in GPUS), "No accelerator. Choose GPU T4 x2 or TPU v5e-8 and start again."
        print("TPU v5e-8" if TPU else GPUS)
        print(sh("nproc; free -g | head -2; df -h /tmp /kaggle/working | cat; python --version"))

        os.environ["PATH"] += ":" + os.path.expanduser("~/.local/bin")
        if TPU:
            SESSION_HOURS = min(SESSION_HOURS, 8.6)
            # Kaggle's TPU image ships the CPU build of TensorFlow. This is Kaggle's own recipe for the TPU build.
            print(sh("uv pip uninstall --system jax tensorflow-cpu")[-300:])
            print(sh("uv pip install --system tensorflow-tpu==2.18.0 "
                     "--find-links https://storage.googleapis.com/libtpu-tf-releases/index.html")[-600:])
        print(sh(f"{sys.executable} -m pip install -q pycocoevalcap" + ("" if TPU else " onnx onnxscript onnxruntime"))[-600:])
        if not sh("command -v java"):
            print(sh("apt-get -qq update && apt-get -qq install -y default-jre-headless")[-300:])
        """),
        *source_cells(),
        code("""
        RUNS = Path("/kaggle/working/runs")
        # Kaggle's disk failed once when the features took about 100 GB, although it reported far more free space.
        os.environ.update(CAPTIONING_CACHE="/tmp/features", CAPTIONING_CACHE_GB="80", CAPTIONING_RUNS=str(RUNS), KERAS_HOME="/tmp/keras",
                          TF_CPP_MIN_LOG_LEVEL="2", TF_FORCE_GPU_ALLOW_GROWTH="true")
        captioning("restore /kaggle/input")  # experiments of an earlier session

        split = locate("splits.json")
        if split is None:
            prepare_photos("/tmp/coco", "all" if MODE == "train" else "1000")
            split = Path("/tmp/coco/captions/splits.json")
        DATA = split.parent.parent
        os.environ["CAPTIONING_DATA"] = str(DATA)
        photos = len(list((DATA / "images").glob("*.tfrecord")))
        print("data:", DATA, "|", photos, "photo files |", (DATA / "captions/summary.json").read_text())
        assert MODE == "test" or photos == 124, "Some photo files are missing."
        """),
        md("""
        ## Hardware test
        Times real training steps on random features. On two GPUs, TensorFlow and PyTorch run side by side, because the same Keras
        models train on both. TensorFlow is used unless it fails here.
        """),
        code("""
        import json, threading

        BACKEND = "tensorflow"
        OUT = Path("/kaggle/working/speed")

        def speed_tests(*tests):
            '''Run (options, backend) pairs at the same time, one per GPU. A TPU does them one after another.'''
            threads = []
            for i, (options, backend) in enumerate(tests):
                place = {} if TPU else {"CUDA_VISIBLE_DEVICES": str(i % len(GPUS))}
                process = start(f"bench {options}", KERAS_BACKEND=backend, **place)
                threads.append(threading.Thread(target=follow, args=(process, f"{backend}: ")))
                threads[-1].start()
                if TPU:
                    threads[-1].join()
            for t in threads:
                t.join()

        main = f"--experiments f1_strong_full f2_strong_full_scst k2_recipe_30k m_resnet_lstm_bahdanau --out {OUT}/tensorflow.json"
        if MODE == "test" and not TPU:
            speed_tests((main, "tensorflow"), (f"--experiments k2_recipe_30k f1_strong_full --out {OUT}/torch.json", "torch"))
        elif MODE == "test":
            speed_tests((main, "tensorflow"))
        elif not TPU:
            speed_tests((f"--experiments k2_recipe_30k --out {OUT}/tensorflow.json", "tensorflow"))
        if not TPU:
            results = json.loads((OUT / "tensorflow.json").read_text()) if (OUT / "tensorflow.json").exists() else {}
            if not any(r["hardware"] != "CPU" for r in results.values()):
                BACKEND = "torch"
                print("TensorFlow cannot train on this GPU, so PyTorch will be used.")
        os.environ["KERAS_BACKEND"] = BACKEND
        print("backend:", BACKEND)
        """),
        code("""
        if MODE == "test":
            speed_tests(*[(f"--encoders {name} --out {OUT}/encoder_{name}.json", BACKEND) for name in ("convnext_base", "resnet50")])
            for path in sorted(OUT.glob("*.json")):
                print(path.name, path.read_text())
            print(f"test finished after {minutes():.0f} minutes")
        """),
        md("## Training\nEvery line says which GPU it comes from. The scores during training are for tracking only."),
        code("""
        if MODE == "train":
            left = 60 * SESSION_HOURS - minutes()
            code = captioning(f"queue configs/queue.txt --minutes {left:.0f}" + (" --tpu" if TPU else ""))
            # No error here: Kaggle does not let another notebook use the output of a version that failed.
            print("Everything in the queue is finished." if code == 0 else "NOT EVERYTHING IS FINISHED. The reason is in the output above.")
        """),
        md("""
        ## Results
        Every number below comes from a metrics file written by the official scorer on the 5,000 validation images. The captions
        of the test split are saved too, but they are scored only once, when all choices have been made.
        """),
        code("""
        if MODE == "train":
            captioning("score --split val")
            captioning("report")
        """),
        nbf.v4.new_code_cell(BEST_MODEL.strip() + '\n\nif MODE == "train":\n    show_best_model()'),
        code("""
        # ONNX models and measured scores for the web app. Any computer can do this later as well: it needs PyTorch, but no accelerator.
        if MODE == "train" and not TPU:
            captioning("export /kaggle/working/app_models", KERAS_BACKEND="torch", CUDA_VISIBLE_DEVICES="")
            print(sh("du -sh /kaggle/working/* | sort -h"))
        """),
    ]


def prepare_notebook() -> list:
    needed = ["__init__", "__main__", "config", "text", "dataset", "images", "cli"]
    return [
        md("""
        # Image captioning on COCO: data

        Makes the fixed Karpathy split and shrinks the 123,287 COCO photos to 384 px TFRecords (7.3 GB), so that training never has to
        read small files. Run it once. It took 39 minutes on a Kaggle CPU.

        **Settings:** Accelerator = *None*, which uses no GPU or TPU hours, and Internet = *on*. Then **Save Version → Save & Run All**.
        The output is the input of the training notebook.

        **Input:** the public datasets `shtvkumar/karpathy-splits` and `awsaf49/coco-2017-dataset`.
        """),
        *[c for c in source_cells() if not c.source.startswith("%%writefile captioning/")
          or c.source.split("\n")[0].split("/")[1].removesuffix(".py") in needed],
        nbf.v4.new_code_cell(HELPERS.strip()),
        code('prepare_photos("/kaggle/working/coco")'),
    ]


def results_notebook() -> list:
    return [
        md("""
        # Image captioning on COCO: final results

        Scores the test split. Run it once, when every choice has been made on the validation split. It needs no accelerator.

        **Input:** the output of the training notebook, and the output of the data notebook.

        **Output:** `results.zip` with the tables, typical mistakes, attention maps, settings, captions and scores, and `app-models.zip`
        with every finished model for the web app. Its folder `models` belongs into the folder `app` of the project.
        """),
        nbf.v4.new_code_cell(HELPERS.strip()),
        code("""
        print(sh(f"{sys.executable} -m pip install -q pycocoevalcap onnx onnxscript onnxruntime")[-600:])
        if not sh("command -v java"):
            print(sh("apt-get -qq update && apt-get -qq install -y default-jre-headless")[-300:])
        """),
        *source_cells(),
        code("""
        RUNS = Path("/tmp/runs")
        split = locate("splits.json")
        assert split, "Click Add Input and choose the output of the data notebook."
        os.environ.update(CAPTIONING_DATA=str(split.parent.parent), CAPTIONING_RUNS=str(RUNS), KERAS_HOME="/tmp/keras",
                          KERAS_BACKEND="torch", CUDA_VISIBLE_DEVICES="")
        captioning("restore /kaggle/input")
        finished = sorted(p.parent.name for p in RUNS.glob("*/finished.json"))
        print(len(finished), "finished experiments:", *finished)
        assert finished, "Click Add Input and choose the output of the training notebook."
        """),
        code("""
        from concurrent.futures import ThreadPoolExecutor

        groups = [finished[i::4] for i in range(4) if finished[i::4]]
        with ThreadPoolExecutor(4) as pool:
            for split in ("val", "test"):
                assert not any(pool.map(lambda names: captioning(f"score {' '.join(names)} --split {split}"), groups))
        captioning("report")
        """),
        nbf.v4.new_code_cell(BEST_MODEL.strip() + "\n\nshow_best_model()"),
        code("""
        import shutil

        # Everything small. The weights stay in the output of the training notebook.
        shutil.make_archive("results", "zip", shutil.copytree(RUNS, "/tmp/results", ignore=shutil.ignore_patterns("*.npz", "logs")))
        assert captioning("export /tmp/app/models") == 0
        shutil.make_archive("app-models", "zip", "/tmp/app")
        print(sh("ls -la *.zip"))
        """),
    ]


def build(name: str, cells: list, accelerator: str, gpu: bool, sources: list = DATA_SOURCES) -> None:
    nb = nbf.v4.new_notebook(cells=cells)
    for i, c in enumerate(nb.cells):
        c["id"] = f"c{i}"
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": accelerator, "isInternetEnabled": True, "isGpuEnabled": gpu, "language": "python",
                              "sourceType": "notebook", "dataSources": sources}}
    nbf.validate(nb)
    nbf.write(nb, ROOT / "notebooks" / name)
    print(name, len(nb.cells), "cells", (ROOT / "notebooks" / name).stat().st_size // 1000, "KB")


if __name__ == "__main__":
    build("caption_prepare.ipynb", prepare_notebook(), "none", gpu=False)
    build("caption_train.ipynb", train_notebook(), "nvidiaTeslaT4", gpu=True)
    build("caption_results.ipynb", results_notebook(), "none", gpu=False, sources=[])
