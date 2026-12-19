"""检查课程作业。默认离线运行四项测试，events 和 qmnist 需单独指定。"""
import argparse
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
VISION = ROOT / "手写数字识别与垃圾分类"
DATA = VISION / "datasets" / "5fbdf571c06d3433df85ac65-momodel"
DEPLOY = VISION / "results" / "deploy"
STOCK = ROOT / "A股预测"


def check_weights(task):
    manifest = json.loads((DEPLOY / f"{task}.json").read_text(encoding="utf-8"))
    for item in manifest["members"]:
        path = DEPLOY / item["file"]
        if not path.is_file() or path.stat().st_size < 1024:
            raise SystemExit(f"{path.name} 缺失或仅有 Git LFS 指针。请在仓库根目录运行 git lfs pull。")


def stock(full):
    import numpy as np

    predict = runpy.run_path(str(STOCK / "main.py"))["predict"]
    prices = np.load(STOCK / "train_data.npy", allow_pickle=False)
    windows = np.lib.stride_tricks.sliding_window_view(prices, 15)
    if windows.shape != (1985, 15):
        raise ValueError("课程价格序列的长度不符")
    x, y = windows[:, :14].copy(), windows[:, 14]
    pred = predict(x)
    if pred.shape != (len(x), 1) or not np.isfinite(pred).all():
        raise ValueError("预测结果的形状或数值异常")
    np.testing.assert_allclose(pred[0, 0], 13.2834, atol=0.00005)
    np.testing.assert_allclose(predict(x[:1]), pred[:1])
    np.testing.assert_allclose(predict(x[::-1])[::-1], pred)
    limit = np.array([[5.92, 5.87, 6.01, 6.02, 5.83, 5.84, 5.82,
                       5.91, 6.50, 7.15, 7.87, 8.66, 9.53, 10.48]])
    np.testing.assert_allclose(predict(limit), [[11.5153]], atol=0.00005)
    for method, values in (("末值基线", x[:, -1]), ("复测程序", pred[:, 0])):
        error = np.abs(values - y)
        print(f"课程序列 {len(y):,} 个窗口 · {method} · MAE {error.mean():.5f} 元 · "
              f"MAPE {(error / y).mean():.4%}")

    # 表 3.4 的八段回测从目标下标 399 开始。按分和千分比比较，临界值归入右组。
    cents = np.rint(prices * 100).astype(np.int64)
    last = cents[398:-1]
    delta = np.abs(cents[399:] - last)
    groups = (delta[:, None] * 1000 >= last[:, None] * [5, 10, 30, 100]).sum(axis=1)
    counts = np.bincount(groups, minlength=5)
    np.testing.assert_array_equal(counts, [301, 273, 689, 326, 11])
    print("单股回测 · 按涨跌幅绝对值从小到大分组 ·", counts.tolist())


def events():
    """复算第一部分第 8.6 节表中前两行，逐批读取，标签不传给预测函数。"""
    import numpy as np

    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError:
        raise SystemExit("读取 Parquet 需先运行 python -m pip install pyarrow") from None

    predict = runpy.run_path(str(STOCK / "main.py"))["predict"]
    folder = STOCK / "datasets" / "ex_dates"
    prices = [f"p{i:02d}" for i in range(1, 15)]
    # 每行分别为末值基线、复测程序的 MAE（元）和 MAPE（%）。
    reference = {
        "test": [[0.909265, 2.46535], [0.912502, 2.48006]],
        "external": [[0.795580, 2.44629], [0.798956, 2.46087]],
    }
    for name, rows, positives in (("train", 801260, 3000), ("valid", 759437, 2955),
                                  ("test", 738580, 2937), ("external", 396017, 1608)):
        evaluate = name in reference
        columns = prices + ["target", "event"] if evaluate else ["event"]
        count = event_count = 0
        totals = np.zeros((2, 2))
        with pq.ParquetFile(folder / f"{name}.parquet") as table:
            for batch in table.iter_batches(batch_size=16384, columns=columns):
                count += len(batch)
                event_count += batch.column("event").sum().as_py()
                if evaluate:
                    x = np.column_stack([batch.column(p).to_numpy() for p in prices])
                    y = batch.column("target").to_numpy()
                    errors = np.abs(np.stack([x[:, -1], predict(x)[:, 0]]) - y)
                    totals[:, 0] += errors.sum(axis=1)
                    totals[:, 1] += (errors / y).sum(axis=1)
        if (count, event_count) != (rows, positives):
            raise ValueError(f"{name} 的窗口数或事件数与报告不符")
        print(f"{name} · {count:,} 个窗口 · {event_count:,} 个事件日")
        if evaluate:
            metrics = totals / count * [1, 100]
            for method, (mae, mape) in zip(("末值基线", "复测程序"), metrics):
                print(f"  {method} · MAE {mae:.6f} 元 · MAPE {mape:.5f}%")
            if not np.allclose(metrics, reference[name], rtol=0, atol=[5e-7, 5e-6]):
                raise ValueError(f"{name} 的 MAE 或 MAPE 与报告不符")


def reversi(full):
    folder = ROOT / "黑白棋(Mini AlphaGo)"
    sys.path.insert(0, str(folder))
    try:
        from board import Board
        from game import Game
    finally:
        sys.path.pop(0)

    player = runpy.run_path(str(folder / "main.py"))["AIPlayer"]
    black, white = player("X"), player("O")
    board = Board()
    legal = set(board.get_legal_actions("X"))
    if black.get_move(board) not in legal:
        raise ValueError("黑棋开局落点不合法")
    board._board = [list("XO.XXXXX")] + [list("XXXXXXXX") for _ in range(7)]
    if white.get_move(board) is not None or black.get_move(board) != "C1":
        raise ValueError("单方无合法着法时的处理有误")
    # 第二部分附录 A 中 v7 第 3 局，剩六格时黑方唯一最优落点为 H2。
    board._board = [list(row) for row in (
        "OXOOOO..", ".OXOO...", "OXOXOOOX", "XXXXXOXX",
        "XXXXOXXX", "XXXXXOXX", "XXXXXXXX", "XXXXXXXX",
    )]
    if black.get_move(board) != "H2":
        raise ValueError("六空格残局未选中最优着法 H2")
    if not full:
        black.time_limit = white.time_limit = 0.01
    game = Game(black, white)
    with contextlib.redirect_stdout(io.StringIO()):
        game.run()
    if not game.game_over():
        raise RuntimeError("对局提前结束")
    print(f"黑白棋 · 自对弈结束 · 黑 {game.board.count('X')} 比 白 {game.board.count('O')}")


def accuracy(name, output, labels, expected):
    correct = sum(a == b for a, b in zip(output, labels, strict=True))
    print(f"{name} · {correct:,} / {len(labels):,} · {correct / len(labels):.3%}")
    if correct != expected:
        raise ValueError(f"{name} 预期答对 {expected:,} 张，实测 {correct:,} 张")


def digits(full):
    check_weights("mnist")
    import numpy as np
    import predict_mnist

    folder = DATA / "MNIST" / "test"
    x = np.fromfile(folder / "t10k-images-idx3-ubyte", np.uint8, offset=16).reshape(10000, 28, 28)
    y = np.fromfile(folder / "t10k-labels-idx1-ubyte", np.uint8, offset=8).reshape(10000)
    if not full:
        accuracy("MNIST 快速检查", map(predict_mnist.predict, x[:10]), y[:10], 10)
        return
    compare_digits("MNIST", x, y, (9974, 9980, 9, 3))


def qmnist():
    check_weights("mnist")
    from urllib.error import URLError

    import torch
    from torchvision.datasets import QMNIST
    from torchvision.datasets.utils import download_and_extract_archive

    cache = Path(torch.hub.get_dir()).parent / "datasets"
    raw = cache / "QMNIST" / "raw"
    print(f"QMNIST · 测试集缓存 {raw}")
    try:
        dataset = QMNIST(cache, what="test50k", download=True)
    except (URLError, TimeoutError, ConnectionError):
        print("无法连接 GitHub，改从 jsDelivr 下载并按 TorchVision 提供的校验值核对。")
        mirror = "https://cdn.jsdelivr.net/gh/facebookresearch/qmnist@master/"
        for url, md5 in QMNIST.resources["test"]:
            download_and_extract_archive(mirror + url.rsplit("/", 1)[-1], raw, md5=md5)
        dataset = QMNIST(cache, what="test50k")
    compare_digits("QMNIST", dataset.data.numpy(), dataset.targets[:, 0].numpy(),
                   (49843, 49846, 33, 30))


def compare_digits(name, x, y, expected):
    """同一次前向计算同时得到原图组六模型和完整十模型的预测。"""
    import numpy as np
    import torch
    from digit_inference import DigitClassifier, model_logits

    model = DigitClassifier(DEPLOY / "mnist.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    members = model.spec["members"]
    nets = [net.to(device) for net in model.models]
    weights = torch.tensor([m["weight"] for m in members], device=device).view(-1, 1, 1)
    single_view = [i for i, m in enumerate(members) if m["views"] == 1]
    if len(single_view) != 6 or len(members) != 10 or model.spec["aggregation"] != "probabilities":
        raise ValueError("数字模型配置与报告中的两组集成方案不一致")
    baseline, output = [], []
    with torch.inference_mode():
        for batch in torch.from_numpy(x).split(128):
            pixels = batch.to(device).float().unsqueeze(1) / 255
            logits = torch.stack([model_logits(net, pixels, m["views"])
                                  for net, m in zip(nets, members, strict=True)])
            probs = logits.softmax(2)
            baseline.extend(probs[single_view].mean(0).argmax(1).tolist())
            output.extend((probs * weights).sum(0).argmax(1).tolist())
    before, after = np.asarray(baseline) == y, np.asarray(output) == y
    changes = (int((after & ~before).sum()), int((before & ~after).sum()))
    print(f"{name} · 六模型 {before.sum():,}/{len(y):,} · 十模型 {after.sum():,}/{len(y):,}"
          f"（{after.mean():.3%}）· 纠正 {changes[0]} 张 · 新错 {changes[1]} 张")
    if (before.sum(), after.sum(), *changes) != expected:
        raise ValueError(f"{name} 与报告中的正确张数或配对结果不一致，预期 {expected}")


def garbage(full):
    check_weights("garbage")
    from PIL import Image
    import torch
    from main import LABELS, Predictor, predict, preprocess

    folder = DATA / "garbage_26x100"
    codes = [line.split(":")[-1].strip() for line in
             (folder / "label.txt").read_text(encoding="gbk").splitlines() if "_" in line]
    images, labels = [], []
    for code, label in zip(codes, LABELS, strict=True):
        files = sorted((folder / "val" / code).glob("*.jpg"))
        if len(files) != 5:
            raise ValueError(f"{code} 应有 5 张验证照片")
        for path in files if full else files[:1]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
            labels.append(label)
        if not full and len(images) == 3:
            break
    if full and torch.cuda.is_available():
        classifier = Predictor(DEPLOY / "garbage.json")
        (net, spec), = classifier.models
        net.cuda()
        output = []
        with torch.inference_mode():
            for i in range(0, len(images), 4):
                x = torch.cat([preprocess(im, spec["size"], "garbage")
                               for im in images[i:i+4]]).cuda()
                scores = net(x)
                if spec["flip"]:
                    scores = (scores + net(x.flip(-1))) / 2
                output.extend(LABELS[k] for k in scores.argmax(1).tolist())
    else:
        output = map(predict, images)
    accuracy("垃圾分类" if full else "垃圾分类快速检查", output, labels, 130 if full else 3)


if __name__ == "__main__":
    tasks = {"stock": stock, "reversi": reversi, "digits": digits, "garbage": garbage}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="all", choices=["all", *tasks, "events", "qmnist"])
    parser.add_argument("--full", action="store_true", help="使用仓库内全部测试图像和默认对弈时限")
    args = parser.parse_args()
    sys.path.insert(0, str(VISION))
    if args.task == "events":
        events()
    elif args.task == "qmnist":
        qmnist()
    else:
        for name, test in tasks.items():
            if args.task in ("all", name):
                test(args.full)
