import os

import matplotlib

matplotlib.use("Agg")  # save plots to files without opening windows

import pandas as pd

from src.dataset_manager import DataSetManager
from src.model_benchmark import ModelBenchmark
from src.visualizer import Visualizer

FOLDER = os.path.dirname(os.path.abspath(__file__))


def data_path(filename):
    return os.path.join(FOLDER, "data", filename)


def get_datasets():
    intrusion = DataSetManager(
        name="intrusion",
        path=data_path("ids2018_sample.csv"),
        target="Label",
        class_names=["Benign", "DDoS", "FTP brute", "SSH brute"],
        label_map={"Benign": 0, "DDoS attacks-LOIC-HTTP": 1,
                   "FTP-BruteForce": 2, "SSH-Bruteforce": 3},
        # These only exist in the original Kaggle CSV. They identify the
        # computer or the time, not the behaviour of the traffic
        drop_columns=["Timestamp", "Dst Port", "Flow ID", "Src IP", "Src Port", "Dst IP"],
        category_columns=["Protocol"],
        max_rows=40000,
    )

    phishing = DataSetManager(
        name="phishing",
        path=data_path("dataset_phishing.csv"),
        target="status",
        class_names=["Legitimate", "Phishing"],
        label_map={"legitimate": 0, "phishing": 1},
        drop_columns=["url"],
    )

    android = DataSetManager(
        name="android",
        path=data_path("android_malware.csv"),
        target="class",
        class_names=["Benign", "Malware"],
        label_map={"B": 0, "S": 1},
    )

    return [intrusion, phishing, android]


def run_dataset(manager):
    print("\nDataset:", manager.name)
    manager.load()
    manager.clean()
    for key in manager.info:
        print(" ", key, "=", manager.info[key])

    results_folder = os.path.join(FOLDER, "outputs", "results")
    os.makedirs(results_folder, exist_ok=True)
    start = os.path.join(results_folder, manager.name)

    plots = Visualizer(os.path.join(FOLDER, "outputs", "figures", manager.name),
                       manager.class_names)

    # EDA
    top = manager.top_features()
    plots.class_balance(manager.data, manager.target)
    plots.correlation_heatmap(manager.data, top, manager.target)
    plots.feature_distributions(manager.data, top, manager.target)
    manager.count_outliers().to_csv(start + "_outliers.csv", index=False)
    pd.Series(manager.info).to_csv(start + "_summary.csv", header=["value"])

    # Models
    split = manager.split_and_preprocess()
    benchmark = ModelBenchmark(split, len(manager.class_names))
    results = benchmark.run()
    depth = benchmark.depth_check()
    importance = benchmark.feature_importance()

    plots.confusion_matrices(benchmark.matrices)
    plots.model_comparison(results)
    plots.train_vs_test(results)
    plots.depth_curve(depth)
    plots.importance(importance)

    results.to_csv(start + "_results.csv", index=False)
    depth.to_csv(start + "_depth.csv", index=False)
    importance.to_csv(start + "_importance.csv", index=False)
    print(results.round(4).to_string(index=False))

    return benchmark


if __name__ == "__main__":
    for manager in get_datasets():
        run_dataset(manager)
    print("\nFinished. Check the outputs folder.")
