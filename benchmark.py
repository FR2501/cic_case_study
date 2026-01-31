import json
import os
import time

from pathlib import Path

from matplotlib import pyplot as plt

import numpy as np

from openai import OpenAI

import pandas as pd

import seaborn as sns

from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

BENCHMARK_DATASETS_PATH = "benchmark_datasets"
BENCHMARK_RESULTS_PATH = "benchmark_results"

SCICITE_PATH = os.path.join(BENCHMARK_DATASETS_PATH, "scicite")
ACL_ARC_PATH = os.path.join(BENCHMARK_DATASETS_PATH, "acl-arc")

PLOT_PATH = "plots"

CONFIG_PATH = "config.json"
with open(CONFIG_PATH, "rb") as f:
    config = json.load(f)

# =====

TAGSET_PATH = "class_definitions"

tagsets = {}

for tagset, path in [("SciCite", SCICITE_PATH), ("ACL-ARC", ACL_ARC_PATH)]:
    class_definitions = {}
    
    tagset_path = os.path.join(TAGSET_PATH, tagset)
    for tag in os.listdir(tagset_path):
        tag_name, _ = os.path.splitext(tag)

        with open(os.path.join(tagset_path, tag), 'r') as f:
            definition = f.read()

        class_definitions.update({tag_name: definition})
    
    tagsets.update({tagset: class_definitions})

# =====

system_prompts = {}

system_prompt_template = ""
with open("system_prompt_template.txt", "r") as f:
    system_prompt_template = f.read()

for tagset, class_definitions in tagsets.items():
    tagset_system_prompt = system_prompt_template

    tagset_system_prompt = tagset_system_prompt.replace("@@num_class@@", str(len(class_definitions)))
    tagset_system_prompt = tagset_system_prompt.replace("@@classes@@", ", ".join(class_definitions.keys()))
    tagset_system_prompt = tagset_system_prompt.replace("@@class_definitions@@", "\n".join(
        [f"{name}: {definition}" for name, definition in class_definitions.items()]))

    system_prompts.update({tagset: tagset_system_prompt})

# ===== Helper functions

acl_arc_test_data_path = os.path.join(ACL_ARC_PATH, 'test.jsonl')
scicite_test_data_path = os.path.join(SCICITE_PATH, 'test.jsonl')

def load_data(benchmark_set):
    test_data = []
    test_labels = []

    if benchmark_set == "ACL-ARC":
        path = acl_arc_test_data_path
    elif benchmark_set == "SciCite":
        path = scicite_test_data_path
    else:
        raise ValueError(f'Invalid benchmark set: {benchmark_set}')

    with open(path, 'r') as f:
        for line in f:
            raw_data = json.loads(line)

            if benchmark_set == "ACL-ARC":
                text = raw_data['text']
                cite_marker_offset = raw_data['cite_marker_offset']
                text = "@@CITATION@@".join([text[:cite_marker_offset[0]], text[cite_marker_offset[1]:]])

                section_title = raw_data['section_name']
                test_label = raw_data['intent']
            elif benchmark_set == "SciCite":
                text = raw_data['string']
                try:
                    cite_marker_offset = (int(raw_data['citeStart']), int(raw_data['citeEnd']))
                except ValueError as e:
                    continue

                text = "@@CITATION@@".join([text[:cite_marker_offset[0]], text[cite_marker_offset[1]:]])

                section_title = raw_data['sectionName']
                test_label = raw_data['label']
            else:
                # This was checked before and can never actually happen,
                # but now PyLance is happy.
                raise ValueError(f'Invalid benchmark set: {benchmark_set}')
            
            test_data.append(f"{section_title} @@@ {text}")
            test_labels.append(test_label)

    return test_data, test_labels
  

def load_acl_arc_data():
    return load_data("ACL-ARC")


def load_scicite_data():
    return load_data("SciCite")


def prfs(y_true, y_pred, labels, average=None):
    return precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=average
    )



def run_benchmark(test_data, test_labels, model, result_path):
    predictions = []

    if not os.path.exists(result_path):
        Path.mkdir(Path(result_path), parents=True, exist_ok=True)

        api_key = config['openai_api_key']
        base_url = config['openai_base_url']

        client = OpenAI(api_key=api_key, base_url=base_url)

        temperature = 0
        if model == "azure.gpt-5-nano":
            temperature = 1
        for i, cc in enumerate(test_data):
            roles = ["system", "user"]
            if model == "kit.mixtral-8x22b-instruct":
                roles = ["user", "assistant"]

            try:
                response = client.chat.completions.create(
                    temperature = temperature,
                    model = model,
                    messages = [{"role": roles[0], "content": system_prompts['ACL-ARC']}, 
                                {"role": roles[1], "content": cc}], # type: ignore
                )

                label = response.choices[0].message.content
                if not label:
                    predictions.append("NONE\n")
                else:
                    predictions.append(label + '\n')
                print(predictions[-1], test_labels[i])

                time.sleep(0.2)

            except Exception as e:
                print(e)

        with open(result_path, 'w') as f:
            f.writelines(predictions)

    with open(result_path, 'r') as f:
        predictions = [l.strip() for l in f.readlines()]

    # Post-processing of predictions: Unify labels, and try to parse non-label instances
    predictions = [x.replace("COMPARISON_OR_CONTRAST", "CompareOrContrast").replace("EXTENSION", "extends").lower().strip() for x in predictions]
    predictions = [x.split(" @@@ ")[0].strip() if " @@@ " in x else x for x in predictions]
    test_labels = [x.lower().strip() for x in test_labels]

    all_labels = sorted(set(test_labels))

    result = {'labels': all_labels, 
              'prfs': list(prfs(test_labels, predictions, all_labels)),  # type: ignore
              'prfs_avg': prfs(test_labels, predictions, all_labels, average='macro'),
              'confusion_matrix': confusion_matrix(test_labels, predictions, labels=all_labels)}

    return result

# ===== Benchmark

acl_arc_test_data, acl_arc_test_labels = load_acl_arc_data()
scicite_test_data, scicite_test_labels = load_scicite_data()

results = {}

# ACL-ARC
for model in config['openai_models']:
    result_path = os.path.join(BENCHMARK_RESULTS_PATH, os.path.join('acl-arc', model))
    results.update({('acl-arc', model): run_benchmark(acl_arc_test_data, acl_arc_test_labels, model, result_path)})

# SciCite
for model in config['openai_models']:
    result_path = os.path.join(BENCHMARK_RESULTS_PATH, os.path.join('scicite', model))
    results.update({('scicite', model): run_benchmark(scicite_test_data, scicite_test_labels, model, result_path)})

# Conversion to Pandas.DataFrame
rows = []

for result, metrics in results.items():
    rows.append({'dataset': result[0], 'model': result[1], 'metrics': metrics})
results_df = pd.DataFrame(rows)

Path.mkdir(Path(PLOT_PATH), exist_ok=True)

font = {'size'   : 14}

plt.rc('font', **font)

# Confusion matrix by dataset

for dataset, group in results_df.groupby("dataset"):
    plot_path = os.path.join(PLOT_PATH, f'{dataset}-confusion.pdf')

    if os.path.exists(plot_path):
        continue

    n_models = len(group)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    
    # Handle single-model edge case
    if n_models == 1:
        axes = [axes]
    
    for ax, (_, row) in zip(axes, group.iterrows()):
        cm = row["metrics"]['confusion_matrix']
        labels = [x.upper()[:4] for x in row["metrics"]['labels']]


        model = row["model"]
        
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=sns.light_palette("#009682", as_cmap=True),
            cbar=False,
            ax=ax,
            xticklabels=labels,
            yticklabels=labels,
        )
        
        ax.set_title(f"{model}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    
    plt.tight_layout()
    plt.savefig(plot_path)

    plot_path = os.path.join(PLOT_PATH, f'{dataset}-confusion-norm.pdf')

    if os.path.exists(plot_path):
        continue

    n_models = len(group)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))

    for ax, (_, row) in zip(axes, group.iterrows()):
        cm = row["metrics"]['confusion_matrix']
        labels = [x.upper()[:4] for x in row["metrics"]['labels']]

        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, None]

        model = row["model"]
        
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap=sns.light_palette("#009682", as_cmap=True),
            cbar=False,
            ax=ax,
            xticklabels=labels,
            yticklabels=labels
        )
        
        ax.set_title(f"{model}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    
    plt.tight_layout()
    plt.savefig(plot_path)