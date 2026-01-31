import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go

from sklearn.metrics import f1_score, confusion_matrix

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def make_plots_and_tables(df, result_path):
    #df = df[df['label'] != "UNCERTAIN"]

    human = (
        df[df["model"] == "human"]
        .rename(columns={"label": "human_label"})
        .loc[:, ["tagset", "cc", "human_label"]]
    )

    models = df[df["model"] != "human"]
    print(models)

    merged = models.merge(human, on=["tagset", "cc"], how="inner")

    print(merged)

    macro_f1(merged, result_path)
    confusion(merged, result_path)
    confusion_per_paper(merged, result_path)
    confusion_per_paper_ensemble(merged, result_path)
    sankey(merged, result_path)

def macro_f1(merged, result_path):
    result_path = os.path.join(result_path, "datacite_macro_f1_bars.pdf")

    if os.path.exists(result_path):
        return

    records = []

    for tagset, g in merged.groupby("tagset"):
        for model, gm in g.groupby("model"):
            f1 = f1_score(
                gm["human_label"],
                gm["label"],
                average="macro"
            )
            records.append({
                "tagset": tagset,
                "model": model,
                "macro_f1": f1
            })

    f1_df = pd.DataFrame(records)
    
    model_order = sorted(f1_df["model"].unique())
    tagset_order = ["ACL-ARC", "SciCite", "DataCite"]

    plt.figure(figsize=(10, 4))

    sns.barplot(
        data=f1_df,
        x="tagset",
        y="macro_f1",
        hue="model",
        palette=sns.light_palette("#009682", reverse=True, n_colors=4),
        saturation=1,
        hue_order=model_order,
        order=tagset_order
    )

    plt.xlabel("Tagset")
    plt.ylabel("Macro F1")
    plt.legend(title="Model", frameon=True)
    plt.tight_layout()
    plt.savefig(result_path)

def confusion(merged, result_path):
    result_path = os.path.join(result_path, "datacite_confusion.pdf")

    if os.path.exists(result_path):
        return
    
    datacite = merged[merged["tagset"] == "DataCite"]
    labels = sorted(datacite["human_label"].unique())

    n_models = datacite["model"].nunique()
    fig, axes = plt.subplots(
        1, n_models,
        figsize=(4 * n_models, 5),
        sharey=True
    )

    if n_models == 1:
        axes = [axes]  # safety for single-model case

    for ax, (model, g) in zip(axes, datacite.groupby("model")):
        cm = confusion_matrix(
            g["human_label"],
            g["label"],
            labels=labels,
        )

        sns.heatmap(
            cm,
            ax=ax,
            cmap=sns.light_palette("#009682", as_cmap=True),
            square=True,
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            annot=True,
            fmt="d"
        )

        ax.set_title(model)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(result_path)


def get_max_label(label_list):
    label_list_upper = [l.upper() for l in label_list]  # normalize case
    if 'USES' in label_list_upper:
        return 'USES'
    elif 'MENTIONS' in label_list_upper:
        return 'MENTIONS'
    else:
        return "UNCERTAIN"


def confusion_per_paper(merged, result_path):
    result_path = os.path.join(result_path, "datacite_confusion_per_paper.pdf")

    if os.path.exists(result_path):
        return
    
    datacite_ungrouped = merged[merged["tagset"] == "DataCite"]
    labels = sorted(datacite_ungrouped["label"].unique())

    datacite_ungrouped['cc'] = datacite_ungrouped['cc'].str.rsplit('-', n=1).str[0]
    print(datacite_ungrouped)

    datacite_grouped = grouped = datacite_ungrouped.groupby(['model', 'cc']).agg({
        'label': list,
        'human_label': 'first',
        'tagset': 'first'  # optional: keep one value per group
    }).reset_index()


    datacite_grouped['label'] = datacite_grouped['label'].apply(get_max_label)

    datacite = datacite_grouped

    n_models = datacite["model"].nunique()
    fig, axes = plt.subplots(
        1, n_models,
        figsize=(4 * n_models, 5),
        sharey=True
    )

    if n_models == 1:
        axes = [axes]  # safety for single-model case

    for ax, (model, g) in zip(axes, datacite.groupby("model")):
        cm = confusion_matrix(
            g["human_label"],
            g["label"],
            labels=labels,
        )

        sns.heatmap(
            cm,
            ax=ax,
            cmap=sns.light_palette("#009682", as_cmap=True),
            square=True,
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            annot=True,
            fmt="d"
        )

        ax.set_title(model)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(result_path)


def confusion_per_paper_ensemble(merged, result_path):
    result_path = os.path.join(result_path, "datacite_confusion_per_paper_ensemble.pdf")

    if os.path.exists(result_path):
        return
    
    datacite_ungrouped = merged[merged["tagset"] == "DataCite"]
    labels = sorted(datacite_ungrouped["human_label"].unique())

    datacite_ungrouped['cc'] = datacite_ungrouped['cc'].str.rsplit('-', n=1).str[0]
    print(datacite_ungrouped)

    datacite_grouped = grouped = datacite_ungrouped.groupby(['cc']).agg({
        'label': list,
        'human_label': 'first',
        'model': lambda _: 'ensemble',
        'tagset': 'first'  # optional: keep one value per group,
    }).reset_index()


    datacite_grouped['label'] = datacite_grouped['label'].apply(get_max_label)

    datacite = datacite_grouped

    n_models = 1
    fig, axes = plt.subplots(
        1, 1,
        figsize=(4 * n_models, 5),
    )

    if n_models == 1:
        axes = [axes]  # safety for single-model case

    for ax, (model, g) in zip(axes, datacite.groupby("model")):
        cm = confusion_matrix(
            g["human_label"],
            g["label"],
            labels=labels,
        )

        sns.heatmap(
            cm,
            ax=ax,
            cmap=sns.light_palette("#009682", as_cmap=True),
            square=True,
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            annot=True,
            fmt="d",
        )

        ax.set_title(model)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    plt.tight_layout()
    plt.savefig(result_path)


def sankey(merged, result_path):
    result_path = os.path.join(result_path, "sankey.pdf")

    if os.path.exists(result_path):
        return
    
    df = merged[merged['model'] == 'kit.gpt-oss-120b']

    # Filter only relevant tagsets
    df_filtered = df[df['tagset'].isin(['ACL-ARC', 'SciCite', 'DataCite'])].copy()

    df_filtered['label'] = df_filtered['tagset'] + ':' + df_filtered['label']

    # ACL-ARC -> SciCite
    acl_sci = pd.merge(
        df_filtered[df_filtered['tagset']=='ACL-ARC'][['cc', 'label']],
        df_filtered[df_filtered['tagset']=='SciCite'][['cc', 'label']],
        on='cc',
        suffixes=('_ACL', '_Sci')
    )

    # SciCite -> DataCite
    sci_data = pd.merge(
        df_filtered[df_filtered['tagset']=='SciCite'][['cc', 'label']],
        df_filtered[df_filtered['tagset']=='DataCite'][['cc', 'label']],
        on='cc',
        suffixes=('_Sci', '_Data')
    )

    # Count number of papers for each ACL-ARC -> SciCite edge
    flow1 = acl_sci.groupby(['label_ACL', 'label_Sci']).size().reset_index(name='count')

    # Count number of papers for each SciCite -> DataCite edge
    flow2 = sci_data.groupby(['label_Sci', 'label_Data']).size().reset_index(name='count')

    # All unique labels across layers
    labels = list(pd.unique(pd.concat([
        flow1['label_ACL'], flow1['label_Sci'], flow2['label_Data']
    ])))

    label_to_index = {label: i for i, label in enumerate(labels)}

    # Build sources, targets, values
    sources = []
    targets = []
    values = []

    # ACL-ARC -> SciCite
    for _, row in flow1.iterrows():
        sources.append(label_to_index[row['label_ACL']])
        targets.append(label_to_index[row['label_Sci']])
        values.append(row['count'])

    # SciCite -> DataCite
    for _, row in flow2.iterrows():
        sources.append(label_to_index[row['label_Sci']])
        targets.append(label_to_index[row['label_Data']])
        values.append(row['count'])

    # Map layer numbers
    layer_nodes = {
        0: flow1['label_ACL'].unique(),
        1: flow1['label_Sci'].unique(),
        2: flow2['label_Data'].unique()
    }

    # Assign colors per layer
    colors = [''] * len(labels)
    layer_colors = ["rgba(0,150,130,0.4)", "rgba(0,150,130,0.6)", "rgba(0,150,130,1.0)"]  # Blue, Orange, Green

    for layer, nodes in layer_nodes.items():
        for node in nodes:
            colors[label_to_index[node]] = layer_colors[layer]


    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=labels,
            color=colors
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values
        )
    )])

    fig.update_layout(font_size=14)
    fig.write_image(result_path, width=1000, height=500)









    




