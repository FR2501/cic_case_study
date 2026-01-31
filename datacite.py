import json
import multiprocessing
import os
import requests
import shutil
import time

from collections import defaultdict
from datetime import datetime
from pathlib import Path

# =====

from plots_and_tables import make_plots_and_tables
from utils import make_result_dataframe, parse_tei

# =====

from grobid_client.grobid_client import GrobidClient

import Levenshtein

from matplotlib import pyplot as plt
import numpy as np

from openai import OpenAI

import pandas as pd

import plotly.graph_objects as go

import pybliometrics
from pybliometrics.scopus import ScopusSearch

from pypaperretriever import PaperRetriever

import seaborn as sns

from sklearn.metrics import confusion_matrix, recall_score, precision_score

import tqdm

# ==========

print("Launching reproduction of CIC case study ...")
start_time = datetime.now()

pybliometrics.init()

CONFIG_PATH = "config.json"
with open(CONFIG_PATH, "rb") as f:
    config = json.load(f)

SOURCE_ARTICLES = [
    "2-s2.0-78651466764", # Quantitative analysis of culture using millions of digitized books
    "2-s2.0-85095712904", # Syntactic annotations for the Google Books Ngram Corpus
    "2-s2.0-85063341101", # Enhanced search with wildcards and morphological inflections in the Google Books Ngram Viewer
]

PDF_PATH = "pdf"
TEI_PATH = "tei"
CCS_PATH = "ccs"
TAGSET_PATH = "class_definitions"
CLASSIFICATIONS_PATH = 'classifications'
GROUND_TRUTH_PATH = "ccs_annotations"
PLOT_PATH = "plots"

CITATION_MARKER = "@@CITATION@@"

# =====

print("\nFetching titles of source articles ...")

source_titles = {}
for source_article in SOURCE_ARTICLES:
    query = f"EID({source_article})"
    results = ScopusSearch(query).results

    if not results or len(results) != 1:
        raise RuntimeError(f"Scopus returned an invalid result for EID {source_article}. Please check your input.")
    else:
        if results[0].title:
            source_titles.update({source_article: results[0].title.lower()})

for source_article, title in source_titles.items():
    print(f"-- {source_article} -> {title}")

# =====

print("\nFinding referencing articles ...")
referencing_articles = {}
for source_article in SOURCE_ARTICLES:
    print(f"-- Querying Scopus for {source_article} ...")

    query = f"REF({source_article})"
    referencing_articles.update({source_article: ScopusSearch(query).results})
    print(f"-- Found {len(referencing_articles[source_article])} articles.")

num_total_articles = sum([len(y) for y in referencing_articles.values()])
print(f"{num_total_articles} articles were found in total.")

num_openaccess_articles = sum([len([x for x in y if x.openaccess]) for y in referencing_articles.values()])
print(f"\n{num_openaccess_articles} articles are labeled as 'Open Access' in Scopus.")

# =====

print("\nStarting PDF downloads ...")
download_start_time = datetime.now()

Path.mkdir(Path(PDF_PATH), exist_ok=True)
if config["attempt_download"] == "True":
    for source_article in SOURCE_ARTICLES:
        print(f"-- Downloading articles referencing {source_article} ...")

        for referencing_article in tqdm.tqdm(referencing_articles[source_article]):
            if referencing_article.openaccess:
                num_openaccess_articles += 1

                result_path = os.path.join(PDF_PATH, f'{referencing_article.eid}.xml')
                if os.path.exists(result_path):
                    continue
                
                try:
                    retriever = PaperRetriever(
                        email = config["email"],
                        doi = referencing_article.doi,
                        download_directory = PDF_PATH,
                        filename = f'{referencing_article.eid}.pdf'
                    )
                    retriever.download()
                except Exception as e:
                    pass


download_end_time = datetime.now()
print(f"All downloads finished after {download_end_time - download_start_time}.")

num_retrieved_articles = len([x for x in os.listdir(PDF_PATH) if x.endswith(".pdf")])
print(f"{num_retrieved_articles} article PDFs could be retrieved.")

# =====

force_regenerate_tei = config["force_regenerate_tei"] == "True"
if force_regenerate_tei or not os.path.exists(TEI_PATH):
    client = GrobidClient()

    client.process(
        service = "processFulltextDocument",
        input_path = PDF_PATH,
        output = TEI_PATH,
        segment_sentences = True,
        n = multiprocessing.cpu_count(),
        force = False,
    )

num_parsed_articles = len([x for x in os.listdir(TEI_PATH) if x.endswith(".xml")])
print(f"\n{num_parsed_articles} articles were correctly parsed.")

# =====

print('\nExtracting citation contexts ...')

num_bibkey_not_found = 0
num_bibkey_found_but_no_ref = 0
citation_contexts_by_referencing_article = {}

for source_article in SOURCE_ARTICLES:
    source_title = source_titles[source_article]

    for referencing_article in referencing_articles[source_article]:
        tei_path = os.path.join(TEI_PATH, referencing_article.eid + '.grobid.tei.xml')

        if os.path.exists(tei_path):
            _, sections, bib = parse_tei(tei_path)

            best_key = None
            best_edit_distance = len(source_titles[source_article])

            for key, title in [(x, y.lower()) for (x, y) in bib.items()]:
                if title == source_title:
                    best_key = key
                    best_edit_distance = 0
                    break

                edit_distance = Levenshtein.distance(title, source_title)
                if edit_distance < best_edit_distance:
                    best_key = key
                    best_edit_distance = edit_distance


            if best_edit_distance > 5:
                print(f"-- {source_article} was expected, but not found in the bibliography of {referencing_article.eid} (closest candidate had edit distance {best_edit_distance}.).")
                num_bibkey_not_found += 1
            else:
                if referencing_article not in citation_contexts_by_referencing_article:
                    citation_contexts_by_referencing_article.update({referencing_article: []})

                for section in sections:
                    section_title = section['title']
                    citation_contexts = []
                    
                    for paragraph in section['paragraphs']:
                        if f'#{best_key}' not in [x[0] for x in paragraph['citations']]:
                            continue

                        text = paragraph['text']
                        for bib_key, text_key in paragraph['citations']:
                            if f'#{best_key}' == bib_key:
                                text = text.replace(text_key, CITATION_MARKER)
                                
                        citation_contexts.append((section_title, text))
                    
                    if citation_contexts:
                        citation_contexts_by_referencing_article[referencing_article] += citation_contexts
                
                if not citation_contexts_by_referencing_article[referencing_article]:
                    citation_contexts_by_referencing_article.pop(referencing_article)

                        
num_citation_contexts = sum([len(y) for y in citation_contexts_by_referencing_article.values()])

print(f"In total, {num_bibkey_not_found} bibliography keys were not found.")
print(f"{num_citation_contexts} citation contexts were found in {len(citation_contexts_by_referencing_article)} articles.")

# =====

if not os.path.exists(CCS_PATH):
    os.mkdir(CCS_PATH)

    for referencing_article, citation_contexts in citation_contexts_by_referencing_article.items():
        for i, citation_context in enumerate(citation_contexts):
            with open(os.path.join(CCS_PATH, f'{referencing_article.eid}-{i}.cc'), "w+") as f:
                f.write(f'{citation_context[0]} @@@ {citation_context[1]}\n')

# =====

tagsets = {}

for tagset in os.listdir(TAGSET_PATH):
    class_definitions = {"UNCERTAIN": "None of the other labels apply. Prefer this label over fuzzy predictions."}
    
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

# =====

if config['attempt_labeling'] == "True":
    api_key = config['openai_api_key']
    base_url = config['openai_base_url']

    client = OpenAI(api_key=api_key, base_url=base_url)

    for model in config['openai_models']:
        for tagset, system_prompt in system_prompts.items():
            for cc_file in os.listdir(CCS_PATH):
                result_path = os.path.join(CLASSIFICATIONS_PATH, model)
                result_path = os.path.join(result_path, tagset)
                Path.mkdir(Path(result_path), parents=True, exist_ok=True)

                result_path = os.path.join(result_path, cc_file + '.label')
                if not os.path.exists(result_path):
                    citation_context = ""
                    with open(os.path.join(CCS_PATH, cc_file), 'r') as f:
                        citation_context = f.read()

                    if not citation_context:
                        raise RuntimeError("Empty citation context")
                    else:
                        roles = ["system", "user"]
                        if model == "kit.mixtral-8x22b-instruct":
                            roles = ["user", "assistant"]

                        temperature = 0
                        if model == "azure.gpt-5-nano":
                            temperature = 1

                        try:
                            response = client.chat.completions.create(
                                temperature = temperature,
                                model = model,
                            messages = [{"role": roles[0], "content": system_prompts[tagset]}, 
                                        {"role": roles[1], "content": citation_context}], # type: ignore
                            )

                            label = response.choices[0].message.content
                            if label:
                                label = label.strip()
                            if not label:
                                print(f"No label given.")
                            else:
                                print(label)
                                # Some models like to add '.' at the end.
                                if label not in tagsets[tagset]:
                                    print(f"Invalid label: '{label}'")
                                    print(tagsets[tagset].keys())

                                print(label)
                                with open(result_path, 'w+') as f:
                                    f.write(label)

                            time.sleep(0.2)

                        except Exception as e:
                            print(e)

# =====

results_df = make_result_dataframe(tagsets, config, CLASSIFICATIONS_PATH, GROUND_TRUTH_PATH)
print(results_df)

make_plots_and_tables(results_df, PLOT_PATH)

# =====

end_time = datetime.now()
print(f"\nTotal time: {end_time - start_time}")
print("Done!")

# ==========

