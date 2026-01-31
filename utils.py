import os

from lxml import etree

import pandas as pd


TEI_NAMESPACE = {"tei": "http://www.tei-c.org/ns/1.0"}

def parse_tei(path):
    tree = etree.parse(path)
    root = tree.getroot()

    paper_title = None

    title_el = root.find(
        ".//tei:teiHeader//tei:titleStmt/tei:title",
        namespaces=TEI_NAMESPACE
    )
    if title_el is not None and title_el.text:
        paper_title = " ".join(title_el.itertext()).strip()

    sections = []

    for div in root.xpath(".//tei:text/tei:body/tei:div", namespaces=TEI_NAMESPACE):
        # Section title
        head = div.find("tei:head", namespaces=TEI_NAMESPACE)
        section_title = head.text.strip() if head is not None else "UNKNOWN"

        paragraphs = []

        for p in div.findall("tei:p", namespaces=TEI_NAMESPACE):
            text_parts = []
            citations = []

            for node in p.iter():
                if node.tag == f"{{{TEI_NAMESPACE['tei']}}}ref" and node.get("type") == "bibr":
                    citations.append((node.get("target"), node.text))  # e.g. (#b12, [8])
                if node.text:
                    text_parts.append(node.text)

            paragraph_text = " ".join(text_parts).strip()

            paragraphs.append({
                "text": paragraph_text,
                "citations": citations
            })

        sections.append({
            "title": section_title,
            "paragraphs": paragraphs
        })

    bib = {}

    for bibl in root.xpath(".//tei:listBibl/tei:biblStruct", namespaces=TEI_NAMESPACE):
        xml_id = bibl.get("{http://www.w3.org/XML/1998/namespace}id")

        ref_title = bibl.find(".//tei:title", namespaces=TEI_NAMESPACE)

        title_text = ""
        if ref_title.text is not None:
            title_text = ref_title.text.lower()

        bib.update({xml_id: title_text})

    return paper_title, sections, bib


def make_result_dataframe(tagsets, config, classifications_path, ground_truth_path, ground_truth_name="human"):
    rows = []

    for tagset in tagsets:
        for model in config['openai_models']:
            label_path = os.path.join(classifications_path, model, tagset)

            for cc in os.listdir(label_path):
                cc_name, _ = os.path.splitext(cc)

                cc_path = os.path.join(label_path, cc)

                with open(cc_path, "r") as f:
                    label = f.readline().strip().upper()

                if label not in tagsets[tagset]:
                    for candidate in tagsets[tagset].keys():
                        if candidate in label:
                            label = candidate
                            break
                    
                    if label not in tagsets[tagset]:
                        print(f"Invalid label: {label}\n\n")

                rows.append({
                    "tagset": tagset,
                    "model": model,
                    "cc": cc_name,
                    "label": label,
                })


    for cc_file in os.listdir(ground_truth_path):
        cc_path = os.path.join(ground_truth_path, cc_file)

        with open(cc_path, "r") as f:
            content = f.readline().strip()
            acl_label, scicite_label, datacite_label = [x.strip() for x in content.split(",")]

        cc_file = cc_file[:-1]

        # Add one row per tagset
        rows.append({
            "tagset": "ACL-ARC",
            "model": ground_truth_name,
            "cc": cc_file,
            "label": acl_label,
        })
        rows.append({
            "tagset": "SciCite",
            "model": ground_truth_name,
            "cc": cc_file,
            "label": scicite_label,
        })
        rows.append({
            "tagset": "DataCite",
            "model": ground_truth_name,
            "cc": cc_file,
            "label": datacite_label,
        })

    return pd.DataFrame(rows)