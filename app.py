"""Contract Intelligence | portfolio UI for the existing weakly supervised GAT."""
import os
import sys
import json
import hashlib
import tempfile
import time
import logging
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import pymupdf as fitz
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
sys.path.insert(0, str(ROOT / 'src'))
CLASSES = ['Low', 'Medium', 'High']
COLORS = ['#25946d', '#d39429', '#c34c54']
EDGE_STYLES = {'STRUCTURAL':'solid', 'SEMANTIC':'dashed', 'REFERENTIAL':'dotted'}
NAVY = '#315778'
torch.set_num_threads(2)
st.set_page_config(page_title='Contract Risk Intelligence', page_icon='⚖️', layout='wide')
st.markdown('''<style>
.block-container{max-width:1250px;padding-top:2rem;padding-bottom:3rem}
.hero{background:linear-gradient(120deg,#101e33,#203e59);color:#fff;padding:2rem 2.3rem;border-radius:18px;border:1px solid #38516a;margin:0 0 1.2rem}
.hero .eyebrow{font-size:.72rem;letter-spacing:.17em;font-weight:700;color:#e4c88f;margin-bottom:.7rem}
.hero h1{font-size:clamp(1.7rem,4vw,2.65rem);font-weight:700;line-height:1.1;color:#fff;margin:0 0 .55rem;padding:0;letter-spacing:-.04em}
.hero p{color:#c5d4e5;font-size:1rem;margin:0;max-width:750px;line-height:1.6}
[data-testid="stMetric"]{border-radius:13px;padding:0.9rem 1rem;min-height:108px}
[data-testid="stMetricValue"]{font-weight:650;letter-spacing:-.04em}
[data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.17)}
.stDownloadButton button,.stButton button{border-radius:8px}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model(checkpoint_mtime):
    from model_definition import GATModel
    model = GATModel(384,64,3,heads=4).cpu()
    model.load_state_dict(torch.load(RESULTS/'demo_model.pt',map_location='cpu',weights_only=True))
    model.eval()
    return model

@st.cache_resource
def load_graph_functions():
    from graph_construction import generate_node_embeddings, build_graph, convert_nx_to_pyg_data
    return generate_node_embeddings, build_graph, convert_nx_to_pyg_data

@st.cache_data
def dataset_counts():
    paths = list((ROOT/'data'/'contracts').rglob('*.pdf'))
    return pd.Series([p.parent.name for p in paths],dtype='str').value_counts().rename_axis('Company').reset_index(name='Contracts')

def read_metrics():
    path = RESULTS/'demo_metrics.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    return None

def hero(section, heading, desc):
    # All arguments are developer-controlled constants, never uploaded content.
    st.markdown(f'<div class="hero"><div class="eyebrow">CONTRACT INTELLIGENCE / {section}</div><h1>{heading}</h1><p>{desc}</p></div>',unsafe_allow_html=True)

def kpis(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value,border=True)

def donut(frame,category,value,colors,domain):
    return alt.Chart(frame).mark_arc(innerRadius=65,outerRadius=105,cornerRadius=3).encode(
        theta=alt.Theta(f'{value}:Q'),color=alt.Color(f'{category}:N',scale=alt.Scale(domain=domain,range=colors),legend=alt.Legend(orient='bottom')),
        tooltip=[alt.Tooltip(f'{category}:N'),alt.Tooltip(f'{value}:Q',format=',')]).properties(height=255)

def make_sample():
    # Fictional text only. Deliberate spacing creates distinct PDF text blocks.
    clauses=[('1. Scope','The supplier will provide software maintenance and technical support for the customer.'),('2. Payment','Invoices are payable within thirty days of receipt.'),('3. Liability','The supplier accepts unlimited liability for losses caused by a breach of this agreement.'),('4. Indemnification','The supplier shall indemnify the customer against third-party claims arising from its services.'),('5. Termination','The customer may terminate for convenience by providing thirty days notice.'),('6. Confidentiality','Each party will keep the other party\'s confidential information secure.'),('7. Remedies','Liquidated damages may apply if agreed delivery milestones are missed.'),('8. Disputes','Disputes will be resolved through arbitration under the agreed governing law.'),('9. Notices','All written notices will be sent to the designated representatives.')]
    with fitz.open() as doc:
        page=doc.new_page(width=595,height=842)
        page.insert_text((48,42),'FICTIONAL SAMPLE SERVICE AGREEMENT',fontsize=15)
        page.insert_text((48,62),'Synthetic research example. Not a real agreement.',fontsize=9)
        for i,(title,text) in enumerate(clauses):
            y=88+i*77
            page.insert_textbox(fitz.Rect(48,y,547,y+66),title+'\n'+text,fontsize=11,lineheight=1.25)
        return doc.tobytes()

def analyze_pdf(pdf_bytes):
    from data_processing import process_contract_pdf
    if not pdf_bytes or len(pdf_bytes)>5*1024*1024:
        raise ValueError('Use a PDF of at most 5 MB.')
    start=time.perf_counter()
    with fitz.open(stream=pdf_bytes,filetype='pdf') as doc:
