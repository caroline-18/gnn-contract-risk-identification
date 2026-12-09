"""Public research demonstration for the existing GAT contract project."""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import fitz
import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
sys.path.insert(0, str(ROOT / 'src'))
CLASSES = ['Low', 'Medium', 'High']
COLORS = ['#86d3ad', '#f4c56a', '#ef9292']
torch.set_num_threads(2)

st.set_page_config(page_title='Contract Risk Intelligence', page_icon='⚖️', layout='wide')
st.title('Contract Risk Intelligence')
st.caption('Graph Attention Networks • NLP • Contract analytics')
st.warning('Research demonstration only. Labels are derived from a keyword lexicon, not legal experts. A low-risk prediction does not establish that a clause is safe. This is not legal advice. Do not upload confidential or personal documents.')

@st.cache_resource
def load_model(checkpoint_mtime):
    from model_definition import GATModel
    model = GATModel(384, 64, 3, heads=4).cpu()
    model.load_state_dict(torch.load(RESULTS / 'demo_model.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model

@st.cache_resource
def load_graph_functions():
    from graph_construction import generate_node_embeddings, build_graph, convert_nx_to_pyg_data
    return generate_node_embeddings, build_graph, convert_nx_to_pyg_data


def show_evaluation(report, matrix, accuracy, losses, epochs):
    cols = st.columns(2)
    cols[0].metric('Accuracy vs lexicon labels', f'{accuracy:.1%}')
    cols[1].metric('Macro F1 vs lexicon labels', f"{report['macro avg']['f1-score']:.3f}")
    st.subheader('Per-class performance')
    st.dataframe(pd.DataFrame(report).T.loc[CLASSES], use_container_width=True)
    st.subheader('Confusion matrix')
    st.dataframe(pd.DataFrame(matrix, index=[f'Actual {x}' for x in CLASSES], columns=[f'Predicted {x}' for x in CLASSES]), use_container_width=True)
    if len(losses):
        st.subheader('Training loss')
        st.line_chart(pd.DataFrame({'epoch': epochs, 'loss': losses}).set_index('epoch'))


def show_original_results():
    required = ['test_labels.pt', 'test_predictions.pt', 'losses.pt']
    if not all((RESULTS / f).exists() for f in required):
        st.info('Original evaluation files not found.')
        return
    try:
        truth = torch.as_tensor(torch.load(RESULTS / required[0], map_location='cpu', weights_only=True)).reshape(-1).numpy()
        preds = torch.as_tensor(torch.load(RESULTS / required[1], map_location='cpu', weights_only=True)).reshape(-1).numpy()
        losses = torch.as_tensor(torch.load(RESULTS / required[2], map_location='cpu', weights_only=True)).reshape(-1).tolist()
        if not len(truth) or truth.shape != preds.shape or not np.isin(truth, [0,1,2]).all() or not np.isin(preds, [0,1,2]).all():
            raise ValueError('Unexpected saved evaluation format.')
        report = classification_report(truth, preds, labels=[0,1,2], target_names=CLASSES, output_dict=True, zero_division=0)
        st.caption('Historical evaluation from the original research run; not the newly trained demo model.')
        show_evaluation(report, confusion_matrix(truth, preds, labels=[0,1,2]), float(np.mean(truth == preds)), losses, list(range(0, len(losses)*5, 5)))
    except Exception:
        st.error('The saved evaluation files could not be read safely. Check their format in the repository.')


def analyze_pdf(pdf_bytes):
    from data_processing import process_contract_pdf
    if not pdf_bytes or len(pdf_bytes) > 5 * 1024 * 1024:
        raise ValueError('Use a PDF of at most 5 MB.')
    with fitz.open(stream=pdf_bytes, filetype='pdf') as doc:
        if doc.needs_pass or len(doc) > 20:
            raise ValueError('Use an unencrypted PDF of at most 20 pages.')
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / 'contract.pdf'
        file.write_bytes(pdf_bytes)
        nodes = process_contract_pdf(str(file))
    if not nodes:
        raise ValueError('No extractable text found. Scanned PDFs require OCR before upload.')
    if len(nodes) > 250:
        raise ValueError('This demo accepts up to 250 text blocks per document. Try a shorter extract.')
    embed, build, convert = load_graph_functions()
    graph = build(embed(nodes))
    # Labels are unused by the model at inference; -1 is an explicit placeholder.
    data = convert(graph, torch.full((len(nodes),), -1, dtype=torch.long))
    checkpoint = RESULTS / 'demo_model.pt'
    model = load_model(checkpoint.stat().st_mtime_ns)
    with torch.inference_mode():
        probabilities = model(data).exp()
        scores, classes = probabilities.max(dim=1)
    rows = pd.DataFrame({'Clause': range(1, len(nodes)+1), 'Text': [n['content'] for n in nodes],
        'Type': [n['type'] for n in nodes], 'Predicted risk': [CLASSES[i] for i in classes.tolist()],
        'Model score': scores.tolist()})
    st.subheader('Clause-level predictions')
    for col, name in zip(st.columns(3), CLASSES):
        col.metric(f'{name} risk', int((rows['Predicted risk'] == name).sum()))
    st.caption('Model scores are uncalibrated classification scores, not probabilities of legal harm.')
    st.dataframe(rows, use_container_width=True, hide_index=True, column_config={'Model score': st.column_config.NumberColumn(format='%.3f')})
    st.subheader('Clause relationship graph')
    st.caption(f'{graph.number_of_nodes()} nodes • {graph.number_of_edges()} edges. Showing at most 40 nodes; colors represent predicted classes, not attention explanations.')
    chosen = set(range(min(len(nodes), 40)))
    dot = ['graph Contract {', 'node [style=filled, shape=circle, fontsize=10];']
    for i in sorted(chosen):
        dot.append(f'{i} [label="{i+1}", fillcolor="{COLORS[classes[i].item()]}"];')
    edge_styles = {'STRUCTURAL': 'solid', 'SEMANTIC': 'dashed', 'REFERENTIAL': 'dotted'}
    for u, v, attr in graph.edges(data=True):
        if u in chosen and v in chosen:
            style = edge_styles.get(attr.get('type'), 'solid')
            dot.append(f'{u} -- {v} [style={style}];')
    dot.append('}')
    st.graphviz_chart('\n'.join(dot))
    st.caption('Solid: structural • Dashed: semantic • Dotted: referential. The original simple graph stores the final edge type when relationships overlap.')

page = st.sidebar.radio('Explore', ['Overview', 'Model performance', 'Analyze contract'])
if page == 'Overview':
    paths = list((ROOT / 'data' / 'contracts').rglob('*.pdf'))
    cols = st.columns(3)
    cols[0].metric('Repository contracts', len(paths))
    cols[1].metric('Company folders', len({p.parent.name for p in paths}))
    cols[2].metric('Risk classes', 3)
    st.subheader('Research workflow')
    st.markdown('PDF text blocks → 384-dimensional MiniLM embeddings → structural, semantic and referential graph edges → two-layer GAT → clause-level classification.')
    if paths:
        st.subheader('Dataset coverage')
        st.bar_chart(pd.Series([p.parent.name for p in paths]).value_counts().rename('Contracts'))
    st.info('The demo is trained on heuristic risk labels. Context-sensitive legal assessment and independent validation are outside its current scope.')
    if (RESULTS / 'demo_model.pt').exists():
        st.success('Demo checkpoint available.')
    else:
        st.info('New PDF inference becomes available after the demo training workflow publishes a checkpoint.')
elif page == 'Model performance':
    st.subheader('Evaluation results')
    metrics_path = RESULTS / 'demo_metrics.json'
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
        st.caption(f"Demo model: {metrics['epochs']} epochs; {metrics['train_contracts']} train and {metrics['test_contracts']} test contracts; {metrics['skipped_empty_contracts']} empty PDFs skipped. Split is by document, not necessarily by company or template.")
        show_evaluation(metrics['report'], metrics['confusion_matrix'], metrics['accuracy'], metrics['losses'], list(range(1,len(metrics['losses'])+1)))
        with st.expander('Original research evaluation'):
            show_original_results()
    else:
        show_original_results()
else:
    st.subheader('Analyze a PDF contract')
    if not (RESULTS / 'demo_model.pt').exists():
        st.info('Model checkpoint not available. Run the Train GNN Demo Model workflow first.')
        st.stop()
    upload = st.file_uploader('Choose a public or synthetic PDF (max 5 MB / 20 pages)', type=['pdf'])
    if st.button('Analyze contract', type='primary', disabled=upload is None):
        try:
            with st.spinner('Extracting clauses and running GAT inference...'):
                analyze_pdf(upload.getvalue())
        except ValueError as exc:
            st.warning(str(exc))
        except Exception:
            st.error('Analysis could not complete. Try a smaller text-based PDF or check the application logs.')
