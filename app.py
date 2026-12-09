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
        if doc.needs_pass or len(doc)>20:
            raise ValueError('Use an unencrypted PDF of at most 20 pages.')
        pages=len(doc)
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'contract.pdf'
        file.write_bytes(pdf_bytes)
        nodes=process_contract_pdf(str(file))
    if not nodes:
        raise ValueError('No extractable text. Scanned PDFs require OCR before upload.')
    if len(nodes)>250:
        raise ValueError('This demo accepts up to 250 text blocks. Try a shorter extract.')
    embed,build,convert=load_graph_functions()
    graph=build(embed(nodes))
    data=convert(graph,torch.full((len(nodes),),-1,dtype=torch.long))
    model=load_model((RESULTS/'demo_model.pt').stat().st_mtime_ns)
    with torch.inference_mode():
        scores,classes=model(data).exp().max(dim=1)
    rows=pd.DataFrame({'Clause':range(1,len(nodes)+1),'Text':[n['content'] for n in nodes],
        'Type':[n['type'] for n in nodes],'Predicted risk':[CLASSES[i] for i in classes.tolist()], 'Model score':scores.tolist()})
    # Store only the fields needed for presentation, not tensors or embeddings.
    edges=[(int(u),int(v),str(a.get('type','STRUCTURAL'))) for u,v,a in graph.edges(data=True)]
    return {'rows':rows,'edges':edges,'pages':pages,'elapsed':time.perf_counter()-start}

def csv_bytes(rows):
    safe=rows.copy()
    # Prevent formula execution when a CSV is opened in a spreadsheet.
    for col in ['Text','Type','Predicted risk']:
        safe[col]=safe[col].map(lambda x: "'"+x if x.lstrip().startswith(('=','+','-','@')) or x.startswith(('\t','\r','\n')) else x)
    return safe.to_csv(index=False).encode('utf-8-sig')

def render_result(result):
    rows=result['rows']; edges=result['edges']
    counts=rows['Predicted risk'].value_counts().reindex(CLASSES,fill_value=0)
    st.caption(f"{result['pages']} page(s) · {len(edges):,} graph edges · Analysis time {result['elapsed']:.1f}s (includes model initialization if needed)")
    kpis([('Text blocks',f'{len(rows):,}'),('Low prediction',int(counts['Low'])),('Medium prediction',int(counts['Medium'])),('High prediction',int(counts['High']))])
    st.caption('Predictions reproduce weak lexicon labels imperfectly. Scores are uncalibrated, not probabilities of legal harm.')
    a,b,c=st.tabs(['Risk explorer','Relationship graph','Export'])
    with a:
        left,right=st.columns([1,2])
        with left:
            st.subheader('Prediction mix')
            dist=counts.rename_axis('Risk').reset_index(name='Blocks')
            st.altair_chart(donut(dist,'Risk','Blocks',COLORS,CLASSES),width='stretch')
        with right:
            st.subheader('Review clauses')
            risk=st.multiselect('Predicted class',CLASSES,default=CLASSES,key='risk_filter')
            q=st.text_input('Search clause text',placeholder='e.g. indemnification')
            filtered=rows[rows['Predicted risk'].isin(risk)&rows['Text'].str.contains(q,case=False,regex=False,na=False)].copy()
            filtered['Order']=filtered['Predicted risk'].map({'High':0,'Medium':1,'Low':2})
            filtered=filtered.sort_values(['Order','Model score'],ascending=[True,False]).drop(columns='Order')
            st.caption(f'{len(filtered)} of {len(rows)} blocks shown')
            st.dataframe(filtered,width='stretch',hide_index=True,column_order=['Clause','Predicted risk','Model score','Text','Type'],
                column_config={'Model score':st.column_config.ProgressColumn(min_value=0,max_value=1,format='%.3f'),'Text':st.column_config.TextColumn(width='large')})
            if len(filtered):
                selected=st.selectbox('Read a full text block',filtered['Clause'].tolist(),format_func=lambda n:f'Block {n}')
                row=filtered.loc[filtered['Clause']==selected].iloc[0]
                st.caption(f"Predicted {row['Predicted risk']} · Score {row['Model score']:.3f}")
                st.text(str(row['Text']))
    with b:
        st.subheader('Contract relationship graph')
        st.caption('Nodes are extracted text blocks. Colour denotes the predicted class, not attention weights. Graph limited for readability; predictions use the full graph.')
        kinds=st.multiselect('Relationship types',list(EDGE_STYLES),default=list(EDGE_STYLES))
        start=st.number_input('First block',min_value=1,max_value=len(rows),value=1,step=1)
        limit=st.selectbox('Maximum nodes',[20,40,60],index=1)
        chosen=set(range(int(start)-1,min(len(rows),int(start)-1+limit)))
        dot=['graph Contract {','graph [bgcolor="transparent",overlap=false];','node [style=filled,shape=circle,fontsize=10,fontcolor=white];','edge [color="#8392a5"];']
        for i in sorted(chosen):
            color=COLORS[CLASSES.index(rows.iloc[i]['Predicted risk'])]
            dot.append(f'{i} [label="{i+1}",fillcolor="{color}",color="{color}"];')
        shown=0
        for u,v,kind in edges:
            if u in chosen and v in chosen and kind in kinds:
                dot.append(f'{u} -- {v} [style={EDGE_STYLES[kind]}];');shown+=1
        dot.append('}')
        st.graphviz_chart('\n'.join(dot))
        st.caption(f'{len(chosen)} nodes · {shown} visible edges. Solid: structural; dashed: semantic; dotted: referential. Overlapping edge types retain only the final type in the original simple graph.')
        eframe=pd.DataFrame(edges,columns=['From','To','Type'])
        if not eframe.empty:
            eframe[['From','To']]+=1
            with st.expander('Inspect graph edges'):
                st.dataframe(eframe[eframe['Type'].isin(kinds)],hide_index=True,width='stretch')
    with c:
        st.subheader('Export analysis')
        st.write('Download the complete model output for this document. Treat all predictions as experimental.')
        st.download_button('Download clause analysis (CSV)',csv_bytes(rows),'contract-analysis.csv','text/csv',type='primary')
        if st.button('Clear analysis from this session'):
            st.session_state.pop('analysis_result',None)
            st.rerun()

def show_evaluation(report,matrix,accuracy,losses,epochs):
    support=sum(float(report[x]['support']) for x in CLASSES)
    kpis([('Accuracy',f'{accuracy:.1%}'),('Macro F1',f"{report['macro avg']['f1-score']:.1%}"),('High-class recall',f"{report['High']['recall']:.1%}"),('High-class precision',f"{report['High']['precision']:.1%}")])
    if support:
        baseline=max(report[x]['support'] for x in CLASSES)/support
        st.info(f'Majority-class accuracy baseline: {baseline:.1%}. Metrics measure agreement with keyword-generated labels, not independently annotated legal risk. Accuracy is misleading under class imbalance.')
    left,right=st.columns(2)
    with left:
        st.subheader('Confusion matrix')
        frame=pd.DataFrame([{'Actual':a,'Predicted':p,'Count':int(matrix[i][j])} for i,a in enumerate(CLASSES) for j,p in enumerate(CLASSES)])
        base=alt.Chart(frame).encode(x=alt.X('Predicted:N',sort=CLASSES),y=alt.Y('Actual:N',sort=CLASSES))
        heat=base.mark_rect(cornerRadius=4).encode(color=alt.Color('Count:Q',scale=alt.Scale(scheme='blues'),legend=None),tooltip=['Actual','Predicted','Count'])
        labels=base.mark_text(fontSize=17).encode(text='Count:Q',color=alt.condition(alt.datum.Count>frame.Count.max()*.5,alt.value('white'),alt.value('#16283e')))
        st.altair_chart((heat+labels).properties(height=255),width='stretch')
    with right:
        st.subheader('Training loss')
        if len(losses):
            frame=pd.DataFrame({'Epoch':epochs,'Loss':losses})
            chart=alt.Chart(frame).mark_line(color=NAVY,point=True).encode(x='Epoch:Q',y=alt.Y('Loss:Q',scale=alt.Scale(zero=False)),tooltip=['Epoch',alt.Tooltip('Loss:Q',format='.4f')]).properties(height=255)
            st.altair_chart(chart,width='stretch')
    st.subheader('Per-class evaluation')
    frame=pd.DataFrame(report).T.loc[CLASSES].reset_index(names='Risk')
    long=frame.melt(id_vars='Risk',value_vars=['precision','recall','f1-score'],var_name='Metric',value_name='Score')
    chart=alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(x=alt.X('Risk:N',sort=CLASSES),xOffset='Metric:N',y=alt.Y('Score:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),color='Metric:N',tooltip=['Risk','Metric',alt.Tooltip('Score:Q',format='.1%')]).properties(height=275)
    st.altair_chart(chart,width='stretch')
    st.dataframe(frame,width='stretch',hide_index=True,column_config={x:st.column_config.NumberColumn(format='percent') for x in ['precision','recall','f1-score']})

def original_results():
    try:
        truth=torch.as_tensor(torch.load(RESULTS/'test_labels.pt',map_location='cpu',weights_only=True)).reshape(-1).numpy()
        preds=torch.as_tensor(torch.load(RESULTS/'test_predictions.pt',map_location='cpu',weights_only=True)).reshape(-1).numpy()
        losses=torch.as_tensor(torch.load(RESULTS/'losses.pt',map_location='cpu',weights_only=True)).reshape(-1).tolist()
        if not len(truth) or truth.shape!=preds.shape or not np.isin(truth,[0,1,2]).all() or not np.isin(preds,[0,1,2]).all():
            raise ValueError('Unexpected evaluation data format')
        report=classification_report(truth,preds,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0)
        st.caption('Historical research run, separate from the deployed demo checkpoint.')
        show_evaluation(report,confusion_matrix(truth,preds,labels=[0,1,2]),float(np.mean(truth==preds)),losses,list(range(0,len(losses)*5,5)))
    except Exception:
        st.warning('Original evaluation files could not be read safely.')

metrics=read_metrics()
with st.sidebar:
    st.markdown('## ⚖️ Contract Intelligence')
    st.caption('GAT / NLP / RESEARCH DEMO')
    page=st.radio('Workspace',['Overview','Analyze contract','Model performance','Methodology'],label_visibility='collapsed')
    st.divider()
    if (RESULTS/'demo_model.pt').exists():
        st.caption('● Trained checkpoint available')
    else:
        st.caption('Checkpoint not yet available')
    st.markdown('[Source repository](https://github.com/caroline-18/GNN-Contract-Risk-Identification)')
    st.caption('Educational research only. Not legal advice.')

if page=='Overview':
    hero('OVERVIEW','Understand contracts beyond the text.','A graph-based research workspace for exploring contractual relationships and experimental clause-level risk signals.')
    companies=dataset_counts()
    if metrics:
        report=metrics['report']
        total=sum(metrics['train_class_counts'])+int(report['macro avg']['support'])
        kpis([('Contracts processed',metrics['train_contracts']+metrics['test_contracts']),('Text-block nodes',f'{total:,}'),('High-class recall',f"{report['High']['recall']:.2%}"),('Macro F1',f"{report['macro avg']['f1-score']:.2%}")])
    else:
        kpis([('Repository contracts',int(companies.Contracts.sum())),('Company folders',len(companies)),('Risk classes',3)])
    l,r=st.columns([1,1.35])
    with l:
        with st.container(border=True):
            st.subheader('Document split')
            if metrics:
                split=pd.DataFrame({'Split':['Training','Testing'],'Contracts':[metrics['train_contracts'],metrics['test_contracts']]})
                st.altair_chart(donut(split,'Split','Contracts',[NAVY,'#cbd5e1'],['Training','Testing']),width='stretch')
                st.caption('Document-level split; company and template overlap are possible.')
            else: st.info('Training metadata unavailable.')
    with r:
        with st.container(border=True):
            st.subheader('Dataset coverage')
            chart=alt.Chart(companies).mark_bar(color=NAVY,cornerRadiusEnd=4).encode(y=alt.Y('Company:N',sort='-x',title=None),x=alt.X('Contracts:Q',title='PDFs'),tooltip=['Company','Contracts']).properties(height=255)
            st.altair_chart(chart,width='stretch')
            st.caption('PDF files grouped by repository folder.')
    st.subheader('Explore the workflow')
    for col,(number,title,body) in zip(st.columns(4),[('01','Extract','PDF text blocks'),('02','Embed','MiniLM / 384 dimensions'),('03','Connect','Three relationship types'),('04','Classify','Two-layer GAT')]):
        with col:
            with st.container(border=True):
                st.caption(number); st.markdown(f'**{title}**');st.write(body)
    st.info('Select Analyze contract in the sidebar to try a fictional agreement or upload a public PDF. Labels are keyword-derived; the model is not validated for legal decisions.')

elif page=='Analyze contract':
    hero('ANALYSIS','Explore a contract','Run the trained GAT on a public PDF or a fictional example, then inspect predicted classes and relationships.')
    st.warning('Do not upload confidential or personal documents. Low predicted risk does not establish that a clause is safe. Not legal advice.')
    if not (RESULTS/'demo_model.pt').exists():
        st.info('Run the training workflow to publish a model checkpoint.');st.stop()
    source=st.radio('Choose an input',['Try a synthetic sample','Upload a PDF'],horizontal=True)
    if source=='Try a synthetic sample':
        content=make_sample()
        # PDF serialization may generate a random file ID each time. Use a stable source key.
        source_key='synthetic-sample-v1'
        st.caption('A fictional services agreement with payment, liability, indemnification and other example provisions.')
        st.download_button('Download sample PDF',content,'synthetic-contract.pdf','application/pdf')
    else:
        upload=st.file_uploader('Public PDF only · Maximum 5 MB / 20 pages / 250 text blocks',type=['pdf'])
        content=upload.getvalue() if upload is not None else None
        source_key=hashlib.sha256(content).hexdigest() if content else None
    if st.session_state.get('analysis_result',{}).get('source')!=source_key:
        st.session_state.pop('analysis_result',None)
    if st.button('Run contract analysis',type='primary',disabled=not content):
        st.session_state.pop('analysis_result',None)
        try:
            with st.spinner('Extracting text, generating embeddings and running GAT inference…'):
                result=analyze_pdf(content)
                result['source']=source_key
                st.session_state['analysis_result']=result
        except ValueError as exc: st.warning(str(exc))
        except Exception:
            logging.exception('Contract inference failed')
            st.error('Analysis failed. Try a smaller text-based PDF or inspect the deployment logs.')
    if 'analysis_result' in st.session_state:
        render_result(st.session_state['analysis_result'])

elif page=='Model performance':
    hero('EVALUATION','Measure the model, not just accuracy.','Held-out document evaluation, class-level performance and training diagnostics for the experimental checkpoint.')
    if metrics:
        st.caption(f"{metrics['epochs']} epochs · {metrics['train_contracts']} training documents · {metrics['test_contracts']} test documents · {metrics['skipped_empty_contracts']} empty PDFs skipped · weak supervision")
        show_evaluation(metrics['report'],metrics['confusion_matrix'],metrics['accuracy'],metrics['losses'],list(range(1,len(metrics['losses'])+1)))
        st.subheader('Training class imbalance')
        frame=pd.DataFrame({'Risk':CLASSES,'Blocks':metrics['train_class_counts']})
        st.dataframe(frame,hide_index=True,width='stretch')
        st.caption('Minority classes are very sparse. High recall comes at the cost of many false positives.')
        with st.expander('Original research evaluation'): original_results()
    else: original_results()

else:
    hero('METHODOLOGY','From documents to graphs.','The existing research pipeline combines semantic language representations with clause relationships and graph attention.')
    st.markdown('''### Architecture
    - **Extraction:** PDF text blocks segmented using PyMuPDF and heading patterns.
    - **Embeddings:** all-MiniLM-L6-v2, 384-dimensional features.
    - **Graph:** adjacent blocks, cosine similarity above 0.8, and references to defined terms. A simple graph retains one edge type per pair.
    - **Model:** two GAT layers; 64 hidden features, 4 attention heads, 0.6 dropout and three output classes.
    - **Supervision:** a keyword lexicon supplies heuristic training and evaluation labels.
    ### Limitations
    The classifier is not independently validated by legal experts. Scores are uncalibrated. Graph edges are not attention explanations. Extraction uses text blocks rather than guaranteed legal clause boundaries. The dataset is imbalanced, and evaluation may not generalize to unseen companies or templates. Scanned files require external OCR.
    ### Privacy
    The demo processes PDFs on the hosting server, not solely in your browser. Uploaded text and results can remain in your current Streamlit session; use Clear analysis to remove displayed results. Do not submit confidential or personal material.''')

st.divider()
st.caption('Contract Risk Intelligence · Graph Attention Networks · Educational research demonstration · Not legal advice')
