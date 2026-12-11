"""Custom dataset workspace for the existing churn application."""
import hashlib
import re
import io
import pandas as pd
import numpy as np
import altair as alt
import seaborn as sns
from html import escape
import streamlit as st
import matplotlib.pyplot as plt
import dynamic_train as dt


COLORS = {"No churn": "#34D399", "Churn": "#FB7185", "Low": "#34D399", "Medium": "#FBBF24", "High": "#FB7185"}


def readable_label(name):
    known = {'tenure': 'Tenure', 'MonthlyCharges': 'Monthly Charges', 'TotalCharges': 'Total Charges', 'SeniorCitizen': 'Senior Citizen', 'HasCrCard': 'Has Credit Card', 'IsActiveMember': 'Is Active Member', 'NumOfProducts': 'Number of Products'}
    if name in known:
        return known[name]
    return re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', str(name).replace('_', ' ')).strip().title()


def dark_chart(chart):
    return chart.configure(background='#121827').configure_view(stroke=None).configure_axis(labelColor='#CBD5E1', titleColor='#CBD5E1', gridColor='#334155', domainColor='#475569', tickColor='#475569').configure_legend(labelColor='#CBD5E1', titleColor='#CBD5E1')


def card(label, value, color="#818CF8"):
    st.markdown(f'<div style="border:1px solid #64748b55;border-top:3px solid {color};border-radius:12px;padding:16px;background:#64748b12"><div style="font-size:14px;opacity:.85">{escape(str(label))}</div><div style="font-size:28px;font-weight:700;color:{color}">{escape(str(value))}</div></div>', unsafe_allow_html=True)


def donut(data, category, count, palette):
    base = alt.Chart(data).encode(theta=alt.Theta(count+":Q", stack=True), color=alt.Color(category+":N", scale=alt.Scale(domain=list(palette), range=list(palette.values())), legend=alt.Legend(orient="bottom", title=None)), tooltip=[alt.Tooltip(category+":N"), alt.Tooltip(count+":Q", format=",d")])
    return dark_chart(base.mark_arc(innerRadius=60, outerRadius=95).properties(height=230))


def rate_chart(grouped):
    base = alt.Chart(grouped).encode(y=alt.Y("Group:N", sort="-x", title=None), x=alt.X("Rate:Q", title="Churn rate (%)", scale=alt.Scale(domain=[0,100])), tooltip=["Group:N", alt.Tooltip("Rate:Q", format=".1f"), "Customers:Q"])
    bars = base.mark_bar(cornerRadiusEnd=5).encode(color=alt.Color("Rate:Q", scale=alt.Scale(domain=[0,50,100], range=["#34D399","#FBBF24","#FB7185"]), legend=None))
    return dark_chart((bars + base.mark_text(align="left", dx=5, color="#E2E8F0", fontWeight="bold").encode(text=alt.Text("Rate:Q", format=".1f"))).properties(height=max(160, min(500, 28*len(grouped)))))


def render_dynamic_ui(page):
    st.title(page)
    if page == 'Dataset Upload':
        st.caption('Upload a labeled CSV, select the churn outcome and exclude identifiers.')
        upload = st.file_uploader('Upload labeled training CSV', type=['csv'], key='dyn_training')
        if upload is None and 'workspace_raw' not in st.session_state:
            st.info('Upload a CSV with customer features and a known churn outcome.')
            return
        raw = upload.getvalue() if upload is not None else st.session_state['workspace_raw']
        fingerprint = hashlib.sha256(raw).hexdigest()
        try:
            df = pd.read_csv(io.BytesIO(raw))
            if df.empty:
                raise ValueError('CSV has no data rows.')
        except Exception as e:
            st.error(f'Cannot read CSV: {e}')
            return
        if st.session_state.get('dyn_file') != fingerprint:
            st.session_state['dyn_file'] = fingerprint
            st.session_state.pop('dyn_result', None)
            st.session_state.pop('dyn_single_result', None)
        a,b,c = st.columns(3)
        a.metric('Rows', len(df)); b.metric('Columns', len(df.columns)); c.metric('Missing cells', int(df.isna().sum().sum()))
        st.dataframe(df.head(20), hide_index=True)
        candidates = dt.suggest_target_columns(df)
        if not candidates:
            st.error('No binary target column detected. A labeled churn dataset is required.')
            return
        previous = st.session_state.get('workspace_config')
        same = previous is not None and previous[0] == fingerprint
        target = st.selectbox('Target column (actual churn outcome)', candidates, index=candidates.index(previous[1]) if same and previous[1] in candidates else 0, key=f'dyn_target_{fingerprint}')
        labels = dt.get_target_labels(df, target)
        if len(labels) != 2:
            st.error('Choose a target with two nonblank labels.'); return
        guess = previous[2] if same and previous[1] == target else dt.suggest_positive_label(df, target)
        pos = st.selectbox('Which label means churned?', labels, index=labels.index(guess) if guess in labels else 0, key=f'dyn_pos_{fingerprint}_{target}')
        excluded = st.multiselect('Exclude IDs, personal identifiers and outcome-derived features', [c for c in df.columns if c != target], default=previous[3] if same and previous[1] == target else dt.suggest_id_columns(df,target), key=f'dyn_exclude_{fingerprint}_{target}')
        st.caption('Exclude any column that would not be available before a customer churns. Automatic detection cannot identify every leakage feature.')
        st.session_state['workspace_raw'] = raw
        st.session_state['workspace_config'] = (fingerprint, target, pos, excluded)
        st.success('Dataset ready. Open Customer Analytics or Train & Compare from the sidebar.')
        return
    if 'workspace_config' not in st.session_state:
        st.info('Open Dataset Upload in the sidebar and configure a labeled CSV first.')
        return
    fingerprint, target, pos, excluded = st.session_state['workspace_config']
    df = pd.read_csv(io.BytesIO(st.session_state['workspace_raw']))
    signature = (fingerprint, target, pos, tuple(sorted(excluded)))
    if page == 'Customer Analytics':
        valid = df[target].notna() & df[target].astype(str).str.strip().ne('')
        churn = int((df.loc[valid,target].astype(str).str.strip() == pos).sum())
        total = int(valid.sum())
        for col, label, value, color in zip(st.columns(4), ['Labeled customers','Active','Churned','Churn rate'], [f'{total:,}',f'{total-churn:,}',f'{churn:,}',f'{churn/max(total,1):.1%}'], ['#818CF8','#34D399','#FB7185','#FBBF24']):
            with col: card(label,value,color)
        left,right = st.columns([1,2])
        with left:
            st.subheader('Customer distribution')
            st.altair_chart(donut(pd.DataFrame({'Status':['No churn','Churn'],'Customers':[total-churn,churn]}),'Status','Customers',{k:COLORS[k] for k in ['No churn','Churn']}), use_container_width=True)
        with right:
            st.subheader('Explore churn by feature')
            choices = [c for c in df.columns if c != target and c not in excluded and df[c].nunique() >= 2 and (df[c].nunique() <= 30 or pd.api.types.is_numeric_dtype(df[c]))]
            if choices:
                feature = st.selectbox('Group customers by', choices, key=f'dyn_analytics_{fingerprint}_{target}')
                groups = df.loc[valid,feature]
                if groups.nunique()>30:
                    groups = pd.qcut(groups, q=5, duplicates='drop').astype(str)
                grouped = pd.DataFrame({'Group':groups.astype('string').fillna('Missing'), 'Churn':(df.loc[valid,target].astype(str).str.strip()==pos).astype(int)})
                summary = grouped.groupby('Group').Churn.agg(Rate='mean', Customers='size').reset_index()
                summary['Rate'] *= 100
                st.altair_chart(rate_chart(summary),use_container_width=True)
                eligible = summary[summary.Customers >= 10]
                if not eligible.empty:
                    top = eligible.sort_values('Rate',ascending=False).iloc[0]
                    st.info(f"Highest observed churn group (at least 10 records): {top['Group']} — {top['Rate']:.1f}% across {top['Customers']} customers. Association, not causation.")
            else:
                st.info('No suitable feature available for grouped analytics.')
    elif page == 'Train & Compare':
        signature = (fingerprint,target,pos,tuple(sorted(excluded)))
        if st.button('Train all four models', type='primary', key='dyn_train_button'):
            st.session_state.pop('dyn_result', None)
            st.session_state.pop('dyn_single_result', None)
            progress = st.progress(0, text='Preparing dataset')
            try:
                result = dt.train_models(df,target,pos,excluded,progress_callback=lambda step,total,msg: progress.progress(step/total,text=msg))
                st.session_state['dyn_result'] = (signature,result)
                progress.progress(1.0,text='Training complete')
            except Exception as e:
                progress.empty(); st.error(f'Training failed: {e}')
        saved = st.session_state.get('dyn_result')
        if saved is None or saved[0] != signature:
            st.info('Train with the current dataset and settings to unlock predictions.')
            return
        result = saved[1]
        st.success(f"Best model: {result['best_model']} — {result['config']['selection_metric']}")
        st.caption(f"Training rows: {result['train_rows']:,} | Test rows: {result['test_rows']:,}")
        for warning in result['warnings']:
            st.warning(warning)
        metrics = result['metrics']
        display_metrics = metrics.copy()
        for metric in ['CV F1', 'Accuracy', 'Precision', 'Recall', 'F1']:
            display_metrics[metric] = display_metrics[metric].map(lambda v: f"{v:.2%}")
        st.dataframe(display_metrics, hide_index=True, use_container_width=True)
        long = metrics.melt(id_vars='Model',value_vars=['Accuracy','Precision','Recall','F1'],var_name='Metric',value_name='Score')
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(x=alt.X('Model:N',axis=alt.Axis(labelAngle=-15),title=None),xOffset='Metric:N',y=alt.Y('Score:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),color=alt.Color('Metric:N',scale=alt.Scale(domain=['Accuracy','Precision','Recall','F1'],range=['#60A5FA','#FBBF24','#34D399','#A78BFA'])),tooltip=['Model:N','Metric:N',alt.Tooltip('Score:Q',format='.2%')]).properties(height=260)
        st.altair_chart(dark_chart(chart),use_container_width=True)
        st.download_button('Download model metrics', metrics.to_csv(index=False).encode(), 'custom_metrics.csv', 'text/csv', key='dyn_metrics')
        st.subheader('Confusion matrices')
        # Narrow center columns keep the 2x2 grid compact on wide screens.
        for i, (name, cm) in enumerate(result['confusion_matrices'].items()):
            if i % 2 == 0:
                _, left, right, _ = st.columns([1, 2, 2, 1])
            fig, ax = plt.subplots(figsize=(4.2, 2.65), facecolor='#121827')
            ax.set_facecolor('#121827')
            labels = [result['class_labels']['negative'], result['class_labels']['positive']]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                        xticklabels=labels, yticklabels=labels, ax=ax,
                        annot_kws={'size': 12}, linewidths=1, linecolor='#121827')
            ax.set_title(name, color='#E2E8F0', fontsize=11, pad=8)
            ax.set_xlabel('Predicted label', color='#CBD5E1', fontsize=9)
            ax.set_ylabel('Actual label', color='#CBD5E1', fontsize=9)
            ax.tick_params(colors='#CBD5E1', labelsize=9, length=0)
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
            fig.tight_layout(pad=0.7)
            (left if i % 2 == 0 else right).pyplot(fig)
            plt.close(fig)
        model = result['best_model']
        bundle = dt.get_model_bundle(result, model)
        if st.button('Save best model', key='dyn_save'):
            try:
                path = dt.save_model(result,model_name=model)
                st.success(f'Saved to {path}')
            except Exception as e:
                st.error(str(e))
    else:
        saved = st.session_state.get('dyn_result')
        if saved is None or saved[0] != signature:
            st.info('Train models in Train & Compare first.')
            return
        result = saved[1]
        model = result['best_model']
        bundle = dt.get_model_bundle(result, model)
        meta = bundle['feature_metadata']
        if page == 'Single Prediction':
            st.caption(f"Using best model: {model}.")
            st.subheader('Single customer prediction')
            meta = bundle['feature_metadata']
            with st.form(f'dyn_single_{signature}_{model}'):
                values = {}
                cols = st.columns(3)
                for i,f in enumerate(meta['numeric']+meta['categorical']):
                    with cols[i%3]:
                        if f['type']=='numeric':
                            values[f['name']] = st.number_input(readable_label(f['name']), value=float(f['default']), key=f'dyn_num_{signature}_{f["name"]}')
                        else:
                            opts = f['options'] or ['']
                            values[f['name']] = st.selectbox(readable_label(f['name']),opts,index=opts.index(f['default']) if f['default'] in opts else 0,key=f'dyn_cat_{signature}_{f["name"]}')
                submitted = st.form_submit_button('Predict churn')
            if submitted:
                try:
                    p = dt.predict_single(bundle,values)
                    st.session_state['dyn_single_result'] = (signature, model, p)
                except Exception as e:
                    st.error(str(e))
            previous = st.session_state.get('dyn_single_result')
            if previous and previous[:2] == (signature, model):
                p = previous[2]
                st.subheader('Prediction results')
                a,b,c = st.columns(3)
                color = COLORS.get(p['risk_level'],'#818CF8')
                with a: card('Predicted label',p['prediction'],color)
                with b: card('Estimated churn probability',f"{p['churn_probability']:.1%}",color)
                with c: card('Risk level',p['risk_level'],color)
                probability = float(p['churn_probability'])
                st.markdown(f'<div style="height:14px;background:#64748b44;border-radius:8px;overflow:hidden"><div style="height:100%;width:{probability*100:.2f}%;background:{color}"></div></div>',unsafe_allow_html=True)
                st.markdown('**Suggested retention action**')
                st.info({'High':'Consider a proactive service check and a relevant retention offer.','Medium':'Consider a satisfaction check and monitor engagement.','Low':'Maintain regular service and engagement.'}.get(p['risk_level'],'Review customer needs.'))
                st.caption('Model estimate, not a guarantee or a calibrated probability.')
        elif page == 'Bulk Prediction':
            st.caption(f"Using model: {model}. Upload a separate CSV containing the required features.")
            st.subheader('Bulk prediction')
            st.download_button('Download input template',pd.DataFrame(columns=meta['feature_order']).to_csv(index=False).encode(),'prediction_template.csv','text/csv',key='dyn_template')
            batch = st.file_uploader('Upload customers to predict',type=['csv'],key=f'dyn_batch_{signature}_{model}')
            if batch is not None:
                try:
                    incoming = pd.read_csv(io.BytesIO(batch.getvalue()))
                    missing = dt.get_missing_features(bundle,incoming)
                    if missing:
                        st.error('Missing required features: '+', '.join(missing))
                    else:
                        output = dt.predict_bulk(bundle,incoming)
                        counts = output['Risk_Level'].value_counts().reindex(['Low','Medium','High'],fill_value=0)
                        for col, risk in zip(st.columns(3),counts.index):
                            with col: card(risk+' risk',f'{counts[risk]:,}',COLORS[risk])
                        st.altair_chart(donut(counts.rename_axis('Risk').reset_index(name='Customers'),'Risk','Customers',{k:COLORS[k] for k in counts.index}),use_container_width=True)
                        st.caption(f'{len(output):,} customers processed. Preview shows up to 100 rows; download includes all results.')
                        prediction_columns = ['Churn_Prediction', 'Churn_Probability', 'Risk_Level']
                        front = [c for c in prediction_columns if c in output.columns]
                        preview = output[front + [c for c in output.columns if c not in front]].head(100).copy()
                        if 'Churn_Probability' in preview:
                            preview['Churn_Probability'] = preview['Churn_Probability'].map(lambda v: f'{v:.1%}')
                        st.dataframe(preview,hide_index=True,use_container_width=True)
                        st.download_button('Download predictions',output.to_csv(index=False).encode(),'churn_predictions.csv','text/csv',key='dyn_download')
                except Exception as e:
                    st.error(f'Prediction failed: {e}')
