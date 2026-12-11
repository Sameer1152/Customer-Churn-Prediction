import hmac
import io
import pandas as pd
import altair as alt
import streamlit as st
from dynamic_ui import render_dynamic_ui

st.set_page_config(page_title='Churn Analytics', page_icon='📊', layout='wide')
USERNAME, PASSWORD = 'admin', 'admin123'  # Local demonstration only
st.session_state.setdefault('logged_in', False)
st.session_state.setdefault('page', 'Home')

st.markdown('''<style>
.stApp {background:#0f172a;color:#f8fafc}
[data-testid="stSidebar"] {background:#111c30;border-right:1px solid #334155}
[data-testid="stHeader"] {background:transparent}
.block-container {max-width:100%;padding:2rem 3rem}
h1,h2,h3 {color:#f8fafc!important}
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {background:#4f46e5;color:white;border:0;border-radius:9px;min-height:42px}
[data-testid="stForm"], [data-testid="stMetric"] {background:#1e293b;border:1px solid #334155;border-radius:14px;padding:20px}
.stButton button[kind="secondary"] {background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:9px;min-height:42px}
.hero {background:linear-gradient(110deg,#4338ca,#1d4ed8);border-radius:18px;padding:28px;margin-bottom:22px;color:white}
.hero h1 {margin:0;font-size:34px}.hero p {color:#dbeafe;margin:10px 0 0}
.card {background:#1e293b;border:1px solid #334155;border-radius:14px;padding:20px;min-height:140px;margin-bottom:12px}
.card p {color:#aabbd1;font-size:14px}.card h3 {font-size:19px;margin:8px 0}
</style>''', unsafe_allow_html=True)

PAGES = ['Home','Dataset Upload','Customer Analytics','Train & Compare','Single Prediction','Bulk Prediction']
ICONS = ['🏠','📂','📊','⚙️','👤','📑']

def go(page):
    st.session_state.page = page

def login():
    st.markdown('<style>.stApp{background:linear-gradient(135deg,#0f172a,#172554,#1e1b4b)}[data-testid="stSidebar"]{display:none}</style>', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center;margin:45px 0 30px"><div style="color:#a5b4fc;letter-spacing:3px">MACHINE LEARNING PLATFORM</div><h1 style="font-size:44px">Churn Analytics</h1><p style="color:#aabbd1">Customer Intelligence &amp; Predictive Analytics</p></div>', unsafe_allow_html=True)
    _, center, _ = st.columns([1,1.2,1])
    with center:
        with st.form('login_form'):
            st.subheader('Welcome Back')
            st.caption('Sign in to access your analytics workspace.')
            user = st.text_input('Username')
            password = st.text_input('Password', type='password')
            submitted = st.form_submit_button('Sign In', use_container_width=True)
        if submitted:
            if hmac.compare_digest(user.encode(), USERNAME.encode()) and hmac.compare_digest(password.encode(), PASSWORD.encode()):
                st.session_state.logged_in = True
                go('Home')
                st.rerun()
            else:
                st.error('Invalid username or password.')
        st.caption('B.Tech CSE | Machine Learning Minor Project')

def home():
    st.markdown('<div class="hero"><h1>Welcome, Admin</h1><p>Customer intelligence and predictive analytics — workspace overview.</p></div>', unsafe_allow_html=True)
    config = st.session_state.get('workspace_config')
    raw = st.session_state.get('workspace_raw')
    total = churn = None
    result = None
    if config is not None and raw is not None:
        fingerprint, target, pos, excluded = config
        df = pd.read_csv(io.BytesIO(raw))
        labels = df[target].astype(str).str.strip()
        valid = df[target].notna() & labels.ne('')
        total = int(valid.sum())
        churn = int((labels[valid] == pos).sum())
        saved = st.session_state.get('dyn_result')
        if saved is not None and saved[0] == (fingerprint, target, pos, tuple(sorted(excluded))):
            result = saved[1]
    best = result['best_model'] if result else '—'
    score = '—'
    if result:
        score = f"{result['metrics'].loc[result['metrics']['Model'] == best, 'CV F1'].iloc[0]:.1%}"
    for col, (label, value) in zip(st.columns(4), [('Dataset status','Loaded' if total is not None else 'Not uploaded'), ('Labeled customers',f'{total:,}' if total is not None else '—'), ('Best model',best), ('Best CV F1',score)]):
        col.metric(label,value)
    st.caption('Model status: ' + ('Training complete' if result else 'Not trained for current dataset settings'))
    left, right = st.columns(2)
    with left:
        st.subheader('Customer distribution')
        if total is not None and total > 0:
            st.caption(f'Active: {total-churn:,} | Churned: {churn:,} | Churn rate: {churn/total:.1%}')
            data = pd.DataFrame({'Status':['Active','Churned'],'Customers':[total-churn,churn]})
            chart = alt.Chart(data).mark_arc(innerRadius=65).encode(theta='Customers:Q',color=alt.Color('Status:N',scale=alt.Scale(domain=['Active','Churned'],range=['#34d399','#fb7185'])),tooltip=['Status:N','Customers:Q']).properties(height=250,background='#0f172a').configure_view(stroke=None).configure_legend(labelColor='#e2e8f0',titleColor='#e2e8f0')
            st.altair_chart(chart,use_container_width=True,theme=None)
        else:
            st.info('Upload a labeled dataset to see customer distribution.')
    with right:
        st.subheader('Model performance')
        if result:
            chart = alt.Chart(result['metrics']).mark_bar(cornerRadiusEnd=4).encode(y=alt.Y('Model:N',sort='-x',title=None),x=alt.X('CV F1:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='%')),color=alt.condition(alt.datum.Model == best,alt.value('#818cf8'),alt.value('#475569')),tooltip=['Model:N',alt.Tooltip('CV F1:Q',format='.2%')]).properties(height=250,background='#0f172a').configure_view(stroke=None).configure_axis(labelColor='#e2e8f0',titleColor='#e2e8f0',gridColor='#334155')
            st.altair_chart(chart,use_container_width=True,theme=None)
        else:
            st.info('Train the four models to see their cross-validation scores.')
    st.divider()
    st.subheader('Application workflow')
    st.info('Upload dataset → Explore analytics → Train models → Generate predictions → Export results')
    st.subheader('Supported algorithms')
    for col, name in zip(st.columns(4), ['Logistic Regression','Decision Tree','Random Forest','Gradient Boosting']):
        col.markdown(f'<div class="card" style="min-height:65px;padding:14px"><h3>{name}</h3></div>',unsafe_allow_html=True)

def logout():
    st.session_state.clear()

if not st.session_state.logged_in:
    login()
else:
    with st.sidebar:
        st.title('Churn Analytics')
        st.caption('Customer Intelligence Platform')
        st.success('Admin Online')
        st.divider()
        for page, icon in zip(PAGES, ICONS):
            st.button(f'{icon} {page}', key='nav_'+page, on_click=go, args=(page,), use_container_width=True, type='primary' if st.session_state.page == page else 'secondary')
        st.divider()
        st.button('🚪 Logout', on_click=logout, use_container_width=True)
    if st.session_state.page == 'Home':
        home()
    else:
        render_dynamic_ui(st.session_state.page)
