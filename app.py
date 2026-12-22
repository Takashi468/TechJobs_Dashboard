import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title='Tech Jobs in the AI Era', page_icon='📉', layout='wide')

@st.cache_data
def load_data():
    weekly = pd.read_csv('tech_jobs_weekly_prepared.csv', parse_dates=['Date'])
    panel = pd.read_csv('sector_weekly_US.csv', parse_dates=['Date'])
    forecast = pd.read_csv('forecast_tech_12w.csv', parse_dates=['Date', 'Forecast_Date'])
    return weekly, panel, forecast

weekly, panel, forecast = load_data()
info = joblib.load('saved_models/best_model_info.pkl')
TECH = ['Software_Dev', 'Data_Analytics', 'IT_Systems', 'IT_Infra_Ops']
CHATGPT = pd.Timestamp('2022-11-30')

st.title('📉 ตลาดงานสาย Tech ในยุค AI (US)')
st.caption('ข้อมูล: Indeed Hiring Lab (Job Postings Index, AI Tracker) · Layoffs.fyi | 1 ก.พ. 2020 = 100')

last = weekly.iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric('Tech_Avg ล่าสุด', f"{last['Tech_Avg']:.1f}", f"{last['Tech_Avg'] - 100:.1f} จากก่อนโควิด")
c2.metric('ตลาดงานรวม', f"{last['All_Sectors']:.1f}", f"{last['All_Sectors'] - 100:.1f} จากก่อนโควิด")
c3.metric('ประกาศงานที่เกี่ยวกับ AI', f"{last['AI_Share']:.2f}%")
c4.metric('ข้อมูลล่าสุด', f"{last['Date']:%d %b %Y}")

PHASES = ['1. Pre-ChatGPT', '2. Tech Decline', '3. AI Surge']
PHASE_COLORS = {'1. Pre-ChatGPT': 'rgba(0,180,216,0.12)', '2. Tech Decline': 'rgba(230,57,70,0.12)', '3. AI Surge': 'rgba(244,162,97,0.18)'}
BOUNDS = [weekly['Date'].min(), CHATGPT, pd.Timestamp('2025-01-01'), weekly['Date'].max()]

def shade_phases(fig):
    for p, s, e in zip(PHASES, BOUNDS[:-1], BOUNDS[1:]):
        fig.add_vrect(x0=s, x1=e, fillcolor=PHASE_COLORS[p], line_width=0, layer='below',
                      annotation_text=p, annotation_position='top left', annotation_font_size=11)
    return fig

tab0, tab1, tab2, tab3 = st.tabs(['AI ทำให้งาน Tech หายจริงไหม?', 'สำรวจสายอาชีพ', 'AI และ Layoff',
                                  f"พยากรณ์ {info['horizon_weeks']} สัปดาห์"])

with tab0:
    st.markdown('**งาน Tech ร่วงก่อน AI บูม:** ช่วงที่งาน Tech ลดลงหนัก (Phase 2) สัดส่วนงาน AI แทบไม่เปลี่ยน '
                'ส่วนช่วงที่งาน AI พุ่ง (Phase 3) งาน Tech ทรงตัว')
    fig = make_subplots(specs=[[{'secondary_y': True}]])
    fig.add_trace(go.Scatter(x=weekly['Date'], y=weekly['Tech_Avg'], name='Tech_Avg', line=dict(color='#0077B6', width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=weekly['Date'], y=weekly['AI_Share'], name='AI_Share (%)', line=dict(color='#E63946', width=3)), secondary_y=True)
    shade_phases(fig)
    fig.update_layout(height=480, hovermode='x unified', template='plotly_white', legend=dict(orientation='h', y=-0.12))
    fig.update_yaxes(title_text='Tech Job Postings Index', secondary_y=False)
    fig.update_yaxes(title_text='AI-related postings (%)', secondary_y=True, showgrid=False)
    st.plotly_chart(fig, width='stretch')
    ph = weekly.groupby('Phase').agg(Tech_เริ่ม=('Tech_Avg', 'first'), Tech_สิ้นสุด=('Tech_Avg', 'last'),
                                     AI_เริ่ม=('AI_Share', 'first'), AI_สิ้นสุด=('AI_Share', 'last'))
    ph['r (Tech, AI)'] = [weekly[weekly.Phase == p]['Tech_Avg'].corr(weekly[weekly.Phase == p]['AI_Share']) for p in ph.index]
    st.dataframe(ph.round(2), width='stretch')
    c1, c2 = st.columns(2)
    c1.metric('ตำแหน่ง Senior / Manager (ก.พ. 2020 → ก.พ. 2025)', '-19%')
    c2.metric('ตำแหน่ง Junior / Standard (ก.พ. 2020 → ก.พ. 2025)', '-34%')
    st.caption('Junior/Senior: Indeed Hiring Lab (30 ก.ค. 2025)')

with tab1:
    all_sectors = sorted(panel['Sector'].unique())
    sel = st.multiselect('เลือกสายอาชีพ (เปรียบเทียบได้ทั้ง 47 สาย)', all_sectors,
                         default=['Software Development', 'Data & Analytics', 'Nursing', 'Construction'])
    start = st.slider('ตั้งแต่ปี', 2020, int(weekly['Year'].max()), 2020)
    d = panel[panel['Sector'].isin(sel) & (panel['Date'].dt.year >= start)]
    fig = go.Figure()
    for sct, g in d.groupby('Sector'):
        fig.add_trace(go.Scatter(x=g['Date'], y=g['Index'], name=sct, line=dict(width=3 if g['Is_Tech'].iloc[0] else 1.6)))
    fig.add_hline(y=100, line_color='grey', annotation_text='ก่อนโควิด')
    fig.add_vline(x=CHATGPT.timestamp() * 1000, line_dash='dot', line_color='red', annotation_text='ChatGPT')
    fig.update_layout(height=480, hovermode='x unified', template='plotly_white')
    st.plotly_chart(fig, width='stretch')
    latest = panel[panel['Date'] == panel['Date'].max()].sort_values('Index')
    fig = go.Figure(go.Bar(x=latest['Index'], y=latest['Sector'], orientation='h',
                           marker_color=['#E63946' if t else '#9e9e9e' for t in latest['Is_Tech']]))
    fig.add_vline(x=100, line_color='black')
    fig.update_layout(height=900, template='plotly_white', title='ดัชนีล่าสุดทุกสายอาชีพ (สีแดง = สาย Tech)')
    st.plotly_chart(fig, width='stretch')

with tab2:
    fig = make_subplots(specs=[[{'secondary_y': True}]])
    fig.add_trace(go.Scatter(x=weekly['Date'], y=weekly['Tech_Avg'], name='Tech_Avg'), secondary_y=False)
    fig.add_trace(go.Scatter(x=weekly['Date'], y=weekly['AI_Share'], name='AI_Share (%)', line=dict(color='red')), secondary_y=True)
    fig.update_layout(title='ประกาศงาน Tech ลดลง ขณะที่ประกาศงานที่เกี่ยวกับ AI เพิ่มขึ้น', height=420, template='plotly_white')
    st.plotly_chart(fig, width='stretch')
    fig = make_subplots(specs=[[{'secondary_y': True}]])
    fig.add_trace(go.Scatter(x=weekly['Date'], y=weekly['Tech_Avg'], name='Tech_Avg'), secondary_y=False)
    fig.add_trace(go.Scatter(x=weekly['Date'], y=weekly['Layoffs_12w'], name='Layoffs (12w)', fill='tozeroy',
                             line=dict(color='#E63946', dash='dash')), secondary_y=True)
    fig.update_layout(title='ประกาศงาน Tech เทียบกับการ Layoff', height=420, template='plotly_white')
    st.plotly_chart(fig, width='stretch')

with tab3:
    st.markdown(f"**โมเดล:** {info['model_name']} · MAE {info['mae']:.2f} จุด "
                f"(Baseline {info['baseline_mae']:.2f}) · RMSE {info['rmse']:.2f} · R² {info['r2_score']:.3f}")
    sector = st.selectbox('เลือกสายงาน', forecast['Sector'].tolist())
    f = forecast[forecast['Sector'] == sector].iloc[0]
    hist = panel[(panel['Sector'] == sector) & (panel['Date'] >= panel['Date'].max() - pd.Timedelta(weeks=104))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist['Date'], y=hist['Index'], name='ข้อมูลจริง'))
    fig.add_trace(go.Scatter(x=[f['Date'], f['Forecast_Date']], y=[f['Index'], f['Predicted_Index_12w']],
                             name='พยากรณ์', line=dict(dash='dash', color='red'), mode='lines+markers'))
    fig.update_layout(height=450, template='plotly_white', title=f'{sector}: พยากรณ์อีก {info["horizon_weeks"]} สัปดาห์')
    st.plotly_chart(fig, width='stretch')
    st.metric(f"ดัชนีที่พยากรณ์ ณ {f['Forecast_Date']:%d %b %Y}", f"{f['Predicted_Index_12w']:.1f}",
              f"{f['Predicted_Return_12w'] * 100:+.1f}%")
    st.dataframe(forecast, width='stretch')
    st.caption('ผลพยากรณ์คำนวณจาก notebook ณ วันที่รันล่าสุด ไม่ได้อัปเดตอัตโนมัติ')
