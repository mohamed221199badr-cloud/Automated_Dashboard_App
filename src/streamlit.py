import plotly.express as px
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 
import io
import html
import os
import warnings
import numpy as np
from pandas.plotting import scatter_matrix
from helper import analysis_button, cat, drawpivot, eda_target, feature_insight, group, load_data, num
from controllers import DataController ,ProjectController
from app.data.profile import profile_dataframe
from app.analysis.eda import run_eda
from app.analysis.insights import run_insights
from app.llm.explain import explain_insights
from app.llm.gemini import get_client
from app.chat.graph import ask as chat_ask
from app.chat.tools import Data as ChatData
import hashlib, json as _json
from app.analysis import charts
from app.data.sql import ReadOnlyDB, SQLConnectionError
from app.security.sql_guard import SQLNotAllowed
from helper.config import get_settings
from helper.auto_briefing import generate_briefing
from helper.anomaly import detect_anomalies
from helper.suggested_questions import suggest_questions
from helper.explain_change import explain_change
from helper.data_story import build_story
from helper.story_video import make_story_video, default_tts
from PIL import Image
        
# Ignore only deprecation and future warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)



st.set_page_config(page_title="Explore Your Dataset", page_icon= ':bar_chart:',
                    layout="wide",  
                    initial_sidebar_state="expanded")


with st.sidebar:
    st.image(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo.png"))
    st.title("Automated EDA project")
    st.info ("This project is used to Explore your data set  by easy and interactive dashboard   with preprocessing just upload your data or Explore the project by defult data set (Churn Dataset) :heart_eyes: by:[Mohamed Badr](https://www.linkedin.com/in/mohamed-badr-301378248/?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=android_app) :heart_eyes:")
    file = st.file_uploader("Upload Your Dataset To exlore it and make easy interactive dashboard ,By Defult Churn Data-Set is uploaded ")

    with st.expander("🗄️ Or connect to a SQL database (read-only)"):
        st.caption("Only SELECT queries run, on a read-only connection. The URL is kept in memory for this session only. "
                   "Supported: SQLite, PostgreSQL, MySQL (the last two need their Python driver installed).")
        db_url = st.text_input("Database URL", type="password", placeholder="sqlite:///path/to/file.db")
        if st.button("Connect") and db_url:
            try:
                _cfg = get_settings()
                st.session_state["db"] = ReadOnlyDB(db_url, _cfg.SQL_MAX_ROWS, _cfg.SQL_TIMEOUT_SECONDS)
                st.session_state.pop("sql_df", None)
            except SQLConnectionError as e:
                st.session_state.pop("db", None)
                st.error(str(e))
        _db = st.session_state.get("db")
        if _db is not None:
            st.success("Connected (read-only)")
            _tables = _db.tables()
            _table = st.selectbox("Table", _tables) if _tables else None
            _custom = st.text_area("Or a custom SELECT query (optional)", placeholder="SELECT ... FROM ...")
            c_load, c_off = st.columns(2)
            if c_load.button("Load data"):
                try:
                    st.session_state["sql_df"] = _db.query(_custom) if _custom.strip() else _db.load_table(_table)
                    st.session_state["sql_label"] = "custom query" if _custom.strip() else _table
                except (SQLNotAllowed, SQLConnectionError) as e:
                    st.error(str(e))
            if c_off.button("Disconnect"):
                _db.close()
                for _k in ("db", "sql_df", "sql_label"):
                    st.session_state.pop(_k, None)
                st.rerun()
        if "sql_df" in st.session_state and file is None:
            st.info(f"Using SQL data: {st.session_state['sql_label']} ({len(st.session_state['sql_df']):,} rows)")

    if file is None and "sql_df" in st.session_state:
        df = st.session_state["sql_df"].copy()
    else:
        df = load_data(file)
    cat_f= cat(df)
    num_f=num(df)
    target=st.selectbox("Target Column:",df.columns[::-1])

    summary_stat = "📋Basic Information And summary Statistics"
    general_eda = "📊General EDA"
    dashboard = '🎮Interactive Dashboard'
    eda_report = '🤖Automated EDA Report'
    insights_page = '💡Proactive Insights'
    chat_page = '💬Chat with your data'

    choice = st.radio("Navigation", [summary_stat,general_eda,dashboard,eda_report,insights_page,chat_page])


@st.cache_data(show_spinner=False)
def _cached_briefing(data):
    try:
        _c = get_client()
        _fn = (lambda p: _c.generate(p, max_output_tokens=400).text) if _c.available else None
    except Exception:
        _fn = None
    return generate_briefing(data, llm_client=_fn)


@st.cache_data(show_spinner=False)
def _cached_questions(key, _df):
    try:
        _c = get_client()
        _fn = (lambda p: _c.generate(p, max_output_tokens=300).text) if _c.available else None
    except Exception:
        _fn = None
    return suggest_questions(_df, llm_client=_fn)


# Cairo (Google Fonts) for the Arabic blocks only. If the font cannot load, the browser falls back to the default font.
_AR_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600&display=swap');
div[data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] .ar-marker),
div[data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] .ar-marker) button p,
.ar-brief { font-family: 'Cairo', 'Source Sans Pro', sans-serif; }
.ar-brief { direction: rtl; text-align: right; }
div[data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] .ar-marker) button { width: 100%; min-height: 4.5rem; direction: rtl; }
</style>"""

# The "why?" section reuses the Cairo font already loaded by the briefing CSS (no second font load), RTL for Arabic.
_WHY_CSS = """<style>
div[data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] .why-marker) { direction: rtl; text-align: right; }
div[data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] .why-marker) * { font-family: 'Cairo', 'Source Sans Pro', sans-serif; }
</style>"""


def _sq_emoji(q):  # generic emoji by question type, used for the button label only
    return "🧮" if "إجمالي" in q else "📊" if "متوسط" in q else "📈" if "تغير" in q else "💡"



if choice== summary_stat:
    
    st.image('https://www.datasciencedegreeprograms.net/wp-content/uploads/2021/08/shutterstock_1642441465-2048x1225.jpg')
    # Cairo (Google Fonts) for the Arabic blocks only. If the font cannot load, the browser falls back to the default font.
    st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600&display=swap');
div[data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] .ar-marker),
div[data-testid="stVerticalBlock"]:has(> div[data-testid="element-container"] .ar-marker) button p,
.ar-brief { font-family: 'Cairo', 'Source Sans Pro', sans-serif; }
.ar-brief { direction: rtl; text-align: right; }
</style>""", unsafe_allow_html=True)
    with st.expander("📋 ملخص سريع", expanded=False):
        try:
            st.markdown(f'<div class="ar-brief">{html.escape(_cached_briefing(df))}</div>', unsafe_allow_html=True)
        except Exception:
            st.caption("تعذر إنشاء الملخص السريع.")
    try:  # anomalies: fixed z-score code, no LLM; if anything fails the section is skipped
        _anomalies = detect_anomalies(df, max_items=5)
        if _anomalies:
            with st.expander(f"⚠️ شواذ محتملة ({len(_anomalies)})", expanded=False):
                for _a in _anomalies:
                    _badge = "🔴" if _a["severity"] == "high" else "🟡"
                    st.write(
                        f"{_badge} {_a['column']} — قيمة {_a['value']:.2f} "
                        f"(انحراف {_a['zscore']:+.1f}σ) في الصف {_a['row_index']}"
                    )
                st.caption(
                    "القيم دي بعيدة إحصائيًا عن المتوسط. قد تكون خطأ إدخال أو حدث حقيقي يستحق النظر."
                )
        else:
            st.caption("✅ لم نرصد شواذ إحصائية واضحة.")
    except Exception:
        pass
    with st.container():
        st.markdown(_WHY_CSS + '<span class="why-marker"></span>', unsafe_allow_html=True)
        st.markdown("### 🔍 ليه؟")
        st.caption("اختار رقم عايز تفهم تغيّر ليه (المؤشر) وطريقة تقسيمه (التصنيف)، وهنوريك أكتر 3 فئات أثّرت في التغيير. "
                   "الأداة بتقارن النص التاني من البيانات بالنص الأول (بترتيب التاريخ لو فيه عمود تاريخ).")
        _num_cols = [c for c in df.select_dtypes(include='number').columns if df[c].dropna().nunique() > 2]  # skip 0/1 flags
        _cat_cols = [c for c in df.select_dtypes(include=['object','category']).columns if 2 <= df[c].nunique() <= 50]
        if not _num_cols:
            st.caption("لازم عمود رقمي فيه تنوع (مش 0/1).")
        elif not _cat_cols:
            st.caption("الأداة دي محتاجة عمود تصنيفي (نص فيه من 2 الى 50 قيمة مختلفة).")
        else:
            # sensible default: put columns that are not 0/1 flags or unique IDs first (all stay selectable)
            _good = [c for c in _num_cols if 2 < df[c].nunique() < len(df)]
            _num_cols = _good + [c for c in _num_cols if c not in _good]
            _c1, _c2 = st.columns(2)
            _m = _c1.selectbox("المؤشر (رقم)", _num_cols, key="why_metric", help="العمود الرقمي اللي عايز تعرف سبب تغيره")
            _d = _c2.selectbox("التصنيف (فئات)", _cat_cols, key="why_dim", help="العمود اللي هنقسّم عليه التغيير")
            _wsig = (df.shape, tuple(map(str, df.columns)))
            if st.button("اشرح التغيير", key="why_btn", type="primary"):
                st.session_state["why_result"] = {"m": _m, "d": _d, "sig": _wsig, "res": explain_change(df, _m, _d, n=3)}  # {"mode","items"}
            _w = st.session_state.get("why_result")
            if _w and _w["sig"] == _wsig:  # the last result stays visible; it says which choice it belongs to
                _items = _w["res"].get("items", [])
                _temporal = _w["res"].get("mode") == "temporal"
                if not _temporal:
                    st.caption("⚠️ مفيش عمود تاريخ. دي مقارنة نصفين بالصفوف، مش تغير زمني.")
                if _items:
                    _top = _items[0]
                    st.markdown(f"أكبر تأثير على **{_w['m']}** جه من **{_top['category']}**: {_top['delta']:+,.2f}")
                    _rows = []
                    for _r in _items:
                        _cat = str(_r["category"])
                        for _ch in "\\`*_[]|<>~":
                            _cat = _cat.replace(_ch, "\\" + _ch)
                        _sign = "▲" if _r["delta"] > 0 else "▼" if _r["delta"] < 0 else "▬"
                        _rows.append(f"| {_sign} | {_cat} | {_r['delta']:+,.2f} | {_r['pct']:+.1f}% |")
                    st.markdown("| | الفئة | التغيير | النسبة من إجمالي النص الأول |\n|:--:|:--|--:|--:|\n" + "\n".join(_rows))
                    st.caption(f"النتيجة دي لـ «{_w['m']}» حسب «{_w['d']}». ▲ زيادة و▼ نقص في "
                               + ("الفترة التانية مقارنة بالأولى (مترتبة بالتاريخ). " if _temporal else "النص التاني من الصفوف مقارنة بالأول. ")
                               + "النسبة = حجم التغيير ÷ إجمالي المؤشر في النص الأول.")
                else:
                    st.info("مش قادر أحسب التغيير للاختيار ده. جرّب مؤشر أو تصنيف تاني.")
                if (_w["m"], _w["d"]) != (_m, _d):
                    st.caption("غيّرت الاختيار بعد آخر نتيجة. اضغط «اشرح التغيير» لتحديثها.")
    with st.container():  # data story: fixed numbers from code, optional Gemini rewording (numbers must stay identical)
        st.markdown(_WHY_CSS + '<span class="why-marker"></span>', unsafe_allow_html=True)
        st.markdown("### 🎬 قصة البيانات")
        st.caption("بتجمّع أهم الأرقام اللي اتحسبت فوق في قصة قصيرة: مقدمة و3 نقط وخاتمة، تقدر تنسخها وتستخدمها كسكريبت أو مقال.")
        _sw = st.session_state.get("why_result")
        _swhy = None
        if _sw and _sw.get("sig") == (df.shape, tuple(map(str, df.columns))):
            _swhy = {"m": _sw["m"], "d": _sw["d"], **_sw["res"]}
        if st.button("حوّلها لقصة", key="story_btn"):
            try:
                _c = get_client()
                _fn = (lambda p: _c.generate(p, max_output_tokens=500).text) if _c.available else None
            except Exception:
                _fn = None
            st.session_state["story"] = {"sig": (df.shape, tuple(map(str, df.columns))), "why": _swhy, "res": build_story(df, _swhy, llm_client=_fn)}
        _st = st.session_state.get("story")
        if _st and _st["sig"] == (df.shape, tuple(map(str, df.columns))):
            if _st["res"]["text"]:
                st.text_area("النص (انسخه)", _st["res"]["text"], height=300, key="story_text_%d" % hash(_st["res"]["text"]))
                st.caption("الأرقام محسوبة بالكود. " + ("اتعاد صياغتها بالذكاء الاصطناعي مع التأكد إن الأرقام ما اتغيرتش." if _st["res"]["reworded"] else "النص ده من قالب ثابت."))
                _vkey = (_st["sig"], _st["res"]["text"])
                if st.button("🎥 اعمل فيديو", key="story_video_btn"):
                    with st.spinner("بجهّز الفيديو... ممكن ياخد وقت"):
                        try:
                            _c2 = get_client()
                            _vfn = (lambda p: _c2.generate(p, max_output_tokens=600).text) if _c2.available else None
                        except Exception:
                            _vfn = None
                        st.session_state["story_video"] = {"key": _vkey, "res": make_story_video(df, _st["res"], _st.get("why"), tts=default_tts, llm_client=_vfn)}
                st.caption("الصوت بيتعمل بخدمة خارجية مجانية (نص القصة بيتبعت لها).")
                _sv = st.session_state.get("story_video")
                if _sv and _sv["key"] == _vkey:
                    if _sv["res"].get("ok"):
                        st.video(_sv["res"]["bytes"])
                        st.download_button("حمّل الفيديو", _sv["res"]["bytes"], file_name="data_story.mp4", mime="video/mp4", key="story_video_dl")
                        st.caption("الأرقام في الفيديو هي نفس أرقام النص فوق." + (""))
                    else:
                        st.info("مقدرتش أعمل الفيديو دلوقتي (ffmpeg أو الخط أو خدمة الصوت مش متاحة). والقصة النصية فوق شغالة.")
            else:
                st.info("مفيش بيانات رقمية كفاية أعمل منها قصة.")
    st.header("1-Sample Of Data")
   
    st.dataframe(df.sample())

    st.header("2-Exploratory each feature")
    st.dataframe(feature_insight(df,target))
    
    st.header('3-Statistics')
    st.dataframe(df.describe())
    
    st.header('4-Groupby & Pinvot Plot')
    
    col1 ,col2,col3,col4 =st.columns([.5,.5,.5,.5])
    with col1:

        g1=st.selectbox("1-Select categotical featue 1",cat_f )
    with col2:
        g2=st.selectbox("1-Select categotical featue 2",sorted(set(cat_f)-set([g1])))
    with col3:
        val=st.selectbox("1-Select numerical featue",sorted(set(num_f)))
    with col4:
        agg=st.selectbox("1-Select aggregation fun",['mean','sum','min','max'])
    
    k=[g1,g2]

    g,p=group(df[[g1,g2,val]],k,agg)   
    st.dataframe(g)   
    
    _fig = drawpivot(p)
    st.pyplot(_fig)
    plt.close(_fig)

    st.header('5-Data Profile')
    with st.expander("Automatic data profile and quality warnings", expanded=True):
        prof = profile_dataframe(df)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", f"{prof['rows']:,}")
        m2.metric("Columns", prof['columns'])
        m3.metric("Duplicate rows", prof['duplicate_rows'])
        m4.metric("Memory (MB)", prof['memory_mb'])
        for w in prof['warnings']:
            st.warning(w)
        if not prof['warnings']:
            st.success("No data quality warnings.")
        st.dataframe(pd.DataFrame([{k: v for k, v in c.items() if k in ('name', 'kind', 'dtype', 'null_pct', 'unique')}
                                   for c in prof['column_profiles']]).set_index('name'))
    
if choice == general_eda:
    st.title('Exploratory Data analysis')
    st.image('https://th.bing.com/th/id/OIP.I9CAlMorFphXUKDzzIVqRgHaD4?rs=1&pid=ImgDetMain')
    st.header("1-Target analysis")
    eda_target(df,target)


    st.header("2-Correlation Map")
    # corrplot(df)
   
    st.header("2-Pair Plot")
    #pairplot(df)

if choice == dashboard :
    
    st.title("Play With Feature Visulaizations")
    tap1 ,tap2,tap3 = st.tabs( ["Scatter","Histogram",'boxplot'])
    with tap1:
        col1 ,col2,col3,col4 =st.columns([.5,.5,.5,.5])
        with col1:
            x = st.selectbox("1Chose Feature To Put in X-axis ",num_f )
        with col2:
            y = st.selectbox("2Chose Feature To Put in Y-axis ",num_f )
        with col3:
            color = st.selectbox("Color ",[None]+num_f )
        with col4:
            size = st.selectbox("Size",[None]+num_f )
                                             
        fig=px.scatter(df,x,y,color=color,size=size)
        #=sns.regplot(x=x ,y=y ,data=df,ax=ax)
        st.plotly_chart(fig)

        #   Display the plot in Streamlit
        #st.pyplot(fig)
        
    with tap2:    
        fig, ax = plt.subplots()
        x = st.selectbox("Chose Feature To Put in X-axis  ",num_f )
        sns.histplot(x=x  ,data=df,ax=ax)
    
        # Display the image in Streamlit
        st.pyplot(fig)
        
        analysis_button('Hist plot ',x)
        plt.close(fig)  # after the button: it saves the current figure
    with tap3:
        fig, ax = plt.subplots()
        col1 ,col2 =st.columns([.5,.5])
        with col2:
            x = st.selectbox("Chose Feature To Put in X-axis   ",cat_f )
        with col1:
            y = st.selectbox("Chose Feature To Put in Y-axis ",num_f )
       
        sns.boxplot(x=x,y=y  ,data=df,ax=ax)
        #   Display the plot in Streamlit
        st.pyplot(fig)
        
        analysis_button('box plot',x)
        plt.close(fig)  # after the button: it saves the current figure


@st.cache_data(show_spinner="Analysing your data...")
def _cached_eda(data, target_col):
    return run_eda(data, target_col)


if choice == eda_report:
    st.title("Automated EDA Report")
    st.caption("Everything below is computed with statistics (no AI guesses): every sentence comes from a number you can check.")
    report = _cached_eda(df, target)
    prof = report["profile"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{prof['rows']:,}")
    m2.metric("Columns", prof['columns'])
    m3.metric("Numeric columns", sum(1 for k in report["kinds"].values() if k == "numeric"))
    m4.metric("Findings", len(report["findings"]))

    st.header("Key findings")
    icons = {"driver": "🎯", "quality": "🧹", "correlation": "🔗", "outliers": "📈", "distribution": "📊", "imbalance": "⚖️"}
    for f in report["findings"]:
        st.markdown(f"{icons.get(f['kind'], '•')} {f['text']}")

    tab_t, tab_c, tab_d = st.tabs([f"Drivers of {target}", "Correlations", "Distributions"])
    with tab_t:
        tgt = report["target"]
        if not tgt or not tgt["drivers"]:
            st.info("No target analysis available for this column.")
        else:
            if tgt["type"] == "categorical":
                st.plotly_chart(charts.target_distribution(df, target))
            else:
                st.plotly_chart(charts.numeric_target_distribution(df, target))
            strong = [d_ for d_ in tgt["drivers"] if d_["p"] < 0.01][:6]
            for d_ in strong:
                if tgt["type"] == "categorical" and d_["kind"] == "categorical":
                    st.plotly_chart(charts.focus_rate_by_category(df, target, d_["column"]))
                elif tgt["type"] == "categorical":
                    st.plotly_chart(charts.numeric_by_target(df, target, d_["column"]))
                elif d_["kind"] == "categorical":
                    st.plotly_chart(charts.target_by_category(df, target, d_["column"]))
                else:
                    st.plotly_chart(charts.scatter_vs_target(df, target, d_["column"]))
    with tab_c:
        if report["correlations"]:
            st.plotly_chart(charts.correlation_heatmap(df))
            st.dataframe(pd.DataFrame(report["correlations"]))
        else:
            st.info("No strong correlations (|r| >= 0.5) between numeric columns.")
    with tab_d:
        if report["numeric"]:
            st.dataframe(pd.DataFrame(report["numeric"]).set_index("column"))
            col_pick = st.selectbox("Column to plot", [n["column"] for n in report["numeric"]])
            if col_pick:
                st.plotly_chart(charts.histogram(df, col_pick))
        else:
            st.info("This dataset has no numeric columns to summarise.")


@st.cache_data(show_spinner="Scanning your data for insights...")
def _cached_insights(data):
    return run_insights(data)


if choice == insights_page:
    st.title("Proactive Insights")
    st.caption("The app scans your data on its own and lists what deserves attention, most important first. "
               "Computed with statistics (no AI guesses); every card shows the numbers behind it.")
    res = _cached_insights(df)
    ins = res["insights"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Insights shown", len(ins))
    c2.metric("High priority", sum(1 for i in ins if i["severity"] == "high"))
    c3.metric("Rows scanned", f"{res['rows']:,}")
    if not ins:
        st.success("Nothing unusual found: no notable quality problems, outliers, strong links or segment gaps.")
    # Optional AI wording. Off by default; one call per click, results kept in the session.
    _client = get_client()
    _sig = hashlib.sha256(_json.dumps([(i["title"], i["text"]) for i in ins], sort_keys=True).encode()).hexdigest()
    if _client.available and ins:
        st.caption("Optional: Gemini can reword these findings for a non-technical reader. It receives only the finding titles, "
                   "text and column names (no rows of your data), and any rewrite that changes a number is discarded.")
        if st.button("Explain in business language"):
            with st.spinner("Asking Gemini..."):
                st.session_state["ai_explain"] = (_sig, explain_insights(ins, _client))
    elif ins:
        st.caption("AI wording is off: add GOOGLE_API_KEY to src/.env to enable the optional 'Explain in business language' button.")
    _ai = st.session_state.get("ai_explain")
    if _ai and _ai[0] == _sig:
        if _ai[1]["error"]:
            st.warning(_ai[1]["error"])
        else:
            st.success(f"AI wording applied to {_ai[1]['rewritten']} finding(s)"
                       + (f"; {_ai[1]['rejected']} rewrite(s) discarded because they changed a number" if _ai[1]["rejected"] else "") + ".")
        ins = _ai[1]["insights"]
    badge = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}
    kinds_found = sorted({i["kind"] for i in ins})
    pick = st.multiselect("Filter by type", kinds_found, default=kinds_found)
    for i in [i for i in ins if i["kind"] in pick]:
        with st.container(border=True):
            st.markdown(f"**{badge[i['severity']]}** · {i['title']}")
            st.write(i["text"])
            st.caption(f"Suggested next step: {i['action']}")
            with st.expander("Evidence"):
                st.json({"type": i["kind"], "score": i["score"], "columns": i["columns"], **i["evidence"]})
    if res["detector_errors"]:
        st.warning("Some checks could not run on this data: " + ", ".join(res["detector_errors"]))


@st.cache_resource(show_spinner=False)
def _chat_data(_df, sig):
    return ChatData(_df)


if choice == chat_page:
    st.title("Chat with your data")
    st.caption("Ask in plain language. Every answer is computed by a fixed, pre-written analysis tool (no AI-written code), "
               "and shows the table and settings behind it.")
    _client = get_client()
    st.caption("Wording by Gemini is ON: your question and the column names are sent to Gemini, never the rows." if _client.available
               else "Running without AI (keyword matching). Add GOOGLE_API_KEY to src/.env for flexible wording.")
    _sig = hashlib.sha256((",".join(map(str, df.columns)) + str(len(df))).encode()).hexdigest()
    if st.session_state.get("chat_sig") != _sig:  # new dataset: start a fresh conversation
        st.session_state["chat_sig"], st.session_state["chat"] = _sig, []
    chat = st.session_state["chat"]
    if not chat:  # empty chat: suggest questions built from the column names only
        _sq_key = (
            str(df.shape) + "_" +
            "_".join(map(str, df.columns.tolist())) + "_" +
            "_".join(str(d) for d in df.dtypes.tolist())
        )
        try:
            _sq = _cached_questions(_sq_key, df)
        except Exception:
            _sq = []
        if _sq:
            st.markdown(_AR_CSS, unsafe_allow_html=True)
            with st.container():
                st.markdown('<span class="ar-marker"></span><div class="ar-brief">💡 جرّب تسأل:</div>', unsafe_allow_html=True)
                st.caption("اضغط على سؤال ليبدأ المحادثة")
                for _i in range(0, len(_sq), 3):  # 3 per row; a short last row is centered with empty spacer columns
                    _row = _sq[_i:_i + 3]
                    _w = {1: [1, 1, 1], 2: [1, 2, 2, 1], 3: [1, 1, 1]}[len(_row)]
                    _cols = st.columns(_w)
                    for _col, _q in zip(_cols[1:1 + len(_row)] if len(_row) < 3 else _cols, _row):
                        if _col.button(f"{_sq_emoji(_q)} {_q}", key=f"sq_{hash(_q)}", use_container_width=True):
                            st.session_state["chat_pending"] = _q  # clean question text, no emoji; consumed by the chat_pending logic below
                            st.rerun()
            if not _client.available:
                st.caption("ℹ️ الأسئلة بالعربي تحتاج مفتاح Gemini.")
    for _m in chat:
        with st.chat_message(_m["role"]):
            st.write(_m["text"])
            if _m["role"] == "assistant" and _m.get("ok"):
                if _m.get("chart") is not None:
                    st.plotly_chart(_m["chart"], key=f"ch{_m['n']}")
                if _m.get("table") is not None:
                    st.dataframe(_m["table"], hide_index=True)
                with st.expander("How this was computed"):
                    st.json({"tool": _m["tool"], "settings": _m["params"], "rows_used": _m["rows_used"],
                             "chosen_by": _m["planner"], "wording": _m["wording"]})
    _q = st.chat_input("Ask a question about your data") or st.session_state.pop("chat_pending", None)
    if _q:
        _hist = [{"question": m["question"], "tool": m["tool"], "params": m["params"]} for m in chat if m["role"] == "assistant" and m.get("tool")]
        with st.spinner("Working..."):
            _a = chat_ask(df, _q, _hist, _client, data=_chat_data(df, _sig))
        _n = len(chat)
        chat.append({"role": "user", "text": _a["question"]})
        chat.append({"role": "assistant", "n": _n, "question": _a["question"], **{k: _a[k] for k in ("text", "table", "chart", "tool", "params", "rows_used", "planner", "wording", "ok")}})
        st.rerun()
    if chat and st.button("Clear conversation"):
        st.session_state["chat"] = []
        st.rerun()
