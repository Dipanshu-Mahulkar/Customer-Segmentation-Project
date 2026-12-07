import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Customer Segmentation", page_icon="👥", layout="wide")
st.markdown("""
<style>
.stApp{background:#f4f7fb;color:#172554}
.main .block-container{padding-top:1.6rem;padding-bottom:2rem}
h1,h2,h3{color:#172554!important;font-weight:700}
[data-testid="stMetric"]{background:#fff;padding:18px;border-radius:13px;border:1px solid #dce5f1;box-shadow:0 3px 12px rgba(20,40,80,.06)}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *,[data-testid="stMetricValue"],[data-testid="stMetricValue"] *{color:#172554!important;opacity:1!important}
[data-testid="stSidebar"]{background:#fff}
</style>
""", unsafe_allow_html=True)

st.title("👥 Customer Segmentation & Analytics")
st.caption("Discover customer groups using demographics, purchasing patterns and K-Means clustering.")

REQUIRED={"CustomerID","Age","Annual Income (k$)","Spending Score (1-100)"}

def load_sample():
    return pd.read_csv(Path(__file__).parent/"data"/"sample_customers.csv")

def clean_data(df):
    df=df.copy()
    df.columns=[str(c).strip() for c in df.columns]
    aliases={"Customer ID":"CustomerID","Customer_Id":"CustomerID","ID":"CustomerID",
             "Income":"Annual Income (k$)","Annual Income":"Annual Income (k$)",
             "Spending Score":"Spending Score (1-100)","Spending_Score":"Spending Score (1-100)"}
    df=df.rename(columns={c:aliases[c] for c in df.columns if c in aliases})
    missing=REQUIRED-set(df.columns)
    if missing: raise ValueError("Missing required columns: "+", ".join(sorted(missing)))
    for col in ["Age","Annual Income (k$)","Spending Score (1-100)"]:
        df[col]=pd.to_numeric(df[col],errors="coerce")
    df=df.dropna(subset=list(REQUIRED))
    df=df[(df["Age"].between(15,100))&(df["Annual Income (k$)"]>=0)&(df["Spending Score (1-100)"].between(1,100))]
    if "Gender" not in df.columns: df["Gender"]="Not specified"
    df["Gender"]=df["Gender"].fillna("Not specified").astype(str)
    if "Annual Spend" not in df.columns:
        df["Annual Spend"]=df["Spending Score (1-100)"]*df["Annual Income (k$)"]*10
    else:
        df["Annual Spend"]=pd.to_numeric(df["Annual Spend"],errors="coerce")
        df["Annual Spend"]=df["Annual Spend"].fillna(df["Spending Score (1-100)"]*df["Annual Income (k$)"]*10)
    if "Purchase Frequency" not in df.columns:
        df["Purchase Frequency"]=np.maximum(1,(df["Spending Score (1-100)"]/10).round()).astype(int)
    else:
        df["Purchase Frequency"]=pd.to_numeric(df["Purchase Frequency"],errors="coerce").fillna(1)
    return df.reset_index(drop=True)

with st.sidebar:
    st.header("⚙️ Analysis Controls")
    upload=st.file_uploader("Upload customer CSV or Excel",type=["csv","xlsx","xls"])
    st.caption("Required: CustomerID, Age, Annual Income (k$), Spending Score (1-100)")
    st.divider()
    k=st.slider("Number of customer segments",2,8,5)
    use_freq=st.checkbox("Include purchase frequency",True)
    use_spend=st.checkbox("Include annual spend",False)

try:
    if upload:
        raw=pd.read_csv(upload) if upload.name.lower().endswith(".csv") else pd.read_excel(upload)
        df=clean_data(raw)
        st.sidebar.success(f"Loaded {len(df):,} customers")
    else:
        df=clean_data(load_sample())
        st.sidebar.info("Using included sample customer dataset")
except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

if len(df)<k:
    st.error(f"At least {k} valid customer records are required.")
    st.stop()

features=["Age","Annual Income (k$)","Spending Score (1-100)"]
if use_freq: features.append("Purchase Frequency")
if use_spend: features.append("Annual Spend")
scaled=StandardScaler().fit_transform(df[features].astype(float))
model=KMeans(n_clusters=k,random_state=42,n_init=10)
df["Cluster"]=model.fit_predict(scaled)

means=df.groupby("Cluster").agg(income=("Annual Income (k$)","mean"),
    spend=("Spending Score (1-100)","mean"),freq=("Purchase Frequency","mean"))
imed=df["Annual Income (k$)"].median()
smed=df["Spending Score (1-100)"].median()
fmed=df["Purchase Frequency"].median()
def describe(r):
    hi=r.income>=imed; hs=r.spend>=smed; hf=r.freq>=fmed
    if hs and hf: return "Loyal High Spenders"
    if hs and hi: return "Premium Spenders"
    if hs: return "Active Spenders"
    if hi: return "Affluent Cautious"
    if hf: return "Regular Customers"
    return "Low Engagement"
names={int(i):describe(r) for i,r in means.iterrows()}
df["Segment"]=df["Cluster"].map(names)
score=silhouette_score(scaled,df["Cluster"]) if df["Cluster"].nunique()>1 and len(df)>k else 0

st.subheader("📌 Customer Overview")
a,b,c,d,e=st.columns(5)
a.metric("Total Customers",f"{len(df):,}")
b.metric("Customer Segments",f"{df.Cluster.nunique()}")
c.metric("Average Age",f"{df.Age.mean():.1f} yrs")
d.metric("Avg. Annual Income",f"${df['Annual Income (k$)'].mean():,.1f}k")
e.metric("Avg. Spending Score",f"{df['Spending Score (1-100)'].mean():.1f}/100")
st.caption(f"Silhouette Score: {score:.3f} — a cluster-separation indicator; interpret with the dataset context.")
st.divider()

profile=df.groupby("Segment",as_index=False).agg(
    Customers=("CustomerID","count"),Avg_Age=("Age","mean"),
    Avg_Income=("Annual Income (k$)","mean"),
    Avg_Spending_Score=("Spending Score (1-100)","mean"),
    Avg_Purchase_Frequency=("Purchase Frequency","mean"),
    Avg_Annual_Spend=("Annual Spend","mean"))

left,right=st.columns(2)
with left:
    counts=df.groupby("Segment",as_index=False).size().rename(columns={"size":"Customers"})
    fig=px.bar(counts.sort_values("Customers"),x="Customers",y="Segment",orientation="h",
        color="Customers",text="Customers",title="Customers in Each Segment",template="plotly_white",color_continuous_scale="Blues")
    fig.update_layout(coloraxis_showscale=False,xaxis_title="Number of customers",yaxis_title="")
    st.plotly_chart(fig,use_container_width=True)
with right:
    fig=px.scatter(df,x="Annual Income (k$)",y="Spending Score (1-100)",color="Segment",
        size="Purchase Frequency",hover_data=["CustomerID","Age","Gender"],
        title="Income vs Spending Behaviour",template="plotly_white")
    st.plotly_chart(fig,use_container_width=True)

left,right=st.columns(2)
with left:
    fig=px.box(df,x="Segment",y="Age",color="Segment",title="Age Distribution by Segment",template="plotly_white")
    fig.update_layout(showlegend=False,xaxis_title="")
    st.plotly_chart(fig,use_container_width=True)
with right:
    fig=px.bar(profile,x="Segment",y="Avg_Spending_Score",color="Avg_Income",
        title="Segment Spending Score Profile",template="plotly_white",color_continuous_scale="Teal")
    fig.update_layout(xaxis_title="",yaxis_title="Average spending score")
    st.plotly_chart(fig,use_container_width=True)

st.divider()
st.subheader("🧭 Segment Profiles")
profile_show=profile.copy()
for col in profile_show.select_dtypes(include="number").columns: profile_show[col]=profile_show[col].round(1)
st.dataframe(profile_show,use_container_width=True,hide_index=True)

st.subheader("🔎 Customer Explorer")
options=["All"]+sorted(df.Segment.unique().tolist())
chosen=st.selectbox("Filter customers by segment",options)
view=df if chosen=="All" else df[df.Segment==chosen]
st.dataframe(view.sort_values("CustomerID"),use_container_width=True,hide_index=True)
st.download_button("⬇️ Download selected customer segment (CSV)",
    view.to_csv(index=False).encode("utf-8"),"customer_segments.csv","text/csv")

with st.expander("🧠 How the model works"):
    st.markdown("""
    1. Validate and clean customer records.
    2. Scale selected numeric features using **StandardScaler**.
    3. Apply **K-Means clustering** using the selected number of clusters.
    4. Describe clusters using average income, spending score and purchase frequency relative to dataset medians.
    5. Use the silhouette score as one indicator of cluster separation.

    Segment names are heuristic descriptions, not verified customer personas. The included dataset is synthetic demo data.
    """)
st.caption("Built with Python • Streamlit • Pandas • Scikit-learn • Plotly")
