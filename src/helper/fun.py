import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 
import io
import warnings
import numpy as np
from pandas.plotting import scatter_matrix
from models.enums.ResponseSignals import Signals
from controllers import DataController ,ProjectController
from PIL import Image
from models import generate_text
from helper.config import get_settings

#load the data
import re

from app.data.loaders import DEFAULT_DATASET, load_upload
from app.security.upload_limits import UploadError


@st.cache_data(show_spinner=False)
def _load_default():
    return pd.read_csv(DEFAULT_DATASET)


def load_data (path):
    """Default sample when nothing is uploaded, otherwise the validated upload.
    Kept as the single entry point so existing callers keep working."""
    if path is None:
        #data_validate
        DataController().validate_uploaded_file(file=DEFAULT_DATASET)
        return _load_default().copy()
    try:
        return load_upload(path, max_mb=get_settings().FILE_MAX_SIZE)
    except UploadError as e:
        st.error(str(e))
        st.stop()

#Explore each feature 
def feature_insight(df,target):
    is_num = lambda c: pd.api.types.is_numeric_dtype(df[c])
    df_unique = pd .DataFrame([[
                    i,
                    df[i].corr(df[target]) if (is_num(i) and is_num(target)) else None,
                    int(df[i].isna().sum()),
                    int(df[i].nunique(dropna=False))]
                    for i in df.columns],columns=['Feature',
                                                  'Corr with target',
                                                  'N.null',
                                                  'N.of unique values']).set_index('Feature')
    return df_unique.T.astype(object)

#Clean data
def clean(df,df_ID=None):
    """Return a cleaned COPY: drop duplicate rows, drop numeric columns with >25% nulls,
    fill remaining numeric nulls with the mean and categorical nulls with the mode.
    The input frame is never modified."""
    data = df.copy().drop_duplicates(keep='first')
    for c in list(data.columns):
        nulls = data[c].isna().sum()
        if nulls == 0:
            continue
        if pd.api.types.is_numeric_dtype(data[c]):
            if nulls > data.shape[0]/4:
                data = data.drop(columns=c)
            else:
                data[c] = data[c].fillna(data[c].mean())
        else:
            data[c] = data[c].fillna(data[c].mode()[0])
    return data

#corr heatmap

def corrplot(data):
    numeric_columns = data.select_dtypes(exclude=['object']).columns
    corr_matrix = data[numeric_columns].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
    plt.title('Correlation Heatmap')
    st.pyplot(fig)
    plt.close(fig)

def num(data):
    num_feature=[i for  i in data.columns  if data[i].dtype !='object' and not pd.api.types.is_datetime64_any_dtype(data[i])]  # dates behave like text lists did before the loader parsed them
    return num_feature

def cat(data):
    cat_feature=[i for  i in data.columns  if data[i].dtype =='object' or pd.api.types.is_datetime64_any_dtype(data[i])]
    return cat_feature

def eda_target(df,target):
    if df[target].dtypes=='object':
        col1 ,col2 = st.columns([3,2])
        with col1:
            st.subheader("Target Variable Distribution")
            st.bar_chart(df[target].value_counts())
        with col2:
            # Create the pie chart with hole using st.pyplot and matplotlib
            fig, ax = plt.subplots()
            target_counts=df[target].value_counts()
            ax.pie(target_counts, labels=target_counts.index, autopct="%1.1f%%", startangle=140 , **{'wedgeprops': dict(width=0.7)})
            st.subheader(" Target Variable Distribution")

            st.pyplot(fig)
            plt.close(fig)

        #df[target].value_counts().plot.bar()
    else :
        #fig, ax = plt.subplots()
        #df[target].hist(bins=20, color='lightgreen', edgecolor='black', alpha=0.7, ax=ax)
        col1,col2 = st.columns([.3,.3])
        with col1:
            fig, ax = plt.subplots()
            sns.kdeplot(df[target], ax=ax)

            #   Display the plot in Streamlit
            st.pyplot(fig)
            plt.close(fig)
        with col2:
            fig, ax = plt.subplots()
            sns.boxplot(df[target], ax=ax)
            #   Display the plot in Streamlit
            st.pyplot(fig)
            plt.close(fig)


def pairplot(df):
    #sns.pairplot(df)
    fig, ax = plt.subplots()

    scatter_matrix(df, alpha=0.8, figsize=(10, 10), diagonal='hist',ax=ax)

    #   Display the plot in Streamlit
    st.pyplot(fig)
    plt.close(fig)
        
def group(data, g_based,agg):
    
    # Specify multiple aggregation functions
    fun = {
        'mean': np.mean,
        'sum': np.sum,
        'min': np.min,
        'max': np.max
    }

    # Perform groupby and calculate multiple aggregations
    g = data.groupby(g_based, as_index=False).agg(fun[agg])
    # Create pivot table
    pivot = g.pivot(index=g_based[0],columns=g_based[1])
    return g , pivot

def drawpivot (pivot):
    fig, ax = plt.subplots()
    cmap = plt.get_cmap('RdBu')
    cmap.set_bad(color='black')
    im = ax.pcolor(pivot, cmap=cmap)

    row_labels =pivot.columns.levels[1]
    col_labels = pivot.index

    ax.set_xticks(np.arange(pivot.shape[1]) + 0.5, minor=False)
    ax.set_yticks(np.arange(pivot.shape[0]) + 0.5, minor=False)

    ax.set_xticklabels(row_labels, minor=False)
    ax.set_yticklabels(col_labels, minor=False)

    plt.xticks(rotation=90)

    fig.colorbar(im)   
    return fig


def describe_img( x,custom_prompt='decribe The img'):
    img_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x)) + ".png"
    image_path =ProjectController().get_path(img_name) #'histogram.png'
        
    plt.savefig(image_path)
    img_file= Image.open(image_path)
    txt = generate_text(img_file,custom_prompt)
    st.write(txt)

def analysis_button(button_name,x):
    if st.button(f"Analysis The {button_name} Figure"):
        try:
            describe_img( x)
        except Exception as e:  # missing key, network or model errors must not crash the dashboard
            st.warning(f"AI analysis is not available: {e}")
        