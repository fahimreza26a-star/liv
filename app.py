import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression, LassoCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif, chi2, RFE
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(layout="wide")

@st.cache_data
def load_csv(uploaded_file, path_input):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if path_input:
        return pd.read_csv(path_input)
    return None


def plot_confusion(cm, title="Confusion Matrix"):
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    return fig


def train_and_evaluate(df, target_col, balance_method, models_to_run):
    df = df.copy()
    # Encode categorical columns
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object', 'category']).columns:
        if col == target_col:
            continue
        try:
            df[col] = le.fit_transform(df[col].astype(str))
        except Exception:
            pass

    X = df.drop(columns=[target_col])
    y = df[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if balance_method == 'SMOTE':
        sampler = SMOTE(random_state=42)
        X_res, y_res = sampler.fit_resample(X_scaled, y)
    elif balance_method == 'Undersample':
        sampler = RandomUnderSampler(random_state=42)
        X_res, y_res = sampler.fit_resample(X_scaled, y)
    else:
        X_res, y_res = X_scaled, y

    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42, stratify=y_res)

    model_map = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(),
        'Random Forest': RandomForestClassifier(),
        'SVM': SVC(probability=True),
        'Naive Bayes': GaussianNB(),
        'KNN': KNeighborsClassifier()
    }

    results = {}
    for name in models_to_run:
        model = model_map.get(name)
        if model is None:
            continue
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred, output_dict=True)
        results[name] = {'accuracy': acc, 'confusion': cm, 'report': cr, 'model': model}
    return results


def select_features(df, target_col, method, k):
    df = df.copy()
    le = LabelEncoder()
    for col in df.select_dtypes(include=['object', 'category']).columns:
        if col == target_col:
            continue
        df[col] = le.fit_transform(df[col].astype(str))

    X = df.drop(columns=[target_col])
    y = df[target_col]

    if method == 'ANOVA':
        selector = SelectKBest(score_func=f_classif, k=k)
        X_sel = selector.fit_transform(X, y)
        cols = X.columns[selector.get_support()]
        return pd.DataFrame(X_sel, columns=cols), cols.tolist()
    elif method == 'RFE':
        est = RandomForestClassifier(random_state=42)
        selector = RFE(estimator=est, n_features_to_select=k)
        X_sel = selector.fit_transform(X, y)
        cols = X.columns[selector.get_support()]
        return pd.DataFrame(X_sel, columns=cols), cols.tolist()
    elif method == 'LASSO':
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        lasso = LassoCV(cv=5, random_state=42).fit(X_scaled, y)
        mask = lasso.coef_ != 0
        if mask.sum() == 0:
            # fallback to top-k by absolute coef
            idx = np.argsort(np.abs(lasso.coef_))[-k:]
            cols = X.columns[idx]
        else:
            cols = X.columns[mask]
        return X[cols], cols.tolist()
    else:
        return X, X.columns.tolist()


def main():
    st.title('Liver Cirrhosis Research — Streamlit App')

    with st.sidebar:
        st.header('Data')
        uploaded_file = st.file_uploader('Upload CSV', type=['csv'])
        path_input = st.text_input('Or enter local CSV path', value='')
        df = load_csv(uploaded_file, path_input)

        st.markdown('---')
        st.header('Preprocessing')
        # allow user to select target column
        if df is not None:
            target_col = st.selectbox('Target column', options=list(df.columns), index=0)
        else:
            target_col = st.text_input('Target column name (if CSV not provided)', value='Status')

        balance_method = st.selectbox('Balance method', options=['None', 'SMOTE', 'Undersample'])

        st.markdown('---')
        st.header('Models')
        model_choices = st.multiselect('Select models to run', options=['Logistic Regression','Decision Tree','Random Forest','SVM','Naive Bayes','KNN'], default=['Logistic Regression','Random Forest'])

        run_button = st.button('Run')

    if df is None:
        st.info('Upload a CSV or enter a valid path in the sidebar to begin.')
        return

    st.subheader('Dataset')
    st.write(df.head())
    st.write(df.describe(include='all'))

    # show class distribution for target if present
    if target_col in df.columns:
        st.subheader(f'Class distribution: {target_col}')
        vc = df[target_col].value_counts()
        fig, ax = plt.subplots()
        sns.barplot(x=vc.index.astype(str), y=vc.values, palette='viridis', ax=ax)
        ax.set_ylabel('Count')
        st.pyplot(fig)

    if run_button:
        with st.spinner('Training models...'):
            results = train_and_evaluate(df, target_col, balance_method, model_choices)

        for name, res in results.items():
            st.subheader(name)
            st.write(f"Accuracy: {res['accuracy']*100:.2f}%")
            st.markdown('Classification report:')
            st.dataframe(pd.DataFrame(res['report']).transpose())
            fig = plot_confusion(res['confusion'], title=f'Confusion Matrix — {name}')
            st.pyplot(fig)

        st.success('Done')


if __name__ == '__main__':
    main()
