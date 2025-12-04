import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, precision_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="HR Analytics: Talent Retention Intelligence",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with Modern Styling
st.markdown("""
<style>
    /* Main Background & Typography */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main-header {
        font-size: 3.5rem;
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4, #45B7D1, #96CEB4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 800;
        text-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    
    .section-header {
        font-size: 2.2rem;
        color: #2c3e50;
        margin-bottom: 1.5rem;
        font-weight: 700;
        border-left: 5px solid #3498db;
        padding-left: 15px;
        background: linear-gradient(45deg, #2c3e50, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .subsection-header {
        font-size: 1.6rem;
        color: #34495e;
        margin-bottom: 1rem;
        font-weight: 600;
        border-bottom: 3px solid #e74c3c;
        padding-bottom: 8px;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(145deg, #ffffff, #f8f9fa);
        padding: 1.5rem;
        border-radius: 20px;
        border: none;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(0,0,0,0.15);
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #2c3e50;
        margin-bottom: 0.5rem;
    }
    
    .metric-label {
        font-size: 1rem;
        color: #7f8c8d;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Alert Cards */
    .alert-high {
        background: linear-gradient(135deg, #ff6b6b, #ee5a52);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        border: none;
        box-shadow: 0 8px 25px rgba(255, 107, 107, 0.3);
        margin: 1rem 0;
        animation: pulse 2s infinite;
    }
    
    .alert-medium {
        background: linear-gradient(135deg, #feca57, #ff9ff3);
        color: #2c3e50;
        padding: 1.5rem;
        border-radius: 15px;
        border: none;
        box-shadow: 0 8px 25px rgba(254, 202, 87, 0.3);
        margin: 1rem 0;
    }
    
    .alert-low {
        background: linear-gradient(135deg, #48dbfb, #0abde3);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        border: none;
        box-shadow: 0 8px 25px rgba(72, 219, 251, 0.3);
        margin: 1rem 0;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.8rem 2rem;
        border-radius: 25px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }

    /* Sidebar */
    .css-1d391kg {
        background: linear-gradient(180deg, #2c3e50 0%, #3498db 100%);
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #2c3e50 0%, #34495e 100%);
    }

    /* Cards */
    .info-card {
        background: linear-gradient(135deg, #74b9ff, #0984e3);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(116, 185, 255, 0.3);
    }
    
    .success-card {
        background: linear-gradient(135deg, #00b894, #00a085);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0, 184, 148, 0.3);
    }
    
    .warning-card {
        background: linear-gradient(135deg, #fdcb6e, #e17055);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(253, 203, 110, 0.3);
    }

    /* Animations */
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .fade-in {
        animation: fadeIn 0.8s ease-out;
    }

    /* Progress Bars */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }

    /* Dataframes */
    .dataframe {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }

    /* Custom Metric Colors */
    .metric-1 { border-left-color: #e74c3c; }
    .metric-2 { border-left-color: #3498db; }
    .metric-3 { border-left-color: #2ecc71; }
    .metric-4 { border-left-color: #f39c12; }
    .metric-5 { border-left-color: #9b59b6; }
    .metric-6 { border-left-color: #1abc9c; }

    /* Tooltips */
    .tooltip {
        position: relative;
        display: inline-block;
    }
    
    .tooltip .tooltiptext {
        visibility: hidden;
        width: 200px;
        background-color: #2c3e50;
        color: white;
        text-align: center;
        border-radius: 6px;
        padding: 8px;
        position: absolute;
        z-index: 1;
        bottom: 125%;
        left: 50%;
        margin-left: -100px;
        opacity: 0;
        transition: opacity 0.3s;
    }
    
    .tooltip:hover .tooltiptext {
        visibility: visible;
        opacity: 1;
    }

    /* Section Dividers */
    .section-divider {
        height: 4px;
        background: linear-gradient(90deg, #667eea, #764ba2, #667eea);
        border: none;
        margin: 2rem 0;
        border-radius: 2px;
    }

</style>
""", unsafe_allow_html=True)

def calculate_feature_association(df, features):
    """
    Calculate association matrix using appropriate metrics for different data types
    """
    from scipy.stats import chi2_contingency
    import numpy as np
    
    n_features = len(features)
    association_matrix = pd.DataFrame(np.zeros((n_features, n_features)), 
                                    index=features, columns=features)
    
    for i, feat1 in enumerate(features):
        for j, feat2 in enumerate(features):
            if i == j:
                association_matrix.iloc[i, j] = 1.0
            else:
                # Get data types
                dtype1 = df[feat1].dtype
                dtype2 = df[feat2].dtype
                
                # Both numerical - use Pearson correlation
                if np.issubdtype(dtype1, np.number) and np.issubdtype(dtype2, np.number):
                    corr = df[[feat1, feat2]].corr().iloc[0, 1]
                    association_matrix.iloc[i, j] = abs(corr) if not np.isnan(corr) else 0.0
                
                # Both categorical - use Cramér's V
                elif not np.issubdtype(dtype1, np.number) and not np.issubdtype(dtype2, np.number):
                    # Create contingency table
                    contingency_table = pd.crosstab(df[feat1], df[feat2])
                    chi2, p, dof, expected = chi2_contingency(contingency_table)
                    n = contingency_table.sum().sum()
                    phi2 = chi2 / n
                    r, k = contingency_table.shape
                    phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
                    rcorr = r - ((r-1)**2)/(n-1)
                    kcorr = k - ((k-1)**2)/(n-1)
                    cramers_v = np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))
                    association_matrix.iloc[i, j] = cramers_v if not np.isnan(cramers_v) else 0.0
                
                # Mixed types - use Correlation Ratio (ETA)
                else:
                    # Determine which is categorical and which is numerical
                    if np.issubdtype(dtype1, np.number):
                        numerical_feat = feat1
                        categorical_feat = feat2
                    else:
                        numerical_feat = feat2
                        categorical_feat = feat1
                    
                    # Calculate correlation ratio
                    categories = df[categorical_feat].unique()
                    y_mean = df[numerical_feat].mean()
                    category_means = df.groupby(categorical_feat)[numerical_feat].mean()
                    category_counts = df.groupby(categorical_feat)[numerical_feat].count()
                    
                    ss_between = ((category_means - y_mean) ** 2 * category_counts).sum()
                    ss_total = ((df[numerical_feat] - y_mean) ** 2).sum()
                    
                    eta_squared = ss_between / ss_total if ss_total > 0 else 0
                    association_matrix.iloc[i, j] = np.sqrt(eta_squared) if not np.isnan(eta_squared) else 0.0
    
    return association_matrix

class HRAnalyticsDashboard:
    def __init__(self, data):
        self.data = data
        self.preprocess_data()
        
    def preprocess_data(self):
        """Preprocess the dataset for analysis"""
        df = self.data.copy()
        
        # Convert Attrition to binary
        df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
        
        # Encode categorical variables
        categorical_cols = ['BusinessTravel', 'Department', 'EducationField', 
                          'Gender', 'JobRole', 'MaritalStatus', 'OverTime']
        
        self.label_encoders = {}
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Remove constant columns
        constant_cols = [col for col in df.columns if df[col].nunique() == 1]
        df = df.drop(columns=constant_cols, errors='ignore')
        
        self.processed_data = df
        
    def calculate_retention_metrics(self):
        """Calculate key retention metrics"""
        df = self.data
        
        attrition_count = (df['Attrition'] == 'Yes').sum() if 'Attrition' in df.columns else 0
        total_employees = len(df)
        
        metrics = {
            'Overall Attrition Rate': f"{attrition_count / total_employees * 100:.1f}%" if total_employees > 0 else "0%",
            'Total Employees': total_employees,
            'Employees Left': attrition_count,
            'Average Tenure (Years)': df['YearsAtCompany'].mean() if 'YearsAtCompany' in df.columns else 0,
            'Average Monthly Income': f"${df['MonthlyIncome'].mean():.0f}" if 'MonthlyIncome' in df.columns else "$0",
            'Promotion Rate': f"{(df['YearsSinceLastPromotion'] == 0).sum() / len(df) * 100:.1f}%" if 'YearsSinceLastPromotion' in df.columns else "0%"
        }
        
        return metrics
    
    def create_attrition_breakdown(self):
        """Create visualizations for attrition breakdown"""
        df = self.data
        
        # Department-wise attrition
        if 'Department' in df.columns and 'Attrition' in df.columns:
            dept_attrition = pd.crosstab(df['Department'], df['Attrition'], normalize='index') * 100
            dept_attrition = dept_attrition.reset_index()
            fig1 = px.bar(dept_attrition, x='Department', y='Yes', 
                         title='📊 Attrition Rate by Department',
                         color='Yes', color_continuous_scale='viridis')
            fig1.update_layout(
                xaxis_title='Department', 
                yaxis_title='Attrition Rate (%)',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
        else:
            fig1 = px.bar(title='Department data not available')
        
        # Job satisfaction vs attrition
        if 'JobSatisfaction' in df.columns and 'Attrition' in df.columns:
            fig2 = px.box(df, x='Attrition', y='JobSatisfaction', 
                         title='😊 Job Satisfaction vs Attrition',
                         color='Attrition',
                         color_discrete_sequence=['#ff6b6b', '#48dbfb'])
            fig2.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
        else:
            fig2 = px.box(title='Job Satisfaction data not available')
        
        # Monthly income distribution
        if 'MonthlyIncome' in df.columns and 'Attrition' in df.columns:
            fig3 = px.histogram(df, x='MonthlyIncome', color='Attrition', 
                              barmode='overlay', 
                              title='💰 Income Distribution by Attrition Status',
                              nbins=30,
                              color_discrete_sequence=['#ff6b6b', '#48dbfb'])
            fig3.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
        else:
            fig3 = px.histogram(title='Income data not available')
        
        return fig1, fig2, fig3
    
    def build_ml_model(self, algorithm='random_forest'):
        """Build and evaluate ML model for attrition prediction"""
        df = self.processed_data
        
        if 'Attrition' not in df.columns:
            return {'error': 'Attrition column not found'}
        
        # Prepare features and target
        exclude_cols = ['Attrition', 'EmployeeNumber', 'EmployeeCount', 'StandardHours', 'Over18']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Ensure we have features
        if not feature_cols:
            return {'error': 'No features available for modeling'}
        
        X = df[feature_cols]
        y = df['Attrition']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Initialize model
        if algorithm == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        elif algorithm == 'logistic_regression':
            model = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
        elif algorithm == 'gradient_boosting':
            model = GradientBoostingClassifier(random_state=42)
        else:  # svm
            model = SVC(probability=True, random_state=42, class_weight='balanced')
        
        # Train model
        if algorithm == 'svm':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = (y_pred == y_test).mean()
        auc_score = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred, zero_division=0)
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False).head(10)
        else:
            # For linear models, use absolute coefficients
            if hasattr(model, 'coef_'):
                importance = np.abs(model.coef_[0])
                feature_importance = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': importance
                }).sort_values('importance', ascending=False).head(10)
            else:
                feature_importance = None
        
        return {
            'model': model,
            'feature_importance': feature_importance,
            'accuracy': accuracy,
            'auc_score': auc_score,
            'precision': precision,
            'feature_names': feature_cols,
            'X_test': X_test if algorithm != 'svm' else X_test_scaled,
            'y_test': y_test,
            'y_pred_proba': y_pred_proba,
            'scaler': scaler if algorithm == 'svm' else None
        }
    
    def employee_segmentation(self, n_clusters=4):
        """Perform employee segmentation using clustering - FIXED VERSION"""
        df = self.processed_data
        
        # Select features for clustering
        cluster_features = ['Age', 'MonthlyIncome', 'YearsAtCompany', 'JobSatisfaction', 
                          'WorkLifeBalance', 'YearsSinceLastPromotion']
        
        # Ensure all features exist
        cluster_features = [f for f in cluster_features if f in df.columns]
        
        if not cluster_features:
            st.error("No clustering features available")
            return None, None
            
        X_cluster = df[cluster_features]
        
        # Convert to numeric and handle any non-numeric data
        X_cluster = X_cluster.apply(pd.to_numeric, errors='coerce')
        
        # Drop columns that became all NaN after conversion
        X_cluster = X_cluster.dropna(axis=1, how='all')
        
        if X_cluster.empty:
            st.error("No suitable numeric data for clustering")
            return None, None
        
        # Drop rows with any NaN values
        X_cluster = X_cluster.dropna()
        
        if len(X_cluster) == 0:
            st.error("No valid data points after cleaning")
            return None, None
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_cluster)
        
        # Apply K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)
        
        # Add clusters to dataframe
        df_clustered = X_cluster.copy()
        df_clustered['Cluster'] = clusters
        
        # PCA for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        fig = px.scatter(x=X_pca[:, 0], y=X_pca[:, 1], color=clusters.astype(str),
                       title='👥 Employee Segmentation (PCA Visualization)',
                       labels={'x': 'Principal Component 1', 'y': 'Principal Component 2'},
                       color_discrete_sequence=px.colors.qualitative.Bold)
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        # FIXED: Use numeric_only=True to avoid object dtype errors
        cluster_profiles = df_clustered.groupby('Cluster').mean(numeric_only=True)
        
        return fig, cluster_profiles
    
    def calculate_turnover_cost(self, employee_data, industry_multiplier=1.5):
        """Calculate turnover cost for an employee"""
        if 'MonthlyIncome' not in employee_data.columns or employee_data.empty:
            return 0
            
        # Industry standard: 1.5x annual salary for turnover cost
        annual_salary = employee_data['MonthlyIncome'].iloc[0] * 12
        turnover_cost = annual_salary * industry_multiplier
        return turnover_cost
    
    def send_manager_alert(self, employee_id, risk_score):
        """Simulate manager alert system"""
        employee_data = self.data[self.data['EmployeeNumber'] == employee_id]
        if not employee_data.empty:
            dept = employee_data['Department'].iloc[0] if 'Department' in employee_data.columns else 'Unknown'
            job_role = employee_data['JobRole'].iloc[0] if 'JobRole' in employee_data.columns else 'Unknown'
            
            manager_alert = f"""
            🚨 HIGH ATTRITION RISK ALERT 🚨
            
            Employee: {employee_id}
            Risk Score: {risk_score:.1%}
            Department: {dept}
            Job Role: {job_role}
            
            Recommended Actions:
            - Schedule immediate 1:1 meeting
            - Review career development plan
            - Assess workload and work-life balance
            - Consider retention package if needed
            """
            return manager_alert
        return None

def analyze_feedback_sentiment(text_data):
    """Simulate NLP sentiment analysis on exit interviews"""
    sentiments = {
        'positive_keywords': ['growth', 'opportunity', 'support', 'flexible', 'appreciate'],
        'negative_keywords': ['stress', 'overwhelmed', 'burnout', 'micromanage', 'bureaucracy'],
        'sentiment_score': 0.65,
        'key_themes': ['Workload concerns', 'Career growth opportunities', 'Work-life balance']
    }
    return sentiments

def connect_hr_system(system_name, api_endpoint):
    """Simulate HR system integration"""
    integration_status = {
        'system': system_name,
        'status': 'Connected' if system_name in ['Workday', 'SuccessFactors'] else 'Not Configured',
        'last_sync': '2024-01-15 14:30:00',
        'employees_synced': 1470
    }
    return integration_status

def create_sample_data():
    """Create comprehensive sample data"""
    np.random.seed(42)
    n_samples = 500
    
    sample_data = {
        'Age': np.random.randint(18, 65, n_samples),
        'Attrition': np.random.choice(['Yes', 'No'], n_samples, p=[0.16, 0.84]),
        'BusinessTravel': np.random.choice(['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'], n_samples, p=[0.7, 0.2, 0.1]),
        'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], n_samples, p=[0.4, 0.5, 0.1]),
        'DistanceFromHome': np.random.randint(1, 30, n_samples),
        'Education': np.random.randint(1, 5, n_samples),
        'EducationField': np.random.choice(['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Other'], n_samples),
        'EmployeeNumber': range(1, n_samples + 1),
        'EnvironmentSatisfaction': np.random.randint(1, 5, n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.6, 0.4]),
        'JobInvolvement': np.random.randint(1, 5, n_samples),
        'JobLevel': np.random.randint(1, 6, n_samples),
        'JobRole': np.random.choice(['Sales Executive', 'Research Scientist', 'Laboratory Technician', 
                                  'Manufacturing Director', 'Healthcare Representative', 'Manager'], n_samples),
        'JobSatisfaction': np.random.randint(1, 5, n_samples),
        'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n_samples, p=[0.35, 0.45, 0.2]),
        'MonthlyIncome': np.random.randint(1000, 20000, n_samples),
        'NumCompaniesWorked': np.random.randint(0, 10, n_samples),
        'OverTime': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'PercentSalaryHike': np.random.randint(10, 25, n_samples),
        'PerformanceRating': np.random.randint(1, 5, n_samples),
        'RelationshipSatisfaction': np.random.randint(1, 5, n_samples),
        'StockOptionLevel': np.random.randint(0, 4, n_samples),
        'TotalWorkingYears': np.random.randint(0, 40, n_samples),
        'TrainingTimesLastYear': np.random.randint(0, 6, n_samples),
        'WorkLifeBalance': np.random.randint(1, 5, n_samples),
        'YearsAtCompany': np.random.randint(0, 20, n_samples),
        'YearsInCurrentRole': np.random.randint(0, 15, n_samples),
        'YearsSinceLastPromotion': np.random.randint(0, 10, n_samples),
        'YearsWithCurrManager': np.random.randint(0, 15, n_samples)
    }
    return pd.DataFrame(sample_data)

def create_custom_metric(value, label, delta=None, delta_color="normal"):
    """Create a custom styled metric component"""
    metric_class = f"metric-{np.random.randint(1, 7)}"
    
    html = f"""
    <div class="metric-card {metric_class} fade-in">
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """
    return html

def main():
    # Header with animated gradient
    st.markdown("""
    <div class="fade-in">
        <h1 class="main-header">🏢 HR Analytics: Talent Retention Intelligence</h1>
        <p style="text-align: center; color: #7f8c8d; font-size: 1.2rem; margin-bottom: 3rem;">
            Advanced AI-powered insights for employee retention and talent management
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Dataset loading section
    st.sidebar.markdown("""
    <div style="background: linear-gradient(135deg, #667eea, #764ba2); padding: 2rem; border-radius: 15px; margin-bottom: 2rem;">
        <h2 style="color: white; margin: 0;">📊 Data Configuration</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Option 1: File upload
    uploaded_file = st.sidebar.file_uploader("📁 Upload HR Dataset (CSV)", type=['csv'])
    
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            st.sidebar.success(f"✅ Uploaded dataset: {len(data)} employees")
        except Exception as e:
            st.sidebar.error(f"❌ Error reading file: {e}")
            st.info("Using sample data instead...")
            data = create_sample_data()
    else:
        # Option 2: Load sample data
        with st.spinner("🎯 Loading sample dataset..."):
            data = create_sample_data()
        st.sidebar.markdown("""
        <div class="info-card">
            <h3>📊 Demo Mode</h3>
            <p>Using sample dataset for demonstration</p>
        </div>
        """, unsafe_allow_html=True)
    
    if data is None or data.empty:
        st.error("❌ No dataset available. Please upload a CSV file.")
        return
    
    # Display dataset info
    with st.expander("📁 Dataset Overview", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(create_custom_metric(len(data), "Total Employees"), unsafe_allow_html=True)
        with col2:
            st.markdown(create_custom_metric(len(data.columns), "Features"), unsafe_allow_html=True)
        with col3:
            attrition_rate = (data['Attrition'] == 'Yes').mean() * 100
            st.markdown(create_custom_metric(f"{attrition_rate:.1f}%", "Attrition Rate"), unsafe_allow_html=True)
        
        st.markdown("### 📋 First 10 Employees")
        st.dataframe(data.head(10).style.background_gradient(cmap='Blues'), use_container_width=True)
    
    # Initialize dashboard
    dashboard = HRAnalyticsDashboard(data)
    
    # Sidebar Navigation with styling
    st.sidebar.markdown("""
    <div style="background: linear-gradient(135deg, #2c3e50, #34495e); padding: 1.5rem; border-radius: 15px; margin: 2rem 0;">
        <h2 style="color: white; margin: 0 0 1rem 0;">🧭 Navigation</h2>
    </div>
    """, unsafe_allow_html=True)
    
    section = st.sidebar.radio("", 
                             ["📈 Overview & Metrics", 
                              "🔍 Attrition Analysis", 
                              "🤖 Predictive Modeling", 
                              "👥 Employee Segmentation",
                              "🎯 Retention Strategies",
                              "🔄 System Integration"])
    
    if section == "📈 Overview & Metrics":
        st.markdown('<div class="section-header">📈 Retention Metrics Dashboard</div>', unsafe_allow_html=True)
        
        # Key metrics with custom styling
        metrics = dashboard.calculate_retention_metrics()
        
        col1, col2, col3 = st.columns(3)
        col4, col5, col6 = st.columns(3)
        
        with col1:
            st.markdown(create_custom_metric(metrics['Overall Attrition Rate'], "Overall Attrition Rate"), unsafe_allow_html=True)
        with col2:
            st.markdown(create_custom_metric(metrics['Total Employees'], "Total Employees"), unsafe_allow_html=True)
        with col3:
            st.markdown(create_custom_metric(metrics['Employees Left'], "Employees Left"), unsafe_allow_html=True)
        with col4:
            st.markdown(create_custom_metric(f"{float(metrics['Average Tenure (Years)']):.1f} years", "Average Tenure"), unsafe_allow_html=True)
        with col5:
            st.markdown(create_custom_metric(metrics['Average Monthly Income'], "Avg Monthly Income"), unsafe_allow_html=True)
        with col6:
            st.markdown(create_custom_metric(metrics['Promotion Rate'], "Promotion Rate"), unsafe_allow_html=True)
        
        # Quick insights with styled cards
        st.markdown('<div class="subsection-header">🚨 Critical Insights</div>', unsafe_allow_html=True)
        insight_col1, insight_col2 = st.columns(2)
        
        with insight_col1:
            st.markdown("""
            <div class="warning-card">
                <h3>⚠️ High-Risk Factors</h3>
                <ul>
                <li>Low job satisfaction scores</li>
                <li>Long time since last promotion</li>
                <li>Overtime requirements</li>
                <li>Low work-life balance</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with insight_col2:
            st.markdown("""
            <div class="success-card">
                <h3>💡 Retention Opportunities</h3>
                <ul>
                <li>Career development programs</li>
                <li>Flexible work arrangements</li>
                <li>Competitive compensation</li>
                <li>Recognition programs</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    elif section == "🔍 Attrition Analysis":
        st.markdown('<div class="section-header">🔍 Deep Dive: Attrition Analysis</div>', unsafe_allow_html=True)
        
        # Create visualizations
        fig1, fig2, fig3 = dashboard.create_attrition_breakdown()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            st.plotly_chart(fig2, use_container_width=True)
        
        st.plotly_chart(fig3, use_container_width=True)
        
        # Enhanced Association Analysis
        st.markdown('<div class="subsection-header">📊 Feature Association Analysis</div>', unsafe_allow_html=True)
        
        # Select features for association analysis
        available_features = dashboard.processed_data.columns.tolist()
        
        if len(available_features) > 0:
            selected_features = st.multiselect("Select features for association analysis:", 
                                             available_features, 
                                             default=available_features[:8] if len(available_features) >= 8 else available_features)
            
            if selected_features and len(selected_features) >= 2:
                # Calculate association matrix using appropriate metrics
                with st.spinner("🔍 Calculating feature associations..."):
                    association_matrix = calculate_feature_association(dashboard.processed_data, selected_features)
                
                fig_association = px.imshow(association_matrix, 
                                         title="🔗 Feature Association Matrix",
                                         color_continuous_scale='RdBu_r',
                                         aspect="auto",
                                         zmin=0, zmax=1)
                fig_association.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    xaxis_title="Features",
                    yaxis_title="Features",
                    height=600
                )
                
                # Add annotations for better readability
                fig_association.update_traces(
                    text=np.round(association_matrix.values, 2),
                    texttemplate="%{text}",
                    hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Association: %{z:.3f}<extra></extra>"
                )
                
                st.plotly_chart(fig_association, use_container_width=True)
                
                # Interpretation guide
                with st.expander("📖 How to interpret this matrix"):
                    st.markdown("""
                    **Association Strength Guide:**
                    - **0.0 - 0.1**: Very weak association
                    - **0.1 - 0.3**: Weak association  
                    - **0.3 - 0.5**: Moderate association
                    - **0.5 - 0.7**: Strong association
                    - **0.7 - 1.0**: Very strong association
                    
                    **Metrics Used:**
                    - 🔢 Numerical vs Numerical: Pearson Correlation
                    - 🔤 Categorical vs Categorical: Cramér's V
                    - 🔢🔤 Mixed Types: Correlation Ratio (ETA)
                    """)
                
                # Show top associations with Attrition
                if 'Attrition' in selected_features:
                    st.markdown('<div class="subsection-header">🎯 Top Associations with Attrition</div>', unsafe_allow_html=True)
                    
                    attrition_associations = association_matrix['Attrition'].drop('Attrition').sort_values(ascending=False)
                    top_associations = attrition_associations.head(10)
                    
                    fig_top = px.bar(x=top_associations.values, y=top_associations.index,
                                   title='📈 Top Features Associated with Attrition',
                                   orientation='h',
                                   color=top_associations.values,
                                   color_continuous_scale='viridis')
                    fig_top.update_layout(
                        xaxis_title="Association Strength",
                        yaxis_title="Features",
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        showlegend=False
                    )
                    st.plotly_chart(fig_top, use_container_width=True)
            else:
                st.warning("Please select at least 2 features for association analysis")
        else:
            st.warning("No features available for association analysis")

    elif section == "🤖 Predictive Modeling":
        st.markdown('<div class="section-header">🤖 Predictive Analytics: Attrition Risk</div>', unsafe_allow_html=True)
        
        # Model selection
        algorithm = st.selectbox("Select ML Algorithm:", 
                               ["random_forest", "logistic_regression", 
                                "gradient_boosting"],
                               format_func=lambda x: x.replace('_', ' ').title())
        
        if st.button("🚀 Train Predictive Model", use_container_width=True):
            with st.spinner("🤖 Training AI model..."):
                results = dashboard.build_ml_model(algorithm)
            
            if 'error' in results:
                st.error(f"Model training failed: {results['error']}")
            else:
                # Display results with styled metrics
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(create_custom_metric(f"{results['accuracy']*100:.2f}%", "Model Accuracy"), unsafe_allow_html=True)
                with col2:
                    st.markdown(create_custom_metric(f"{results['auc_score']:.3f}", "AUC Score"), unsafe_allow_html=True)
                with col3:
                    st.markdown(create_custom_metric(f"{results['precision']*100:.2f}%", "Precision"), unsafe_allow_html=True)
                
                # Feature importance
                if results['feature_importance'] is not None:
                    st.markdown('<div class="subsection-header">🎯 Top Predictive Features</div>', unsafe_allow_html=True)
                    fig_importance = px.bar(results['feature_importance'], 
                                         x='importance', y='feature',
                                         title='📊 Feature Importance Ranking',
                                         orientation='h',
                                         color='importance',
                                         color_continuous_scale='viridis')
                    fig_importance.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)'
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
                    
                    # Enhanced interpretation
                    st.markdown("""
                    <div class="info-card">
                        <h3>🔍 Feature Impact Analysis</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    top_feature = results['feature_importance'].iloc[0]['feature']
                    top_importance = results['feature_importance'].iloc[0]['importance']
                    
                    st.info(f"""
                    **Key Insight**: `{top_feature}` is the strongest predictor of attrition, 
                    contributing **{top_importance*100:.1f}%** to the model's decision-making.
                    """)
                
                # Risk prediction for individual employees
                st.markdown('<div class="subsection-header">🎯 Employee Risk Assessment</div>', unsafe_allow_html=True)
                if 'EmployeeNumber' in dashboard.data.columns:
                    employee_id = st.selectbox("Select Employee ID:", 
                                             dashboard.data['EmployeeNumber'].unique())
                    
                    if employee_id:
                        employee_data = dashboard.processed_data[dashboard.processed_data['EmployeeNumber'] == employee_id]
                        if not employee_data.empty:
                            if algorithm == 'svm':
                                risk_score = results['model'].predict_proba(
                                    results['scaler'].transform(employee_data[results['feature_names']])
                                )[0, 1]
                            else:
                                risk_score = results['model'].predict_proba(
                                    employee_data[results['feature_names']]
                                )[0, 1]
                            
                            # Display risk with color coding
                            col_risk1, col_risk2, col_risk3 = st.columns(3)
                            
                            with col_risk1:
                                st.markdown(create_custom_metric(f"{risk_score*100:.1f}%", f"Risk Score for Employee {employee_id}"), unsafe_allow_html=True)
                            
                            with col_risk2:
                                turnover_cost = dashboard.calculate_turnover_cost(employee_data)
                                st.markdown(create_custom_metric(f"${turnover_cost:,.0f}", "Estimated Turnover Cost"), unsafe_allow_html=True)
                            
                            with col_risk3:
                                risk_level = "High Risk" if risk_score > 0.7 else "Medium Risk" if risk_score > 0.3 else "Low Risk"
                                risk_color = "alert-high" if risk_score > 0.7 else "alert-medium" if risk_score > 0.3 else "alert-low"
                                st.markdown(f"""
                                <div class="{risk_color}">
                                    <h3>📊 Risk Level</h3>
                                    <h2>{risk_level}</h2>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Real-time alert system
                            if risk_score > 0.7:
                                alert_message = dashboard.send_manager_alert(employee_id, risk_score)
                                st.markdown("""
                                <div class="alert-high">
                                    <h2>🚨 HIGH RISK ALERT</h2>
                                    <p>Manager Intervention Required</p>
                                </div>
                                """, unsafe_allow_html=True)
                                st.text_area("📋 Alert Details:", alert_message, height=150)
                else:
                    st.warning("EmployeeNumber column not available for individual risk assessment")

    elif section == "👥 Employee Segmentation":
        st.markdown('<div class="section-header">👥 Employee Segmentation Analysis</div>', unsafe_allow_html=True)
        
        n_clusters = st.slider("Number of Clusters:", 2, 6, 4)
        
        if st.button("🎯 Perform Segmentation", use_container_width=True):
            with st.spinner("🔍 Clustering employees..."):
                result = dashboard.employee_segmentation(n_clusters)
            
            if result is not None:
                fig, profiles = result
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("Could not generate clustering visualization")
                
                if profiles is not None and not profiles.empty:
                    st.markdown('<div class="subsection-header">📊 Cluster Profiles</div>', unsafe_allow_html=True)
                    st.dataframe(profiles.style.background_gradient(cmap='viridis'), use_container_width=True)
                    
                    # Cluster interpretation
                    st.markdown('<div class="subsection-header">🎯 Cluster Interpretation</div>', unsafe_allow_html=True)
                    for cluster_id in range(len(profiles)):
                        cluster_data = profiles.loc[cluster_id]
                        with st.expander(f"👥 Cluster {cluster_id} Profile"):
                            info_text = ""
                            if 'Age' in cluster_data:
                                info_text += f"- **Average Age**: {cluster_data['Age']:.1f} years\n"
                            if 'MonthlyIncome' in cluster_data:
                                info_text += f"- **Average Income**: ${cluster_data['MonthlyIncome']:.0f}\n"
                            if 'YearsAtCompany' in cluster_data:
                                info_text += f"- **Tenure**: {cluster_data['YearsAtCompany']:.1f} years\n"
                            if 'JobSatisfaction' in cluster_data:
                                info_text += f"- **Job Satisfaction**: {cluster_data['JobSatisfaction']:.1f}/4\n"
                            if 'WorkLifeBalance' in cluster_data:
                                info_text += f"- **Work-Life Balance**: {cluster_data['WorkLifeBalance']:.1f}/4\n"
                            if 'YearsSinceLastPromotion' in cluster_data:
                                info_text += f"- **Last Promotion**: {cluster_data['YearsSinceLastPromotion']:.1f} years ago\n"
                            
                            if info_text:
                                st.write(info_text)
                            else:
                                st.write("No profile data available")
                else:
                    st.error("Could not generate cluster profiles")
            else:
                st.error("Clustering failed - check your data")

    elif section == "🎯 Retention Strategies":
        st.markdown('<div class="section-header">🎯 Personalized Retention Strategies</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="subsection-header">🔧 Intervention Strategies by Risk Level</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="alert-low">
                <h3>🟢 Low Risk (0-30%)</h3>
                <ul>
                <li>Maintain engagement</li>
                <li>Career path planning</li>
                <li>Skill development</li>
                <li>Regular feedback</li>
                <li><strong>Cost</strong>: $1,000-2,000/employee</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="alert-medium">
                <h3>🟡 Medium Risk (30-70%)</h3>
                <ul>
                <li>Manager check-ins</li>
                <li>Flexible work options</li>
                <li>Recognition programs</li>
                <li>Mentorship opportunities</li>
                <li><strong>Cost</strong>: $3,000-5,000/employee</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="alert-high">
                <h3>🔴 High Risk (70-100%)</h3>
                <ul>
                <li>Executive intervention</li>
                <li>Customized retention packages</li>
                <li>Immediate promotion consideration</li>
                <li>Workload assessment</li>
                <li><strong>Cost</strong>: $8,000-15,000/employee</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

    elif section == "🔄 System Integration":
        st.markdown('<div class="section-header">🔄 HR System Integration</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="subsection-header">🔗 Connect HR Platforms</div>', unsafe_allow_html=True)
        
        col_int1, col_int2 = st.columns(2)
        
        with col_int1:
            system = st.selectbox("Select HR System:", 
                                ["Workday", "SuccessFactors", "BambooHR", "ADP", "Custom"])
            
            if st.button("🔌 Test Connection", use_container_width=True):
                status = connect_hr_system(system, f"api.{system.lower()}.com")
                st.json(status)
        
        st.markdown('<div class="subsection-header">📝 Exit Interview Analysis</div>', unsafe_allow_html=True)
        
        if st.button("🧠 Analyze Exit Interview Sentiment", use_container_width=True):
            sentiment_results = analyze_feedback_sentiment("")
            
            col_sent1, col_sent2 = st.columns(2)
            
            with col_sent1:
                st.markdown(create_custom_metric(f"{sentiment_results['sentiment_score']:.2f}", "Overall Sentiment Score"), unsafe_allow_html=True)
                st.markdown("""
                <div class="success-card">
                    <h3>✅ Positive Themes</h3>
                </div>
                """, unsafe_allow_html=True)
                for theme in sentiment_results['positive_keywords']:
                    st.write(f"✨ {theme}")
            
            with col_sent2:
                st.markdown("""
                <div class="warning-card">
                    <h3>⚠️ Improvement Areas</h3>
                </div>
                """, unsafe_allow_html=True)
                for theme in sentiment_results['negative_keywords']:
                    st.write(f"🔧 {theme}")

if __name__ == "__main__":
    main()