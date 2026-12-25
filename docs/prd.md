# Predictive Maintenance

For this assessment, you are required to build a **Machine Learning solution** for an aircraft MRO organization to predict whether a component will require an **unscheduled removal within the next 30 flight cycles**.

A historical dataset containing aircraft information, component usage, sensor readings, fault codes, maintenance history, and removal labels will be provided. Approximately 2% of the records are positive.
    
## Evaluation Criteria:

- **Data Preparation**: Missing data, outliers, categorical features, and class imbalance
- **Data Splitting**: Prevention of temporal, aircraft-level, and component-level data leakage
- **Modeling**: Feature engineering, model selection, and comparison
- **Evaluation**: Metrics and threshold selection based on MRO impact
- **Explainability**: Ability to explain why a component is classified as high risk
- **Production Design**: Deployment, monitoring, retraining, and integration with MRO workflows

## Your Task:

Build a proof-of-concept model that:

- Compares at least two machine learning models.
- Produces a risk score for each component.
- Uses an appropriate time-based or group-based data split.
- Explains the main factors behind high-risk predictions.
- Detects at least 80% of actual removals while generating no more than five alerts per 100 active components.
- Describes how the model handles new components, missing data, and model drift.

## Output Requirements

- Data preparation and modeling approach
- Model evaluation and threshold selection
- Example predictions and explanations
- Proposed deployment and monitoring approach
- Limitations and future improvements

## Submission:

You need to submit the following items:

- Documentation (short report or slide): Show your approach, results, design decisions, and limitations
- Code: You can submit your code via GitHub repository link.
- Mock Dataset: public Google Drive or OneDrive link.
