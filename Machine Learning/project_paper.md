# Explainable Machine Learning for Joint Efficacy-Toxicity Assessment in Early Drug Discovery

## Abstract

Artificial intelligence and machine learning are increasingly used to accelerate hit identification, lead optimization, and safety triage in drug discovery. However, many predictive systems remain difficult to interpret, which limits trust, scientific insight, and practical adoption in medicinal chemistry workflows. This project presents an explainable machine learning framework for early-stage drug candidate assessment that combines efficacy-oriented molecular classification with toxicity prediction and interactive explainability. The implemented system integrates a ChEMBL-derived efficacy dataset with Tox21 toxicity endpoints using shared SMILES identifiers, derives a compact descriptor space based on molecular weight, LogP, hydrogen bond acceptors, hydrogen bond donors, and topological polar surface area, and trains tree-based machine learning models for multiclass efficacy prediction and binary toxicity prediction. A Streamlit-based dashboard operationalizes the workflow for exploratory analysis, single-sample prediction, batch scoring, candidate ranking, and post hoc explanation using SHAP and LIME.

On the currently merged project dataset, the working sample size is 76 molecules across three protein-associated efficacy classes, with a strongly imbalanced class distribution and a binary toxicity split of 59 non-toxic versus 17 toxic instances. Under the dashboard train-test setting, the random forest model achieved 0.9375 efficacy accuracy and 0.5625 toxicity accuracy, whereas the decision tree model achieved 0.9375 efficacy accuracy and 0.625 toxicity accuracy. A secondary reference pipeline implemented in `ml.py` uses a repeated stratified meta-learning validation strategy and reports mean accuracy and weighted F1 scores near 0.974. The paper argues that the project is valuable as an explainable AI prototype for drug screening, but its current predictive claims should be interpreted cautiously because of limited sample size, severe imbalance, and methodological differences between the dashboard and the reference pipeline.

The main contribution of the work is not a claim of clinical readiness, but a reproducible and interpretable decision-support prototype that demonstrates how toxicity-aware ranking, local explanation, and global feature attribution can be integrated into an end-to-end molecular analytics environment. The system is especially suitable for academic demonstration, rapid hypothesis generation, and teaching-oriented explainable AI studies in cheminformatics.

**Keywords:** explainable artificial intelligence, drug discovery, toxicity prediction, cheminformatics, Streamlit, SHAP, LIME, random forest, decision tree, Tox21, ChEMBL

## 1. Introduction

Drug discovery is expensive, high risk, and data intensive, with attrition often driven by failures in efficacy, toxicity, selectivity, and pharmacokinetic behavior. Computational approaches have therefore become central to modern discovery pipelines because they allow researchers to prioritize compounds before committing to costly wet-lab validation. Over the last decade, machine learning has moved from being a support tool for quantitative structure-activity relationship modeling to a broader engine for target identification, molecular property prediction, de novo design, and translational decision support (Sliwoski et al., 2014; Vamathevan et al., 2019; Chen et al., 2018). In parallel, open resources such as ChEMBL and Tox21 have made it feasible to train models on chemical and bioactivity data at scale (Gaulton et al., 2012; Richard et al., 2021).

Despite this progress, black-box prediction remains a practical obstacle in life-science adoption. A model that predicts activity or toxicity without clarifying why it made that prediction is harder to trust, debug, or translate into medicinal chemistry action. This challenge has motivated the rapid growth of explainable artificial intelligence (XAI), which seeks to make model behavior transparent enough to support scientific interpretation and responsible deployment (Arrieta et al., 2020; Jiménez-Luna et al., 2020; Kundu, 2021). In drug discovery, explainability matters not only for regulatory and ethical reasons, but also because chemists need interpretable signals that can guide scaffold refinement, analog selection, and risk mitigation.

The present project addresses this need by building an explainable machine learning workflow for joint efficacy-toxicity assessment. Instead of optimizing only one endpoint, the system combines efficacy labeling from protein-associated molecular records with toxicity evidence from Tox21 and uses a compact physicochemical descriptor space to support prediction and ranking. The project emphasizes interpretability by integrating SHAP for global feature attribution and LIME for local decision explanation, and it exposes the entire workflow through an interactive Streamlit application. This design makes the system useful not only for experimentation, but also for demonstration, teaching, and exploratory candidate triage.

From a methodological standpoint, the project contains two connected but distinct layers. The first is a dashboard-centric multi-output classification pipeline implemented in `app.py`, which supports interactive exploration, prediction, and scoring. The second is a reference evaluation pipeline implemented in `ml.py`, which uses base models and a meta-learning stage with repeated stratified cross-validation. This separation is useful for experimentation, but it also introduces evaluation heterogeneity that must be discussed carefully when interpreting the results.

The objective of this paper is therefore threefold: first, to present the architecture and workflow of the proposed explainable drug-discovery analytics system; second, to evaluate the current implementation on the available project dataset; and third, to critically assess the strengths and limitations of the approach in relation to the broader XAI and cheminformatics literature. As shown later in the manuscript, the system is promising as an interpretable screening prototype, but its current dataset constraints mean it should be positioned as a research and educational platform rather than a production-ready discovery engine.

## 2. Literature Review

Machine learning in drug discovery has evolved from classical QSAR and virtual screening models toward broader data-driven pipelines that address target prediction, toxicity, synthesis planning, and lead optimization. Early computational reviews established the importance of in silico methods for reducing search cost in pharmaceutical research, especially during hit-to-lead and lead optimization phases (Sliwoski et al., 2014). More recent work has shown that modern machine learning can support many stages of the discovery lifecycle, including molecular property prediction, biomarker analysis, patient stratification, and clinical development planning (Vamathevan et al., 2019). This broader shift has been enabled by increasing data availability, stronger algorithms, and better cheminformatics infrastructure.

Within small-molecule modeling, deep learning became especially prominent after evidence accumulated that neural architectures could learn task-relevant chemical representations directly from molecular features and graph-like encodings. Gawehn et al. (2016) described deep learning as a major transition in drug discovery informatics, while Chen et al. (2018) documented how deep models expanded beyond bioactivity prediction into de novo molecular design, synthesis support, and imaging applications. Benchmark studies such as MoleculeNet provided a comparative framework for evaluating model families across standardized molecular prediction tasks and helped make performance claims more reproducible (Wu et al., 2018). At the same time, work by Yang et al. (2019) showed that learned molecular representations can be effective but are highly task dependent, reinforcing the need for careful benchmark design and domain-specific validation.

Toxicity prediction has been a particularly important application area because toxicity is a major cause of late-stage failure. The Tox21 initiative played a central role by providing a large, standardized chemical library linked to multiple toxicity endpoints and by encouraging community-wide algorithmic comparison (Richard et al., 2021). The DeepTox line of research demonstrated that deep learning could achieve strong toxicological prediction performance, especially when careful preprocessing and ensemble modeling were applied (Mayr et al., 2016). However, subsequent reviews and practical assessments have emphasized that predictive success in toxicity modeling often depends on data quality, endpoint definition, chemical space coverage, and imbalance handling rather than algorithm choice alone (Muratov et al., 2020; Bender & Cortés-Ciriano, 2021).

Parallel to predictive performance research, the explainability literature has grown rapidly. Arrieta et al. (2020) framed XAI as a response to the need for understandable, responsible, and human-centered machine learning systems. In drug discovery specifically, Jiménez-Luna et al. (2020) argued that explainability can transform model outputs into actionable medicinal chemistry insight by showing which descriptors, fragments, or structural motifs influence model decisions. Related cheminformatics work such as similarity maps has already demonstrated the value of visually decomposing molecular contributions to guide interpretation (Riniker & Landrum, 2013). Yet, the field still faces a tension between predictive complexity and mechanistic interpretability.

Among post hoc explanation methods, SHAP and LIME are especially influential. LIME explains single predictions by fitting a local surrogate model around the instance of interest, enabling practitioners to inspect feature contributions for a particular decision (Ribeiro et al., 2016). SHAP, based on Shapley values, offers a theoretically grounded way to estimate feature importance globally and locally across model outputs (Lundberg & Lee, 2017). These approaches have been widely adopted because they can be layered on top of existing trained models without redesigning the modeling pipeline. However, their outputs can still be sensitive to correlated features, local sampling choices, and class imbalance, so explanations must be interpreted alongside data limitations rather than as standalone truth claims.

The drug discovery literature also highlights the importance of realistic expectations. High-profile successes such as deep-learning-enabled identification of antibiotic candidates and rapid DDR1 kinase inhibitor discovery have illustrated the transformative potential of AI-guided molecular search (Stokes et al., 2020; Zhavoronkov et al., 2019). Nevertheless, several authors caution that performance gains in benchmarks do not automatically translate into medicinal chemistry value unless models are rigorously validated on realistic tasks with clear decision utility (Walters & Murcko, 2020; Bender & Cortés-Ciriano, 2021). This warning is directly relevant to small academic datasets, where optimistic metrics can emerge from narrow chemical diversity, label imbalance, or train-test leakage.

Data resources are another crucial dimension. ChEMBL remains one of the most important open bioactivity repositories for small-molecule drug discovery and has supported a wide range of target prediction and QSAR studies (Gaulton et al., 2012; Gaulton et al., 2017). Tox21 complements such bioactivity resources by providing toxicity screening measurements that are directly relevant for early safety assessment (Richard et al., 2021). The present project uses this combination in a practical way: efficacy is proxied through protein-associated labels from a ChEMBL-style dataset, while toxicity is abstracted from selected Tox21 endpoints. This strategy is computationally convenient and appropriate for proof-of-concept work, although it simplifies the richer biological and toxicological context found in full-scale discovery programs.

Tree-based learning remains competitive in this domain because it is robust on small tabular datasets and works well with chemically meaningful descriptors. Random forests are widely used for QSAR and cheminformatics tasks because they tolerate nonlinear interactions, reduce overfitting relative to a single tree, and provide stable baseline performance (Breiman, 2001; Mayr et al., 2018). Decision trees, while simpler and less stable, remain valuable for interpretability and can serve as transparent meta-models in stacked pipelines (Quinlan, 1986). In the current project, these models are an appropriate engineering choice because the working dataset is small and descriptor based, making large neural models unnecessary at this stage.

Overall, the literature suggests four conclusions that motivate the proposed system. First, machine learning is useful in early drug discovery when grounded in meaningful chemical representations and appropriate validation. Second, toxicity-aware modeling is essential because efficacy alone is not enough for candidate prioritization. Third, explainability techniques such as SHAP and LIME can improve scientific usability when paired with cautious interpretation. Fourth, benchmark-like accuracy numbers must be contextualized by data scale, class balance, and decision relevance. The proposed project sits exactly at this intersection: it is a compact, interpretable, tabular-machine-learning pipeline for candidate assessment, and its value lies in explainable triage rather than in claiming state-of-the-art predictive superiority.

## 3. Methodology

The project implements a descriptor-based, explainable machine learning workflow for drug candidate analysis. The methodology combines data integration, preprocessing, model training, explainability, and candidate scoring. The implementation is distributed mainly across `app.py` and `ml.py`, where the former serves as the interactive application layer and the latter serves as the reference experimental pipeline.

### 3.1 Data Sources

As summarized in **Table 1**, the system uses two project datasets:

**Table 1. Data sources used in the proposed system**

| Dataset | File used in project | Purpose in pipeline | Key fields |
|---|---|---|---|
| ChEMBL-style efficacy set | `archive/molecule_classification_dataset.csv` | Protein-associated efficacy labeling | `SMILES`, `Molecular Weight`, `LogP`, `HBA`, `HBD`, `TPSA`, `Protein` |
| Tox21 toxicity set | `archive (1)/tox21.csv` | Toxicity endpoint labeling | `smiles`, `NR-AR`, `NR-ER`, `SR-MMP`, other assay fields |

The active application merges these datasets using canonicalized SMILES strings. This creates a working merged dataset of 76 samples after preprocessing and descriptor filtering.

### 3.2 Feature Space

The project uses a compact descriptor set consisting of five physicochemical properties, shown in **Table 2**.

**Table 2. Molecular descriptors used as input features**

| Feature | Meaning | Expected modeling role |
|---|---|---|
| Molecular Weight | Approximate molecular size | Affects permeability, binding behavior, and ADME-related tendencies |
| LogP | Lipophilicity | Strongly associated with membrane crossing and toxicity risk |
| HBA | Hydrogen bond acceptors | Influences binding and polarity |
| HBD | Hydrogen bond donors | Influences intermolecular interactions and bioavailability |
| TPSA | Topological polar surface area | Related to polarity, absorption, and transport properties |

For the Tox21-side processing in `ml.py`, these descriptors are computed from SMILES using RDKit. In `app.py`, the merged dataset is cleaned so that suffixed columns generated by joins, such as `_x` and `_y`, are normalized back to the canonical descriptor names.

### 3.3 Target Construction

The system predicts two targets:

1. `Efficacy`: a multiclass label derived from the `Protein` column using label encoding.
2. `Toxicity`: a binary label derived from selected Tox21 endpoints.

The toxicity target is constructed as:

\[
Toxicity_i = \max(NR\text{-}AR_i,\ NR\text{-}ER_i,\ SR\text{-}MMP_i)
\]

This means a compound is marked toxic if any of the selected endpoints is positive. The simplification is useful for prototype modeling, although it compresses multi-endpoint safety information into a single binary output.

### 3.4 Model Design

The dashboard pipeline in `app.py` uses multi-output classification with:

- `RandomForestClassifier`
- `DecisionTreeClassifier`

Both models are wrapped with `MultiOutputClassifier`, enabling simultaneous prediction of efficacy and toxicity from the same descriptor vector. The default dashboard configuration uses:

- train-test split: 80:20
- random state: 42
- random forest trees: 300
- max depth: unrestricted when set to 0

The reference experimental pipeline in `ml.py` follows a different design:

1. Train a random forest efficacy model on the efficacy dataset.
2. Train a random forest toxicity model on the toxicity dataset.
3. Obtain prediction probabilities from both base models.
4. Concatenate those probabilities into meta-features.
5. Train a decision tree meta-model under repeated stratified cross-validation.

This design allows the dashboard to show both an operational interactive model and an experiment-oriented reference model.

## 4. System Architecture

The overall system architecture is shown in **Figure 1**.

**Figure 1. Overall system architecture of the proposed explainable drug-discovery platform**

```mermaid
flowchart LR
    A[ChEMBL-style efficacy CSV] --> C[Data loading and cleaning]
    B[Tox21 toxicity CSV] --> C
    C --> D[SMILES normalization and merge]
    D --> E[Descriptor matrix]
    E --> F1[Random Forest MultiOutput model]
    E --> F2[Decision Tree MultiOutput model]
    E --> G[Reference pipeline in ml.py]
    F1 --> H[Prediction and candidate scoring]
    F2 --> H
    H --> I[Single prediction]
    H --> J[Batch scoring]
    H --> K[Candidate finder]
    F1 --> L[SHAP explanations]
    F1 --> M[LIME explanations]
    F2 --> L
    F2 --> M
    G --> N[Repeated stratified meta-learning validation]
    L --> O[Interactive Streamlit dashboard]
    M --> O
    I --> O
    J --> O
    K --> O
    N --> O
```

### High-resolution figure note

The diagrams in this manuscript are supplied as vector-style Mermaid source blocks. For Word submission, they should be exported to SVG or PDF and then rendered at the target print standard. For this paper type, line-art figures should be exported at the equivalent of 1000-1200 dpi, combination figures at 600 dpi, and photographic or color images at 300 dpi. This satisfies the formatting intent better than embedding low-resolution screenshots.

## 5. Detailed Explanation of the Proposed Methodology

This section presents the proposed methodology in a stepwise and implementation-oriented manner. The design philosophy of the project is to keep the predictive core simple, interpretable, and usable in a lightweight research environment while still incorporating modern explainability methods and practical candidate triage logic.

### 5.1 Stage 1: Data Ingestion and Harmonization

The workflow begins by loading the efficacy and toxicity datasets from the local project directory. Both datasets are normalized by trimming column names and canonicalizing the molecular string field to `SMILES`. Because real-world CSVs often contain naming inconsistencies, the code explicitly harmonizes lowercase `smiles` to uppercase `SMILES`, strips whitespace, and removes unnecessary columns such as the unnamed index field from the efficacy dataset. This seemingly simple engineering step is important because molecular joins are highly sensitive to identifier quality.

After normalization, the two datasets are merged on the `SMILES` field using an inner join. The use of an inner join ensures that only compounds present in both data sources are retained for downstream learning. This improves consistency of label availability, although it also reduces the sample count significantly. In the current project state, the post-merge dataset contains only 76 records, which immediately establishes the scale constraints of the study. The system then resolves duplicate descriptor names introduced by the join by reconstructing canonical feature columns from `_x` and `_y` variants and dropping rows that still contain missing descriptor values.

### 5.2 Stage 2: Label Engineering

The efficacy label is created by applying `LabelEncoder` to the `Protein` field. In the active dataset, this produces three classes: `DRD2`, `EGFR`, and `HDAC1`. This multiclass target functions as an efficacy proxy because the dataset associates molecules with a protein category rather than with a continuous potency endpoint. The toxicity label is defined more directly by binarizing selected Tox21 assay endpoints and taking the maximum across `NR-AR`, `NR-ER`, and `SR-MMP`. The rationale is that a positive response in any one of these assays indicates some toxicological concern worth surfacing in early triage.

This target construction is operationally effective for a compact project, but it introduces an important limitation. The efficacy label is not an experimentally quantified efficacy score, and the toxicity label collapses several mechanistically distinct assays into a single binary variable. As a result, the predicted outputs should be interpreted as screening-oriented labels rather than definitive pharmacological truth. This distinction is essential for professional reporting.

### 5.3 Stage 3: Descriptor-Based Representation

Instead of using graph neural networks or sequence-based encoders, the project adopts a descriptor-based representation. This choice is justified by the available sample size and by the need to maintain interpretability. The five descriptors used here are standard in medicinal chemistry and have intuitive physical meaning. For example, high LogP often correlates with lipophilicity-related liabilities, while TPSA and hydrogen bonding features can influence membrane permeability and target interaction profiles. Because these variables are directly interpretable by chemists, they form a practical bridge between machine learning outputs and domain reasoning.

The descriptor strategy also supports post hoc explainability more naturally. SHAP values computed over a small descriptor set are easy to communicate, and LIME explanations over the same set remain legible without overwhelming the user. In low-data academic settings, this often provides better practical value than more complex representation learning architectures that may offer higher benchmark scores but lower day-to-day interpretability.

### 5.4 Stage 4: Predictive Modeling

The dashboard pipeline trains two alternative multi-output classifiers: a random forest and a decision tree. Each model receives the same five-dimensional feature vector and outputs both the encoded efficacy class and the binary toxicity label. The multi-output design keeps the prediction interface simple for the user because a single model invocation returns both targets. Tree-based methods were selected because they are well suited to small tabular datasets, require limited feature scaling, and provide stable baseline behavior.

The reference pipeline in `ml.py` uses a more layered strategy. It first trains separate random forest base models for efficacy and toxicity. The class probability vectors produced by those base learners are then concatenated and supplied to a decision tree meta-model. Evaluation is performed using repeated stratified k-fold cross-validation. Conceptually, this is a stacked architecture in which lower-level models summarize two related tasks and the upper-level decision tree learns a toxicity-focused integration rule. This design is attractive for experimentation because it can model task interaction, but it is not directly equivalent to the dashboard model, which is why cross-pipeline metric comparison must be made with care.

### 5.5 Stage 5: Explainability Layer

The explainability layer is central to the proposed system and is shown in **Figure 2**.

**Figure 2. Proposed methodology workflow with explainability integration**

```mermaid
flowchart TD
    A[Load raw CSV files] --> B[Clean columns and normalize SMILES]
    B --> C[Merge efficacy and toxicity records]
    C --> D[Build descriptor matrix]
    D --> E[Encode Protein to Efficacy]
    D --> F[Aggregate Tox21 endpoints to binary Toxicity]
    E --> G[Train predictive models]
    F --> G
    G --> H[Generate predictions]
    H --> I[Compute probabilities]
    I --> J[SHAP global importance]
    I --> K[LIME local explanation]
    J --> L[Human-interpretable dashboard]
    K --> L
```

SHAP is used for global explanation by quantifying normalized absolute feature contribution over test instances. This helps identify which descriptors are most influential for either efficacy or toxicity in the fitted model. LIME is used for local explanation by building a local surrogate model around a selected test point or uploaded batch instance. Together, these methods address two different interpretability questions:

- Which features generally drive the model?
- Why did the model predict this outcome for this specific molecule?

This dual-view explanation design is useful in drug discovery because global patterns inform scientific intuition, whereas local explanations support compound-level review and prioritization.

### 5.6 Stage 6: Candidate Scoring and Ranking

For operational ranking, the application computes:

\[
DrugScore_i = \hat{Efficacy}_i - \hat{Toxicity}_i
\]

where `Pred_Efficacy` is the encoded class index and `Pred_Toxicity` is the binary toxicity output. The system also assigns qualitative candidate categories based on rule logic:

- Best candidate: predicted efficacy class index greater than zero and toxicity equals zero
- Effective but toxic: efficacy class index greater than zero and toxicity equals one
- Safe but ineffective: efficacy class index equals zero and toxicity equals zero
- Poor candidate: efficacy class index equals zero and toxicity equals one

This ranking scheme is easy to use in the dashboard and is appropriate for a prototype. However, because the efficacy label is an encoded class index rather than a calibrated pharmacological efficacy score, the drug score should be viewed as a heuristic prioritization signal rather than a true medicinal chemistry utility function. In future work, this could be replaced with calibrated probabilities or domain-specific multi-criteria scoring.

### 5.7 Stage 7: User-Facing Analytical Modes

The proposed methodology is ultimately delivered through seven application modes:

1. Overview dashboard for project KPIs and dataset preview.
2. Data explorer for descriptor summaries and class distributions.
3. Validation page for reference pipeline metrics and class-balance checks.
4. Single prediction page for manual or dataset-driven inference.
5. Explainability page for SHAP and LIME visualization.
6. Batch scoring page for uploaded CSV prediction.
7. Candidate finder page for shortlist generation under confidence and toxicity thresholds.

This interface-oriented design is a methodological contribution in its own right because it turns the model from a static script into an interactive decision-support system.

## 6. Experimental Results

This section reports the observed experimental behavior of the implemented system on the current project dataset. All results are derived from the active codebase and should be interpreted in light of the small merged sample size and class imbalance.

### 6.1 Dataset Profile

The merged dataset generated by the application contains 76 compounds. The descriptor summary is given in **Table 3**, and the label distribution is shown in **Table 4**.

**Table 3. Descriptive statistics of the five input descriptors**

| Feature | Count | Mean | Std. Dev. | Min | 25% | Median | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Molecular Weight | 76 | 362.913 | 94.998 | 153.140 | 311.692 | 365.025 | 411.105 | 654.610 |
| LogP | 76 | 3.750 | 1.638 | 0.090 | 2.792 | 3.845 | 4.845 | 7.220 |
| HBA | 76 | 3.868 | 1.517 | 1.000 | 3.000 | 4.000 | 5.000 | 7.000 |
| HBD | 76 | 1.171 | 1.063 | 0.000 | 0.000 | 1.000 | 2.000 | 4.000 |
| TPSA | 76 | 47.114 | 30.827 | 3.240 | 23.470 | 44.255 | 68.360 | 118.210 |

**Table 4. Label distribution of the merged dataset**

| Target | Class | Count |
|---|---|---:|
| Efficacy | DRD2 | 71 |
| Efficacy | EGFR | 4 |
| Efficacy | HDAC1 | 1 |
| Toxicity | Non-toxic (0) | 59 |
| Toxicity | Toxic (1) | 17 |

As shown in **Table 4**, the efficacy distribution is highly skewed toward `DRD2`, and the toxicity distribution is also imbalanced. This immediately explains why high overall accuracy can coexist with weak minority-class sensitivity.

### 6.2 Dashboard Model Performance

The dashboard train-test evaluation results are summarized in **Table 5**.

**Table 5. Performance of the dashboard models on the held-out test split**

| Model | Efficacy Accuracy | Efficacy Weighted F1 | Toxicity Accuracy | Toxicity Weighted F1 | Mean Accuracy Across Targets |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9375 | 0.9073 | 0.5625 | 0.4500 | 0.7500 |
| Decision Tree | 0.9375 | 0.9073 | 0.6250 | 0.5625 | 0.7813 |

The results in **Table 5** show a clear separation between efficacy and toxicity difficulty. Both models perform strongly on the efficacy target, but the toxicity target is much harder. This is unsurprising because toxicity is defined from sparse binary endpoints and has fewer positive examples. The decision tree outperforms the random forest on toxicity in this specific split, although the difference is modest and may not be stable under resampling.

### 6.3 Confusion-Matrix Analysis

To better understand the classification behavior, **Table 6** reports the confusion matrices observed in the dashboard evaluation.

**Table 6. Confusion matrices for the dashboard models**

| Model | Target | Confusion matrix |
|---|---|---|
| Random Forest | Efficacy | `[[15, 0], [1, 0]]` |
| Random Forest | Toxicity | `[[9, 1], [6, 0]]` |
| Decision Tree | Efficacy | `[[15, 0], [1, 0]]` |
| Decision Tree | Toxicity | `[[9, 1], [5, 1]]` |

The efficacy confusion matrices show that almost all test compounds fall into the dominant class structure, which inflates apparent success. The toxicity confusion matrices are more revealing: the random forest fails to recover any toxic positive in the observed split, while the decision tree detects one toxic sample. This explains the substantial gap between apparent accuracy and practical usefulness. In early drug discovery, false negatives in toxicity assessment can be more costly than moderate losses in specificity, so this result strongly suggests that toxicity-oriented evaluation metrics should receive more emphasis than overall average accuracy.

### 6.4 Reference Pipeline Results

The reference pipeline implemented in `ml.py` produces stronger aggregate results under repeated stratified validation, as summarized in **Table 7**.

**Table 7. Reference validation metrics from `ml.py`**

| Metric | Value |
|---|---:|
| Mean accuracy | 0.9738 |
| Accuracy standard deviation | 0.0321 |
| Mean weighted F1 | 0.9737 |
| F1 standard deviation | 0.0323 |
| Validation samples | 76 |

At first glance, the values in **Table 7** appear substantially better than the dashboard split results in **Table 5**. However, this should not be interpreted as proof that the interactive model underperforms in any absolute sense. Rather, the two pipelines evaluate different model formulations under different protocols. The reference pipeline uses separate base learners, meta-features, and repeated stratified cross-validation focused on the toxicity target, whereas the dashboard uses direct multi-output prediction on a single held-out split. Therefore, the comparison is informative but not apples-to-apples.

### 6.5 Interpretation of the Results

Three conclusions emerge from the experimental analysis.

First, descriptor-based modeling is sufficient to generate meaningful and usable predictions in a compact prototype environment. Even with only five descriptors, the system can discriminate broad efficacy classes and assign toxicity-aware rankings. This supports the practical value of lightweight cheminformatics pipelines in educational and exploratory settings.

Second, toxicity modeling is the main bottleneck. The weak minority-class recovery in **Table 6** suggests that any candidate shortlist produced by the current system should be interpreted conservatively. In other words, the platform is currently more reliable as a broad filtering and explanation tool than as a definitive toxicity screen.

Third, explainability is one of the strongest aspects of the system. Because the feature space is small and chemically meaningful, SHAP and LIME outputs are interpretable enough to support human review. This is a major advantage over opaque benchmark-focused models that may produce higher scores but offer less transparency.

### 6.6 Comparative Discussion with Prior Work

The proposed system should be viewed relative to the literature summarized in **Table 8**.

**Table 8. Comparison of the proposed project with representative literature**

| Study | Main focus | Model family | Explainability | Scale relative to this project |
|---|---|---|---|---|
| Wu et al. (2018) | Benchmarking molecular ML tasks | Multiple ML models | Limited benchmark interpretation | Much larger |
| Mayr et al. (2016) | Toxicity prediction on Tox21 | Deep learning ensembles | Limited direct interpretability | Much larger |
| Jiménez-Luna et al. (2020) | XAI for drug discovery | Review/conceptual | Central theme | Broader conceptual scope |
| Stokes et al. (2020) | Antibiotic discovery | Deep learning | Not the central emphasis | Much larger and experimentally validated |
| Proposed project | Joint efficacy-toxicity triage | Tree-based tabular ML | SHAP + LIME integrated in app | Smaller, prototype-oriented |

As shown in **Table 8**, the contribution of this project is not scale or state-of-the-art accuracy. Instead, it is the integration of compact descriptor-based prediction, toxicity-aware ranking, and usable explainability inside an interactive platform. This makes it especially appropriate as a capstone, prototype, or methodological demonstration project.

## 7. Conclusion

This paper presented an explainable machine learning framework for early-stage drug candidate assessment that combines efficacy-oriented molecular classification, toxicity prediction, and interactive explanation. The system integrates ChEMBL-style efficacy data with Tox21 toxicity endpoints, uses a small but interpretable descriptor set, and delivers prediction, ranking, and explanation through a Streamlit dashboard. The experimental analysis shows that the system is capable of producing useful candidate triage signals and human-readable explanations, especially for educational and exploratory research purposes.

At the same time, the current implementation has important limitations. The merged dataset is very small, the class distribution is highly imbalanced, and the dashboard and reference pipelines use different evaluation strategies. These constraints mean the project should be positioned as an interpretable research prototype rather than a production-grade discovery engine. Future work should focus on larger and more diverse data, better toxicity-sensitive metrics, calibrated ranking functions, and unified validation methodology.

## References

Reference list note: The references below were curated toward widely cited journal papers and a small number of foundational conference papers commonly treated as high-impact sources in this area. Quartile assignments can vary by indexing year and database, so institutional verification should be performed before final submission.

Arrieta, A. B., Diaz-Rodriguez, N., Del Ser, J., Bennetot, A., Tabik, S., Barbado, A., Garcia, S., Gil-Lopez, S., Molina, D., Benjamins, R., Chatila, R., & Herrera, F. (2020). Explainable artificial intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI. *Information Fusion, 58*, 82-115.

Bender, A., & Cortes-Ciriano, I. (2021). Artificial intelligence in drug discovery: What is realistic, what are illusions? Part 1: Ways to make an impact, and why we are not there yet. *Drug Discovery Today, 26*(2), 511-524.

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.

Chen, H., Engkvist, O., Wang, Y., Olivecrona, M., & Blaschke, T. (2018). The rise of deep learning in drug discovery. *Drug Discovery Today, 23*(6), 1241-1250.

Ekins, S. (2016). The next era: Deep learning in pharmaceutical research. *Pharmaceutical Research, 33*(11), 2594-2603.

Gawehn, E., Hiss, J. A., & Schneider, G. (2016). Deep learning in drug discovery. *Molecular Informatics, 35*(1), 3-14.

Gaulton, A., Bellis, L. J., Bento, A. P., Chambers, J., Davies, M., Hersey, A., Light, Y., McGlinchey, S., Michalovich, D., Al-Lazikani, B., & Overington, J. P. (2012). ChEMBL: A large-scale bioactivity database for drug discovery. *Nucleic Acids Research, 40*(D1), D1100-D1107.

Gaulton, A., Hersey, A., Nowotka, M., Bento, A. P., Chambers, J., Mendez, D., Mutowo, P., Atkinson, F., Bellis, L. J., Cibrian-Uhalte, E., Davies, M., Dedman, N., Karlsson, A., Magarinos, M. P., Overington, J. P., Papadatos, G., Smit, I., & Leach, A. R. (2017). The ChEMBL database in 2017. *Nucleic Acids Research, 45*(D1), D945-D954.

Gentile, F., Agrawal, V., Hsing, M., Ton, A.-T., Ban, F., Norinder, U., Gleave, M. E., & Cherkasov, A. (2020). Deep docking: A deep learning platform for augmentation of structure based drug discovery. *ACS Central Science, 6*(6), 939-949.

Jimenez-Luna, J., Grisoni, F., & Schneider, G. (2020). Drug discovery with explainable artificial intelligence. *Nature Machine Intelligence, 2*(10), 573-584.

Kundu, S. (2021). AI in medicine must be explainable. *Nature Medicine, 27*, 1328.

Lo, Y.-C., Rensi, S. E., Torng, W., & Altman, R. B. (2018). Machine learning in chemoinformatics and drug discovery. *Drug Discovery Today, 23*(8), 1538-1546.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765-4774).

Mayr, A., Klambauer, G., Unterthiner, T., & Hochreiter, S. (2016). DeepTox: Toxicity prediction using deep learning. *Frontiers in Environmental Science, 3*, Article 80.

Mayr, A., Klambauer, G., Unterthiner, T., Steijaert, M., Wegner, J. K., Ceulemans, H., Clevert, D.-A., & Hochreiter, S. (2018). Large-scale comparison of machine learning methods for drug target prediction on ChEMBL. *Chemical Science, 9*(24), 5441-5451.

Muratov, E. N., Bajorath, J., Sheridan, R. P., Tetko, I. V., Filimonov, D., Poroikov, V., Oprea, T. I., Baskin, I. I., Varnek, A., Roitberg, A., Isayev, O., Curtarolo, S., Fourches, D., & Tropsha, A. (2020). QSAR without borders. *Chemical Society Reviews, 49*(11), 3525-3564.

Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning, 1*, 81-106.

Richard, A. M., Huang, R., Waidyanatha, S., Shinn, P., Collins, B. J., Thillainadarajah, I., Grulke, C. M., Williams, A. J., Lougee, R. R., Judson, R. S., Houck, K. A., Filer, D. L., Smith, D., Simeonov, A., Jadhav, A., & Tice, R. R. (2021). The Tox21 10K compound library: Collaborative chemistry advancing toxicology. *Chemical Research in Toxicology, 34*(2), 189-216.

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). “Why should I trust you?” Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135-1144).

Riniker, S., & Landrum, G. A. (2013). Similarity maps: A visualization strategy for molecular fingerprints and machine-learning methods. *Journal of Cheminformatics, 5*, 43.

Shaker, B., Ahmad, S., Lee, J., Jung, C., & Na, D. (2021). In silico methods and tools for drug discovery. *Computers in Biology and Medicine, 137*, 104851.

Sliwoski, G., Kothiwale, S., Meiler, J., & Lowe, E. W., Jr. (2014). Computational methods in drug discovery. *Pharmacological Reviews, 66*(1), 334-395.

Stokes, J. M., Yang, K., Swanson, K., Jin, W., Cubillos-Ruiz, A., Donghia, N. M., MacNair, C. R., French, S., Carfrae, L. A., Bloom-Ackermann, Z., Tran, V. M., Chiappino-Pepe, A., Badran, A. H., Andrews, I. W., Chory, E. J., Church, G. M., Brown, E. D., Jaakkola, T. S., Barzilay, R., & Collins, J. J. (2020). A deep learning approach to antibiotic discovery. *Cell, 180*(4), 688-702.e13.

Vamathevan, J., Clark, D., Czodrowski, P., Dunham, I., Ferran, E., Lee, G., Li, B., Madabhushi, A., Shah, P., Spitzer, M., & Zhao, S. (2019). Applications of machine learning in drug discovery and development. *Nature Reviews Drug Discovery, 18*(6), 463-477.

Walters, W. P., & Murcko, M. A. (2020). Assessing the impact of generative AI on medicinal chemistry. *Nature Biotechnology, 38*(2), 143-145.

Wu, Z., Ramsundar, B., Feinberg, E. N., Gomes, J., Geniesse, C., Pappu, A. S., Leswing, K., & Pande, V. (2018). MoleculeNet: A benchmark for molecular machine learning. *Chemical Science, 9*(2), 513-530.

Yang, K., Swanson, K., Jin, W., Coley, C., Eiden, P., Gao, H., Guzman-Perez, A., Hopper, T., Kelley, B., Mathea, M., Palmer, A., Settels, V., Jaakkola, T., Jensen, K., & Barzilay, R. (2019). Analyzing learned molecular representations for property prediction. *Journal of Chemical Information and Modeling, 59*(8), 3370-3388.

Zhavoronkov, A., Ivanenkov, Y. A., Aliper, A., Veselov, M. S., Aladinskiy, V. A., Aladinskaia, A. V., Terentiev, V. A., Polykovskiy, D. A., Kuznetsov, M. D., Asadulaev, A., Volkov, Y., Zholus, A., Shayakhmetov, R. R., Zhebrak, A., Minaeva, L. I., Zagribelnyy, B. A., Lee, L. H., Soll, R., Madge, D., Xing, L., Guo, T., Aspuru-Guzik, A., & others. (2019). Deep learning enables rapid identification of potent DDR1 kinase inhibitors. *Nature Biotechnology, 37*(9), 1038-1040.
