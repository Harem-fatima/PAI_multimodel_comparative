"""One layout shared by the three dataset pages."""
import os
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import content
import ui
from ui import service

BACKEND_FIGURES = os.path.join(ui.BACKEND, "outputs", "figures")


def show(name):
    bundle = ui.get_bundle(name)
    st.markdown('<img alt="" style="width:150px;float:right" src="%s">' % ui.image(name),
                unsafe_allow_html=True)
    st.title(ui.TITLES[name])
    st.write(content.STORY[name]["role"])

    tabs = st.tabs(["Overview", "Explore data", "Models", "Compare all models",
                    "Try a prediction", "Insights"])
    with tabs[0]:
        show_overview(name, bundle)
    with tabs[1]:
        show_explore(name, bundle)
    with tabs[2]:
        show_models(name, bundle)
    with tabs[3]:
        show_compare(name, bundle)
    with tabs[4]:
        show_playground(name, bundle)
    with tabs[5]:
        show_insights(name, bundle)


# ---------------------------------------------------------------- Overview

def show_overview(name, bundle):
    info = bundle["info"]
    story = content.STORY[name]
    names = bundle["class_names"]

    ui.tiles([("Records used", format(info["rows_after"], ",")),
              ("Features", info["columns"]),
              ("Classes", len(names)),
              ("Training records", format(bundle["train_rows"], ",")),
              ("Test records", format(bundle["test_rows"], ","))])

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("About this data")
        st.write(story["source"])
        st.markdown("**What the classes mean**")
        for class_name in names:
            text = story["classes"].get(class_name, "")
            st.markdown("- **%s**: %s (%s records)" % (class_name, text, format(info["class_" + class_name], ",")))
        st.markdown("**What the features describe**")
        for line in story["groups"]:
            st.markdown("- " + line)
    with right:
        counts = [info["class_" + c] for c in names]
        figure = px.pie(names=names, values=counts, hole=0.55, title="Class distribution",
                        color_discrete_sequence=ui.COLORS)
        figure.update_traces(textinfo="label+percent")
        ui.show_chart(figure, 340, key=name + "_pie")

    figure = px.bar(x=names, y=counts, text=counts, title="Records in each class",
                    color=names, color_discrete_sequence=ui.COLORS, labels={"x": "", "y": "Records"})
    figure.update_layout(showlegend=False)
    ui.show_chart(figure, 300, key=name + "_classes")

    st.subheader("Things to watch for")
    for line in story["challenges"]:
        st.markdown("- " + line)
    if name == "intrusion":
        ui.note("This is a small cleaned sample of two days, not the full Kaggle files. Its benign share is "
                "not the real one, so the very high scores should not be expected on a live network.")

    st.subheader("How the data was prepared")
    numbers = {1: "%d missing and %d infinite values found" % (info["missing_values"], info["infinite_values"]),
               2: "%s duplicate rows removed" % format(info["duplicates"], ","),
               4: "%s train and %s test records" % (format(bundle["train_rows"], ","), format(bundle["test_rows"], ","))}
    for row in range(2):
        for column, number in zip(st.columns(3), range(row * 3, row * 3 + 3)):
            title, text = content.STEPS[number]
            extra = ""
            if (number + 1) in numbers:
                extra = "<br><b style='font-size:1rem'>%s</b>" % numbers[number + 1]
            column.markdown('<div class="tile"><span class="pixel">Step %d</span><br><b style="font-size:1.2rem">%s</b>'
                            '%s<br>%s</div>' % (number + 1, title, extra, text), unsafe_allow_html=True)


# ---------------------------------------------------------------- Explore

def show_explore(name, bundle):
    info = bundle["info"]
    names = bundle["class_names"]
    ui.tiles([("Rows before cleaning", format(info["rows_before"], ",")),
              ("Missing values", info["missing_values"]),
              ("Infinite values", info["infinite_values"]),
              ("Duplicate rows removed", format(info["duplicates"], ",")),
              ("Rows after cleaning", format(info["rows_after"], ","))])

    st.subheader("A look at the data")
    st.caption("Eight random rows after cleaning. Scroll sideways to see more columns.")
    st.dataframe(bundle["preview"], hide_index=True, width="stretch")

    data = bundle["explore"]
    target = bundle["target"]
    labels = data[target].map(dict(enumerate(names)))
    features = [c for c in data.columns if c != target]

    st.subheader("Features most linked to the target")
    attack = (data[target] > 0).astype(int)
    link = data[features].corrwith(attack).sort_values()
    figure = px.bar(x=link.values, y=link.index, orientation="h", title="Correlation with 'is an attack' (or phishing, or malware)",
                    labels={"x": "Correlation", "y": ""}, color_discrete_sequence=ui.COLORS)
    ui.show_chart(figure, 340, key=name + "_link")

    st.subheader("Feature explorer")
    left, right = st.columns([2, 1])
    feature = left.selectbox("Feature", features, key=name + "_feature")
    kind = right.radio("Chart", ["Box plot", "Histogram"], horizontal=True, key=name + "_kind")

    if data[feature].nunique() <= 2:
        share = data.groupby(labels)[feature].mean()
        figure = px.bar(x=share.index, y=share.values, title="Share of records where this is 1",
                        labels={"x": "", "y": "Share"}, color_discrete_sequence=ui.COLORS)
    elif kind == "Histogram":
        cut = data[feature].quantile(0.99)
        shown = data[data[feature] <= cut]
        figure = px.histogram(shown, x=feature, color=labels[shown.index], nbins=40, barmode="overlay",
                              opacity=0.65, color_discrete_sequence=ui.COLORS,
                              title="Distribution by class (top 1% of values hidden)",
                              labels={"color": "Class"})
    else:
        figure = go.Figure()
        for i, class_name in enumerate(names):
            values = data[feature][labels == class_name]
            q1, middle, q3 = values.quantile([0.25, 0.5, 0.75])
            low = values[values >= q1 - 1.5 * (q3 - q1)].min()
            high = values[values <= q3 + 1.5 * (q3 - q1)].max()
            figure.add_trace(go.Box(name=class_name, q1=[q1], median=[middle], q3=[q3], x=[class_name],
                                    lowerfence=[low], upperfence=[high], marker_color=ui.COLORS[i % 5]))
        figure.update_layout(title="Spread by class (outliers hidden)", showlegend=False)
    ui.show_chart(figure, key=name + "_dist")

    st.write("Average value of each strong feature in every class:")
    st.dataframe(data[features].groupby(labels.values).mean().round(3).T, width="stretch")

    figure = px.imshow(bundle["correlation"], text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                       color_continuous_scale=["#765747", "#F7F0E6", "#8E6FA8"],
                       title="Correlation of the strongest features")
    ui.show_chart(figure, 500, key=name + "_corr")

    if len(bundle["outliers"]) > 0:
        figure = px.bar(bundle["outliers"], x="outliers", y="feature", orientation="h",
                        title="Features with the most outliers (IQR rule)", color_discrete_sequence=ui.COLORS)
        figure.update_yaxes(autorange="reversed")
        ui.show_chart(figure, 360, key=name + "_out")
        st.caption("Outliers were counted but kept. In security data an unusual value can be the attack itself.")
    else:
        st.write("Every feature here is yes/no, so there are no outliers to count.")

    pictures = os.path.join(BACKEND_FIGURES, name)
    if os.path.isdir(pictures):
        with st.expander("Pictures made by the backend Visualizer class"):
            for file in sorted(os.listdir(pictures)):
                if file.endswith(".png") and file[0] in "123":
                    st.image(os.path.join(pictures, file), caption=file[2:-4].replace("_", " "))


# ---------------------------------------------------------------- Models

def choose_model(key):
    left, right = st.columns(2)
    family = left.selectbox("Model", list(ui.FAMILIES), key=key + "_family")
    version = right.selectbox("Version", ui.FAMILIES[family], key=key + "_version_" + family)
    return family, version


def per_class_table(matrix, names):
    rows = []
    for i, class_name in enumerate(names):
        correct = matrix[i][i]
        predicted = matrix[:, i].sum()
        actual = matrix[i, :].sum()
        precision = correct / predicted if predicted > 0 else 0
        recall = correct / actual if actual > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
        rows.append([class_name, int(actual), precision, recall, f1])
    return pd.DataFrame(rows, columns=["Class", "Test records", "Precision", "Recall", "F1"])


def show_models(name, bundle):
    names = bundle["class_names"]
    family, version = choose_model(name + "_eval")
    row = bundle["results"].set_index("Model").loc[version]
    matrix = bundle["matrices"][version]

    st.caption(content.MODELS[family])
    ui.tiles([("Accuracy", "{:.2%}".format(row["Test Accuracy"])),
              ("Precision", "{:.2%}".format(row["Precision"])),
              ("Recall", "{:.2%}".format(row["Recall"])),
              ("F1-score", "{:.2%}".format(row["F1"])),
              ("AUC", "{:.3f}".format(bundle["auc"][version]))])
    if len(names) > 2:
        st.caption("Precision, recall and F1 are macro averages over all classes. AUC is one-vs-rest.")
    else:
        st.caption("Precision, recall and F1 are for the attack class.")
        ui.tiles([("Missed attacks (false negatives)", int(row["False Negatives"])),
                  ("False alarms (false positives)", int(row["False Positives"])),
                  ("Training time", "{:.2f} s".format(row["Seconds"]))])
    if row.get("Hit iteration limit") is True or row.get("Hit iteration limit") == 1:
        ui.note("This version stopped at its iteration limit before it finished learning.")

    left, right = st.columns(2)
    with left:
        percent = st.toggle("Show percentages", key=name + "_percent")
        if percent:
            shown = np.round(matrix / matrix.sum(axis=1, keepdims=True) * 100, 1)
        else:
            shown = matrix
        figure = px.imshow(shown, x=names, y=names, text_auto=True,
                           color_continuous_scale=["#F7F0E6", "#B9A5C9", "#4B352F"],
                           labels=dict(x="Predicted", y="Actual"), title="Confusion matrix")
        figure.update_coloraxes(showscale=False)
        ui.show_chart(figure, key=name + "_matrix")
    with right:
        figure = go.Figure()
        for i, part in enumerate(["Train", "Test"]):
            values = [row[part + " Accuracy"], row["Train F1"] if part == "Train" else row["F1"]]
            figure.add_bar(name=part, x=["Accuracy", "F1"], y=values, marker_color=ui.COLORS[i],
                           text=["{:.1%}".format(v) for v in values])
        figure.update_layout(title="Training vs testing", barmode="group", yaxis_range=[0, 1.12])
        ui.show_chart(figure, key=name + "_traintest")
        gap = row["Train Accuracy"] - row["Test Accuracy"]
        if gap > 0.04:
            st.caption("The gap of %.1f points between training and testing suggests overfitting." % (gap * 100))
        elif row["Test Accuracy"] < 0.9:
            st.caption("Both scores are modest, which suggests underfitting or hard data.")
        else:
            st.caption("Training and testing scores are close, so this model generalises well.")

    st.write("Scores for each class")
    table = per_class_table(matrix, names)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["Precision", "Recall", "F1"]})

    if len(names) == 2 and version in bundle["roc"]:
        grid, tpr = bundle["roc"][version]
        figure = go.Figure()
        figure.add_scatter(x=grid, y=tpr, name=version, line=dict(color="#765747", width=3), fill="tozeroy",
                           fillcolor="rgba(185,165,201,0.35)")
        figure.add_scatter(x=[0, 1], y=[0, 1], name="Guessing", line=dict(color="#A88CA8", dash="dash"))
        figure.update_layout(title="ROC curve (AUC %.3f)" % bundle["auc"][version],
                             xaxis_title="False positive rate", yaxis_title="True positive rate")
        ui.show_chart(figure, 380, key=name + "_roc")

    if family == "Decision Tree":
        figure = px.line(bundle["depth"], x="depth", y=["train", "test"], markers=True,
                         title="Accuracy at each tree depth", color_discrete_sequence=ui.COLORS)
        ui.show_chart(figure, key=name + "_depth")
        st.caption("Training accuracy keeps climbing with depth. When test accuracy stops following, the tree "
                   "is only memorising. This curve uses test data, so it is a diagnosis, not a way to pick the model.")
    if family == "Random Forest":
        figure = px.bar(bundle["importance"], x="importance", y="feature", orientation="h",
                        title="Most important features", color_discrete_sequence=ui.COLORS)
        figure.update_yaxes(autorange="reversed")
        ui.show_chart(figure, key=name + "_importance")
    if family == "Logistic Regression":
        show_weights(name, bundle, "models")


def show_weights(name, bundle, where):
    model = bundle["models"]["LR (scaled)"][0]
    weights = np.abs(model.coef_).mean(axis=0)
    table = pd.DataFrame({"feature": bundle["feature_names"], "weight": weights})
    table = table.sort_values("weight", ascending=False).head(10)
    figure = px.bar(table, x="weight", y="feature", orientation="h", color_discrete_sequence=ui.COLORS,
                    title="Largest weights of scaled Logistic Regression (size only)")
    figure.update_yaxes(autorange="reversed")
    ui.show_chart(figure, key=name + "_weights_" + where)


# ---------------------------------------------------------------- Compare

def show_compare(name, bundle):
    names = bundle["class_names"]
    results = bundle["results"]

    st.subheader("All 10 versions side by side")
    metric = st.radio("Metric", ["Test Accuracy", "Precision", "Recall", "F1"], horizontal=True,
                      key=name + "_metric")
    ordered = results.sort_values(metric)
    figure = px.bar(ordered, x=metric, y="Model", orientation="h", text=ordered[metric].round(4),
                    color_discrete_sequence=["#765747"], title=metric + " (the axis starts above zero)")
    figure.update_xaxes(range=[max(0, ordered[metric].min() - 0.05), 1.01])
    ui.show_chart(figure, 440, key=name + "_all")

    st.subheader("Overfitting check")
    gap = results[["Model", "Train Accuracy", "Test Accuracy"]].copy()
    figure = go.Figure()
    figure.add_bar(name="Train", x=gap["Model"], y=gap["Train Accuracy"], marker_color="#765747")
    figure.add_bar(name="Test", x=gap["Model"], y=gap["Test Accuracy"], marker_color="#B9A5C9")
    figure.update_layout(barmode="group", title="Train vs test accuracy (the axis starts above zero)")
    figure.update_yaxes(range=[max(0, gap["Test Accuracy"].min() - 0.05), 1.01])
    ui.show_chart(figure, 400, key=name + "_gap")
    st.caption("A tall brown bar next to a much shorter lavender one means the model memorised the training data.")

    left, right = st.columns(2)
    with left:
        st.subheader("Does scaling matter?")
        pairs = [("Logistic Regression", "LR (unscaled)", "LR (scaled)"),
                 ("KNN k=3", "KNN k=3 (unscaled)", "KNN k=3 Euclidean")]
        rows = []
        indexed = results.set_index("Model")
        for label, before, after in pairs:
            rows.append([label, "Unscaled", indexed.loc[before, "F1"]])
            rows.append([label, "Scaled", indexed.loc[after, "F1"]])
        figure = px.bar(pd.DataFrame(rows, columns=["Model", "Data", "F1"]), x="Model", y="F1", color="Data",
                        barmode="group", color_discrete_sequence=["#E8C9C5", "#765747"], title="F1 before and after scaling")
        figure.update_yaxes(range=[max(0, min(r[2] for r in rows) - 0.05), 1.01])
        ui.show_chart(figure, 340, key=name + "_scale")
    with right:
        st.subheader("KNN settings")
        knn = results[results["Model"].isin(["KNN k=3 Euclidean", "KNN k=11 Euclidean",
                                             "KNN k=3 Manhattan", "KNN k=11 Manhattan"])]
        figure = px.bar(knn, x="Model", y=["Recall", "F1"], barmode="group", color_discrete_sequence=ui.COLORS,
                        title="k and distance type")
        figure.update_yaxes(range=[max(0, knn["Recall"].min() - 0.05), 1.01])
        figure.update_layout(legend_title="")
        ui.show_chart(figure, 340, key=name + "_knn")

    st.subheader("What each model relies on")
    left, right = st.columns(2)
    with left:
        show_weights(name, bundle, "compare")
    with right:
        figure = px.bar(bundle["importance"], x="importance", y="feature", orientation="h",
                        title="Random Forest feature importance", color_discrete_sequence=ui.COLORS)
        figure.update_yaxes(autorange="reversed")
        ui.show_chart(figure, 400, key=name + "_rf")

    st.subheader("ROC and AUC")
    defaults = [ui.FAMILIES[f][0] for f in ui.FAMILIES]
    if len(names) == 2:
        figure = go.Figure()
        for i, version in enumerate(defaults):
            grid, tpr = bundle["roc"][version]
            figure.add_scatter(x=grid, y=tpr, name="%s (%.3f)" % (version, bundle["auc"][version]),
                               line=dict(color=ui.COLORS[i], width=3))
        figure.add_scatter(x=[0, 1], y=[0, 1], name="Guessing", line=dict(color="#CCCCCC", dash="dash"))
        figure.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate",
                             title="ROC curves (AUC in brackets)")
        ui.show_chart(figure, 400, key=name + "_rocall")
    else:
        table = pd.DataFrame({"Model": list(bundle["auc"]), "AUC (one-vs-rest)": list(bundle["auc"].values())})
        st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("Every confusion matrix")
    versions = list(results["Model"])
    figure = make_subplots(rows=2, cols=5, subplot_titles=versions, horizontal_spacing=0.04, vertical_spacing=0.16)
    for i, version in enumerate(versions):
        figure.add_trace(go.Heatmap(z=bundle["matrices"][version], x=names, y=names, showscale=False,
                                    colorscale=["#F7F0E6", "#B9A5C9", "#4B352F"], text=bundle["matrices"][version],
                                    texttemplate="%{text}", textfont=dict(size=11)), row=i // 5 + 1, col=i % 5 + 1)
    figure.update_yaxes(autorange="reversed", tickfont=dict(size=8))
    figure.update_xaxes(tickfont=dict(size=8))
    figure.update_annotations(font_size=11)
    ui.show_chart(figure, 560, key=name + "_allmatrix")
    st.caption("Rows are the true class and columns are the prediction.")

    st.subheader("Training time")
    figure = px.bar(results.sort_values("Seconds"), x="Seconds", y="Model", orientation="h",
                    color_discrete_sequence=["#A88CA8"], title="Seconds to train and predict")
    ui.show_chart(figure, 380, key=name + "_time")

    with st.expander("Full results table"):
        st.dataframe(results, hide_index=True, width="stretch")


# ---------------------------------------------------------------- Prediction

def sound(kind):
    """A hidden marker that the sound script listens for."""
    st.markdown('<span data-sound="%s" data-id="%s" hidden></span>' % (kind, time.time_ns()),
                unsafe_allow_html=True)


def explain(family, class_name):
    text = {
        "Logistic Regression": "It added up a weight for every feature and turned the total into a probability.",
        "K-Nearest Neighbors (KNN)": "It found the most similar training records and let them vote.",
        "Decision Tree": "It asked a series of yes/no questions about the features until it reached a leaf.",
        "Random Forest": "One hundred different trees each gave an opinion, and the forest combined them.",
    }
    return text[family] + " The answer it reached is " + class_name + "."


def show_playground(name, bundle):
    names = bundle["class_names"]
    samples = bundle["samples"]
    features = bundle["manager"].raw_features
    st.write("Choose a model, pick a ready-made record from the test data, and press Predict. "
             "You never have to type all %d feature values." % len(features))
    family, version = choose_model(name + "_play")
    source = st.radio("Record to test", ["Ready-made sample", "Upload a CSV file"],
                      horizontal=True, key=name + "_source")

    rows = None
    actual = None
    if source == "Ready-made sample":
        labels = []
        for i in range(len(samples)):
            labels.append("Sample %d (really %s)" % (i + 1, names[int(samples["actual_class"][i])]))
        chosen = st.selectbox("Sample from the test data", labels, key=name + "_sample")
        number = labels.index(chosen)
        rows = samples.iloc[[number]][features].copy()
        actual = names[int(samples["actual_class"][number])]

        with st.expander("Change a few values (optional)"):
            important = [f for f in bundle["importance"]["feature"] if f in features][:4]
            for column, feature in zip(st.columns(len(important)), important):
                value = column.number_input(feature, value=float(rows[feature].fillna(0).iloc[0]),
                                            key="%s_%d_%s" % (name, number, feature))
                if value != float(rows[feature].fillna(0).iloc[0]):
                    rows[feature] = value
                    actual = None  # an edited record has no known answer
    else:
        st.download_button("Download an example CSV", samples[features].to_csv(index=False),
                           file_name=name + "_example.csv", mime="text/csv")
        upload = st.file_uploader("CSV with the same columns as the example", type="csv",
                                  key=name + "_upload")
        if upload is not None:
            try:
                rows = pd.read_csv(upload, nrows=1000)
            except Exception:
                st.error("This file could not be read as CSV. Save it as CSV and upload it again.")
                sound("error")

    if st.button("Predict", type="primary", key=name + "_predict", disabled=rows is None):
        waiting = st.empty()
        waiting.markdown('<div class="brewing"><i></i>Brewing your prediction...</div>',
                         unsafe_allow_html=True)
        try:
            numbers, probabilities = service.predict(bundle, version, rows)
            time.sleep(0.5)
        except ValueError as error:
            waiting.empty()
            st.error(str(error))
            sound("error")
            return
        waiting.empty()
        sound("success")
        show_result(name, bundle, family, rows, actual, numbers, probabilities)


def show_result(name, bundle, family, rows, actual, numbers, probabilities):
    names = bundle["class_names"]

    if len(rows) > 1:
        table = pd.DataFrame({"Row": range(1, len(rows) + 1),
                              "Prediction": [names[n] for n in numbers]})
        if probabilities is not None:
            table["Probability"] = probabilities.max(axis=1).round(3)
        st.dataframe(table, hide_index=True, width="stretch")
        summary = table["Prediction"].value_counts()
        figure = px.bar(x=summary.index, y=summary.values, title="Predicted classes in your file",
                        labels={"x": "", "y": "Rows"}, color_discrete_sequence=ui.COLORS)
        ui.show_chart(figure, 300, key=name + "_batch")
        st.download_button("Download predictions", table.to_csv(index=False),
                           file_name="predictions.csv", mime="text/csv")
        return

    predicted = names[numbers[0]]
    check = ""
    if actual is not None:
        check = "This matches the true label." if actual == predicted else \
                "The true label is " + actual + ", so the model got this one wrong."
    st.markdown('<div class="result">Prediction<strong>%s</strong>%s %s</div>'
                % (predicted, explain(family, predicted), check), unsafe_allow_html=True)

    if probabilities is not None:
        figure = px.bar(x=probabilities[0], y=names, orientation="h", range_x=[0, 1.12],
                        text=["{:.1%}".format(p) for p in probabilities[0]],
                        labels={"x": "Probability", "y": ""}, title="Class probabilities",
                        color_discrete_sequence=ui.COLORS)
        ui.show_chart(figure, 260, key=name + "_probability")
        st.caption("For KNN the probability is the share of the nearest neighbours that voted for the class.")

    important = [f for f in bundle["importance"]["feature"] if f in bundle["manager"].raw_features][:5]
    table = pd.DataFrame({"Feature": important,
                          "This record": [pd.to_numeric(rows[f], errors="coerce").iloc[0] for f in important]})
    for number, class_name in enumerate(names):
        table["Typical " + class_name] = [bundle["typical"].loc[number, f] for f in important]
    st.write("How this record compares on features the Random Forest found important "
             "(typical means the training median):")
    st.dataframe(table, hide_index=True, width="stretch")

    st.write("What the four models say about the same record:")
    votes = []
    for model_family in ui.FAMILIES:
        version = ui.FAMILIES[model_family][0]
        number_list, chance = service.predict(bundle, version, rows)
        votes.append([model_family, version, names[number_list[0]], round(float(chance[0].max()), 3)])
    table = pd.DataFrame(votes, columns=["Model", "Version used", "Prediction", "Confidence"])
    st.dataframe(table, hide_index=True, width="stretch")
    if table["Prediction"].nunique() == 1:
        st.caption("All four models agree.")
    else:
        st.caption("The models disagree on this record, which is a sign it is a hard case.")


# ---------------------------------------------------------------- Insights

def show_insights(name, bundle):
    names = bundle["class_names"]
    results = bundle["results"].set_index("Model")
    best = results["F1"].idxmax()
    best_recall = results["Recall"].idxmax()

    st.subheader("What the results say")
    lines = []
    lines.append("**Best overall:** %s has the highest F1 (%.4f) and %.2f%% accuracy."
                 % (best, results.loc[best, "F1"], results.loc[best, "Test Accuracy"] * 100))
    if best_recall == best:
        lines.append("**Recall:** the same model also has the highest recall (%.4f), so the choice does not "
                     "change if catching attacks matters most." % results.loc[best, "Recall"])
    else:
        lines.append("**Recall:** if catching attacks matters most, %s is better (recall %.4f against %.4f)."
                     % (best_recall, results.loc[best_recall, "Recall"], results.loc[best, "Recall"]))

    tree = results.loc["Tree (full depth)"]
    lines.append("**Overfitting:** the unlimited tree scores %.1f%% on training data and %.1f%% on test data. "
                 "The Random Forest scores %.1f%% on test data."
                 % (tree["Train Accuracy"] * 100, tree["Test Accuracy"] * 100,
                    results.loc["Random Forest", "Test Accuracy"] * 100))
    shallow = results.loc["Tree (depth 5)"]
    lines.append("**Limiting depth:** a tree stopped at depth 5 scores %.1f%% on training and %.1f%% on test data."
                 % (shallow["Train Accuracy"] * 100, shallow["Test Accuracy"] * 100))
    lines.append("**Scaling:** Logistic Regression goes from %.1f%% to %.1f%% accuracy when the data is scaled, "
                 "and KNN (k=3) from %.1f%% to %.1f%%."
                 % (results.loc["LR (unscaled)", "Test Accuracy"] * 100, results.loc["LR (scaled)", "Test Accuracy"] * 100,
                    results.loc["KNN k=3 (unscaled)", "Test Accuracy"] * 100,
                    results.loc["KNN k=3 Euclidean", "Test Accuracy"] * 100))
    lines.append("**KNN settings:** with k=3, Manhattan F1 is %.4f and Euclidean F1 is %.4f. With k=11 they are "
                 "%.4f and %.4f." % (results.loc["KNN k=3 Manhattan", "F1"], results.loc["KNN k=3 Euclidean", "F1"],
                                     results.loc["KNN k=11 Manhattan", "F1"], results.loc["KNN k=11 Euclidean", "F1"]))
    if len(names) == 2:
        lines.append("**Mistakes of the best model:** it missed %d attacks and raised %d false alarms on %s test records."
                     % (results.loc[best, "False Negatives"], results.loc[best, "False Positives"],
                        format(bundle["test_rows"], ",")))
    else:
        table = per_class_table(bundle["matrices"][best], names)
        weakest = table.loc[table["Recall"].idxmin()]
        lines.append("**Weakest class for the best model:** %s, with recall %.3f on %d test records."
                     % (weakest["Class"], weakest["Recall"], weakest["Test records"]))
        weak_lr = per_class_table(bundle["matrices"]["LR (unscaled)"], names)
        lowest = weak_lr.loc[weak_lr["Recall"].idxmin()]
        lines.append("**Accuracy can hide a small class:** unscaled Logistic Regression has %.1f%% accuracy but "
                     "macro F1 of only %.3f. For %s its recall is %.3f."
                     % (results.loc["LR (unscaled)", "Test Accuracy"] * 100, results.loc["LR (unscaled)", "F1"],
                        lowest["Class"], lowest["Recall"]))
    for line in lines:
        st.markdown("- " + line)

    st.subheader("Reading these numbers carefully")
    notes = ["The test set is used both to compare models and to pick the best one, so the best score is slightly optimistic.",
             "One train/test split was used, so very small differences between models can change with another split.",
             "Nothing here was tuned with cross validation or a hyperparameter search."]
    if name == "intrusion":
        notes.append("The sample is small and clean, with very different attack types. Scores this high would not "
                     "be expected on real traffic, and the best models differ by only a few records.")
    if name == "phishing":
        notes.append("google_index and page_rank rely on outside services, so a real filter may not have them.")
    if name == "android":
        notes.append("Removing duplicate rows halves the data, so the scores are not directly comparable with "
                     "studies that keep the copies.")
    for line in notes:
        st.markdown("- " + line)

    st.subheader("The four models in short")
    for family in content.MODELS:
        st.markdown("**%s.** %s" % (family, content.MODELS[family]))
