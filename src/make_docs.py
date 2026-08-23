from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

HEADER = {
    "name": "Puranjyoti Bera",
    "roll": "2548035",
    "guide": "Dr. Asha Unnikrishnan",
    "code": "MDS507C-4",
    "course": "Natural Language Processing",
}


def add_header_block(doc, title):
    h = doc.add_heading(title, level=0)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for label, value in [
        ("Submitted By", f"{HEADER['name']} – {HEADER['roll']}"),
        ("Faculty Guide", HEADER["guide"]),
        ("Paper Code", HEADER["code"]),
        ("Course Name", HEADER["course"]),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f"{label}: ")
        run.bold = True
        p.add_run(value)

    doc.add_paragraph()


def add_body(doc, text):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def build_abstract():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    add_header_block(doc, "Hate Speech versus Offensive Language: An NLP Classification Study")

    doc.add_heading("Abstract", level=1)

    add_body(doc,
        "Automated hate speech detection systems are widely deployed by social media platforms "
        "to flag harmful content, but a persistent weakness in these systems is the conflation of "
        "hate speech with merely offensive or profane language. Treating the two as equivalent "
        "leads to two opposite failure modes: over-censorship of language that is crude but not "
        "targeted or discriminatory, and under-detection of genuinely hateful content that is "
        "phrased in a less overtly aggressive way. This project investigates whether a text "
        "classification model can reliably distinguish hate speech, offensive language, and neutral "
        "text, and examines where such a model succeeds and where it fails."
    )

    add_body(doc,
        "The study uses the publicly available Davidson et al. (2017) dataset of 24,783 tweets, "
        "each manually annotated by multiple human coders into one of three categories: hate speech, "
        "offensive language, or neither. Two modelling approaches are compared. The first is a "
        "classical machine learning pipeline using TF-IDF feature vectors with Logistic Regression "
        "and Linear SVM classifiers. The second is a fine-tuned DistilBERT transformer model. Both "
        "approaches are evaluated on a held-out test split using per-class precision, recall, and "
        "F1-score, with particular attention to the hate speech class, which is the minority class "
        "and the one most affected by the offensive-versus-hate ambiguity."
    )

    add_body(doc,
        "Preliminary results show that while overall classification accuracy is high (87-92% across "
        "models), performance on the hate speech class specifically remains substantially weaker "
        "(F1-score of 0.42-0.46) compared to the offensive language and neutral classes (F1-scores "
        "above 0.85). This gap persists even with the transformer-based model, suggesting the "
        "difficulty is rooted in genuine linguistic and annotation ambiguity between hate speech and "
        "offensive language rather than model capacity alone. A working text classification interface "
        "was also built to demonstrate the model on new, user-provided text in real time."
    )

    add_body(doc,
        "The project contributes an empirical, dataset-grounded analysis of the hate speech versus "
        "offensive language distinction, quantifies the extent of the problem using real annotated "
        "social media data, and discusses the practical implications for content moderation systems "
        "that must balance under- and over-censorship."
    )

    doc.save("results/Abstract_Submission_Puranjyoti_Bera_2548035.docx")


LIT_REVIEW = [
    (
        "Davidson, Warmsley, Macy & Weber (2017)",
        "“Automated Hate Speech Detection and the Problem of Offensive Language,” ICWSM 2017.",
        "Introduced the annotated Twitter dataset used in this project (hate speech / offensive / "
        "neither) and showed that models trained without distinguishing the two tend to over-predict "
        "hate speech on merely offensive text, motivating the need for three-way classification "
        "rather than binary toxic/non-toxic detection."
    ),
    (
        "Waseem & Hovy (2016)",
        "“Hateful Symbols or Hateful People? Predictive Features for Hate Speech Detection on "
        "Twitter,” NAACL Student Research Workshop.",
        "One of the earliest works to build an annotated hate speech Twitter corpus and study which "
        "surface features (character n-grams, user-level features) are predictive, establishing much "
        "of the annotation methodology later datasets, including Davidson et al., built upon."
    ),
    (
        "Schmidt & Wiegand (2017)",
        "“A Survey on Hate Speech Detection using Natural Language Processing,” NLP4CMC "
        "Workshop.",
        "Surveys feature types (surface, sentiment, lexical, linguistic) and classifier choices used "
        "across the hate speech detection literature up to that point, and explicitly identifies the "
        "hate-versus-offensive boundary as one of the field's open problems."
    ),
    (
        "Fortuna & Nunes (2018)",
        "“A Survey on Automatic Detection of Hate Speech in Text,” ACM Computing Surveys.",
        "Reviews definitions of hate speech across studies and shows that inconsistent definitions "
        "across datasets are a major source of the confusion between hate speech and generic "
        "offensive or abusive language, reinforcing this project's choice to work within a single, "
        "consistently annotated dataset."
    ),
    (
        "Mathew, Saha, Yimam, Biemann, Goyal & Mukherjee (2021)",
        "“HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection,” AAAI 2021.",
        "Introduced rationale-annotated hate speech data and demonstrated that models optimizing "
        "only for classification accuracy often rely on superficial lexical cues (e.g. specific "
        "slurs) rather than context or target, which is consistent with the confusion pattern "
        "observed between hate speech and offensive language in this project's results."
    ),
]


def build_final_report():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    add_header_block(doc, "Hate Speech versus Offensive Language: An NLP Classification Study")

    doc.add_heading("1. Introduction and Problem Statement", level=1)
    add_body(doc,
        "Content moderation systems increasingly rely on automated text classifiers to detect hate "
        "speech at scale. A recurring problem in this space is that hate speech and offensive "
        "language are not the same thing, yet are frequently treated as interchangeable by both "
        "datasets and models. Hate speech is language that attacks or demeans a person or group on "
        "the basis of a protected attribute such as race, religion, gender, or sexual orientation. "
        "Offensive language, by contrast, may be profane, crude, or insulting without being targeted "
        "at a protected group. Conflating the two causes two distinct real-world harms: legitimate "
        "but crude speech gets removed (over-censorship), while genuinely hateful content phrased "
        "without explicit slurs slips through undetected."
    )
    add_body(doc,
        "This project builds a three-class text classifier (hate speech / offensive language / "
        "neither) using a real, human-annotated social media dataset, and empirically measures how "
        "well both classical machine learning and transformer-based models can separate these "
        "categories, with a specific focus on where and why the models fail."
    )

    doc.add_heading("2. Literature Survey", level=1)
    for author, cite, note in LIT_REVIEW:
        p = doc.add_paragraph()
        run = p.add_run(f"{author}. {cite}")
        run.bold = True
        add_body(doc, note)

    doc.add_heading("3. Research Gap", level=1)
    add_body(doc,
        "Most publicly available hate speech classifiers report only aggregate accuracy or a single "
        "binary hate/not-hate metric, which obscures how the model performs specifically on the hate "
        "speech class versus the offensive language class. This project addresses that gap by "
        "reporting per-class precision, recall, and F1-score, and by directly comparing a classical "
        "ML pipeline against a fine-tuned transformer on the same three-way distinction, to determine "
        "whether the hate-versus-offensive confusion is a model capacity limitation or a more "
        "fundamental data/annotation limitation."
    )

    doc.add_heading("4. Dataset", level=1)
    add_body(doc,
        "The Davidson et al. (2017) hate speech and offensive language dataset was used "
        "(github.com/t-davidson/hate-speech-and-offensive-language). It contains 24,783 tweets, each "
        "labeled by crowd-sourced annotators (at least three annotators per tweet, majority vote used "
        "as the final label) into one of three classes: hate speech (1,430 tweets), offensive "
        "language (19,190 tweets), and neither (4,163 tweets). This is a genuine, publicly released, "
        "human-annotated dataset; no synthetic or AI-generated text was used at any stage of training "
        "or evaluation."
    )
    add_body(doc,
        "The class distribution is heavily imbalanced, with offensive language comprising "
        "approximately 77% of the data and hate speech only about 5.8%. This imbalance itself is "
        "realistic and reflects actual social media content distributions, and it was treated as "
        "part of the problem rather than corrected away, since content moderation systems must "
        "handle this same imbalance in deployment."
    )

    doc.add_heading("5. Methodology", level=1)

    doc.add_heading("5.1 Preprocessing", level=2)
    add_body(doc,
        "Each tweet was cleaned by removing URLs, @-mentions, and leading retweet (“RT”) "
        "markers, and collapsing repeated whitespace. Minimal cleaning was intentionally used so as "
        "not to strip information (such as capitalization or punctuation patterns) that may correlate "
        "with hostility."
    )

    doc.add_heading("5.2 Classical Machine Learning Baseline", level=2)
    add_body(doc,
        "Cleaned text was vectorized using TF-IDF with unigrams and bigrams (max 20,000 features, "
        "English stop words removed). Two classifiers were trained on an 80/20 stratified train-test "
        "split: Logistic Regression and Linear SVM, both with class-balanced weighting to compensate "
        "for the class imbalance described above."
    )

    doc.add_heading("5.3 Transformer Model", level=2)
    add_body(doc,
        "A DistilBERT (distilbert-base-uncased) model was fine-tuned end-to-end on the same "
        "train/test split for 3 epochs (batch size 32, learning rate 2e-5, max sequence length 64 "
        "tokens), using the Hugging Face Transformers library. Training was run on a local GPU "
        "(NVIDIA RTX 4050)."
    )

    doc.add_heading("5.4 Demonstration Interface", level=2)
    add_body(doc,
        "A lightweight web interface (built with Streamlit) was developed so that arbitrary "
        "user-provided text can be classified interactively using the fine-tuned DistilBERT model, "
        "returning the predicted class along with per-class confidence scores. This served as a "
        "practical demonstration of the trained model beyond static evaluation metrics."
    )

    doc.add_heading("6. Results", level=1)

    add_body(doc, "Overall test-set performance (20% held-out split, 4,957 tweets):")

    table = doc.add_table(rows=1, cols=5)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, h in enumerate(["Model", "Accuracy", "Hate Speech F1", "Offensive Lang. F1", "Neither F1"]):
        hdr[i].text = h

    rows = [
        ("Logistic Regression", "0.87", "0.45", "0.92", "0.86"),
        ("Linear SVM", "0.90", "0.42", "0.94", "0.86"),
        ("DistilBERT (fine-tuned)", "0.92", "0.46", "0.95", "0.90"),
    ]
    for r in rows:
        cells = table.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = v

    doc.add_paragraph()

    add_body(doc, "Confusion matrices for each model on the test set:")
    for cap, path in [
        ("Logistic Regression", "results/confusion_matrix_logistic_regression.png"),
        ("Linear SVM", "results/confusion_matrix_linear_svc.png"),
        ("DistilBERT", "results/confusion_matrix_distilbert.png"),
    ]:
        doc.add_picture(path, width=Inches(3.2))
        cap_p = doc.add_paragraph(cap)
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.runs[0].italic = True

    add_body(doc,
        "Across all three models, offensive language and neither are classified reliably "
        "(F1-scores between 0.86 and 0.95), while hate speech is classified substantially worse "
        "(F1-scores between 0.42 and 0.46) despite it being the class of greatest practical "
        "importance for content moderation. Confusion matrices (see project results folder) show "
        "that the majority of hate speech misclassifications are predicted as offensive language, "
        "not as neither — that is, the model correctly senses hostility in the text but fails to "
        "recognize that the hostility is targeted at a protected group rather than being generic "
        "profanity."
    )
    add_body(doc,
        "Manual inspection of individual predictions (via the demonstration interface) confirms this "
        "pattern. For example, the text “thanks little bitch” is confidently classified as "
        "offensive language (99.6% confidence), and “Can I double stuff your Oreo?” is "
        "confidently classified as neither (99.3% confidence). By contrast, texts referencing race or "
        "religion in a hostile framing, such as “What be the peckin order? 1 white Christian 2 "
        "colored 3 Porto Ricans 4 Arab 5 Jews…”, are classified as hate speech but with "
        "markedly lower confidence (around 65-69%), reflecting genuine model uncertainty rather than "
        "a clear-cut decision."
    )

    add_body(doc, "Screenshots of the demonstration interface on live input:")
    for cap, path in [
        ("Hate speech example — predicted correctly at 69% confidence",
         "results/screenshots/app_hate_speech_example.jpg"),
        ("Neutral example — predicted correctly at 99% confidence",
         "results/screenshots/app_neither_example.jpg"),
    ]:
        doc.add_picture(path, width=Inches(5.5))
        cap_p = doc.add_paragraph(cap)
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.runs[0].italic = True

    add_body(doc,
        "A further pair of inputs illustrates the model's sensitivity to the offensive-versus-"
        "neutral boundary specifically: the near-identical inputs “bro, what are you doing...man?” "
        "and “bro, what the f**k are you doing...man?” are classified as neither (94% confidence) "
        "and offensive language (99% confidence) respectively. The prediction flips based on a "
        "single profane word despite the sentence otherwise being identical, showing that the model "
        "has learned a genuine lexical trigger for offensiveness rather than reacting to sentence "
        "structure or topic alone."
    )
    for cap, path in [
        ("Minimal pair, neutral phrasing — predicted “neither” at 94% confidence",
         "results/screenshots/app_neither_minimal_pair.png"),
        ("Minimal pair, profanity added — predicted “offensive language” at 99% confidence",
         "results/screenshots/app_offensive_minimal_pair.png"),
    ]:
        doc.add_picture(path, width=Inches(5.5))
        cap_p = doc.add_paragraph(cap)
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.runs[0].italic = True

    doc.add_heading("7. Critical Analysis: Strengths and Limitations", level=1)

    doc.add_heading("Strengths", level=2)
    add_body(doc,
        "The project uses a genuine, human-annotated, publicly documented dataset rather than "
        "synthetic data, giving the results real-world validity. It compares a classical baseline "
        "against a transformer model on an identical split, isolating whether performance "
        "differences are due to modelling approach. It also reports per-class metrics rather than "
        "only aggregate accuracy, which is essential given the severe class imbalance and the "
        "practical importance of the minority (hate speech) class."
    )

    doc.add_heading("Limitations", level=2)
    add_body(doc,
        "The dataset is drawn entirely from Twitter and from a period several years in the past, so "
        "results may not generalize to other platforms, languages, or more recent slang and coded "
        "language. The label boundary between hate speech and offensive language in the source "
        "dataset itself reflects human annotator judgment, and annotator disagreement on this exact "
        "distinction has been documented in prior literature (see Section 2); some of the model's "
        "errors may therefore reflect genuine ambiguity in the ground truth rather than model "
        "failure. The DistilBERT model was fine-tuned for only 3 epochs with a fixed hyperparameter "
        "set; broader hyperparameter search or a larger base model may improve hate speech recall "
        "further, though the persistence of the same weakness across both a simple and a much more "
        "capable model suggests the ceiling is set more by label ambiguity than by model capacity."
    )

    doc.add_heading("8. Conclusion and Future Work", level=1)
    add_body(doc,
        "This project demonstrates, using real annotated social media data, that the practical "
        "difficulty in hate speech detection lies less in distinguishing hostile from neutral "
        "language and more in distinguishing hostility that targets a protected group from generic "
        "offensive language. Both a classical TF-IDF-based pipeline and a fine-tuned transformer "
        "model exhibit the same pattern, with hate speech F1-scores roughly half those of the other "
        "two classes. Future work could incorporate rationale-annotated data such as HateXplain to "
        "give the model explicit signal about which words or phrases indicate a targeted attack, "
        "test cross-dataset generalization, and explore whether providing additional context (such as "
        "conversation thread or account history) improves the targeted-versus-generic distinction "
        "that plain text alone struggles to capture."
    )

    doc.add_heading("References", level=1)
    for author, cite, _ in LIT_REVIEW:
        add_body(doc, f"{author}. {cite}")
    add_body(doc,
        "Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). Hate Speech and Offensive "
        "Language Dataset. https://github.com/t-davidson/hate-speech-and-offensive-language"
    )

    doc.save("results/Final_Submission_Puranjyoti_Bera_2548035.docx")


if __name__ == "__main__":
    build_abstract()
    build_final_report()
    print("Saved both documents to results/")
