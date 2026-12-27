"""Write STAT411_Eurovision_Report.docx and its PDF from the saved results.
   python report/figures.py && python report/build_report.py      (the PDF step needs Microsoft Word)"""
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
J = {n: json.loads((OUT / f"{n}.json").read_text(encoding="utf-8")) for n in ["models", "diagnostics"]}
T = {p.stem: pd.read_csv(p) for p in (OUT / "tables").glob("*.csv")}
MOD, BAL, SENS = J["models"]["models"], J["models"]["balance"], J["diagnostics"]["sensitivity"]
WIDE, COL = 7.03, 3.4

doc = Document()
doc.core_properties.author = "Emre Kale"
doc.core_properties.title = "Predicting a Eurovision Top-Ten Finish from Pre-Contest Information"


def font(style, size, bold=False, italic=False):
    style.font.name, style.font.size, style.font.bold, style.font.italic = "Times New Roman", Pt(size), bold, italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    rf = style.element.get_or_add_rPr().get_or_add_rFonts()
    for a in ["asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"]:
        rf.attrib.pop(qn(f"w:{a}"), None)
    for a in ["ascii", "hAnsi", "eastAsia", "cs"]:
        rf.set(qn(f"w:{a}"), "Times New Roman")


st = doc.styles["Normal"]
font(st, 12)
st.paragraph_format.space_after = st.paragraph_format.space_before = Pt(0)
st.paragraph_format.line_spacing = 1.0
st.paragraph_format.widow_control = True
for name, italic in [("Heading 1", False), ("Heading 2", True)]:
    h = doc.styles[name]
    font(h, 12, italic=italic)
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(7), Pt(3)
    h.paragraph_format.keep_with_next = True
doc.styles["Heading 1"].font.small_caps = True
doc.styles["Heading 1"].paragraph_format.alignment = AL.CENTER
font(doc.styles["Caption"], 10)
font(doc.styles["Title"], 20)
th = doc.styles.add_style("Table Header", 1)
th.base_style = st
pb = doc.styles["Title"].element.pPr.find(qn("w:pBdr"))
if pb is not None:
    doc.styles["Title"].element.pPr.remove(pb)

s0 = doc.sections[0]
s0.page_width, s0.page_height = Inches(8.27), Inches(11.69)
s0.top_margin, s0.bottom_margin = Inches(.7), Inches(.75)
s0.left_margin = s0.right_margin = Inches(.62)
s0.footer_distance = Inches(.35)
fp = s0.footer.paragraphs[0]
fp.alignment = AL.CENTER
fld = OxmlElement("w:fldSimple")
fld.set(qn("w:instr"), "PAGE")
fp._p.append(fld)
hy = OxmlElement("w:autoHyphenation")
hy.set(qn("w:val"), "true")
anchor = doc.settings.element.find(qn("w:defaultTabStop"))
anchor.addnext(hy) if anchor is not None else doc.settings.element.append(hy)


def no_hyphens(style):
    """Insert the flag where the schema expects it (before spacing, indent and alignment)."""
    ppr, e = style.element.get_or_add_pPr(), OxmlElement("w:suppressAutoHyphens")
    late = [x for x in ppr if x.tag in {qn(f"w:{t}") for t in ("spacing", "ind", "contextualSpacing", "jc", "outlineLvl")}]
    late[0].addprevious(e) if late else ppr.append(e)


def columns(section, n):
    c = section._sectPr.find(qn("w:cols"))
    if c is None:
        c = OxmlElement("w:cols")
        section._sectPr.append(c)
    c.set(qn("w:num"), str(n))
    c.set(qn("w:space"), "330")


def runs(p, text, size=None, bold=None, italic=None):
    """Tiny markup: *italic*, ~subscript~."""
    for part in re.split(r"(\*[^*]+\*|~[^~]+~)", text):
        if not part:
            continue
        part = part.replace("'", "’")
        r = p.add_run(part.strip("*~") if part[0] in "*~" else part)
        if part[0] == "*":
            r.italic = True
        if part[0] == "~":
            r.font.subscript = True
        if size:
            r.font.size = Pt(size)
        if bold:
            r.bold = True
        if italic:
            r.italic = True
    return p


def para(text, host=None, align=AL.JUSTIFY, indent=True, style=None, size=None, bold=None, italic=None, **kw):
    p = (host or doc).add_paragraph(style=style)
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Inches(.17)
    for k, v in kw.items():
        setattr(p.paragraph_format, k, v)
    return runs(p, text, size, bold, italic)


def h1(t):
    doc.add_heading(t, 1)


def h2(t, new_page=False):
    doc.add_heading(t, 2).paragraph_format.page_break_before = new_page


count = {"Table": 0, "Figure": 0}


def caption(kind, text, host, number=None):
    count[kind] = number or count[kind] + 1
    kw = {"keep_with_next": True, "space_before": Pt(5), "space_after": Pt(2)} if kind == "Table" else \
         {"space_before": Pt(1), "space_after": Pt(6), "keep_together": True}
    para(f"{kind} {count[kind]}: {text}", host, AL.CENTER, False, "Caption", **{"keep_together": True, **kw})


def figure(name, text, host=None, width=COL, number=None):
    p = (host or doc).add_paragraph()
    p.alignment = AL.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(3)
    pic = p.add_run().add_picture(str(HERE / "figures" / f"{name}.png"), width=Inches(width))
    pic._inline.docPr.set("descr", text)
    caption("Figure", text, host, number)


def table(text, header, rows, widths, host=None, size=9):
    caption("Table", text, host)
    limit = COL if host is None else WIDE
    widths = [w * min(1, limit / sum(widths)) for w in widths]
    if host is None:
        t = doc.add_table(rows=1 + len(rows), cols=len(header))
    else:
        t = host.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    pr = t._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ["top", "bottom"]:
        e = OxmlElement(f"w:{edge}")
        for k, v in [("val", "single"), ("sz", "8"), ("space", "0"), ("color", "000000")]:
            e.set(qn(f"w:{k}"), v)
        b.append(e)
    m = OxmlElement("w:tblCellMar")
    for side in ["left", "right"]:
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), "40")
        e.set(qn("w:type"), "dxa")
        m.append(e)
    lay = pr.find(qn("w:tblLayout"))
    lay.addprevious(b)
    lay.addnext(m)
    for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        g.set(qn("w:w"), str(int(w * 1440)))
    for i, row in enumerate([header] + rows):
        trp = t.rows[i]._tr.get_or_add_trPr()
        trp.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trp.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.width = Inches(widths[j])
            p = c.paragraphs[0]
            p.alignment = AL.LEFT if j == 0 or widths[j] > 2 else AL.CENTER
            p.paragraph_format.keep_with_next = i < len(rows)
            if i == 0:
                p.style = doc.styles["Table Header"]
            runs(p, str(v), size, bold=i == 0)
            if i == 0:
                tb, e = OxmlElement("w:tcBorders"), OxmlElement("w:bottom")
                for k, x in [("val", "single"), ("sz", "4"), ("space", "0"), ("color", "000000")]:
                    e.set(qn(f"w:{k}"), x)
                tb.append(e)
                c._tc.get_or_add_tcPr().append(tb)
    p = (host or doc).add_paragraph()
    p.paragraph_format.line_spacing = Pt(7)


class block:
    """Full-width float at the top or bottom of the page that holds the next paragraph."""

    def __init__(self, where):
        self.where = where

    def __enter__(self):
        t = doc.add_table(rows=1, cols=1)
        t.autofit = False
        pr = t._tbl.tblPr
        pos = OxmlElement("w:tblpPr")
        for k, v in [("leftFromText", "0"), ("rightFromText", "0"),
                     ("topFromText", "100" if self.where == "bottom" else "0"),
                     ("bottomFromText", "100" if self.where == "top" else "0"), ("vertAnchor", "margin"),
                     ("horzAnchor", "margin"), ("tblpXSpec", "center"), ("tblpYSpec", self.where)]:
            pos.set(qn(f"w:{k}"), v)
        sty = pr.find(qn("w:tblStyle"))
        sty.addnext(pos) if sty is not None else pr.insert(0, pos)
        t._tbl.tblGrid.find(qn("w:gridCol")).set(qn("w:w"), str(int(WIDE * 1440)))
        self.cell = t.cell(0, 0)
        self.cell.width = Inches(WIDE)
        m = OxmlElement("w:tcMar")
        for side in ["left", "right"]:
            e = OxmlElement(f"w:{side}")
            e.set(qn("w:w"), "0")
            e.set(qn("w:type"), "dxa")
            m.append(e)
        self.cell._tc.get_or_add_tcPr().append(m)
        return self.cell

    def __exit__(self, *a):
        first = self.cell.paragraphs[0]                 # the empty paragraph every new cell starts with
        if not first.text and not first._p.findall(".//" + qn("w:drawing")):
            first._p.getparent().remove(first._p)


f2, f3 = "{:.2f}".format, "{:.3f}".format
mi = lambda s: str(s).replace("-", "−")
pv = lambda p: "<0.001" if p < .001 else f"{p:.3f}"
NAMES = {"ly_final_vote": "Prior final vote share", "ly_final_recip": "Prior final reciprocity",
         "ly_sf_vote": "Prior semi vote share", "ly_sf_recip": "Prior semi reciprocity", "length_s": "Track length (s)",
         "bpm": "Tempo (BPM)", "danceability": "Danceability", "loudness": "Loudness (LUFS)",
         "dynamic_complexity": "Dynamic complexity", "spectral_energy": "Spectral energy", "onset_rate": "Onset rate",
         "spectral_centroid": "Spectral centroid", "total_words": "Total words", "type_token_ratio": "Type-token ratio",
         "compression_ratio": "Compression ratio", "chords_strength": "Chord strength", "dissonance": "Dissonance",
         "joy": "Joy", "fear": "Fear", "vote_x_recip": "Share × reciprocity"}


def num(x):
    return mi(f"{x:.0f}" if abs(x) >= 100 else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}" if abs(x) >= 1 else
              f"{x:.3f}" if abs(x) >= .1 else f"{x:.4f}")


# ======================================================================= title
para("Predicting a Eurovision Top-Ten Finish from Pre-Contest Information: A Leakage-Aware Statistical "
     "Data Mining Study", align=AL.CENTER, indent=False, style="Title", space_after=Pt(6))
para("Emre Kale – 2570505", align=AL.CENTER, indent=False)
para("STAT 411 Statistical Data Mining, Department of Statistics, Middle East Technical University, Ankara, "
     "Türkiye", align=AL.CENTER, indent=False, size=11, italic=True, space_after=Pt(8))
for sty in ("Title", "Caption"):
    no_hyphens(doc.styles[sty])
no_hyphens(th)
columns(s0, 1)
columns(doc.add_section(WD_SECTION.CONTINUOUS), 2)

p = para("", indent=True)
runs(p, "Abstract—", 11, True, True)
runs(p, 'The aim of this paper is to investigate the predictability of a top-ten result in the Eurovision Song Contest using pre-contest data. The dataset consists of 646 entries from 2008–2024 with 24 numerical and five categorical variables and 24.8% positive class. Predictive mean matching was used to impute artificially created missing values (6.1% of the predictor cells) after the missingness mechanism was analysed. Eight logistic models, feature selection, dimension reduction, association rules and hypothesis testing were performed on the training data only. The best predictor is the voting history from the previous year. The final Lasso model has a cross-validated area under the ROC curve (AUC) of 0.650 and a test AUC of 0.681 (95% interval 0.59–0.77). Class rebalancing results in a gain of sensitivity at the expense of specificity but does not improve the order of the entries. If post-contest video counts were included, the cross-validated AUC of the Ridge model would increase from 0.65 to 0.79, demonstrating the potential for data leakage.', 11, True)
para("Index Terms—logistic regression, missing data, data leakage, class imbalance, regularisation, association "
     "rules", size=11, italic=True, space_before=Pt(3))

# ======================================================================= I
h1("I. Introduction")
para('The Eurovision Song Contest is a yearly competition of songs from about forty countries which are judged by public and (usually) jury votes. There are many geographical and voting patterns associated with the results [1], [2] as well as musical ones. The purpose of this paper is to predict pre-contest the chance of a song being in the top ten of the final results and to find features associated with this. The process includes data cleaning and exploration, missing data analysis, confirmatory analysis, feature engineering and modelling. The modelling part is done using only logistic regression and its variations.')
h2("A. Data and variables")
para('This is a public extension [2] of the MIRoVision dataset [1] including lyrics, votes and audio. There are 646 songs in the data (2020 is not included due to cancellation). It is not considered as a time series but year is just another variable. *Top10* is an indicator for being in the top 10 overall. The variables are given in Table 1.')
table("Predictor variables", ["Group", "Variables"], [
    ["Categorical (5)", "semi-final (first, second, automatic finalist); region (five blocs); lyric language "
                        "(English, mixed, other); topic (love, reflection); key (major, minor)"],
    ["Audio (11)", "track length, tempo, danceability, onset rate, loudness, dynamic complexity, dissonance, "
                   "spectral centroid, spectral energy, chord change rate, chord strength"],
    ["Lyrics (8)", "total words, type-token ratio, compression ratio; sadness, joy, love, anger and fear scores"],
    ["Voting (4)", "vote share (countries that voted for the entry's country) and reciprocity (votes returned), in "
                   "the previous year's final and semi-final"],
    ["Other (1)", "contest year"]], [.95, 2.43])

# ======================================================================= II
h1("II. Methods")
h2("A. Cleaning and leakage control")
para('The data contains 646 rows and 194 columns. There are no duplicate rows and no duplicate countries for each year. There are 18 duplicate titles which belong to different songs. The language of lyrics was given as 93 free-text values (with typos) and transformed to three categories. Five regions are defined for countries. A zero value for prior final vote share (247 rows) indicates that the country got no votes in that round (most likely due to non-qualification) and thus should be left as is. A zero value for prior semi-final vote share (129 rows) indicates most often automatic qualification of the country and skipping of the semi-final round. This makes the variable less informative since it combines both cases. The preceding competition for 2021 is 2019. Extreme audio values were also preserved.')
para('The points, order and final place are not known prior to the show or only for the finalists, hence not included. The YouTube counts were also not included since they are obtained much later and are partially dependent on the outcome. These are only used in a sensitivity analysis. For the initial splitting of the data (seed 411, stratified on the response) there were 484 training cases (120 positive) and 162 test cases (40 positive). The training data were used for all exploration, testing and tuning.')
h2("B. Missing data")
para("All predictors were available, hence missing data have been introduced according to the instructions of the study. There are eight sound features which are missing more for the earlier years (missing at random, MAR, with respect to year). Five lyric/chord features and topic are missing with a uniform proportion (missing completely at random, MCAR) [3], [4]. Missing data is 6.1% of total predictor cells and 12.6% of the cells of the 14 affected variables. Only 20% of the observations are fully observed, thus listwise deletion is not possible. The type of missingness was studied using a missingness map, tests of each missingness indicator against year and Little's test [3]. Different methods of imputation like median/mode, k-nearest-neighbour, regression, stochastic chained-equation [5] and predictive mean matching (PMM) were evaluated.")
h2("C. Tests, rules and features")
with block("bottom") as b:
    figure("hist", "Histograms of eight predictors (training data before imputation)", b, WIDE)
    figure("box", "Box plots with jittered points for five predictors, by outcome (training data)", b, WIDE)
para('For group comparison first Shapiro–Wilk and Levene tests were performed. Then either *t*-test/ANOVA or Mann–Whitney/Kruskal–Wallis test with Holm pairwise comparisons depending on whether the conditions for these tests were satisfied. A paired analysis of yearly averages was used to remove differences between contests. P-value correction for multiple testing was done using the Benjamini–Hochberg procedure. The effect of confounders was investigated by Breslow–Day tests and Mantel–Haenszel odds ratios. The Apriori algorithm [6] with minimal support of 0.05 was applied to find association rules from data which was discretised by taking terciles for five numeric variables and low/high (higher than median of positive values)/zero bins for two vote share variables. The maximal size of itemsets was limited to four items.')
para('Five new features were made: energy × danceability, joy and love − sadness − anger − fear (valence), words per second, previous final vote share × reciprocity and previous average vote share. The skewed features were transformed using the Yeo–Johnson transformation. Three methods for feature selection were used: wrapper (recursive feature elimination), filter (mutual information and F statistic) and embedded (Lasso). Features selected by at least two of these methods were retained. The stability on 50 bootstrap samples was evaluated using the Nogueira index [7]. PCA, t-SNE [8] and UMAP [9] were evaluated using silhouette and trustworthiness.')
h2("D. Models and evaluation")
para("The logistic regression model log[*p*/(1 − *p*)] = β~0~ + β~1~*x*~1~ + … + β~k~*x*~k~ was trained using maximum likelihood estimation and regularisation methods Ridge, Lasso [10] and Elastic Net [11] using five-fold cross-validation within the training process to optimise the strength of the penalty (small *C* implies strong penalty) based on log loss. Evaluation was done via stratified ten-fold cross-validation five times, where all steps including imputation, scaling, feature selection, PCA, UMAP and resampling were redone on each training set. Different strategies for dealing with class imbalance (class weights, random over/under-sampling, SMOTE-NC [12], ROSE [13]) were compared with no adjustment. The cut-off value on the test data was chosen to give the highest Youden's index from the out-of-fold prediction on the training data. The Brier score is defined as the mean squared error of the probability estimates. No information from the test set was used during model selection.")

# ======================================================================= III
h1("III. Results")
h2("A. Exploratory analysis")
para('From Table 2 and Figure 1 we can see that there are three non-normal distributions: vote share is highly concentrated on zero, emotion values are close to 0 or 1 and track length is strongly peaked at three minutes with a heavy tail to the right. The distributions of danceability and word count are approximately symmetric, spectral energy slightly skewed to the right and loudness bimodal. This suggests using rank-based tests and transformations for modelling.')
D = T["descriptives"].set_index("Unnamed: 0")
table("Descriptive statistics, training data before imputation", ["Variable", "Miss. %", "Mean", "SD", "Median", "Skew"],
      [[NAMES[c].split(" (")[0], f"{D.missing_pct[c]:.1f}", num(D["mean"][c]), num(D.sd[c]), num(D["median"][c]), mi(f2(D["skew"][c]))]
       for c in ["ly_final_vote", "ly_final_recip", "ly_sf_vote", "length_s", "bpm", "danceability", "loudness",
                 "dynamic_complexity", "spectral_energy", "total_words", "joy", "fear"]], [1.27, .4, .43, .43, .5, .38])
with block("top") as b:
    figure("corr", "Spearman correlations of selected predictors (left) and two highly correlated pairs "
           "by outcome (right)", b, WIDE)
para('In Figure 2 the top ten have clearly higher vote share and reciprocity in the previous final but there is an overlap. They seem to be a bit less joyful and more dynamic and less danceable. In Figure 3 there are strong correlations between variables (vote share and reciprocity 0.94 in finals and 0.82 in semi-finals, type-token and compression ratio −0.86, dissonance and spectral centroid 0.80) so unpenalised models will have multicollinearity.')
O, A_ = T["odds"].set_index("level"), T["cat_assoc"].set_index("variable")
para("Among the categorical variables (Figure 4, Table 3) automatic finalists and minor-key songs appear more frequently in the top ten while Balkan songs less frequently. All correlations are small (Cramér's *V* ≤ 0.15). The unadjusted chi-square *p*-values for key and region are 0.021 and 0.032 respectively which become 0.079 when adjusted and are hence considered as leads rather than results.")
table("Association with *Top10*: odds ratio of each level against all others; *V* and adjusted chi-square *p* refer to "
      "the whole variable", ["Level", "Top ten %", "OR (95% CI)", "*V*", "Adj. *p*"],
      [[lab, f"{O.top10_pct[l]:.0f}", f"{O['or'][l]:.2f} ({O.lo[l]:.2f}–{O.hi[l]:.2f})", f2(A_.cramers_v[O.variable[l]]),
        f3(A_.p_bh[O.variable[l]])] for l, lab in [("Auto", "Automatic finalist"), ("Balkan", "Balkan"), ("Eastern", "Eastern"),
                                                 ("Mediterranean", "Mediterranean"), ("English", "English lyrics"),
                                                 ("love", "Love topic"), ("minor", "Minor key")]],
      [1.15, .5, 1.05, .33, .45])
figure("mosaic", "Mosaic plots of semi-final and region; orange tiles are top-ten entries and widths show group size")

h2("B. Missingness mechanism and imputation")
para("The gaps in the audio block are mostly observed in the initial competitions (Figure 5). For the eight audio variables, it was found that entries containing gaps were on average 4.3 to 5.4 years older (adjusted *p* < 0.001); this contradicts MCAR and is consistent with MAR with respect to year. There is no similar pattern for the other six variables apart from joy (adjusted *p* = 0.018) which had random sampling of gaps and therefore this result is likely due to chance. Little's test for MCAR is not significant (χ² = 2049, df = 1965, *p* = 0.092). This test has low power when there are many sparse missingness patterns and the individual tests give more information. It would have been impossible to rule out values missing not at random (MNAR) in practice but the situation is known here.")
I_ = T["imputation"]
table("Imputation methods on training data. NRMSE: error on removed cells divided by the SD; Corr. shift: largest absolute change in a correlation", ["Method", "NRMSE", "Max KS *D*", "SD ratio", "Corr. shift"],
      [[r.method, f3(r.nrmse), f3(r.ks_max), f3(r.sd_ratio), f3(r.corr_dev)] for r in I_.itertuples()],
      [1.18, .56, .64, .54, .54])
BA = T["before_after"].set_index("variable")
table("Distributions before and after PMM imputation", ["Variable", "Mean before", "Mean after", "SD before", "SD after", "KS *D*"],
      [[NAMES[v].split(" (")[0], num(r.mean_before), num(r.mean_after), num(r.sd_before), num(r.sd_after), f3(r.ks_d)]
       for v, r in BA.iterrows()], [1.18, .48, .48, .46, .46, .42])

with block("top") as b:
    figure("missing", "Missing cells (dark) by variable, with the MAR block above the line (left), and share of missing "
           "cells by year (right)", b, WIDE)
    figure("impute", "Densities of observed values, after PMM and after median filling (training data)", b, WIDE)
para('Regression imputation gives the lowest error (Table 4) but reduces the variance. According to the rules the distribution should be kept the same, therefore PMM was used which keeps the standard deviation and has the lowest Kolmogorov–Smirnov distance. The distributions after PMM are very close to the original distributions (Table 5, Figure 6) with *D* ≤ 0.038 for all variables and the proportion of love songs equal to 0.39. Partly the low value of *D* is due to the way it is constructed (the filled column includes the observed values). The difference in loudness is natural because the missing values are from older competitions.')
h2("C. Confirmatory analysis")
TW, KG, PA = T["two_group"].set_index("variable"), T["k_group"], T["paired"].set_index("variable")
rows = []
for c in ["ly_final_recip", "ly_final_vote", "length_s", "danceability", "dynamic_complexity", "joy"]:
    r = TW.loc[c]
    rows.append([f"{NAMES[c].split(' (')[0]} by outcome", r.test.replace("-", "–"), f"{pv(min(r.shapiro_top, r.shapiro_rest))} / {pv(r.levene)}",
                 pv(r.p), pv(r.p_bh), mi(f2(r.rank_biserial))])
for v, g, lab in [("total_words", "language", "Total words by language"), ("ly_sf_vote", "semi_final", "Prior semi vote share by semi-final"),
                  ("ly_final_vote", "region", "Prior final vote share by region")]:
    r = KG[(KG.variable == v) & (KG.group == g)].iloc[0]
    rows.append([lab, r.test.replace("-", "–"), f"{pv(r.shapiro_resid)} / {pv(r.levene)}", pv(r.p), "–", f2(r.epsilon_sq)])
for c, lab in [("ly_final_vote", "Prior final vote share, yearly pairs"), ("joy", "Joy, yearly pairs")]:
    r = PA.loc[c]
    rows.append([lab, "Paired *t*", f"{pv(r.shapiro_diff)} / –", pv(r.p), pv(r.p_bh), mi(f2(r.mean_diff))])
para('Table 6 tests what is visible on the graphs. For all two-group and multi-group comparisons the Shapiro–Wilk test indicates a non-normal distribution and thus rank tests are applied. The yearly differences are compatible with normality. Top-ten results are from countries which have a larger share of votes in the previous final (median 0.41 vs. 0.19, adjusted *p* < 0.001) and this is confirmed within years with a paired test (16 competitions). They also have slightly longer songs (by about one second at the median). The effects on danceability, dynamic complexity and joy found in Figure 2 are not significant after correction. There are more words in the English lyrics than in the other two groups. Eastern countries have a larger share of votes before than Balkan countries (Holm-adjusted *p* < 0.05).')
para('Region is not responsible for the minor-key link as the crude odds ratio is 1.63 and the Mantel–Haenszel odds ratio is 1.71 (*p* = 0.012; Breslow–Day *p* = 0.66). The crude odds ratio for having received any vote in the previous final is 2.15, reduced to 1.95 when adjusted for semi-final. Although there appears to be an interaction according to the Breslow–Day test (*p* = 0.014) this is due to the automatic finalists where only four did not have any votes in the previous final and therefore should not be taken too seriously.')

h2("D. Association rules")
with block("top") as b:
    table("Assumption checks and confirmatory tests. Effect is the rank-biserial correlation (two groups), η² based on *H* (several groups) or mean yearly difference (pairs); – means not computed or not adjusted",
          ["Comparison", "Test", "Shapiro *p* / Levene *p*", "*p*", "Adj. *p*", "Effect"], rows, [2.45, 1.15, 1.6, .6, .65, .55], b)
with block("bottom") as b:
    figure("dr", "PCA variance and two-dimensional PCA, t-SNE and UMAP maps of the training data, by outcome", b, WIDE, 8)
para('Apriori produced 2579 frequent itemsets out of 38 items, 1295 maximal ones and 67 rules for *Top10*. There are four rules with confidence of at least 0.40 and lift of at least 1.5 (Table 7) which all contain strong voting history and in two cases also a minor key. Two of the rules refer to the prior final and are consistent with the voting tests described before. The other two rules use the prior semi-final vote share, which on its own is not significantly associated with the outcome (adjusted *p* = 0.606), so they remain exploratory. Average confidence is reduced from 0.42 in training data to 0.36 in test data but is still higher than the base rate of 0.25. The numbers in the test data are low and these are association rules, not causal rules.')
RN = {"key_scale=minor": "minor key", "last_final=many_votes": "high prior final share", "danceability=low": "low danceability",
      "language=English": "English", "last_semi=many_votes": "high prior semi share", "semi_final=SF2": "semi-final 2"}
table("Rules with consequent *Top10*", ["Antecedent", "Supp.", "Conf.", "Lift", "Test conf. (*n*)"],
      [[", ".join(RN[i] for i in r.lhs.split(" & ")), f3(r.support), f2(r.confidence), f2(r.lift), f"{r.test_conf:.2f} ({r.test_n})"]
       for r in T["rules"].itertuples()], [1.6, .43, .42, .36, .62])

h2("E. Features and dimension reduction")
para('There are two differences between the groups (Figure 7): share × reciprocity (median 0.21 vs. 0.04, *p* < 0.001) and mean vote share (0.49 vs. 0.34, *p* = 0.007). No difference is found for valence, words per second and energy × danceability (*p* ≥ 0.25). After the Yeo–Johnson transformation, the skewness of track length changed from 3.18 to −0.04, and the skewness of dynamic complexity changed from 1.18 to 0.01. Love and fear remain skewed.')
LM = [("Logistic, original features", "Logistic: original features"), ("Logistic, all + engineered", "Logistic: all + created"),
      ("Logistic, selected", "Logistic: selected"), ("Logistic, PCA (80 %)", "Logistic: PCA (80%)"),
      ("Logistic, selected + UMAP", "Logistic: selected + UMAP"), ("Ridge", "Ridge"), ("Lasso", "Lasso"), ("Elastic net", "Elastic Net")]
with block("bottom") as b:
    table("Model comparison. Cross-validation uses a 0.5 threshold and the test set uses the tuned threshold",
          ["Model", "CV AUC (SD)", "CV PR-AUC", "CV Brier", "CV sens.", "CV spec.", "Test AUC", "Test sens.", "Test spec.", "Test F1", "Test κ"],
          [[lab, f"{MOD[k]['cv']['auc']:.3f} ({MOD[k]['cv_sd']['auc']:.2f})", f3(MOD[k]["cv"]["pr_auc"]), f3(MOD[k]["cv"]["brier"]),
            f2(MOD[k]["cv"]["sensitivity"]), f2(MOD[k]["cv"]["specificity"]), f3(MOD[k]["test"]["auc"]), f2(MOD[k]["test_t"]["sensitivity"]),
            f2(MOD[k]["test_t"]["specificity"]), f2(MOD[k]["test_t"]["f1"]), f2(MOD[k]["test_t"]["kappa"])] for k, lab in LM],
          [1.72, .93, .6, .5, .47, .47, .48, .47, .47, .45, .45], b)
    table("Lasso (penalty fixed at *C* = 0.1) under six treatments of class imbalance, 0.5 threshold",
          ["Treatment", "CV AUC", "CV sens.", "CV spec.", "CV F1", "CV κ", "CV Brier", "Test AUC"],
          [[s] + [f(BAL[f"Lasso | {s}"]["cv"][m]) for f, m in [(f3, "auc"), (f2, "sensitivity"), (f2, "specificity"), (f2, "f1"),
                                                             (f2, "kappa"), (f3, "brier")]] + [f3(BAL[f"Lasso | {s}"]["test"]["auc"])]
           for s in ["None", "Cost-sensitive weights", "Random over-sampling", "Random under-sampling", "SMOTE-NC", "ROSE"]],
          [1.8, .7, .7, .7, .65, .65, .7, .7], b)
para('The three methods all selected prior final reciprocity, share × reciprocity, chord strength and track length. Two of the three also selected fear, dynamic complexity, dissonance and prior semi reciprocity (total of eight columns). However, this result is not stable when resampled (Nogueira index 0.44 for the filter method, 0.34 for the wrapper method and 0.15 for the Lasso).')
figure("engineered", "Three created features by outcome (training data)", number=7)
para('The first two principal components explain 35% of the variance of the 29 numeric variables (for 80% 11 are required). The first components correspond to energy/rhythm, voting history and emotion. With appropriate tuning, both t-SNE and UMAP provide better preservation of the local structure than PCA in two dimensions (trustworthiness 0.93 and 0.92 vs. 0.81), but there is no visible clustering (Figure 8; silhouette maximum value 0.06). The values of the principal components and UMAP can be calculated for new objects and used in models. Standard t-SNE does not allow this, so it was used only for visualisation.')

h2("F. Model comparison")
para('There is no clear winner (Table 8). The cross-validated AUC varies from 0.626 to 0.659 with a standard deviation of about 0.08. There are only three events per column and there are also perfectly collinear variables so the unpenalised model using all columns overfits most, giving an AUC of 0.76 on training data and 0.63 in cross-validation. UMAP coordinates do not help. PCA has the best cross-validated AUC but is difficult to interpret.')
figure("roc", number=9, text="Test-set ROC curves (left); Lasso test-set metrics by threshold, with the chosen 0.22 marked (right). "
       "“Unpenalised” uses the original features")

para('The Lasso model was selected based on cross-validation results. It is within 0.009 of the optimal AUC, shares the best Brier score (0.177 compared to 0.186 if one would always predict the base rate) and selects 10 of 39 columns (*C* = 0.1). The Ridge (*C* = 0.01) and Elastic Net (L1 ratio 0.25, *C* = 0.032) are very similar. Test performance of Lasso gives an AUC of 0.681 (95% bootstrap interval 0.59–0.77) and the ROC curve intersects all others (Figure 9).')
h2("G. Balanced against unbalanced models")
para('With the default 0.5 cut-off the uncorrected Lasso with constant penalty selects just 4% of the top ten items (Table 9; 7% if the penalty is optimised for each fold, Table 8) with a specificity of 0.99. All corrections improve the sensitivity to 0.46–0.58 at the expense of specificity (0.64–0.72). The AUC is almost unchanged while the Brier score is increased due to overestimated probabilities. The selected-feature model and Ridge show the same behaviour. A comparable compromise can be obtained by reducing the cut-off of the uncorrected Lasso to 0.22 (test sensitivity 0.65, specificity 0.64) which does not lead to an inflation of the probabilities and therefore was chosen. The under-sampling method gives the best test AUC (0.737) but a rather low value in cross-validation (0.639) and would thus have to be picked based on the test data.')

h2("H. Interpretation and assumptions")
with block("top") as b:
    figure("diag", "Diagnostics of the selected-feature logit: grouped log-odds for two predictors, Cook's distance with the "
           "4/*n* line, and calibration".replace("*", ""), b, WIDE)
para('The strongest predictors in Lasso are track length (+0.27), share × reciprocity (+0.22) and previous final reciprocity (+0.18). Then come dynamic complexity (+0.08), minor key (+0.07) and the negative effects of joy (−0.06), dissonance (−0.06) and chord strength (−0.07). Except for previous semi reciprocity (−0.01) the direction of effects is consistent with the exploratory analysis and thus sensible. In Table 10 an increase of one SD of track length gives a factor of 1.46 for the odds. This seems to be driven by very long studio versions, since live songs can last at most three minutes: for training tracks up to 185 s the log-odds coefficient decreases from 0.38 to 0.11 (*p* = 0.61, unclustered). Within this range there is no clear evidence that longer songs do better. Chord strength has a negative effect (OR 0.78) even though it was not significant by itself (*p* = 0.158). The two variables related to previous final vote are highly correlated (VIF close to 6) and therefore not individually significant but jointly they are (likelihood ratio 24.4 on 2 df, *p* < 0.001). Note that because of feature selection on the same data the significance levels may be too optimistic.')
CO, PC = T["coefficients"].set_index("Unnamed: 0"), T["penalised_coefs"].set_index("Unnamed: 0")
table("Unpenalised logit on the selected features: odds ratios per SD (track length, dynamic complexity and fear after Yeo–Johnson), standard errors clustered by country; Lasso "
      "coefficients for comparison", ["Term", "OR (95% CI)", "*p*", "VIF", "Lasso"],
      [[NAMES[c].split(" (")[0], f"{r['or']:.2f} ({r.lo:.2f}–{r.hi:.2f})", pv(r.p_cluster), f"{r.vif:.1f}", mi(f"{PC.Lasso[c]:+.2f}")]
       for c, r in CO.drop("const").iterrows()], [1.33, 1.05, .42, .32, .42])
para("Box–Tidwell tests give no significant evidence against linear log-odds (*p* from 0.07 to 0.98) and log-odds are increasing with previous final reciprocity. For track length they rise clearly only above about 185 s (Figure 10), so linearity is questionable. The model is an improvement over the intercept (likelihood ratio 51.0, *p* < 0.001; McFadden *R*² = 0.094) and there is no evidence of lack of fit according to the Hosmer–Lemeshow test (*p* = 0.67). The problem was multicollinearity because, with all columns included, ten VIF values were above 10 (three of them were even infinite), which led to the need for penalties and selection. The data from a single country are not independent so clustered errors are used. There are 31 points with a Cook's distance greater than 4/*n* but none above 0.02. Removing these points changes the sign of fear when refitted so this variable is not reliable.")

h2("I. Robustness")
table("Ridge model (*C* = 0.01) under alternative choices", ["Setting", "CV AUC", "Test AUC"],
      [[lab, f3(SENS[k]["cv_auc"]), f3(SENS[k]["test_auc"])] for k, lab in [
          ("Main ridge model (PMM)", "Main analysis (PMM)"), ("Median/mode imputation", "Median/mode imputation"),
          ("Complete data (no gaps created)", "Complete data, no gaps created"),
          ("+ post-contest YouTube metrics", "Adding post-contest YouTube counts"),
          ("Temporal split (train 2008-21, test 2022-24)", "Train 2008–2021, test 2022–2024")]], [2.1, .6, .7])
para('The effect of imputation and introduced holes on cross-validated AUC is under 0.02 (Table 11). Across 30 random divisions the average test AUC is 0.67 varying between 0.56 and 0.75 which shows the low accuracy of one such division. Because the penalty was carried over from the main analysis, the results for the 2022–2024 period also need to be evaluated carefully. Adding YouTube data increases the cross-validated AUC from 0.65 to 0.79; however, this data was not available prior to the show.')

# ======================================================================= IV
h1("IV. Conclusion")
para('The ability to predict a top-ten result from pre-contest data is not very good (the AUC value for the best model is close to 0.65–0.68). The most reliable feature across all charts and tests is voting history. Track length has the largest Lasso coefficient, but mainly because of very long studio versions. The coefficients of minor key and chord strength are small and not well supported. Most other audio and lyric features add almost nothing. Penalties are useful to reduce the variance for a small number of events. Class corrections shift the decision point but do not improve the ranking.')
para('Limitations of the work are the small number of training positives (only 120), artificial missingness and coarse regions. Automatic classification is used to get emotion scores. The prior semi-final proportion does not distinguish between absent countries and those without support, which could be a future improvement. One limitation of single imputation is the lack of taking into account the imputation uncertainty. Also the constraint of having exactly ten top places per competition is not taken into account. Another possible improvement could be using betting odds or video views prior to the first semi-final.')
h1("AI Use Statement")
para('Claude (Anthropic) was used to write the analysis code, run the analysis, draw the figures and write this report, following the course guidelines and lecture notes. The author then revised the text by hand, and Claude checked and corrected the revised version.')
h1("Code Availability")
URL = "https://github.com/Emrkl33/eurovision-top10"
p = para("The code, data and results are available at ", align=AL.LEFT)
link = OxmlElement("w:hyperlink")
link.set(qn("r:id"), doc.part.relate_to(URL, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                                        is_external=True))
r = p.add_run(URL)
r.font.color.rgb = RGBColor(0x05, 0x63, 0xC1)
r.font.underline = True
link.append(r._r)
p._p.append(link)
p.add_run(".")

h1("References")
for i, r in enumerate([
    "J. A. Burgoyne, J. Spijkervet and D. J. Baker, “Measuring the Eurovision Song Contest: A living dataset for real-world MIR,” in *Proc. ISMIR*, pp. 817–823, 2023. Data: github.com/Spijkervet/eurovision-dataset",
    "K. Adamska and J. D. Reiss, “Predicting Eurovision Song Contest results: A hit song science approach,” *Trans. Int. Soc. Music Inf. Retr.*, vol. 8, no. 1, pp. 93–107, 2025, doi: 10.5334/tismir.214.",
    "R. J. A. Little, “A test of missing completely at random for multivariate data with missing values,” *J. Amer. Statist. Assoc.*, vol. 83, pp. 1198–1202, 1988.",
    "D. B. Rubin, “Inference and missing data,” *Biometrika*, vol. 63, pp. 581–592, 1976.",
    "S. van Buuren and K. Groothuis-Oudshoorn, “mice: Multivariate imputation by chained equations in R,” *J. Stat. Softw.*, vol. 45, no. 3, 2011.",
    "R. Agrawal and R. Srikant, “Fast algorithms for mining association rules,” in *Proc. VLDB*, 1994.",
    "S. Nogueira, K. Sechidis and G. Brown, “On the stability of feature selection algorithms,” *J. Mach. Learn. Res.*, vol. 18, no. 174, 2018.",
    "L. van der Maaten and G. Hinton, “Visualizing data using t-SNE,” *J. Mach. Learn. Res.*, vol. 9, pp. 2579–2605, 2008.",
    "L. McInnes, J. Healy and J. Melville, “UMAP: Uniform manifold approximation and projection for dimension reduction,” arXiv:1802.03426, 2018.",
    "R. Tibshirani, “Regression shrinkage and selection via the lasso,” *J. R. Stat. Soc. B*, vol. 58, pp. 267–288, 1996.",
    "H. Zou and T. Hastie, “Regularization and variable selection via the elastic net,” *J. R. Stat. Soc. B*, vol. 67, pp. 301–320, 2005.",
    "N. V. Chawla, K. W. Bowyer, L. O. Hall and W. P. Kegelmeyer, “SMOTE: Synthetic minority over-sampling technique,” *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002.",
    "G. Menardi and N. Torelli, “Training and assessing classification rules with imbalanced data,” *Data Min. Knowl. Discov.*, vol. 28, pp. 92–122, 2014."], 1):
    para(f"[{i}] {r}", indent=False, size=9, left_indent=Inches(.25), first_line_indent=Inches(-.25))

zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None:
    zoom.set(qn("w:percent"), "100")
path = HERE / "STAT411_Eurovision_Report.docx"
doc.save(path)
try:
    import win32com.client
except ImportError:
    raise SystemExit(f"{path.name} written. The PDF step needs Windows, Microsoft Word and pywin32.")
word = win32com.client.DispatchEx("Word.Application")      # own instance, so documents open in Word stay untouched
try:
    d = word.Documents.Open(str(path), ReadOnly=True)
    d.SaveAs(str(path.with_suffix(".pdf")), FileFormat=17)
    d.Close(False)
finally:
    word.Quit()
