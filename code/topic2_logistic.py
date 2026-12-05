"""MATH F432 | Topic 2: Logistic regression on a bank's term deposit campaign (methods from the course handout)."""
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data" / "bank_marketing.csv", sep=";")
n_raw = len(d); d = d.drop_duplicates().reset_index(drop=True); n_dup = n_raw - len(d)
d.columns = [c.replace(".", "_") for c in d.columns]
d["subscribed"] = (d.y == "yes").astype(int)
d["senior"] = (d.age >= 60).astype(int)
d["cellular"] = (d.contact == "cellular").astype(int)
d["prev_success"] = (d.poutcome == "success").astype(int)
d["prev_failure"] = (d.poutcome == "failure").astype(int)
d["housing_loan"] = (d.housing == "yes").astype(int)
d["personal_loan"] = (d.loan == "yes").astype(int)

# ---- chi-square tests of independence
chi_rows = []
for label, c in [("Previous campaign outcome", "poutcome"), ("Contact channel", "contact"), ("Aged 60 or over", "senior"),
                 ("Housing loan", "housing"), ("Personal loan", "loan")]:
    ct = pd.crosstab(d[c], d.subscribed)
    chi, p, dof, expected = stats.chi2_contingency(ct, correction=False)
    chi_rows.append((label, chi, dof, p))
ct_contact = pd.crosstab(d.contact, d.subscribed)
exp_contact = stats.chi2_contingency(ct_contact, correction=False)[3]

# ---- multicollinearity: correlations among the numeric predictors
econ = ["euribor3m", "emp_var_rate", "nr_employed", "cons_price_idx", "cons_conf_idx", "campaign", "previous"]
corr = d[econ].corr()

# ---- estimation (analysis) sample 70%, holdout sample 30%
order = np.random.default_rng(2026).permutation(len(d)); k = int(round(.7 * len(d)))
train, hold = d.iloc[order[:k]], d.iloc[order[k:]]
all_x = ["euribor3m", "cons_price_idx", "cons_conf_idx", "campaign", "previous", "senior", "cellular",
         "prev_success", "prev_failure", "housing_loan", "personal_loan"]
fit = lambda cols, data=train: smf.logit("subscribed ~ " + " + ".join(cols), data).fit(disp=0)
full = fit(all_x)
# drop insignificant predictors one at a time (Wald test, alpha = 0.05)
x_vars, dropped = list(all_x), []
while True:
    model = fit(x_vars); p = model.pvalues.drop("Intercept")
    if p.max() <= .05: break
    dropped.append((p.idxmax(), p.max())); x_vars.remove(p.idxmax())

def classify(m, data, cut):
    pred = (m.predict(data) >= cut).astype(int); a = data.subscribed
    tn = int(((a == 0) & (pred == 0)).sum()); fp = int(((a == 0) & (pred == 1)).sum())
    fn = int(((a == 1) & (pred == 0)).sum()); tp = int(((a == 1) & (pred == 1)).sum())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, correct=(tn + tp) / len(a), sens=tp / (tp + fn), spec=tn / (tn + fp))
cuts = (.5, .2)
cls = {(name, c): classify(model, data, c) for name, data in [("Analysis", train), ("Holdout", hold)] for c in cuts}
all_no = 1 - hold.subscribed.mean()      # share correct if every client is predicted "No"

clients = pd.DataFrame([dict(euribor3m=4.857, cons_price_idx=93.994, cons_conf_idx=-36.4, campaign=4, previous=0, senior=0, cellular=0, prev_success=0, prev_failure=0, housing_loan=0, personal_loan=0),
                        dict(euribor3m=1.0, cons_price_idx=93.0, cons_conf_idx=-40.0, campaign=1, previous=1, senior=1, cellular=1, prev_success=1, prev_failure=0, housing_loan=0, personal_loan=0)],
                       index=["Client A", "Client B"])
probs = model.predict(clients)

# ---- limitation check: file is in date order, so estimate on earlier rows and hold out later rows
early, late = d.iloc[:k], d.iloc[k:]
m_time = fit(x_vars, early)
time_cls = {c: classify(m_time, late, c) for c in cuts}

if __name__ == "__main__":
    print(len(d), n_dup, d.subscribed.sum(), d.subscribed.mean())
    for r in chi_rows: print(r)
    print(ct_contact, exp_contact.round(1)); print(corr.round(3))
    print(full.summary()); print("dropped", dropped); print(model.summary()); print("G", model.llr, model.df_model, model.llr_pvalue, -2*model.llf, -2*model.llnull)
    print(np.exp(model.params).round(4))
    for k_, v in cls.items(): print(k_, v)
    print("all No", all_no); print(probs)
    print("time split", early.subscribed.mean(), late.subscribed.mean(), time_cls)
