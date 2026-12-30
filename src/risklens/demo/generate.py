"""Invent a loan portfolio in the raw LendingClub column layout.

Nothing here is fitted to, sampled from or compared with real loans. Every
distribution and every coefficient below is a round number chosen by hand so
that the pipeline has something plausible to work on: riskier borrowers get
worse grades and default more often. Results on this data say nothing about
real borrowers, and they are not a substitute for the real-data results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from risklens.preprocessing.cleaning import EMP_LENGTH_YEARS, SUB_GRADES, implied_installment

LOANS, SEED = 240_000, 2026
FIRST_MONTH, LAST_MONTH, SNAPSHOT = "2007-06", "2018-12", pd.Timestamp("2019-03-01")
PURPOSES = {"debt_consolidation": 0.50, "credit_card": 0.20, "home_improvement": 0.08,
            "other": 0.07, "major_purchase": 0.04, "medical": 0.025, "small_business": 0.025,
            "car": 0.02, "moving": 0.01, "vacation": 0.01, "house": 0.01, "renewable_energy": 0.01}


def _expit(z):
    return 1 / (1 + np.exp(-z))


def synthetic_loans(n: int = LOANS, seed: int = SEED) -> pd.DataFrame:
    """``n`` invented loans with origination fields and a ``loan_status`` at the snapshot."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=n)  # hidden credit quality, higher is better; not an output column

    def noisy(weight, scale=1.0):
        """Standard-normal-like score that shares ``weight`` of its variation with quality."""
        return scale * (weight * q + np.sqrt(1 - weight ** 2) * rng.normal(size=n))

    def count(mean, upper):
        return np.minimum(rng.poisson(np.clip(mean, 0.001, None)), upper).astype(float)

    months = pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M").to_timestamp()
    weight = np.linspace(0.3, 2.0, len(months))  # steady invented growth
    issue = months[rng.choice(len(months), n, p=weight / weight.sum())]

    income = np.round(np.exp(np.log(65_000) + noisy(0.25, 0.5)) / 500).clip(24) * 500
    amount = np.round(np.exp(np.log(12_000) + 0.35 * np.log(income / 65_000)
                             + rng.normal(0, 0.55, n)) / 100).clip(10, 350) * 100
    fico = 660 + 5 * np.round(np.clip(32 + noisy(0.7, 32), 0, 185) / 5)
    history = np.clip(np.round(15 + noisy(0.25, 7)), 3, 55)
    total_acc = np.clip(np.round(22 + rng.normal(0, 9, n)), 5, 90)
    open_acc = np.clip(np.round(total_acc * rng.beta(6, 6, n)), 2, total_acc)
    dti = np.round(np.clip(18 - noisy(0.3, 8), 0, 39.9), 2)
    util = np.round(np.clip(52 - noisy(0.5, 24), 0, 110), 1)
    limit = np.round(np.exp(np.log(24_000) + 0.6 * np.log(income / 65_000)
                                 + noisy(0.3, 0.6)) / 100).clip(5) * 100
    balance = np.round(limit * util / 100)
    inquiries = count(np.exp(-0.5 - 0.35 * q), 6)
    recent = count(4 - 1.0 * q, 25)
    delinq = count(np.exp(-1.7 - 0.4 * q), 12)
    records = count(np.exp(-2.2 - 0.3 * q), 6)
    term = np.where((issue >= pd.Timestamp("2010-05-01")) & (rng.random(n) < _expit(
        -1.6 + 0.5 * np.log(amount / 12_000) * 3)), 60, 36)

    rating = (14 - 5.2 * (0.55 * q + 0.35 * (fico - 700) / 32 - 0.15 * (dti - 18) / 8
                          - 0.25 * (recent - 4) / 2) + 2.5 * (term == 60) + rng.normal(0, 2.2, n))
    sub = np.clip(np.round(rating), 1, 35).astype(int)
    int_rate = np.round(np.clip(5.5 + 0.62 * (sub - 1) + rng.normal(0, 0.35, n), 5.3, 28), 2)
    installment = np.ceil(implied_installment(pd.Series(amount), pd.Series(int_rate / 100),
                                              pd.Series(term)).to_numpy() * 100) / 100

    purpose = rng.choice(list(PURPOSES), n, p=np.array(list(PURPOSES.values()))
                         / sum(PURPOSES.values()))
    home = np.where(rng.random(n) < _expit(1.4 * np.log(income / 62_000)), "MORTGAGE",
                    np.where(rng.random(n) < 0.18, "OWN", "RENT"))

    bc_share = rng.beta(8, 4, n)
    bc_limit = np.round(limit * bc_share / 100) * 100
    bc_util = np.round(np.clip(util + rng.normal(4, 10, n), 0, 130), 1)
    rev_accts = np.clip(np.round(total_acc * rng.beta(9, 6, n)), 2, total_acc)
    op_rev = np.clip(np.round(open_acc * rng.beta(10, 4, n)), 1, np.minimum(open_acc, rev_accts))
    actv_rev = np.clip(np.round(op_rev * rng.beta(6, 4, n)), 1, op_rev)
    bc_tl = np.clip(np.round(rev_accts * rng.beta(8, 7, n)), 1, rev_accts)
    bc_sats = np.clip(np.round(bc_tl * rng.beta(8, 6, n)), 1, np.minimum(bc_tl, op_rev))
    actv_bc = np.clip(np.round(bc_sats * rng.beta(7, 4, n)), 1, bc_sats)
    mortgages = np.where(home == "MORTGAGE", 1 + count(np.full(n, 0.8), 6), count(np.full(n, .2), 3))
    mort_balance = np.where(home == "MORTGAGE", income * rng.uniform(1.2, 3.2, n), 0)
    il_balance = np.round(income * rng.beta(2, 5, n))
    tot_bal = np.round(balance + il_balance + mort_balance)
    old_rev = np.clip(np.round(12 * history * rng.uniform(0.6, 1.0, n)), 6, 700)
    new_tl = np.round(rng.exponential(20 / (1 + recent), n)).clip(1, 150)
    late_ever = (delinq > 0) | (rng.random(n) < 0.35)
    major = late_ever & (rng.random(n) < 0.35)

    # Outcome: an invented logistic rule on visible fields, with a little hidden quality left over.
    z = (-2.35 + 0.075 * (sub - 11) - 0.35 * np.log(income / 65_000) + 0.9 * (
        amount / income - 0.2) + 0.014 * (dti - 18) - 0.004 * (fico - 700) + 0.05 * (recent - 4)
        + 0.08 * inquiries + 0.45 * (term == 60) + 0.12 * (home == "RENT")
        + 0.45 * (purpose == "small_business") - 0.15 * (purpose == "car")
        + 0.25 * ((dti > 25) & (util > 70)) - 0.12 * q)
    default = rng.random(n) < _expit(z)
    age = (SNAPSHOT.year - issue.year) * 12 + SNAPSHOT.month - issue.month
    matured = age >= term + 6
    ended = matured | (rng.random(n) < 0.6 * age / term)  # early payoffs and early defaults
    status = np.where(ended, np.where(default, "Charged Off", "Fully Paid"), "Current")

    def maybe(values, share, seed_scale=1.0):
        """Blank a share of the values, as if a bureau had not reported them."""
        return np.where(rng.random(n) < share * seed_scale, np.nan, values)

    zero = np.zeros(n)
    df = pd.DataFrame({
        "id": np.arange(1, n + 1), "issue_d": issue, "loan_status": status,
        "loan_amnt": amount, "funded_amnt": amount, "term": np.char.add(
            np.char.add(" ", term.astype(str)), " months"),
        "int_rate": int_rate, "installment": installment,
        "sub_grade": np.array(SUB_GRADES)[sub - 1],
        "grade": np.array([s[0] for s in SUB_GRADES])[sub - 1], "purpose": purpose,
        "initial_list_status": rng.choice(["w", "f"], n), "annual_inc": income, "dti": dti,
        "emp_length": pd.Series(rng.choice(list(EMP_LENGTH_YEARS), n)).where(rng.random(n) > 0.05),
        "home_ownership": home, "verification_status": rng.choice(
            ["Not Verified", "Source Verified", "Verified"], n),
        "fico_range_low": fico, "fico_range_high": fico + 4,
        "earliest_cr_line": (pd.PeriodIndex(issue, freq="M") - (12 * history).astype(int)
                             ).to_timestamp(),
        "open_acc": open_acc, "total_acc": total_acc, "mort_acc": maybe(mortgages, 0.02),
        "revol_util": util, "revol_bal": balance, "total_rev_hi_lim": limit,
        "bc_util": maybe(bc_util, 0.02), "percent_bc_gt_75": maybe(
            np.round(np.clip(1.4 * bc_util - 45 + rng.normal(0, 15, n), 0, 100)), 0.02),
        "total_bc_limit": bc_limit, "bc_open_to_buy": maybe(
            np.round(bc_limit * np.clip(1 - bc_util / 100, 0, 1)), 0.02),
        "delinq_2yrs": delinq,
        "mths_since_last_delinq": np.where(delinq > 0, rng.integers(1, 25, n), np.where(
            late_ever, rng.integers(25, 84, n), np.nan)),
        "mths_since_last_major_derog": np.where(major, rng.integers(5, 90, n), np.nan),
        "acc_now_delinq": (rng.random(n) < 0.004) + zero,
        "pub_rec": records,
        "mths_since_last_record": np.where(records > 0, rng.integers(10, 118, n), np.nan),
        "pub_rec_bankruptcies": np.minimum(records, rng.integers(0, 2, n)),
        "tax_liens": np.where(records > 1, 1.0, 0.0),
        "collections_12_mths_ex_med": (rng.random(n) < 0.01) + zero,
        "chargeoff_within_12_mths": (rng.random(n) < 0.008) + zero,
        "tot_coll_amt": np.where(rng.random(n) < 0.14, np.round(rng.exponential(900, n)), 0),
        "num_accts_ever_120_pd": np.where(major, 1 + rng.poisson(0.5, n), 0).astype(float),
        "num_tl_90g_dpd_24m": (rng.random(n) < 0.05) * (delinq > 0) + zero,
        "num_tl_30dpd": (rng.random(n) < 0.004) + zero,
        "num_tl_120dpd_2m": (rng.random(n) < 0.002) + zero,
        "pct_tl_nvr_dlq": np.where(late_ever, np.round(100 - rng.exponential(9, n), 1).clip(30), 100),
        "inq_last_6mths": inquiries,
        "mths_since_recent_inq": np.where(inquiries > 0, rng.integers(0, 6, n), np.where(
            rng.random(n) < 0.8, rng.integers(6, 25, n), np.nan)),
        "acc_open_past_24mths": recent,
        "num_tl_op_past_12m": np.minimum(rng.binomial(recent.astype(int), 0.5), recent),
        "mo_sin_rcnt_tl": new_tl, "mo_sin_rcnt_rev_tl_op": new_tl + rng.integers(0, 14, n),
        "mths_since_recent_bc": maybe(new_tl + rng.integers(0, 30, n), 0.02),
        "mo_sin_old_rev_tl_op": old_rev,
        "mo_sin_old_il_acct": maybe(np.round(old_rev * rng.uniform(0.3, 1.1, n)), 0.03),
        "num_rev_accts": rev_accts, "num_op_rev_tl": op_rev, "num_actv_rev_tl": actv_rev,
        "num_rev_tl_bal_gt_0": actv_rev, "num_bc_tl": bc_tl, "num_bc_sats": bc_sats,
        "num_actv_bc_tl": actv_bc, "num_il_tl": np.clip(total_acc - rev_accts, 0, None),
        "num_sats": open_acc, "tot_cur_bal": tot_bal,
        "avg_cur_bal": np.round(tot_bal / open_acc),
        "tot_hi_cred_lim": np.round(limit + 1.3 * il_balance + 1.15 * mort_balance),
        "total_bal_ex_mort": np.round(balance + il_balance),
        "total_il_high_credit_limit": np.round(1.3 * il_balance),
    })
    df["delinq_amnt"] = np.where(df["acc_now_delinq"] > 0, np.round(rng.exponential(1500, n)), 0)
    numbers = df.select_dtypes("number").columns.drop("id")
    return df.astype({c: "float32" for c in numbers})
