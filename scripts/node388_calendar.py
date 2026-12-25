import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score as A
from scipy.stats import binomtest

d = pd.read_parquet("work/m100/388.parquet").sort_values("timestamp").reset_index(drop=True)
d = d[d.value.notna()].reset_index(drop=True)
t = d.timestamp.dt.tz_convert("Europe/Rome")
y = (d.value.astype(float) > 0).values
ix = np.where(y)[0]
on = [ix[0]] + [b for a, b in zip(ix[:-1], ix[1:]) if t[b] - t[a] > pd.Timedelta("6h")]
s = t[on]
print("onsets", len(on))
print("weekday", s.dt.day_name().value_counts().to_dict())
print("hour", s.dt.hour.value_counts().sort_index().to_dict())
tue = (s.dt.dayofweek == 1).sum()
print("Tuesday", tue, "p=", binomtest(int(tue), len(on), 1 / 7, alternative="greater").pvalue)
work = lambda q: (q.dt.dayofweek == 1) & q.dt.hour.between(7, 18)
w = work(s).sum()
base = work(t).mean()
print(
    "Tue 7-18h onsets",
    w,
    "base time share %.3f" % base,
    "p=",
    binomtest(int(w), len(on), base, alternative="greater").pvalue,
)
# month-by-month: any-Tuesday recurring?
print(s[s.dt.dayofweek == 1].dt.strftime("%Y-%m-%d %H:%M").tolist())
c = int(len(d) * 0.8)
cal = work(t).astype(int).values
print(
    "calendar-only detector: sample AUC all %.3f, test %.3f; fires on %.1f%% of time"
    % (A(y, cal), A(y[c:], cal[c:]), 100 * base)
)
