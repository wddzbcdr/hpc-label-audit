import re

p = "paper/main.tex"
s = open(p).read()
i = s.index(r"\section{What the Labels Mark}")
j = s.index(r"\section{Reporting Rules}")
head, body, tail = s[:i], s[i:j], s[j:]
# mark the planned results instead of the exploratory ones
hs = re.findall(r"^\\textbf\{([^{}]*?)\}", body, re.M)
pl = [h for h in hs if "(exploratory)" not in h]
print("planned:", pl)
for h in pl:
    body = body.replace("\\textbf{" + h + "}", "\\textbf{" + h.rstrip(".") + " (planned).}", 1)
body = body.replace(" (exploratory)", "")
head2 = head[head.index(r"\section{Data and Method}") :].replace(" (exploratory)", "")
head = head[: head.index(r"\section{Data and Method}")] + head2
x = r"We wrote the analysis plan before opening other nodes; analyses added later are marked \emph{exploratory}."
assert head.count(x) == 1
head = head.replace(
    x,
    r"We wrote the analysis plan before opening other nodes. Results that follow it are marked \emph{planned} in Sections~\ref{sec:labels} and~\ref{sec:scores}; every other result was added later and is exploratory, although we wrote down an expectation before most of them and report the ones that failed.",
)


# move secondary checks to an appendix
def cut(start, b):
    a = b.index("\\textbf{" + start)
    e = min(k for k in (b.find("\n\n", a),) if k > 0)
    return b[a:e].strip(), b[:a] + b[e:].lstrip("\n")


ap = []
for st in (
    "Other checks sometimes fire first",
    "For the power rule, what remains",
    "Untrained scores mostly find",
    "Long outages are not easier",
    "Existing checks do not predict",
    "Dropping shared events from training",
):
    t, body = cut(st, body)
    ap.append(t)
a = body.index(r"\begin{table}[t]\centering\footnotesize\caption{Isolated anomalous samples without a job")
e = body.index(r"\end{table}", a) + len(r"\end{table}")
tab = body[a:e]
body = body[:a] + body[e:].lstrip("\n")
body = body.replace(
    r"\textbf{The public job table misses jobs in 2020 and 2021.}",
    "\\subsection{Completeness of the Job Table and a Longer Test}\\label{sec:jobs}\n\\textbf{The public job table misses jobs in 2020 and 2021.}",
    1,
)
k = tail.index(r"\bibliographystyle")
appx = (
    "\\appendices\n\\section{Additional Checks}\\label{sec:app}\nAll results in this appendix are exploratory.\n\n"
    + "\n\n".join(ap[:3])
    + "\n\n"
    + tab
    + "\n\n"
    + "\n\n".join(ap[3:])
    + "\n\n"
)
s = head + re.sub(r"\n{3,}", "\n\n", body) + tail[:k] + appx + tail[k:]
open(p, "w").write(s)
