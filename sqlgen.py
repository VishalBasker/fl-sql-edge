"""Builds the SQL for stats, normalization, training gradients and evaluation."""
def linear_term(features, norm=None):
    parts = ["$w0"]
    for i, f in enumerate(features, 1):
        x = f if norm is None else f"(({f} - {float(norm[f][0])!r}) / {float(norm[f][1])!r})"
        parts.append(f"$w{i} * {x}")
    return " + ".join(parts)


def gradient_query(features, label, source, sample_pct=None, seed=0,
                   sample_method="system"):
    sample = (f" USING SAMPLE {sample_pct}% ({sample_method}, {seed})"
              if sample_pct else "")
    grads = [f"AVG(p - {label}) AS g0"]
    grads += [f"AVG((p - {label}) * {f}) AS g{i}" for i, f in enumerate(features, 1)]
    return f"""
        WITH scored AS (
            SELECT *, 1 / (1 + EXP(-({linear_term(features)}))) AS p
            FROM {source}{sample}
        )
        SELECT COUNT(*) AS n,
               {', '.join(grads)},
               AVG(-({label} * LN(GREATEST(p, 1e-12))
                     + (1 - {label}) * LN(GREATEST(1 - p, 1e-12)))) AS loss
        FROM scored"""


def stats_query(features, source):
    cols = []
    for f in features:
        cols += [f"SUM({f}) AS s_{f}", f"SUM({f} * {f}) AS ss_{f}"]
    return f"SELECT COUNT(*) AS n, {', '.join(cols)} FROM {source}"


def normalized_view(features, label, norm, source="readings", name="train_view"):
    cols = [f"({f} - {float(norm[f][0])!r}) / {float(norm[f][1])!r} AS {f}" for f in features]
    return f"CREATE OR REPLACE VIEW {name} AS SELECT {', '.join(cols)}, {label} FROM {source}"


def eval_query(features, label, norm, source):
    return f"""
        WITH pred AS (
            SELECT {label} AS y,
                   CASE WHEN 1 / (1 + EXP(-({linear_term(features, norm)}))) >= 0.5
                        THEN 1 ELSE 0 END AS yhat
            FROM {source}
        )
        SELECT COUNT(*) AS n,
               SUM(CASE WHEN y = 1 AND yhat = 1 THEN 1 ELSE 0 END) AS tp,
               SUM(CASE WHEN y = 0 AND yhat = 1 THEN 1 ELSE 0 END) AS fp,
               SUM(CASE WHEN y = 1 AND yhat = 0 THEN 1 ELSE 0 END) AS fn,
               SUM(CASE WHEN y = yhat THEN 1 ELSE 0 END) AS correct
        FROM pred"""
