"""Evaluación Polya (jurado LLM): comparación de 4 modelos por campo y por bloque.

Genera tablas CSV, resultados.json y figuras PNG (300 dpi).

CLI:
    python polya_campos_bloques.py --src carpeta_con_csv --out salida

Google Colab / Jupyter (subir los CSV a /content o montar Drive):
    !python polya_campos_bloques.py --src /content --out /content/salida
    # o bien, dentro de una celda:
    #   import sys; sys.argv = ["x", "--src", "/content", "--out", "/content/salida"]
    #   exec(open("polya_campos_bloques.py").read())

Archivos esperados en --src (se aceptan prefijos antes del nombre, p. ej. "abc-df_polya_sol.csv"):
    df_polya_sol.csv          -> gpt-6.1-sol   (define el conjunto de ejercicios)
    df_polya_luna.csv         -> gpt-6-luna
    df_gemma4_corregido_2.csv -> gemma4        (trae 298 filas; se filtra a las 158 de sol)
    df_polya_qwen.csv         -> qwen3.8
Los ejercicios descartados por el filtro se imprimen y quedan en tablas/ejercicios_descartados.csv.

Requisitos: pandas, numpy, scipy, matplotlib (todos vienen instalados en Colab).
"""
import sys, re, json, glob, os, itertools, argparse
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", default=".", help="carpeta con los df_polya_*.csv")
ap.add_argument("--out", default="salida", help="carpeta de salida")
ARGS, _ = ap.parse_known_args()   # parse_known_args: ignora los argumentos que agrega Jupyter
SRC, OUT = ARGS.src, ARGS.out
os.makedirs(f"{OUT}/tablas", exist_ok=True)
rng = np.random.default_rng(2026)

# =================================================================== 1. ANÁLISIS
MODELOS = {"gpt-6.1-sol": "df_polya_sol.csv", "gpt-6-luna": "df_polya_luna.csv",
           "gemma4": "df_polya_gemma.csv", "qwen3.8": "df_polya_qwen.csv"}
# Conjunto de referencia: solo se analizan los ejercicios de este archivo. Las filas de
# otros archivos que no estén aquí se descartan y se informan.
REFERENCIA = "gpt-6.1-sol"

def buscar(nombre):
    c = [p for p in glob.glob(os.path.join(SRC, "*.csv")) if os.path.basename(p).endswith(nombre)]
    if len(c) != 1:
        raise FileNotFoundError(f"{nombre}: {c}")
    return c[0]

# ---------------------------------------------------------------- definición de bloques
# (campo, puntaje máximo) ; los pasos se agregan aparte
BLOQUES = {
    "Comprensión del problema": [("descripcion_del_problema", 2), ("datos", 2), ("incognita", 2), ("condiciones", 2),
                    ("informacion_irrelevante", 2), ("informacion_redundante", 2), ("solucion_viable", 1)],
    "Concepción del plan": [("problema_similar", 1), ("propiedad_matematica", 1), ("heuristica", 1),
                            ("estrategia_de_solucion", 2)],
    "Ejecución del plan": [("pasos_descripcion", 1), ("pasos_resultado", 1)],
    "Visión retrospectiva": [("resultado_verificable", 1), ("solucion_alternativa", 1),
                             ("aplicacion_a_otro_problema", 1), ("utiliza_todos_los_datos", 2),
                             ("aplica_todas_las_condiciones", 2), ("reflexion_final", 1)],
}
CAMPOS = [(b, c, m) for b, l in BLOQUES.items() for c, m in l]
ETIQ = {"descripcion_del_problema": "Descripción del problema", "datos": "Datos", "incognita": "Incógnita",
        "condiciones": "Condiciones", "informacion_irrelevante": "Info. irrelevante",
        "informacion_redundante": "Info. redundante", "solucion_viable": "Solución viable",
        "problema_similar": "Problema similar", "propiedad_matematica": "Propiedad matemática",
        "heuristica": "Heurística", "estrategia_de_solucion": "Estrategia",
        "pasos_descripcion": "Pasos: descripción", "pasos_resultado": "Pasos: resultado",
        "resultado_verificable": "Resultado verificable", "solucion_alternativa": "Solución alternativa",
        "aplicacion_a_otro_problema": "Aplicación a otro problema",
        "utiliza_todos_los_datos": "Usa todos los datos",
        "aplica_todas_las_condiciones": "Aplica las condiciones", "reflexion_final": "Reflexión final"}

# ---------------------------------------------------------------- carga
def _clave(x):  # orden natural: 14, 14a, 14b, 15...
    m = re.match(r"(\d+)(.*)", str(x)); return (int(m.group(1)), m.group(2)) if m else (10**9, str(x))

_crudos = {mod: pd.read_csv(buscar(f), dtype={"Id_ejercicio": str}) for mod, f in MODELOS.items()}
for _d in _crudos.values():
    _d["Id_ejercicio"] = _d["Id_ejercicio"].str.strip()
_ref = set(_crudos[REFERENCIA]["Id_ejercicio"])
descartados = {}
for mod, _d in _crudos.items():
    _fuera = sorted(set(_d["Id_ejercicio"]) - _ref, key=_clave)
    _faltan = sorted(_ref - set(_d["Id_ejercicio"]), key=_clave)
    descartados[mod] = _fuera
    print(f"{mod}: {len(_d)} filas; se descartan {len(_fuera)} que no están en {REFERENCIA}"
          + (f"; FALTAN {len(_faltan)}: {_faltan}" if _faltan else ""))
    if _fuera: print("   descartados:", ", ".join(_fuera))
pd.DataFrame([(m, i) for m, l in descartados.items() for i in l], columns=["modelo", "Id_ejercicio"]).to_csv(
    f"{OUT}/tablas/ejercicios_descartados.csv", index=False)

raw, pasos_largos = {}, []
for mod, d in _crudos.items():
    d = d[d["Id_ejercicio"].isin(_ref)].copy()
    d["Id_ejercicio"] = d["Id_ejercicio"].astype(int)   # tras el filtro todos los ids son numéricos
    d = d.set_index("Id_ejercicio")
    raw[mod] = d
    pcols = sorted({int(m.group(1)) for c in d.columns if (m := re.match(r"paso(\d+)_descripcion_score", c))})
    for i, r in d.iterrows():
        n_sol = len(re.findall(r'"id_paso"', str(r["SolGen_Polya_JSON"])))
        ks = [k for k in pcols if pd.notna(r.get(f"paso{k}_descripcion_score")) or pd.notna(r.get(f"paso{k}_resultado_score"))]
        n = max(ks) if ks else 0
        for k in ks:
            pasos_largos.append(dict(modelo=mod, Id_ejercicio=i, paso=k, n_pasos=n, n_pasos_solucion=n_sol,
                                     desc=r.get(f"paso{k}_descripcion_score"), res=r.get(f"paso{k}_resultado_score")))
pasos = pd.DataFrame(pasos_largos)
pasos["posicion"] = np.where(pasos.paso == 1, "Primero", np.where(pasos.paso == pasos.n_pasos, "Último", "Intermedio"))
pasos.to_csv(f"{OUT}/tablas/pasos_largo.csv", index=False)

# agregación de pasos por ejercicio
agg = pasos.groupby(["modelo", "Id_ejercicio"]).agg(
    pasos_descripcion=("desc", "mean"), pasos_resultado=("res", "mean"), n_pasos=("n_pasos", "max"),
    n_pasos_solucion=("n_pasos_solucion", "max"),
    desc_todos=("desc", lambda s: float((s.dropna() == 1).all())),
    res_todos=("res", lambda s: float((s.dropna() == 1).all())),
    n_fallas=("desc", lambda s: 0)).reset_index()
fallas = pasos.assign(f=lambda x: (x.desc == 0).astype(int) + (x.res == 0).astype(int)).groupby(["modelo", "Id_ejercicio"]).f.sum()
agg["n_fallas"] = fallas.values
agg["todos_correctos"] = ((agg.desc_todos == 1) & (agg.res_todos == 1)).astype(float)

# tabla larga normalizada: (modelo, ejercicio, bloque, campo, puntaje bruto, normalizado)
filas = []
for mod, d in raw.items():
    a = agg[agg.modelo == mod].set_index("Id_ejercicio")
    for i, r in d.iterrows():
        for b, c, m in CAMPOS:
            v = a.loc[i, c] if c.startswith("pasos_") and i in a.index else r.get(f"{c}_score", np.nan)
            filas.append(dict(modelo=mod, Id_ejercicio=i, Tipo=r["Tipo"], bloque=b, campo=c, max=m,
                              bruto=v, norm=v / m if pd.notna(v) else np.nan))
L = pd.DataFrame(filas)
L["Tipo"] = L.Tipo.str.replace(r"\s*\n\s*", " ", regex=True).str.strip()

# ejercicios con evaluación completa de los 4 modelos (comprensión no nula en todos)
eval_ok = L[L.campo == "datos"].pivot(index="Id_ejercicio", columns="modelo", values="bruto").notna().all(axis=1)
IDS = sorted(eval_ok[eval_ok].index)
excl = {m: sorted(set(raw[m].index) - set(raw[m][raw[m]["datos_score"].notna()].index)) for m in MODELOS}
LC = L[L.Id_ejercicio.isin(IDS)].copy()
MODS = list(MODELOS)

# ---------------------------------------------------------------- agregaciones por bloque
W = LC.pivot_table(index=["Id_ejercicio", "modelo"], columns="campo", values="norm")
B = LC.pivot_table(index=["Id_ejercicio", "modelo"], columns="campo", values="bruto")
blk = pd.DataFrame(index=W.index)
blk_pts = pd.DataFrame(index=W.index)
blk_max = pd.DataFrame(index=W.index)
for b, l in BLOQUES.items():
    cs = [c for c, _ in l]
    blk[b] = W[cs].mean(axis=1)                                     # A: media de campos normalizados
    mx = pd.Series({c: m for c, m in l})
    blk_pts[b] = B[cs].sum(axis=1) / B[cs].notna().mul(mx).sum(axis=1)  # B: puntos / máximo
    blk_max[b] = (W[cs] == 1).mean(axis=1)                          # C: % de campos al máximo
blk["Global (media de bloques)"] = blk[list(BLOQUES)].mean(axis=1)
blk["Global (media de campos)"] = W[[c for _, c, _ in CAMPOS]].mean(axis=1)
blk_pts["Global"] = B.sum(axis=1) / B.notna().mul(pd.Series({c: m for _, c, m in CAMPOS})).sum(axis=1)
blk_max["Global"] = (W[[c for _, c, _ in CAMPOS]] == 1).mean(axis=1)
blk = blk.reset_index(); blk_pts = blk_pts.reset_index(); blk_max = blk_max.reset_index()

# ---------------------------------------------------------------- estadística
def boot_ci(x, B_=4000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    idx = rng.integers(0, len(x), (B_, len(x)))
    m = x[idx].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj

def cochran_q(X):
    X = np.asarray(X, float); k = X.shape[1]; T = X.sum(0); Ri = X.sum(1); N = X.sum()
    den = k * N - (Ri ** 2).sum()
    if den == 0: return np.nan, 1.0
    Q = (k - 1) * (k * (T ** 2).sum() - N ** 2) / den
    return Q, stats.chi2.sf(Q, k - 1)

def comparar(tabla):
    """tabla: filas=ejercicios, columnas=modelos (valores 0-1). Devuelve global + pares."""
    t = tabla.dropna()
    n, k = t.shape
    binario = set(np.unique(t.values)) <= {0, 1}
    res = dict(n=n, binario=binario)
    if (t.nunique(axis=1) > 1).sum() == 0:
        res.update(prueba="—", estad=np.nan, p=1.0, W=0.0)
    elif binario:
        Q, p = cochran_q(t.values); res.update(prueba="Q de Cochran", estad=Q, p=p, W=np.nan)
    else:
        ch, p = stats.friedmanchisquare(*[t[c] for c in t]); res.update(prueba="Friedman", estad=ch, p=p, W=ch / (n * (k - 1)))
    pares = []
    for a, b in itertools.combinations(t.columns, 2):
        d = t[a] - t[b]
        if (d != 0).sum() == 0: p = 1.0
        elif binario:
            n01 = int(((t[a] == 1) & (t[b] == 0)).sum()); n10 = int(((t[a] == 0) & (t[b] == 1)).sum())
            p = stats.binomtest(n01, n01 + n10, 0.5).pvalue
        else:
            p = stats.wilcoxon(t[a], t[b], zero_method="wilcox").pvalue
        # correlación rank-biserial pareada (signo: a > b positivo)
        dd = d[d != 0]
        if len(dd):
            rk = stats.rankdata(dd.abs()); rrb = (rk[dd > 0].sum() - rk[dd < 0].sum()) / rk.sum()
        else: rrb = 0.0
        pares.append(dict(a=a, b=b, dif=d.mean(), a_gana=int((d > 0).sum()), b_gana=int((d < 0).sum()),
                          empates=int((d == 0).sum()), p=p, r_rb=rrb))
    pares = pd.DataFrame(pares); pares["p_holm"] = holm(pares.p)
    return res, pares

def letras_cld(medias, pares, alfa=0.05):
    """Letras de grupos compactos (modelos que comparten letra no difieren)."""
    sig = {(r.a, r.b): r.p_holm < alfa for r in pares.itertuples()}
    sig.update({(b, a): v for (a, b), v in list(sig.items())})
    # algoritmo simple: maximal cliques de "no difieren"
    nodos = list(medias.sort_values(ascending=False).index); cliques = []
    for size in range(len(nodos), 0, -1):
        for comb in itertools.combinations(nodos, size):
            if all(not sig.get((x, y), False) for x, y in itertools.combinations(comb, 2)):
                if not any(set(comb) <= set(c) for c in cliques): cliques.append(comb)
    cliques.sort(key=lambda c: -max(medias[x] for x in c))
    let = {m: "" for m in nodos}
    for j, c in enumerate(cliques):
        for m in c: let[m] += "abcdefgh"[j]
    return let

res_campos, pares_campos = [], []
for b, c, m in CAMPOS:
    t = LC[LC.campo == c].pivot(index="Id_ejercicio", columns="modelo", values="norm")[MODS]
    r, p = comparar(t)
    med = t.mean()
    let = letras_cld(med, p)
    for mod in MODS:
        ci = boot_ci(t[mod])
        dist = LC[(LC.campo == c) & (LC.modelo == mod)].bruto.value_counts(normalize=True)
        res_campos.append(dict(bloque=b, campo=c, etiqueta=ETIQ[c], max=m, modelo=mod, n=int(t[mod].notna().sum()),
                               media=med[mod], ic_inf=ci[0], ic_sup=ci[1], mediana=t[mod].median(),
                               p_max=(t[mod] == 1).mean(), p_cero=(t[mod] == 0).mean(), grupo=let[mod],
                               prueba=r["prueba"], estad=r["estad"], p=r["p"], W=r["W"]))
    p.insert(0, "campo", c); p.insert(0, "bloque", b); pares_campos.append(p)
RC = pd.DataFrame(res_campos); PC = pd.concat(pares_campos)
RC.to_csv(f"{OUT}/tablas/campos_resumen.csv", index=False); PC.to_csv(f"{OUT}/tablas/campos_pares.csv", index=False)

def resumir_bloques(df, nombre):
    out, prs = [], []
    for col in [c for c in df.columns if c not in ("Id_ejercicio", "modelo")]:
        t = df.pivot(index="Id_ejercicio", columns="modelo", values=col)[MODS]
        r, p = comparar(t); med = t.mean(); let = letras_cld(med, p)
        rk = t.rank(axis=1, ascending=False).mean()
        for mod in MODS:
            ci = boot_ci(t[mod])
            out.append(dict(agregacion=nombre, bloque=col, modelo=mod, media=med[mod], ic_inf=ci[0], ic_sup=ci[1],
                            mediana=t[mod].median(), q1=t[mod].quantile(.25), q3=t[mod].quantile(.75),
                            rango_medio=rk[mod], grupo=let[mod], prueba=r["prueba"], estad=r["estad"], p=r["p"], W=r["W"]))
        p.insert(0, "bloque", col); p.insert(0, "agregacion", nombre); prs.append(p)
    return pd.DataFrame(out), pd.concat(prs)
RB_A, PB_A = resumir_bloques(blk, "A · media de campos normalizados")
RB_B, PB_B = resumir_bloques(blk_pts, "B · puntos sobre máximo")
RB_C, PB_C = resumir_bloques(blk_max, "C · % de campos con puntaje máximo")
RB = pd.concat([RB_A, RB_B, RB_C]); PB = pd.concat([PB_A, PB_B, PB_C])
RB.to_csv(f"{OUT}/tablas/bloques_resumen.csv", index=False); PB.to_csv(f"{OUT}/tablas/bloques_pares.csv", index=False)
blk.to_csv(f"{OUT}/tablas/bloques_por_ejercicio.csv", index=False)

# ---------------------------------------------------------------- pasos
ag = agg[agg.Id_ejercicio.isin(IDS)]
res_pasos = ag.groupby("modelo").agg(pasos_medios=("n_pasos", "mean"), pasos_mediana=("n_pasos", "median"),
                                     pasos_min=("n_pasos", "min"), pasos_max=("n_pasos", "max"),
                                     todos_correctos=("todos_correctos", "mean"), desc_todos=("desc_todos", "mean"),
                                     res_todos=("res_todos", "mean"), fallas_medias=("n_fallas", "mean")).reindex(MODS)
pc = pasos[pasos.Id_ejercicio.isin(IDS)]
res_pasos["pasos_evaluados"] = pc.groupby("modelo").size().reindex(MODS)
res_pasos["acierto_desc_por_paso"] = pc.groupby("modelo").desc.mean().reindex(MODS)
res_pasos["acierto_res_por_paso"] = pc.groupby("modelo").res.mean().reindex(MODS)
res_pasos["coincide_n_pasos_json"] = (ag.n_pasos == ag.n_pasos_solucion).groupby(ag.modelo).mean().reindex(MODS)
res_pasos.to_csv(f"{OUT}/tablas/pasos_resumen.csv")
t_todos = ag.pivot(index="Id_ejercicio", columns="modelo", values="todos_correctos")[MODS]
rq_todos, pq_todos = comparar(t_todos); pq_todos.to_csv(f"{OUT}/tablas/pasos_todos_correctos_pares.csv", index=False)
t_np = ag.pivot(index="Id_ejercicio", columns="modelo", values="n_pasos")[MODS]
fr_np = stats.friedmanchisquare(*[t_np[c] for c in MODS])
pos = pc.melt(id_vars=["modelo", "posicion"], value_vars=["desc", "res"], var_name="parte").groupby(
    ["modelo", "posicion", "parte"]).value.agg(["mean", "count"]).reset_index()
pos.to_csv(f"{OUT}/tablas/pasos_por_posicion.csv", index=False)
pk = pc.assign(k=pc.paso.clip(upper=7)).groupby(["modelo", "k"]).agg(desc=("desc", "mean"), res=("res", "mean"),
                                                                     n=("res", "size")).reset_index()
pk.to_csv(f"{OUT}/tablas/pasos_por_indice.csv", index=False)
# tasa de error por paso según cantidad de pasos de la solución
pc2 = pc.assign(fallo=((pc.desc == 0) | (pc.res == 0)).astype(float),
                tramo=pd.cut(pc.n_pasos, [0, 3, 4, 5, 6, 99], labels=["≤3", "4", "5", "6", "≥7"]))
falla_n = pc2.groupby(["modelo", "tramo"], observed=True).fallo.agg(["mean", "count"]).reset_index()
falla_n.to_csv(f"{OUT}/tablas/fallas_por_n_pasos.csv", index=False)

# ---------------------------------------------------------------- descomposición de varianza (global)
g = blk.pivot(index="Id_ejercicio", columns="modelo", values="Global (media de bloques)")[MODS]
gm = g.values.mean(); n_, k_ = g.shape
ss_mod = n_ * ((g.mean(axis=0) - gm) ** 2).sum(); ss_ej = k_ * ((g.mean(axis=1) - gm) ** 2).sum()
ss_tot = ((g.values - gm) ** 2).sum(); ss_res = ss_tot - ss_mod - ss_ej
varianza = dict(modelo=ss_mod / ss_tot, ejercicio=ss_ej / ss_tot, residual=ss_res / ss_tot)
# ganadores por ejercicio
gan = g.apply(lambda r: r[r == r.max()].index.tolist(), axis=1)
ganadas = {m: sum(m in x for x in gan) for m in MODS}
ganadas_solo = {m: sum(x == [m] for x in gan) for m in MODS}
ultimo = {m: sum(m in x for x in g.apply(lambda r: r[r == r.min()].index.tolist(), axis=1)) for m in MODS}
# correlaciones entre bloques (Spearman) por modelo
corr_bloques = {m: blk[blk.modelo == m][list(BLOQUES)].corr("spearman").round(2) for m in MODS}
# correlación entre modelos del puntaje global por ejercicio (¿los mismos ejercicios son difíciles?)
corr_modelos = g.corr("spearman").round(2)
corr_modelos.to_csv(f"{OUT}/tablas/correlacion_global_entre_modelos.csv")

# ---------------------------------------------------------------- por tipo de ejercicio
tipo = LC[["Id_ejercicio", "Tipo"]].drop_duplicates().set_index("Id_ejercicio").Tipo
bt = blk.assign(Tipo=blk.Id_ejercicio.map(tipo))
por_tipo = bt.groupby(["Tipo", "modelo"])["Global (media de bloques)"].mean().unstack()[MODS]
por_tipo["n"] = bt.groupby("Tipo").Id_ejercicio.nunique()
por_tipo = por_tipo.sort_values("n", ascending=False)
por_tipo.to_csv(f"{OUT}/tablas/global_por_tipo.csv")

# ---------------------------------------------------------------- longitud
pal = {m: raw[m]["SolGen_Polya_JSON"].reindex(IDS).fillna("").str.split().str.len() for m in MODS}
lon = pd.DataFrame(pal)
lon_res = pd.DataFrame({"palabras_media": lon.mean(), "rho_dentro_modelo": [stats.spearmanr(lon[m], g[m]).statistic for m in MODS]}, index=MODS)
# rho residual: quitar efecto modelo y ejercicio (doble centrado)
def dc(x): return x - x.mean(axis=0) - x.mean(axis=1).values[:, None] + x.values.mean()
rho_res = stats.spearmanr(dc(lon[MODS]).values.ravel(), dc(g).values.ravel()).statistic

# ---------------------------------------------------------------- disponibles por modelo (robustez)
disp = []
for mod in MODS:
    full = L[(L.modelo == mod)]
    ok = full[full.campo == "datos"].dropna(subset=["bruto"]).Id_ejercicio
    w = full[full.Id_ejercicio.isin(ok)].pivot_table(index="Id_ejercicio", columns="campo", values="norm")
    gb = np.mean([w[[c for c, _ in l]].mean(axis=1) for l in BLOQUES.values()], axis=0)
    disp.append(dict(modelo=mod, n=len(ok), global_disponibles=gb.mean(),
                     global_140=g[mod].mean()))
disp = pd.DataFrame(disp)

# ---------------------------------------------------------------- volcado para figuras / tablero
json.dump(dict(
    modelos=MODS, n=len(IDS), ids=IDS, excluidos=excl,
    bloques={b: [c for c, _ in l] for b, l in BLOQUES.items()}, etiquetas=ETIQ,
    maximos={c: m for _, c, m in CAMPOS},
    campos=RC.replace({np.nan: None}).to_dict("records"),
    pares_campos=PC.replace({np.nan: None}).to_dict("records"),
    bloques_res=RB.replace({np.nan: None}).to_dict("records"),
    pares_bloques=PB.replace({np.nan: None}).to_dict("records"),
    valores={mod: {c: LC[(LC.modelo == mod) & (LC.campo == c)].sort_values("Id_ejercicio").norm.round(4).tolist()
                   for _, c, _ in CAMPOS} for mod in MODS},
    brutos={mod: {c: LC[(LC.modelo == mod) & (LC.campo == c)].bruto.value_counts().to_dict()
                  for _, c, _ in CAMPOS} for mod in MODS},
    bloques_val={mod: {col: blk[blk.modelo == mod].sort_values("Id_ejercicio")[col].round(4).tolist()
                       for col in blk.columns if col not in ("Id_ejercicio", "modelo")} for mod in MODS},
    pasos=res_pasos.reset_index().replace({np.nan: None}).to_dict("records"),
    pasos_n={mod: t_np[mod].tolist() for mod in MODS},
    friedman_npasos=dict(chi2=fr_np.statistic, p=fr_np.pvalue),
    todos_pares=pq_todos.to_dict("records"), todos_test=rq_todos,
    pasos_posicion=pos.to_dict("records"), pasos_indice=pk.to_dict("records"),
    fallas_n=falla_n.astype({"tramo": str}).to_dict("records"),
    varianza=varianza, ganadas=ganadas, ganadas_solo=ganadas_solo, ultimo=ultimo,
    corr_bloques={m: v.to_dict() for m, v in corr_bloques.items()}, corr_modelos=corr_modelos.to_dict(),
    por_tipo=por_tipo.reset_index().to_dict("records"),
    longitud=lon_res.reset_index().to_dict("records"), rho_residual=rho_res,
    disponibles=disp.to_dict("records"),
), open(f"{OUT}/resultados.json", "w", encoding="utf-8"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("Análisis listo:", len(IDS), "ejercicios en común")


# =================================================================== 2. FIGURAS
FIG = f"{OUT}/figuras"; os.makedirs(FIG, exist_ok=True)
R = json.load(open(f"{OUT}/resultados.json", encoding="utf-8"))
MODS = R["modelos"]; ET = R["etiquetas"]; BLQ = R["bloques"]
COL = {"gpt-6.1-sol": "#2a78d6", "gpt-6-luna": "#eb6834", "gemma4": "#1baf7a", "qwen3.8": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
C = pd.DataFrame(R["campos"]); BR = pd.DataFrame(R["bloques_res"])
N = R["n"]

def guardar(fig, nombre):
    fig.savefig(f"{FIG}/{nombre}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def leyenda(fig, y=1.0):
    fig.legend(handles=[Patch(facecolor=COL[m], label=m) for m in MODS], loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, y))

def cajas(ax, datos, posiciones, colores, ancho=0.18):
    bp = ax.boxplot(datos, positions=posiciones, widths=ancho, patch_artist=True, showfliers=True, whis=1.5,
                    medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2, lw=.8),
                    capprops=dict(color=INK2, lw=.8), flierprops=dict(marker="o", ms=2.5, mfc="none", mec=INK2, alpha=.5))
    for p, c in zip(bp["boxes"], colores):
        p.set_facecolor(c); p.set_alpha(.55); p.set_edgecolor(c); p.set_linewidth(1)
    for x, d, c in zip(posiciones, datos, colores):
        d = np.asarray(d, float); d = d[~np.isnan(d)]
        ax.plot(x, d.mean(), marker="D", ms=5, mfc="white", mec=c, mew=1.6, zorder=5)

# --------------------------------------------------------------- 1. boxplots por campo, una fila por bloque
fig, axs = plt.subplots(4, 1, figsize=(13, 14), gridspec_kw=dict(hspace=.55))
for ax, (b, campos) in zip(axs, BLQ.items()):
    for j, c in enumerate(campos):
        pos = [j + (i - 1.5) * .2 for i in range(4)]
        cajas(ax, [R["valores"][m][c] for m in MODS], pos, [COL[m] for m in MODS])
        for i, m in enumerate(MODS):
            g = C[(C.campo == c) & (C.modelo == m)].grupo.iloc[0]
            ax.text(pos[i], 1.07, g, ha="center", va="bottom", fontsize=7, color=INK2)
        if j: ax.axvline(j - .5, color=GRID, lw=.8)
    ax.set_xticks(range(len(campos))); ax.set_xticklabels([ET[c] for c in campos])
    ax.set_xlim(-.6, len(campos) - .4); ax.set_ylim(-.06, 1.18); ax.set_yticks([0, .5, 1])
    ax.set_ylabel("Puntaje (0–1)"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_title(b, loc="left", fontweight="bold", color=INK, fontsize=11)
leyenda(fig, .925)
fig.suptitle(f"Puntaje normalizado por campo de Polya ({N} ejercicios). Rombo = media; letras = grupos (Holm, α = 0,05)",
             y=.94, fontsize=11, color=INK)
guardar(fig, "01_boxplots_campos")

# una figura por bloque (para insertar por separado)
for b, campos in BLQ.items():
    fig, ax = plt.subplots(figsize=(max(5, 1.7 * len(campos)), 3.6))
    for j, c in enumerate(campos):
        pos = [j + (i - 1.5) * .2 for i in range(4)]
        cajas(ax, [R["valores"][m][c] for m in MODS], pos, [COL[m] for m in MODS])
        for i, m in enumerate(MODS):
            ax.text(pos[i], 1.07, C[(C.campo == c) & (C.modelo == m)].grupo.iloc[0], ha="center", fontsize=7, color=INK2)
        if j: ax.axvline(j - .5, color=GRID, lw=.8)
    ax.set_xticks(range(len(campos))); ax.set_xticklabels([ET[c] for c in campos], rotation=15 if len(campos) > 5 else 0)
    ax.set_xlim(-.6, len(campos) - .4); ax.set_ylim(-.06, 1.18); ax.set_yticks([0, .5, 1]); ax.set_ylabel("Puntaje (0–1)")
    ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_title(b, loc="left", fontweight="bold")
    ax.legend(handles=[Patch(facecolor=COL[m], label=m) for m in MODS], ncol=4, frameon=False, loc="lower left",
              bbox_to_anchor=(0, -.32), fontsize=8)
    guardar(fig, "01_boxplots_" + b.split()[0].lower())

# --------------------------------------------------------------- 2. distribución de puntajes brutos (apiladas)
TON = {0: "#b7d3f6", 1: "#5598e7", 2: "#184f95"}
campos = [c for cs in BLQ.values() for c in cs if not c.startswith("pasos")]
fig = plt.figure(figsize=(10, 12)); labels = []
for c in campos:
    for m in MODS: labels.append((c, m))
ypos = []; yy = 0
for c in campos:
    for m in MODS: ypos.append(yy); yy += 1
    yy += .8
ypos = np.array(ypos)
ax = fig.add_axes([0.22, 0.04, 0.72, 0.88])
for (c, m), yv in zip(labels, ypos):
    mx = R["maximos"][c]; cnt = R["brutos"][m][c]; tot = sum(cnt.values())
    left = 0
    for v in range(mx + 1):
        f = cnt.get(str(float(v)), cnt.get(str(v), 0)) / tot
        col = TON[0] if v == 0 else (TON[2] if v == mx else TON[1])
        ax.barh(yv, f, left=left, color=col, height=.8, edgecolor="white", lw=1)
        left += f
    ax.plot(-.012, yv, "s", color=COL[m], ms=5, clip_on=False)
ax.set_yticks(ypos[::4] + 1.5)
ax.set_yticklabels([ET[c] for c in campos]); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); ax.tick_params(axis="y", length=0, pad=10)
ax.legend(handles=[Patch(color=TON[0], label="0 (mínimo)"), Patch(color=TON[1], label="1 (intermedio, escalas 0–2)"),
                   Patch(color=TON[2], label="máximo")] + [Patch(color=COL[m], label=m) for m in MODS],
          ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.0), fontsize=8)
ax.set_title(f"Distribución de puntajes del jurado por campo (filas: {', '.join(MODS)})", pad=40, fontsize=11)
guardar(fig, "02_distribucion_puntajes")

# --------------------------------------------------------------- 3. boxplots por bloque (agregación A) + global
cols = list(BLQ) + ["Global (media de bloques)"]
A = BR[BR.agregacion.str.startswith("A")]
fig, ax = plt.subplots(figsize=(11, 4.2))
for j, b in enumerate(cols):
    pos = [j + (i - 1.5) * .2 for i in range(4)]
    cajas(ax, [R["bloques_val"][m][b] for m in MODS], pos, [COL[m] for m in MODS])
    for i, m in enumerate(MODS):
        ax.text(pos[i], 1.04, A[(A.bloque == b) & (A.modelo == m)].grupo.iloc[0], ha="center", fontsize=8, color=INK2)
    if j: ax.axvline(j - .5, color=GRID, lw=.8)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace(" (media de bloques)", "") for c in cols])
ax.set_ylim(-.02, 1.1); ax.set_ylabel("Puntaje del bloque (0–1)"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
ax.legend(handles=[Patch(facecolor=COL[m], label=m) for m in MODS], ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.06))
ax.set_title("Puntaje por bloque: media de campos normalizados por ejercicio", pad=48, loc="left")
guardar(fig, "03_boxplots_bloques")

# --------------------------------------------------------------- 4. medias por bloque con IC 95 %
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, m in enumerate(MODS):
    d = A[A.modelo == m].set_index("bloque").loc[cols]
    yv = np.arange(len(cols)) + (i - 1.5) * .17
    ax.errorbar(d.media, yv, xerr=[d.media - d.ic_inf, d.ic_sup - d.media], fmt="o", color=COL[m], ms=6, capsize=0, lw=1.6, label=m)
ax.set_yticks(range(len(cols))); ax.set_yticklabels([c.replace(" (media de bloques)", "") for c in cols]); ax.invert_yaxis()
ax.grid(axis="x", color=GRID, lw=.6); ax.set_xlabel("Media (IC 95 % bootstrap)")
ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0))
guardar(fig, "04_medias_bloques_ic")

# --------------------------------------------------------------- 5. heatmap campos × modelos
camp = [c for cs in BLQ.values() for c in cs]
M = C.pivot(index="campo", columns="modelo", values="media").loc[camp, MODS]
G = C.pivot(index="campo", columns="modelo", values="grupo").loc[camp, MODS]
fig, ax = plt.subplots(figsize=(6.5, 9))
im = ax.imshow(M.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f7f6f2", "#86b6ef", "#184f95"]), vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(4):
        v = M.values[i, j]
        ax.text(j, i, f"{v:.2f}\n{G.values[i, j]}", ha="center", va="center", fontsize=7.5, color="white" if v > .6 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels(MODS); ax.xaxis.tick_top()
ax.set_yticks(range(len(camp))); ax.set_yticklabels([ET[c] for c in camp])
acc = 0
for b, cs in BLQ.items():
    acc += len(cs)
    if acc < len(camp): ax.axhline(acc - .5, color="white", lw=3)
    ax.text(4.0, acc - len(cs) / 2 - .5, b, rotation=-90, va="center", fontsize=8, color=INK2)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
guardar(fig, "05_heatmap_campos")

# --------------------------------------------------------------- 6. pasos
P = pd.DataFrame(R["pasos"]).set_index("modelo").loc[MODS]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(wspace=.35))
ax = axs[0]
cajas(ax, [R["pasos_n"][m] for m in MODS], range(4), [COL[m] for m in MODS], ancho=.55)
ax.set_xticks(range(4)); ax.set_xticklabels(MODS, rotation=15); ax.set_ylabel("Pasos por solución")
ax.set_title("Cantidad de pasos", loc="left"); ax.grid(axis="y", color=GRID, lw=.6)
ax = axs[1]
for i, m in enumerate(MODS):
    for k, (col, lab) in enumerate([("todos_correctos", "Todos los pasos"), ("desc_todos", "Todas las descripciones"), ("res_todos", "Todos los resultados")]):
        ax.plot(P.loc[m, col], k + (i - 1.5) * .15, 'o', color=COL[m], ms=8)
ax.set_yticks(range(3)); ax.set_yticklabels(["Todos los pasos\ncorrectos", "Todas las\ndescripciones", "Todos los\nresultados"])
ax.invert_yaxis(); ax.set_xlim(.6, 1); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set_title("Soluciones sin errores en pasos", loc="left"); ax.grid(axis="x", color=GRID, lw=.6); ax.set_xlim(.75, 1.0)
ax = axs[2]
pp = pd.DataFrame(R["pasos_posicion"])
pp = pp.groupby(["modelo", "posicion"])["mean"].mean().unstack().loc[MODS, ["Primero", "Intermedio", "Último"]]
for i, m in enumerate(MODS):
    ax.plot(range(3), 1 - pp.loc[m], marker="o", color=COL[m], lw=2, ms=6, label=m)
ax.set_xticks(range(3)); ax.set_xticklabels(["Primer paso", "Intermedios", "Último paso"])
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0)); ax.set_ylabel("Tasa de error (desc. y resultado)")
ax.set_title("Errores según posición del paso", loc="left"); ax.grid(axis="y", color=GRID, lw=.6)
fig.legend(handles=[Patch(facecolor=COL[m], label=m) for m in MODS], ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.08))
guardar(fig, "06_pasos")

# --------------------------------------------------------------- 7. sensibilidad a la agregación (global)
ag = [("A · media de campos normalizados", "Global (media de bloques)", "Media de bloques"),
      ("A · media de campos normalizados", "Global (media de campos)", "Media de campos"),
      ("B · puntos sobre máximo", "Global", "Puntos / máximo"),
      ("C · % de campos con puntaje máximo", "Global", "% campos al máximo")]
fig, ax = plt.subplots(figsize=(8, 3.4))
for k, (a, b, lab) in enumerate(ag):
    d = BR[(BR.agregacion == a) & (BR.bloque == b)].set_index("modelo")
    for i, m in enumerate(MODS):
        ax.errorbar(d.loc[m, "media"], k + (i - 1.5) * .15, xerr=[[d.loc[m, "media"] - d.loc[m, "ic_inf"]], [d.loc[m, "ic_sup"] - d.loc[m, "media"]]],
                    fmt="o", color=COL[m], ms=6, lw=1.5, label=m if k == 0 else None)
ax.set_yticks(range(4)); ax.set_yticklabels([x[2] for x in ag]); ax.invert_yaxis(); ax.grid(axis="x", color=GRID, lw=.6)
ax.set_xlabel("Puntaje global (IC 95 %)"); ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0))
guardar(fig, "07_sensibilidad_agregacion")

# --------------------------------------------------------------- 8. global por tipo de ejercicio
T = pd.DataFrame(R["por_tipo"]).set_index("Tipo")
T = T.assign(prom=T[MODS].mean(axis=1)).sort_values("prom")
fig, ax = plt.subplots(figsize=(8, 9))
for i, m in enumerate(MODS):
    ax.scatter(T[m], range(len(T)), color=COL[m], s=28, label=m, zorder=3, edgecolor="white", lw=.8)
for k, (_, r) in enumerate(T.iterrows()):
    ax.plot([r[MODS].min(), r[MODS].max()], [k, k], color=GRID, lw=2, zorder=1)
ax.set_yticks(range(len(T))); ax.set_yticklabels([f"{t}  (n={int(n)})" for t, n in zip(T.index, T.n)], fontsize=8)
ax.grid(axis="x", color=GRID, lw=.6); ax.set_xlabel("Puntaje global medio"); ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.4, 1.0))
guardar(fig, "08_global_por_tipo")

# --------------------------------------------------------------- 9. radar de bloques
ang = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist(); ang += ang[:1]
fig = plt.figure(figsize=(5.5, 5.5)); ax = fig.add_subplot(polar=True)
for m in MODS:
    v = A[A.modelo == m].set_index("bloque").loc[list(BLQ), "media"].tolist(); v += v[:1]
    ax.plot(ang, v, color=COL[m], lw=2, label=m); ax.fill(ang, v, color=COL[m], alpha=.06)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(list(BLQ)); ax.set_ylim(.4, 1); ax.set_yticks([.5, .7, .9])
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.06), ncol=2)
guardar(fig, "09_radar_bloques")
print("Figuras PNG en", FIG)
