import json
import re
import pandas as pd
import os
import textstat
import language_tool_python

textstat.set_lang("es")

# Escala de complejidad Szigriszt-Pazos para evaluación de textos
ESCALA_SZIGRISZT_PAZOS = [
    (85, "Muy fácil", "Educación Primaria, Cómics. Pueden leerlo niños menores de 10 años"),
    (75, "Fácil", "Pueden leerlo niños de 11 años."),
    (65, "Algo Fácil", "Niños de más de 12 años pueden leerlo."),
    (50, "Normal", "Textos populares. Prensa general y deportiva."),
    (35, "Algo difícil", "Bachillerato. Textos de literatura y divulgación. Prensa especializada."),
    (15, "Difícil", "Textos técnicos y pedagógicos, de estudios universitarios."),
    (float("-inf"), "Muy difícil", "Nivel universitario, científico y filosófico."),
]

EJS_PATH = "outputs/"
INPUT_FILE = "dataset_ejs_polya_gpt-6.1-sol.csv"
OUTPUT_FILE = "resultados_eval_gramm_gpt-6.1-sol.csv"
BATCH_SIZE = 10 

def interpretar_szigriszt_pazos(puntaje: float) -> tuple[str, str]:
    """Devuelve (etiqueta, descripción) según la escala Szigriszt-Pazos."""
    for i, (limite, etiqueta, descripcion) in enumerate(ESCALA_SZIGRISZT_PAZOS):
        if (puntaje > limite) if i == 0 else (puntaje >= limite):
            return etiqueta, descripcion
    return ESCALA_SZIGRISZT_PAZOS[-1][1], ESCALA_SZIGRISZT_PAZOS[-1][2]



def check_grammar_szirgriszt(text):
    """Evalúa la gramática y complejidad textual usando métricas de textstat.
    
    Retorna un diccionario con:
    - szigriszt_pazos: puntuación de complejidad
    - escala_szigriszt: clasificación (Muy fácil, Fácil, Normal, etc.)
    - fernandez_huerta: métrica alternativa
    - gutierrez_polini: métrica alternativa
    - crawford: años de escolaridad estimados
    - calidad: evaluación general de legibilidad
    """
    
    if not text or not text.strip():
        return {
            "szigriszt_pazos": 0,
            "nivel": "Vacío",
            "mensaje": "El texto está vacío",
            "calidad": "CRÍTICO",
        }

    try:
        szigriszt_score = textstat.szigriszt_pazos(text)
        nivel, descripcion = interpretar_szigriszt_pazos(szigriszt_score)
        
        fernandez_huerta = textstat.fernandez_huerta(text)
        gutierrez_polini = textstat.gutierrez_polini(text)
        crawford = textstat.crawford(text)
        
        # escala inflesz
        if szigriszt_score >= 80:
            inflesz = "Muy Fácil"
        elif 80 > szigriszt_score >= 65:
            inflesz = "Bastante Fácil"
        elif 65 > szigriszt_score >= 55:
            inflesz = "Normal"
        elif 55 > szigriszt_score >= 40:
            inflesz = "Algo difícil"
        else:
            inflesz = "Muy difícil"
        
        return {
            "szigriszt_pazos": round(szigriszt_score, 2),
            "escala_szigriszt": nivel,
            "descripcion": descripcion,
            "fernandez_huerta": round(fernandez_huerta, 2),
            "gutierrez_polini": round(gutierrez_polini, 2),
            "crawford": round(crawford, 2),
            "inflesz": inflesz,
        }
    except Exception as e:
        return {
            "szigriszt_pazos": 0,
            "escala_szigriszt": "Error",
            "mensaje": f"Error al analizar: {str(e)}",
            "calidad": "ERROR",
        }
    
def check_language_tool(text):
    tool = language_tool_python.LanguageTool('es')
    matches = tool.check(text)
    return matches


def grammar_match_to_dict(match):
    """Convierte un match de language_tool_python en un dict serializable a JSON."""
    return {
        "ruleId": match.rule_id,
        "message": match.message,
        "offset": match.offset,
        "errorLength": match.error_length,
        "replacements": match.replacements,
    }



def escribir_batch(filas, output_path):
    """Agrega un batch de filas al CSV de salida (crea el archivo con header si no existe)."""
    if not filas:
        return
    df_batch = pd.DataFrame(filas)
    existe = os.path.exists(output_path)
    # utf-8-sig solo al crear el archivo: en modo append volvería a escribir el BOM en medio del archivo
    df_batch.to_csv(
        output_path,
        mode="a" if existe else "w",
        header=not existe,
        index=False,
        encoding="utf-8" if existe else "utf-8-sig",
    )


def main():
    df = pd.read_csv(EJS_PATH + INPUT_FILE, encoding="utf-8")
    output_path = EJS_PATH + OUTPUT_FILE

    ya_procesadas = 0
    if os.path.exists(output_path):
        ya_procesadas = len(pd.read_csv(output_path, encoding="utf-8-sig"))
        print(f"Retomando: {ya_procesadas} filas ya procesadas en {output_path}")

    lt_server = os.environ.get("LT_SERVER")
    if lt_server:
        tool = language_tool_python.LanguageTool("es", remote_server=lt_server)
    else:
        tool = language_tool_python.LanguageTool("es")
    filas = []
    try:
        for i in range(ya_procesadas, len(df)):
            print(f"########## Evaluando gramática fila {i + 1}/{len(df)} ###########")
            solgen = df.iloc[i]["SolGen_Polya_Text"]
            if not isinstance(solgen, str):
                solgen = ""

            fila = df.iloc[i].to_dict()

            grammar_res = check_grammar_szirgriszt(solgen)
            fila["grammar_eval"] = json.dumps(grammar_res, ensure_ascii=False)

            language_tool_res = tool.check(solgen) if solgen.strip() else []
            fila["language_tool_eval"] = json.dumps(
                [grammar_match_to_dict(m) for m in language_tool_res], ensure_ascii=False
            )

            fila["cant_errores_language_tool"] = len(language_tool_res)

            filas.append(fila)
            if len(filas) >= BATCH_SIZE:
                escribir_batch(filas, output_path)
                filas = []
    finally:
        # Escribe lo que haya quedado pendiente (también si se interrumpe con Ctrl+C o hay un error)
        escribir_batch(filas, output_path)
        tool.close()

    print(f"Listo. Resultados en {output_path}")

if __name__ == "__main__":
    main()
