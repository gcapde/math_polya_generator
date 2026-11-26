import json
import re
from openai import OpenAI
import pandas as pd
import os
from basic_eval_plan import eval_plan, MAP_SECCIONES as PLAN_MAP_SECCIONES
from basic_eval_problem_understanding import problem_understanding_eval, MAP_SECCIONES as UNDERSTANDING_MAP_SECCIONES
from basic_eval_retrospective import problem_retrospective_eval, MAP_SECCIONES as RETROSPECTIVE_MAP_SECCIONES
from basic_eval_formulation_of_a_plan import eval_formulation_of_a_plan, MAP_SECCIONES as FORMULATION_MAP_SECCIONES
from json_utils import safe_json_loads
import textstat
import loadenv
from anthropic import AnthropicFoundry
from dotenv import load_dotenv

load_dotenv()

endpoint = os.getenv("PROYECT_ENDPOINT")
deployment_name = os.getenv("DEPLOYMENT_NAME")
apikey = os.getenv("API_KEY")

if deployment_name=="openai":
    client = OpenAI(api_key=apikey)    
    # Modelo de OpenAI a utilizar
    MODEL_NAME = "gpt-6.1-sol"
    REASONING = "high"
else:
    print("Using AnthropicFoundry client")
    print(f"Proyect endpoint {endpoint}")
    print(f"Deployment name {deployment_name}")
    client = AnthropicFoundry(
        api_key=apikey,
        base_url=endpoint
    )
    MODEL_NAME = "claude-opus-5-5-fast"

# Archivos de entrada y salida
PROMPT_PATH = "prompts/evalpolya/"
EJS_PATH = "outputs/"
INPUT_FILE = "ejs_gemma4.csv"
OUTPUT_FILE = "resultados_eval_gemma4_-claude.csv"
BATCH_SIZE = 5
REASONING = None


def es_json(valor):
    """Indica si valor es un string que contiene JSON parseable."""
    if not isinstance(valor, str):
        return False
    try:
        safe_json_loads(valor)
    except ValueError:
        return False
    return True


def ordered_names(map_secciones):
    """Nombres de sección en el orden en que la función de evaluación los recorre."""
    return sorted(map_secciones, key=lambda nombre: map_secciones[nombre][0])


def res_to_columns(res, names):
    """Convierte la lista alternada [json, score, json, score, ...] en columnas nombradas."""
    fila = {}
    for i, name in enumerate(names):
        fila[f"{name}_json"] = json.dumps(res[2 * i], ensure_ascii=False)
        fila[f"{name}_score"] = res[2 * i + 1]
    return fila


def escribir_batch(filas, output_path):
    """Agrega un batch de filas al CSV de salida (crea el archivo con header si no existe).

    Como la cantidad de pasos del plan varía entre filas, un batch puede traer columnas
    que el archivo todavía no tiene: en ese caso se reescribe el archivo con la unión de columnas.
    """
    if not filas:
        return
    df_batch = pd.DataFrame(filas)

    if not os.path.exists(output_path):
        df_batch.to_csv(output_path, index=False, encoding="utf-8-sig")
        return

    columnas = pd.read_csv(output_path, nrows=0, encoding="utf-8-sig").columns
    if set(df_batch.columns) <= set(columnas):
        # Mismas columnas (o un subconjunto): se agrega al final respetando el orden del header.
        # utf-8 sin BOM en modo append para no escribir el BOM en medio del archivo
        df_batch.reindex(columns=columnas).to_csv(
            output_path, mode="a", header=False, index=False, encoding="utf-8"
        )
    else:
        # Aparecieron columnas nuevas (más pasos): se reescribe el archivo completo
        df_prev = pd.read_csv(output_path, encoding="utf-8-sig")
        pd.concat([df_prev, df_batch], ignore_index=True).to_csv(
            output_path, index=False, encoding="utf-8-sig"
        )


def procesar_fila(df, i, filas):
    """Evalúa la fila i y agrega a filas sus columnas originales más las de evaluación."""
    fila = df.iloc[i].to_dict()
    solgen_raw = df.iloc[i]["SolGen_Polya_JSON"]
    if not es_json(solgen_raw):
        print(f"########## Fila {i} sin JSON válido ###########")
        filas.append(fila)
        return

    excercise = df.iloc[i]["Letra"]
    solgen = safe_json_loads(solgen_raw)

    print(f"########## Evaluando fila {i + 1}/{len(df)} ###########")
    print("########## Estoy evaluando comprensión del problema ###########")
    res = problem_understanding_eval(solgen, excercise, MODEL_NAME, PROMPT_PATH + "problem_understanding/", client,REASONING)
    print("Resultado comprensión del problema: ", res)
    fila.update(res_to_columns(res, ordered_names(UNDERSTANDING_MAP_SECCIONES)))

    print("########## Estoy evaluando concepción de un plan de resolución ###########")
    res = eval_formulation_of_a_plan(solgen, excercise, MODEL_NAME, PROMPT_PATH + "concepcion_de_un_plan/", client,REASONING)
    print("Resultado concepción de un plan de resolución: ", res)
    fila.update(res_to_columns(res, ordered_names(FORMULATION_MAP_SECCIONES)))

    # El plan tiene un número variable de pasos, cada uno con las mismas subsecciones
    pasos = solgen["ejecucion_del_plan"]["pasos"]
    subsecciones = ordered_names(PLAN_MAP_SECCIONES)
    nombres_pasos = [f"paso{paso_idx + 1}_{sub}" for paso_idx in range(len(pasos)) for sub in subsecciones]
    print("########## Estoy evaluando ejecución del plan ###########")
    res = eval_plan(solgen, excercise, MODEL_NAME, PROMPT_PATH + "ejecucion_de_plan/", client, REASONING)
    print("Resultado ejecución del plan: ", res)
    fila.update(res_to_columns(res, nombres_pasos))

    print("########## Estoy evaluando visión retrospectiva ###########")
    res = problem_retrospective_eval(solgen, excercise, MODEL_NAME, PROMPT_PATH + "vision_retrospectiva/", client,REASONING)
    print("Resultado visión retrospectiva: ", res)
    fila.update(res_to_columns(res, ordered_names(RETROSPECTIVE_MAP_SECCIONES)))

    filas.append(fila)




def main():
    # Leer los archivos
    df = pd.read_csv(EJS_PATH + INPUT_FILE, encoding="utf-8")
    output_path = EJS_PATH + OUTPUT_FILE

    ya_procesadas = 0
    if os.path.exists(output_path):
        ya_procesadas = len(pd.read_csv(output_path, encoding="utf-8-sig"))
        print(f"Retomando: {ya_procesadas} filas ya procesadas en {output_path}")

    filas = []
    try:
        for i in range(ya_procesadas, len(df)):
            procesar_fila(df, i, filas)
            if len(filas) >= BATCH_SIZE:
                escribir_batch(filas, output_path)
                filas = []
    finally:
        escribir_batch(filas, output_path)

    print(f"Listo. Resultados en {output_path}")




if __name__ == "__main__":
    main()
