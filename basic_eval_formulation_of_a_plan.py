from openai import OpenAI
import pandas as pd
import os
import json
from json_utils import try_json_loads, eval_y_score


MAP_SECCIONES = {
    "problema_similar": [0, "prompt_similar_problem_eval.txt"],
    "propiedad_matematica": [1, "prompt_math_property_eval.txt"],
    "heuristica": [2, "prompt_heuristica_eval.txt"],
    "estrategia_de_solucion": [3, "prompt_estrategia_eval.txt"]
}


def read_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()

def problem_formulation_of_a_plan_eval(excercise,prompt, response,model_name,client, reasoning=None):


    # Concatenar el prompt con la entrada
    full_prompt = f"{prompt}\n Letra de ejercicio: {excercise}\n Sección a evaluar:{response}"

    # # Evaluación con OpenAI
    # kwargs = {"reasoning": {"effort": reasoning}} if reasoning else {}
    # response = client.responses.create(
    #     model=model_name,
    #     input=full_prompt,
    #     **kwargs
    # )

    # return response.output_text

    # Evaluación con Anthropic
    message = client.messages.create(
        model=model_name,
        messages=[
            {"role": "user", "content": full_prompt}
        ],
        max_tokens=4096,
    )

    response = "".join(
        block.text for block in message.content
        if block.type == "text"
    )

    return response


def eval_formulation_of_a_plan(solgen, excercise, model_name, prompt_folder, client, reasoning=None):

    secciones = ["problema_similar","propiedad_matematica","heuristica","estrategia_de_solucion"]
    

    prompt = ""
    evaluaciones = []
    for seccion in secciones:

        prompt = read_file(prompt_folder + MAP_SECCIONES[seccion][1])
        # Genero la salida
        response = solgen["concepcion_de_un_plan_de_resolucion"][seccion]

        text_eval = problem_formulation_of_a_plan_eval(excercise, prompt, response, model_name, client, reasoning)
        evaluaciones.append(try_json_loads(text_eval, f"sección '{seccion}'"))

    resultados = [
        elemento
        for evaluacion in evaluaciones
        for elemento in eval_y_score(evaluacion)
    ]

    return resultados

    
    

if __name__ == "__main__":
    eval_formulation_of_a_plan(solgen={"concepcion_de_un_plan_de_resolucion": {}}, excercise="A", model_name=MODEL_NAME, prompt_folder=PROMPT_PATH, apikey=OPENAI_API_KEY)
