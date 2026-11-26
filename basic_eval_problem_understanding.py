from openai import OpenAI
import pandas as pd
import os
import json
from json_utils import try_json_loads, eval_y_score


MAP_SECCIONES = {
    "descripcion_del_problema": [0, "prompt_desc_eval.txt"],
    "datos": [1, "prompt_data_eval.txt"],
    "incognita": [2, "prompt_unknowns_eval.txt"],
    "condiciones": [3, "prompt_conditions_eval.txt"],
    "informacion_irrelevante": [4, "prompt_irrelevant_data.txt"],
    "informacion_redundante": [5, "prompt_redundant_data.txt"],
    "solucion_viable": [6, "prompt_solution_feasibility_eval.txt"]
}


def read_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()

def problem_understanding_llm_eval(excercise,prompt, response,model_name,client, reasoning=None):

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

def problem_understanding_eval(solgen, excercise, model_name, prompt_folder, client, reasoning=None):


    secciones = ["descripcion_del_problema","datos","incognita","condiciones","informacion_irrelevante","informacion_redundante","solucion_viable"]
    

    prompt = ""
    evaluaciones = []
    for seccion in secciones:

        prompt = read_file(prompt_folder + MAP_SECCIONES[seccion][1])
        # Genero la salida
        response = solgen["comprension_del_problema"][seccion]
        text_eval = problem_understanding_llm_eval(excercise, prompt, response, model_name, client, reasoning)
        evaluaciones.append(try_json_loads(text_eval, f"sección '{seccion}'"))

    resultados = [
        elemento
        for evaluacion in evaluaciones
        for elemento in eval_y_score(evaluacion)
    ]
    return resultados

    
    

if __name__ == "__main__":
    problem_understanding_eval(solgen={"comprension_del_problema": {}}, excercise="A", model_name="gpt-6-sol", prompt_folder="prompts/evalpolya/problem_understanding/")
