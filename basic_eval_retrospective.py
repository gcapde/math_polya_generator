from openai import OpenAI
import pandas as pd
import os
import json
from json_utils import try_json_loads, eval_y_score

MAP_SECCIONES = {
    "resultado_verificable": [0, "prompt_resultado_verificable.txt"],
    "solucion_alternativa": [1, "prompt_solucion_alternativa.txt"],
    "aplicacion_a_otro_problema": [2, "prompt_aplicacion_a_otro_problema.txt"],
    "utiliza_todos_los_datos": [3, "prompt_utiliza_todos_los_datos.txt"],
    "aplica_todas_las_condiciones": [4, "prompt_aplica_todas_las_condiciones.txt"],
    "reflexion_final": [5, "prompt_reflexion_final.txt"]
}


def read_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()

def problem_retrospective_llm_eval(excercise,prompt, response,model_name,client, reasoning=None):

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


def problem_retrospective_eval(solgen, excercise, model_name, prompt_folder, client, reasoning=None):

    secciones = ["resultado_verificable","solucion_alternativa","aplicacion_a_otro_problema","utiliza_todos_los_datos","aplica_todas_las_condiciones","reflexion_final"]
    

    prompt = ""
    evaluaciones = []
    vision_retrospectiva = solgen["vision_retrospectiva"]
    for seccion in secciones:

        prompt = read_file(prompt_folder + MAP_SECCIONES[seccion][1])
        # Algunas generaciones ubican estas secciones como hermanas de "vision_retrospectiva" en vez de anidadas
        response = vision_retrospectiva.get(seccion, solgen.get(seccion))
        text_eval = problem_retrospective_llm_eval(excercise, prompt, response, model_name, client, reasoning)
        evaluaciones.append(try_json_loads(text_eval, f"sección '{seccion}'"))

    resultados = [
        elemento
        for evaluacion in evaluaciones
        for elemento in eval_y_score(evaluacion)
    ]

    return resultados

    
    

if __name__ == "__main__":
    problem_retrospective_eval(solgen={"vision_retrospectiva": {}}, excercise="A", model_name=MODEL_NAME, prompt_folder=PROMPT_PATH)
