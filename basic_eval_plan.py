from openai import OpenAI
import pandas as pd
import os
import json
from json_utils import try_json_loads, eval_y_score



MAP_SECCIONES = {
    "descripcion": [0, "prompt_step_desc_eval.txt"],
    "resultado": [1, "prompt_step_eval.txt"]
}


def read_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()

def problem_llm_eval_plan(excercise,prompt, response,model_name, pasos_ant, client, reasoning=None):

    # Concatenar el prompt con la entrada
    full_prompt = f"{prompt}\n Letra de ejercicio: {excercise}\n Pasos anteriores:\n{pasos_ant}\n Sección a evaluar:{response}\n"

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

def eval_plan(solgen, excercise, model_name, prompt_folder, client, reasoning=None):

    pasos = solgen["ejecucion_del_plan"]["pasos"]
    subsecciones = ["descripcion","resultado"]

    prompt = ""
    evaluaciones = []
    for i, paso in enumerate(pasos):
        eval_paso = []
        for subseccion in subsecciones:
            pasos_ant = "\n\n".join(
                f"Paso {indice + 1}:\n"
                f"Descripción: {paso_anterior.get('descripcion', '')}\n"
                f"Resultado: {paso_anterior.get('resultado', '')}"
                for indice, paso_anterior in enumerate(pasos[:i])
            )
            if not pasos_ant:
                pasos_ant = "No hay pasos anteriores."
            prompt = read_file(prompt_folder + MAP_SECCIONES[subseccion][1])
            # Genero la salida
            # Algunos modelos omiten claves (p.ej. 'resultado' embebido en 'descripcion')
            response = paso.get(subseccion)
            if not response:
                print(f"AVISO: paso {i + 1} no tiene '{subseccion}'; se evalúa como sección vacía.")
                response = f"(El paso no incluye la sección '{subseccion}')"

            text_eval = problem_llm_eval_plan(excercise, prompt, response, model_name, pasos_ant, client, reasoning)
            eval_paso.append(try_json_loads(text_eval, f"paso {i + 1} / '{subseccion}'"))
        evaluaciones.append(eval_paso)

    resultados = [
        elemento
        for evaluaciones_paso in evaluaciones
        for evaluacion in evaluaciones_paso
        for elemento in eval_y_score(evaluacion)
    ]

    return resultados

    
    

if __name__ == "__main__":
    eval_plan(solgen={"ejecucion_del_plan": {"pasos": []}}, excercise="A", model_name=MODEL_NAME, prompt_folder=PROMPT_PATH, apikey=OPENAI_API_KEY)
