import json
import re


def extraer_json(texto):
    """Extrae el JSON de la respuesta de un LLM, aunque venga envuelto en un bloque
    markdown (```json ... ```) o precedido/seguido de texto explicativo."""
    texto = (texto or "").strip()

    # 1) Bloque de código markdown en cualquier parte del texto
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", texto, re.DOTALL)
    if match:
        return match.group(1).strip()

    # 2) Desde la primera { o [ hasta la última } o ] correspondiente
    inicio = min((i for i in (texto.find("{"), texto.find("[")) if i != -1), default=-1)
    if inicio != -1:
        cierre = "}" if texto[inicio] == "{" else "]"
        fin = texto.rfind(cierre)
        if fin > inicio:
            return texto[inicio:fin + 1]

    return texto


def safe_json_loads(texto):
    """Parsea JSON devuelto por un LLM, tolerando el fence markdown ```json ... ```,
    texto alrededor del JSON y backslashes sueltos (p.ej. notación matemática tipo
    \\( \\) o \\times) que no son escapes JSON válidos."""
    extraido = extraer_json(texto)
    if not extraido:
        raise ValueError(f"La respuesta del modelo está vacía. Texto recibido: {texto!r}")
    try:
        return json.loads(extraido)
    except json.JSONDecodeError:
        reparado = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', extraido)
        try:
            return json.loads(reparado)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"No se pudo parsear JSON de la respuesta del modelo ({e}).\n"
                f"--- Respuesta cruda ---\n{texto}\n-----------------------"
            ) from e


def try_json_loads(texto, contexto=""):
    """Como safe_json_loads, pero si la respuesta está vacía o no es JSON válido
    imprime un aviso y devuelve None en lugar de lanzar una excepción."""
    try:
        return safe_json_loads(texto)
    except ValueError as e:
        primera_linea = str(e).splitlines()[0]
        print(f"########## Respuesta inválida en {contexto}, se saltea: {primera_linea} ###########")
        return None


def eval_y_score(evaluacion):
    """Devuelve (evaluacion, score), o (None, None) si la evaluación se salteó."""
    if not isinstance(evaluacion, dict):
        return (None, None)
    return (evaluacion, evaluacion.get("score"))
